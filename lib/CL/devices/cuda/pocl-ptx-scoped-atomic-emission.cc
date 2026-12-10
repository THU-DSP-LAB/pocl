#include "pocl-ptx-scoped-atomics.h"
#include "pocl-ptx-scoped-rmw.h"

#include "pocl_debug.h"
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Module.h>
#include <optional>
#include <vector>

namespace pocl::cuda {
namespace {

using namespace llvm;

constexpr unsigned Global = 1;
constexpr unsigned Shared = 3;

struct MemoryOp {
  Instruction *IR;
  Value *Address;
  Value *ValueToWrite;
  Value *Compare;
  IntegerType *Type;
  Align Alignment;
  AtomicOrdering Success;
  AtomicOrdering Failure;
  SyncScope::ID Scope;
};

std::optional<MemoryOp> memoryOp(Instruction &Instruction) {
  constexpr auto None = AtomicOrdering::NotAtomic;
  if (auto *Load = dyn_cast<LoadInst>(&Instruction))
    return MemoryOp{Load,
                    Load->getPointerOperand(),
                    nullptr,
                    nullptr,
                    dyn_cast<IntegerType>(Load->getType()),
                    Load->getAlign(),
                    Load->getOrdering(),
                    None,
                    Load->getSyncScopeID()};
  if (auto *Store = dyn_cast<StoreInst>(&Instruction))
    return MemoryOp{Store,
                    Store->getPointerOperand(),
                    Store->getValueOperand(),
                    nullptr,
                    dyn_cast<IntegerType>(Store->getValueOperand()->getType()),
                    Store->getAlign(),
                    Store->getOrdering(),
                    None,
                    Store->getSyncScopeID()};
  if (auto *Rmw = dyn_cast<AtomicRMWInst>(&Instruction))
    return MemoryOp{Rmw,
                    Rmw->getPointerOperand(),
                    Rmw->getValOperand(),
                    nullptr,
                    dyn_cast<IntegerType>(Rmw->getType()),
                    Rmw->getAlign(),
                    Rmw->getOrdering(),
                    None,
                    Rmw->getSyncScopeID()};
  if (auto *CAS = dyn_cast<AtomicCmpXchgInst>(&Instruction))
    return MemoryOp{CAS,
                    CAS->getPointerOperand(),
                    CAS->getNewValOperand(),
                    CAS->getCompareOperand(),
                    dyn_cast<IntegerType>(CAS->getCompareOperand()->getType()),
                    CAS->getAlign(),
                    CAS->getSuccessOrdering(),
                    CAS->getFailureOrdering(),
                    CAS->getSyncScopeID()};
  return std::nullopt;
}

struct TargetOp {
  MemoryOp Access;
  StringRef Space;
  StringRef Scope;
};

StringRef printedScope(AtomicScope Scope) {
  switch (Scope) {
  case AtomicScope::WorkGroup:
    return "cta";
  case AtomicScope::Device:
    return "gpu";
  case AtomicScope::System:
    return "sys";
  }
  llvm_unreachable("unknown scoped atomic scope");
}

bool validate(const MemoryOp &Access) {
  const auto Space = Access.Address->getType()->getPointerAddressSpace();
  if (Space != Global && Space != Shared)
    return false;
  if (!Access.Type ||
      (Access.Type->getBitWidth() != 32 && Access.Type->getBitWidth() != 64))
    return false;
  if (auto *Rmw = dyn_cast<AtomicRMWInst>(Access.IR);
      Rmw && !findScopedRmw(Rmw->getOperation()))
    return false;
  return Access.Alignment.value() >= Access.Type->getBitWidth() / 8;
}

const char *ordering(bool Acquire, bool Release) {
  if (Acquire)
    return Release ? "acq_rel" : "acquire";
  return Release ? "release" : "relaxed";
}

bool conditionalAcquire(const MemoryOp &Access) {
  return Access.Compare &&
         (isAcquireOrStronger(Access.Success) != isAcquireOrStronger(Access.Failure));
}

std::string sharedCasLoop(const ScopedRmw &Op, StringRef Qualifiers) {
  constexpr StringLiteral Retry = "pocl_rmw_retry_${:uid}";
  const StringRef Inputs =
      Op.Operation == ScopedRmw::BinOp::Xchg ? "$2" : "$0, $2";
  // The successful CAS returns the exact value whose update it committed.
  // On mismatch, the full observed word is the next expected value.
  return (Twine("{\n\t.reg .b64 observed, desired;\n\t") +
          ".reg .pred retry;\n\t"
          "ld.relaxed.cta.shared.b64 $0, [$1];\n" +
          Retry + ":\n\t" +
          Op.Shared64CasUpdate + " desired, " + Inputs +
          ";\n\tatom" + Qualifiers + ".cas.b64 observed, [$1], $0, desired;\n\t" +
          "setp.ne.u64 retry, observed, $0;\n\t"
          "mov.b64 $0, observed;\n\t"
          "@retry bra " + Retry + ";\n\t}")
      .str();
}

std::string rmwAssembly(const TargetOp &Target, const std::string &Qualifiers,
                        const std::string &Prefix) {
  const auto &Access = Target.Access;
  const auto &Op = *findScopedRmw(cast<AtomicRMWInst>(Access.IR)->getOperation());
  const auto Width = Access.Type->getBitWidth();
  // The successful aligned CAS provides the source RMW's acquire/release
  // ordering. Its SC prefix, if any, belongs to the logical operation.
  if (Width == 64 && Target.Space == "shared")
    return Prefix + sharedCasLoop(Op, Qualifiers);
  return Prefix + "atom" + Qualifiers + Op.PtxOpcodeAndType.str() +
         std::to_string(Width) + " $0, [$1], $2;";
}

std::string assembly(const TargetOp &Target) {
  const auto &Access = Target.Access;
  const auto TypeBits = std::to_string(Access.Type->getBitWidth());
  bool Acquire = isAcquireOrStronger(Access.Success) &&
                 !isa<StoreInst>(Access.IR) && !conditionalAcquire(Access);
  bool Release =
      isReleaseOrStronger(Access.Success) && !isa<LoadInst>(Access.IR);
  const std::string Qualifiers = (Twine(".") + ordering(Acquire, Release) +
                                  "." + Target.Scope + "." + Target.Space)
                                     .str();

  std::string Code;
  if (Access.Success == AtomicOrdering::SequentiallyConsistent)
    Code = (Twine("fence.sc.") + Target.Scope + ";\n\t").str();

  if (isa<LoadInst>(Access.IR))
    return Code + "ld" + Qualifiers + ".b" + TypeBits + " $0, [$1];";
  if (isa<StoreInst>(Access.IR))
    return Code + "st" + Qualifiers + ".b" + TypeBits + " [$0], $1;";
  if (isa<AtomicRMWInst>(Access.IR))
    return rmwAssembly(Target, Qualifiers, Code);

  Code += "atom" + Qualifiers + ".cas.b" + TypeBits + " $0, [$1], $2, $3;";
  if (conditionalAcquire(Access)) {
    const char *Comparison = isAcquireOrStronger(Access.Success) ? "eq" : "ne";
    Code += std::string("{ .reg .pred p; setp.") + Comparison + ".u" + TypeBits +
            " p, $0, $2; @p fence.acq_rel." + Target.Scope.str() + "; }";
  }
  return Code;
}

bool isSubtraction(const Instruction &Instruction) {
  const auto *Rmw = dyn_cast<AtomicRMWInst>(&Instruction);
  return Rmw && Rmw->getOperation() == AtomicRMWInst::Sub;
}

const char *registerClass(unsigned Width) { return Width == 64 ? "l" : "r"; }

CallInst *emitInstruction(TargetOp Target) {
  const auto &Access = Target.Access;
  IRBuilder<> Builder(Access.IR);
  const bool Store = isa<StoreInst>(Access.IR);
  const char *Reg = registerClass(Access.Type->getBitWidth());
  const unsigned AddressWidth = Target.Space == "global" ? 64 : 32;
  const char *AddressReg = registerClass(AddressWidth);
  auto *AddressTy = Builder.getIntNTy(AddressWidth);
  auto *Address = Builder.CreatePtrToInt(Access.Address, AddressTy);
  SmallVector<Value *, 3> Operands{Address};
  if (Access.Compare)
    Operands.push_back(Access.Compare);
  auto *Operand = Access.ValueToWrite;
  // PTX has no atomic subtraction. Preserve modulo-width arithmetic,
  // including the signed minimum operand, before emitting the atomic add.
  if (isSubtraction(*Access.IR))
    Operand = Builder.CreateNeg(Operand);
  if (Operand)
    Operands.push_back(Operand);
  SmallVector<Type *, 3> Types;
  for (auto *Operand : Operands)
    Types.push_back(Operand->getType());

  // The CAS result is used again by the conditional fence and must not
  // overwrite its comparison operand. The clobber also orders ordinary IR.
  std::string Regs = Store ? "" : (Twine("=&") + Reg + ",").str();
  Regs += AddressReg;
  for (size_t Index = 1; Index < Operands.size(); ++Index)
    Regs += (Twine(",") + Reg).str();
  Regs += ",~{memory}";
  Type *RetTy = Store ? Builder.getVoidTy() : Access.Type;
  auto *Signature = FunctionType::get(RetTy, Types, false);
  return Builder.CreateCall(
      InlineAsm::get(Signature, assembly(Target), Regs, true), Operands);
}

void emit(TargetOp Target) {
  auto &Access = Target.Access;
  Value *Value = emitInstruction(Target);
  if (auto *CAS = dyn_cast<AtomicCmpXchgInst>(Access.IR)) {
    IRBuilder<> Builder(Access.IR);
    auto *Success = Builder.CreateICmpEQ(Value, Access.Compare);
    Value =
        Builder.CreateInsertValue(PoisonValue::get(CAS->getType()), Value, 0);
    Value = Builder.CreateInsertValue(Value, Success, 1);
  }
  if (!Access.IR->getType()->isVoidTy())
    Access.IR->replaceAllUsesWith(Value);
  Access.IR->eraseFromParent();
}

std::optional<AtomicScope> knownScope(LLVMContext &Context,
                                      SyncScope::ID Scope) {
  for (auto Choice : AtomicScopes)
    if (scopedAtomicId(Context, Choice) == Scope)
      return Choice;
  return std::nullopt;
}

struct ScopedInstruction {
  Instruction *IR;
  AtomicScope Scope;
};

std::optional<std::vector<ScopedInstruction>>
collectFunction(Function &Function) {
  std::vector<ScopedInstruction> Operations;
  for (auto &Instruction : instructions(Function)) {
    auto Access = memoryOp(Instruction);
    if (!Access)
      continue;
    const auto Scope = knownScope(Function.getContext(), Access->Scope);
    if (!Scope)
      continue;
    if (!validate(*Access))
      return std::nullopt;
    Operations.push_back({&Instruction, *Scope});
  }
  return Operations;
}

void emitCurrentInstruction(ScopedInstruction Site) {
  // Earlier operations may have replaced this instruction's operands through
  // RAUW. Only the pending instruction identity and its scope are stable.
  const auto Access = memoryOp(*Site.IR);
  assert(Access);
  const bool IsShared =
      Access->Address->getType()->getPointerAddressSpace() == Shared;
  // OpenCL bounds the scope of atomics on local storage to one work-group.
  const auto Scope = IsShared ? AtomicScope::WorkGroup : Site.Scope;
  emit({*Access, IsShared ? "shared" : "global", printedScope(Scope)});
}

} // namespace

std::unique_ptr<llvm::Module>
emitGpidlScopedAtomics(std::unique_ptr<llvm::Module> Module) {
  for (auto &Function : *Module) {
    auto Operations = collectFunction(Function);
    if (!Operations) {
      POCL_MSG_ERR("[CUDA] GPIDL scoped atomic requires a naturally aligned "
                   "global or shared address\n");
      return nullptr;
    }
    for (auto Operation : *Operations)
      emitCurrentInstruction(Operation);
  }
  return Module;
}

} // namespace pocl::cuda
