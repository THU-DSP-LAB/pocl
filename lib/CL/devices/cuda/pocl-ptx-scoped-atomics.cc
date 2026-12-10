#include "pocl-ptx-gen-internal.h"
#include "pocl-ptx-scoped-atomics.h"
#include "pocl-ptx-scoped-rmw.h"

#include "pocl_debug.h"
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>
#include <optional>
#include <vector>

namespace pocl::cuda {
namespace {

using namespace llvm;

enum class Operation { Load, Store, Rmw, CompareExchange };

struct AtomicOperation {
  Operation Kind;
  AtomicRMWInst::BinOp Rmw = AtomicRMWInst::BAD_BINOP;
};

struct Order {
  unsigned Source;
  AtomicOrdering IR;
};

constexpr std::array Orders = {
    Order{0, AtomicOrdering::Monotonic}, Order{2, AtomicOrdering::Acquire},
    Order{3, AtomicOrdering::Release}, Order{4, AtomicOrdering::AcquireRelease},
    Order{5, AtomicOrdering::SequentiallyConsistent}};

struct AtomicCall {
  CallInst *Call;
  Operation Kind;
  IntegerType *Type;
  AtomicRMWInst::BinOp Rmw;
};

struct Operands {
  Value *Pointer;
  Value *Compare;
  Value *ValueToWrite;
  Value *Success;
  Value *Failure;
  Value *Scope;
};

struct Variant {
  AtomicScope Scope;
  Order Success;
  Order Failure;
};

StringRef overloadedName(StringRef Name) {
  if (!Name.consume_front("_Z"))
    return {};
  unsigned Size = 0;
  if (Name.consumeInteger(10, Size) || Size > Name.size())
    return {};
  return Name.take_front(Size);
}

std::optional<AtomicOperation> operation(StringRef Name) {
  auto Base = overloadedName(Name);
  if (!Base.consume_front("__pocl_gpidl_atomic_v1_"))
    return std::nullopt;
  for (const auto &Entry : ScopedRmwOperations)
    if (Entry.Marker == Base)
      return AtomicOperation{Operation::Rmw, Entry.Operation};
  return StringSwitch<std::optional<AtomicOperation>>(Base)
      .Case("load", AtomicOperation{Operation::Load})
      .Case("store", AtomicOperation{Operation::Store})
      .Case("cas", AtomicOperation{Operation::CompareExchange})
      .Default(std::nullopt);
}

bool checkPointer(const CallInst &Call) {
  auto *Ptr = dyn_cast<PointerType>(Call.getArgOperand(0)->getType());
  if (!Ptr)
    return false;
  const unsigned Space = Ptr->getAddressSpace();
  return Space == 0 || Space == 1 || Space == 3;
}

Type *valueType(const CallInst &Call, Operation Kind) {
  if (Kind == Operation::Load)
    return Call.getType();
  auto *Operand = Call.getArgOperand(1)->getType();
  if (Kind != Operation::CompareExchange)
    return Operand;
  auto *Pair = dyn_cast<FixedVectorType>(Operand);
  if (Pair && Pair->getNumElements() == 2)
    return Pair->getElementType();
  return nullptr;
}

bool validControl(Type *Type) {
  auto *Vector = dyn_cast<FixedVectorType>(Type);
  return Vector && Vector->getNumElements() == 4 &&
         Vector->getElementType()->isIntegerTy(32);
}

bool validWidth(const IntegerType *Type) {
  return Type && (Type->getBitWidth() == 32 || Type->getBitWidth() == 64);
}

std::optional<AtomicCall> describe(CallInst &Call, AtomicOperation Op) {
  const auto Kind = Op.Kind;
  const unsigned NumArgs = Kind == Operation::Load ? 2 : 3;
  if (Call.arg_size() != NumArgs || !checkPointer(Call) ||
      !validControl(Call.getArgOperand(NumArgs - 1)->getType()))
    return std::nullopt;
  auto *Element = dyn_cast_or_null<IntegerType>(valueType(Call, Kind));
  if (!validWidth(Element))
    return std::nullopt;
  if (Kind == Operation::Store ? !Call.getType()->isVoidTy()
                               : Call.getType() != Element)
    return std::nullopt;
  return AtomicCall{&Call, Kind, Element, Op.Rmw};
}

Value *field(IRBuilder<> &Builder, Value *Vector, unsigned Index) {
  if (auto *Scalar = findScalarElement(Vector, Index))
    return Scalar;
  return Builder.CreateExtractElement(Vector, Index);
}

Operands unpack(IRBuilder<> &Builder, const AtomicCall &Atomic) {
  auto &Call = *Atomic.Call;
  Value *Compare = nullptr;
  Value *Write = nullptr;
  if (Atomic.Kind == Operation::CompareExchange) {
    Compare = field(Builder, Call.getArgOperand(1), 0);
    Write = field(Builder, Call.getArgOperand(1), 1);
  } else if (Atomic.Kind != Operation::Load) {
    Write = Call.getArgOperand(1);
  }
  auto *Control = Call.getArgOperand(Call.arg_size() - 1);
  return {directGpidlAtomicAddress(Call.getArgOperand(0)),
          Compare,
          Write,
          field(Builder, Control, 0),
          field(Builder, Control, 1),
          field(Builder, Control, 2)};
}

bool validCasOrders(AtomicOrdering Success, AtomicOrdering Failure) {
  using A = AtomicOrdering;
  if (Failure == A::Monotonic)
    return true;
  if (Failure == A::SequentiallyConsistent)
    return Success == A::SequentiallyConsistent;
  // Release orders the successful write, while acquire orders the value
  // observed on failure. Keep each order on its own CAS outcome.
  return Failure == A::Acquire &&
         (Success == A::Release || isAcquireOrStronger(Success));
}

bool validOrders(Operation Kind, Order Success, Order Failure) {
  using A = AtomicOrdering;
  if (Kind == Operation::CompareExchange)
    return validCasOrders(Success.IR, Failure.IR);
  if (Failure.IR != A::Monotonic)
    return false;
  if (Kind == Operation::Load)
    return Success.IR != A::Release && Success.IR != A::AcquireRelease;
  if (Kind == Operation::Store)
    return Success.IR != A::Acquire && Success.IR != A::AcquireRelease;
  return true;
}

Value *scopeMatches(IRBuilder<> &Builder, Value *Scope, AtomicScope Choice) {
  auto *Match = Builder.CreateICmpEQ(
      Scope, Builder.getInt32(static_cast<unsigned>(Choice)));
  if (Choice != AtomicScope::WorkGroup)
    return Match;
  // PTX has no subgroup scope. CTA is the enclosing scope for subgroup
  // operations, matching the existing CUDA fence scope for subgroups.
  return Builder.CreateOr(Match,
                          Builder.CreateICmpEQ(Scope, Builder.getInt32(4)));
}

Value *matches(IRBuilder<> &Builder, const Operands &Input, Variant Choice) {
  auto *Scope = scopeMatches(Builder, Input.Scope, Choice.Scope);
  auto *Success = Builder.CreateICmpEQ(Input.Success,
                                       Builder.getInt32(Choice.Success.Source));
  if (!Input.Compare)
    return Builder.CreateAnd(Scope, Success);
  auto *Failure = Builder.CreateICmpEQ(Input.Failure,
                                       Builder.getInt32(Choice.Failure.Source));
  return Builder.CreateAnd(Scope, Builder.CreateAnd(Success, Failure));
}

struct Access {
  const AtomicCall &Atomic;
  const Operands &Input;
  Variant Choice;
};

using DetachedInstruction = std::unique_ptr<Instruction, ValueDeleter>;

struct AtomicInstructions {
  DetachedInstruction Effect;
  DetachedInstruction Projection;
  Value *Result;
};

AtomicInstructions materialize(const Access &Request) {
  IRBuilder<> Builder(Request.Atomic.Call->getContext());
  const auto &[Atomic, Input, Choice] = Request;
  const auto Scope = scopedAtomicId(Builder.getContext(), Choice.Scope);
  const Align Alignment(Atomic.Type->getBitWidth() / 8);
  switch (Atomic.Kind) {
  case Operation::Load: {
    auto *Load =
        Builder.CreateAlignedLoad(Atomic.Type, Input.Pointer, Alignment, true);
    Load->setAtomic(Choice.Success.IR, Scope);
    return {DetachedInstruction(Load), nullptr, Load};
  }
  case Operation::Store: {
    auto *Store = Builder.CreateAlignedStore(Input.ValueToWrite, Input.Pointer,
                                             Alignment, true);
    Store->setAtomic(Choice.Success.IR, Scope);
    return {DetachedInstruction(Store), nullptr, nullptr};
  }
  case Operation::Rmw: {
    auto *Rmw = Builder.CreateAtomicRMW(Atomic.Rmw, Input.Pointer,
                                        Input.ValueToWrite, Alignment,
                                        Choice.Success.IR, Scope);
    Rmw->setVolatile(true);
    return {DetachedInstruction(Rmw), nullptr, Rmw};
  }
  case Operation::CompareExchange: {
    auto *CAS = Builder.CreateAtomicCmpXchg(
        Input.Pointer, Input.Compare, Input.ValueToWrite, Alignment,
        Choice.Success.IR, Choice.Failure.IR, Scope);
    CAS->setVolatile(true);
    DetachedInstruction Effect(CAS);
    auto *Old = ExtractValueInst::Create(CAS, {0});
    return {std::move(Effect), DetachedInstruction(Old), Old};
  }
  }
  llvm_unreachable("unknown scoped atomic operation");
}

bool mightBe(Value *Value, unsigned Expected) {
  const auto *Constant = dyn_cast<ConstantInt>(Value);
  return !Constant || Constant->equalsInt(Expected);
}

bool mightChooseScope(Value *Value, AtomicScope Scope) {
  return mightBe(Value, static_cast<unsigned>(Scope)) ||
         (Scope == AtomicScope::WorkGroup && mightBe(Value, 4));
}

struct OrderingPair {
  Order Success;
  Order Failure;
};

std::vector<OrderingPair> orderings(Operation Kind, const Operands &Input) {
  std::vector<OrderingPair> Result;
  for (Order Success : Orders)
    for (Order Failure : Orders)
      if (validOrders(Kind, Success, Failure) &&
          mightBe(Input.Success, Success.Source) &&
          mightBe(Input.Failure, Failure.Source))
        Result.push_back({Success, Failure});
  return Result;
}

std::vector<Variant> variants(Operation Kind, const Operands &Input) {
  std::vector<Variant> Result;
  const auto Orderings = orderings(Kind, Input);
  for (auto Scope : AtomicScopes) {
    if (!mightChooseScope(Input.Scope, Scope))
      continue;
    for (auto Pair : Orderings)
      Result.push_back({Scope, Pair.Success, Pair.Failure});
  }
  return Result;
}

struct AtomicArm {
  BasicBlock *Block;
  Value *Result;
};

AtomicArm createVariant(const Access &Request) {
  auto *Merge = Request.Atomic.Call->getParent();
  auto *Function = Merge->getParent();
  auto *Selected = BasicBlock::Create(Function->getContext(), "atomic.selected",
                                      Function, Merge);
  IRBuilder<> Operation(Selected);
  auto Instructions = materialize(Request);
  Operation.Insert(Instructions.Effect.release());
  if (Instructions.Projection)
    Operation.Insert(Instructions.Projection.release());
  Operation.CreateBr(Merge);
  return {Selected, Instructions.Result};
}

bool fullyKnown(const Operands &Input) {
  return isa<ConstantInt>(Input.Scope) && isa<ConstantInt>(Input.Success) &&
         (!Input.Compare || isa<ConstantInt>(Input.Failure));
}

void replaceCall(CallInst &Call, Value *Result) {
  if (Result)
    Call.replaceAllUsesWith(Result);
  Call.eraseFromParent();
}

void lowerDynamic(AtomicCall Atomic, const Operands &Input,
                  ArrayRef<Variant> Choices) {
  auto &Call = *Atomic.Call;
  auto *Entry = Call.getParent();
  auto *Merge = Entry->splitBasicBlock(Call.getIterator(), "atomic.merge");
  Entry->getTerminator()->eraseFromParent();
  IRBuilder<> Dispatch(Entry);
  auto *Result = Call.getType()->isVoidTy()
                     ? nullptr
                     : PHINode::Create(Call.getType(), Choices.size(),
                                       "atomic.old", &Call);
  for (auto Choice : Choices) {
    const auto Arm = createVariant({Atomic, Input, Choice});
    auto *Next = BasicBlock::Create(Merge->getContext(), "atomic.next",
                                    Merge->getParent(), Merge);
    Dispatch.CreateCondBr(matches(Dispatch, Input, Choice), Arm.Block, Next);
    if (Result)
      Result->addIncoming(Arm.Result, Arm.Block);
    Dispatch.SetInsertPoint(Next);
  }
  // Unrecognized dynamic operands have no valid OpenCL ordering to emit.
  Dispatch.CreateUnreachable();
  replaceCall(Call, Result);
}

bool lower(AtomicCall Atomic, Value *NamedAddress) {
  IRBuilder<> Builder(Atomic.Call);
  auto Input = unpack(Builder, Atomic);
  if (NamedAddress)
    Input.Pointer = NamedAddress;
  const auto Choices = variants(Atomic.Kind, Input);
  if (Choices.empty())
    return false;
  if (fullyKnown(Input)) {
    assert(Choices.size() == 1);
    auto Instructions = materialize({Atomic, Input, Choices.front()});
    Builder.Insert(Instructions.Effect.release());
    if (Instructions.Projection)
      Builder.Insert(Instructions.Projection.release());
    replaceCall(*Atomic.Call, Instructions.Result);
  } else {
    lowerDynamic(Atomic, Input, Choices);
  }
  return true;
}

SmallVector<CallBase *, 8> atomicWrapperCallSites(Function &Wrapper) {
  SmallVector<CallBase *, 8> Sites;
  for (auto *User : Wrapper.users())
    if (auto *Call = dyn_cast<CallBase>(User))
      Sites.push_back(Call);
  return Sites;
}

void promoteWrapperStorage(Function &Function) {
  SmallVector<AllocaInst *, 16> Storage;
  if (Function.empty())
    return;
  for (auto &Instruction : Function.getEntryBlock())
    if (auto *Alloca = dyn_cast<AllocaInst>(&Instruction);
        Alloca && isAllocaPromotable(Alloca))
      Storage.push_back(Alloca);
  if (!Storage.empty()) {
    DominatorTree Tree(Function);
    PromoteMemToReg(Storage, Tree);
  }
}

bool hasAtomicCall(const Function &Function) {
  return any_of(instructions(Function), [](const Instruction &Instruction) {
    const auto *Call = dyn_cast<CallBase>(&Instruction);
    return Call && Call->getCalledFunction() &&
           operation(Call->getCalledFunction()->getName()).has_value();
  });
}

SmallVector<Function *, 8> atomicWrappers(Module &Module, StringRef Prefix) {
  SmallVector<Function *, 8> Wrappers;
  for (auto &Function : Module)
    if (overloadedName(Function.getName()).starts_with(Prefix) &&
        hasAtomicCall(Function))
      Wrappers.push_back(&Function);
  return Wrappers;
}

std::unique_ptr<Module>
specializeAtomicWrappers(std::unique_ptr<Module> Owned, StringRef Prefix) {
  for (auto *Wrapper : atomicWrappers(*Owned, Prefix)) {
    for (auto *Call : atomicWrapperCallSites(*Wrapper)) {
      InlineFunctionInfo Info;
      if (!InlineFunction(*Call, Info).isSuccess())
        return nullptr;
    }
    if (Wrapper->use_empty())
      Wrapper->eraseFromParent();
  }
  return Owned;
}

std::optional<SmallVector<AtomicCall, 8>> callsTo(Function &Function,
                                                  AtomicOperation Op) {
  SmallVector<AtomicCall, 8> Calls;
  for (auto *User : Function.users()) {
    auto *Call = dyn_cast<CallInst>(User);
    auto Atomic = Call ? describe(*Call, Op) : std::nullopt;
    if (!Atomic)
      return std::nullopt;
    Calls.push_back(*Atomic);
  }
  return Calls;
}

std::optional<std::vector<AtomicCall>> collectCalls(Module &Module) {
  std::vector<AtomicCall> Calls;
  for (auto &Function : Module) {
    const auto Kind = operation(Function.getName());
    if (!Kind)
      continue;
    auto Actual = callsTo(Function, *Kind);
    if (!Actual)
      return std::nullopt;
    Calls.insert(Calls.end(), Actual->begin(), Actual->end());
  }
  return Calls;
}

} // namespace

bool hasGpidlScopedAtomicCalls(const llvm::Module &Module) {
  return any_of(Module, [](const Function &Function) {
    return !Function.use_empty() && operation(Function.getName()).has_value();
  });
}

std::unique_ptr<llvm::Module>
materializeGpidlScopedAtomics(std::unique_ptr<llvm::Module> Module) {
  auto Work = std::move(Module);
  // Only the privately owned CUDA clone consumes the scoped library wrappers.
  for (StringRef Prefix : {"__pocl_atomic_", "_cl_atomic_", "_cl_atom_"}) {
    Work = specializeAtomicWrappers(std::move(Work), Prefix);
    if (!Work) {
      POCL_MSG_ERR(
          "[CUDA] cannot inline the GPIDL scoped atomic library wrapper\n");
      return nullptr;
    }
  }
  for (auto &Function : *Work)
    if (hasAtomicCall(Function))
      promoteWrapperStorage(Function);

  auto Calls = collectCalls(*Work);
  if (!Calls) {
    POCL_MSG_ERR("[CUDA] invalid GPIDL scoped atomic library call\n");
    return nullptr;
  }
  for (auto Atomic : *Calls) {
    constexpr unsigned Shared = 3;
    auto *Address = Atomic.Call->getArgOperand(0);
    Value *NamedAddress = nullptr;
    // Keep shared-only joins in the work-group domain before pointer encoding.
    if (Address == directGpidlAtomicAddress(Address) && hasGpidlSharedOrigin(*Address)) {
      IRBuilder<> Builder(Atomic.Call);
      NamedAddress = Builder.CreateAddrSpaceCast(
          Address, PointerType::get(Builder.getContext(), Shared));
    }
    if (!lower(Atomic, NamedAddress)) {
      POCL_MSG_ERR("[CUDA] invalid GPIDL scoped atomic order or scope\n");
      return nullptr;
    }
  }
  return Work;
}

} // namespace pocl::cuda
