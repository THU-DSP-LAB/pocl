#include "pocl-ptx-typed-atomic-contract.h"
#include "pocl-ptx-scoped-atomics.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>

namespace pocl::cuda {

namespace {

bool supportedRmw(const llvm::AtomicRMWInst &instruction, unsigned bits)
{
  return (bits == 32 || bits == 64) &&
         instruction.getOperation() == llvm::AtomicRMWInst::Xchg &&
         instruction.getOrdering() == llvm::AtomicOrdering::AcquireRelease &&
         instruction.getAlign().value() >= bits / 8;
}

std::optional<AtomicScope> lookupScope(const llvm::AtomicRMWInst &instruction)
{
  llvm::SmallVector<llvm::StringRef> scopes;
  instruction.getContext().getSyncScopeNames(scopes);
  const auto id = instruction.getSyncScopeID();
  if (id >= scopes.size()) return std::nullopt;
  for (const auto scope : AtomicScopes)
    if (scopes[id] == scopedAtomicName(scope)) return scope;
  return std::nullopt;
}

} // namespace

std::optional<TypedAtomicOperation> analyzeTypedExchange(const llvm::AtomicRMWInst &instruction)
{
  const unsigned space = instruction.getPointerAddressSpace();
  if (space != TypedGlobalSpace && space != TypedSharedSpace) return std::nullopt;
  if (!instruction.getType()->isIntegerTy()) return std::nullopt;
  const unsigned bits = instruction.getType()->getIntegerBitWidth();
  if (!supportedRmw(instruction, bits)) return std::nullopt;
  const auto scope = lookupScope(instruction);
  if (!scope) return std::nullopt;
  if (space == TypedSharedSpace || *scope == AtomicScope::WorkGroup)
    return TypedAtomicOperation{space, bits, 0, "sm"};
  if (*scope == AtomicScope::System)
    return TypedAtomicOperation{space, bits, 1, "sys"};
  return TypedAtomicOperation{space, bits, 0, "gpu"};
}

namespace {

struct AddressSpaces {
  bool global = false;
  bool local = false;

  void include(const llvm::Instruction &instruction)
  {
    const auto *rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&instruction);
    if (rmw == nullptr) return;
    const auto access = analyzeTypedExchange(*rmw);
    if (!access) return;
    global |= access->address_space == TypedGlobalSpace && access->scope != "sm";
    local |= access->address_space == TypedSharedSpace;
  }
};

} // namespace

bool containsMixedTypedExchange(const llvm::Function &kernel)
{
  AddressSpaces spaces;
  for (const auto &block : kernel)
    for (const auto &instruction : block)
      spaces.include(instruction);
  return spaces.global && spaces.local;
}

} // namespace pocl::cuda
