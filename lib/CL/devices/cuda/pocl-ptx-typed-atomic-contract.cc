#include "pocl-ptx-typed-atomic-contract.h"
#include "pocl-ptx-scoped-atomics.h"
#include "pocl-ptx-scoped-rmw.h"
#include "pocl-ptx-typed-fence-ir.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>

namespace pocl::cuda {

namespace {
using namespace llvm;

std::optional<AtomicScope> lookupScope(const LLVMContext& context, SyncScope::ID id)
{
    SmallVector<StringRef> scopes;
    context.getSyncScopeNames(scopes);
    if (id >= scopes.size()) return std::nullopt;
    for (const auto scope : AtomicScopes)
        if (scopes[id] == scopedAtomicName(scope)) return scope;
    return std::nullopt;
}

struct AtomicInstruction {
    const Value* address;
    Type* word;
    Align alignment;
    AtomicOrdering order;
    SyncScope::ID scope;
    bool read;
    bool write;
    AtomicOrdering failure = AtomicOrdering::NotAtomic;
};

std::optional<AtomicInstruction> classify(const Instruction& instruction)
{
    if (const auto* op = dyn_cast<AtomicRMWInst>(&instruction)) {
        if (!findScopedRmw(op->getOperation())) return std::nullopt;
        return AtomicInstruction{op->getPointerOperand(), op->getType(), op->getAlign(),
            op->getOrdering(), op->getSyncScopeID(), true, true};
    }
    if (const auto* op = dyn_cast<AtomicCmpXchgInst>(&instruction))
        return AtomicInstruction{op->getPointerOperand(), op->getCompareOperand()->getType(),
            op->getAlign(), op->getSuccessOrdering(), op->getSyncScopeID(), true, true,
            op->getFailureOrdering()};
    if (const auto* op = dyn_cast<StoreInst>(&instruction))
        return AtomicInstruction{op->getPointerOperand(), op->getValueOperand()->getType(),
            op->getAlign(), op->getOrdering(), op->getSyncScopeID(), false, true};
    if (const auto* op = dyn_cast<LoadInst>(&instruction))
        return AtomicInstruction{op->getPointerOperand(), op->getType(), op->getAlign(),
            op->getOrdering(), op->getSyncScopeID(), true, false};
    return std::nullopt;
}

bool legal_order(AtomicOrdering order)
{
    switch (order) {
    case AtomicOrdering::Monotonic:
    case AtomicOrdering::Acquire:
    case AtomicOrdering::Release:
    case AtomicOrdering::AcquireRelease:
    case AtomicOrdering::SequentiallyConsistent:
        return true;
    default:
        return false;
    }
}

struct Ordering {
    TypedFence before;
    TypedFence after;
    FencePredicate after_predicate;
};

Ordering fence_order(const AtomicInstruction& op)
{
    const bool acquire = op.read && isAcquireOrStronger(op.order);
    const bool acquire_on_failure = isAcquireOrStronger(op.failure);
    const bool release = op.write && isReleaseOrStronger(op.order);
    const auto before = op.order == AtomicOrdering::SequentiallyConsistent
        ? TypedFence::Sequential : (release ? TypedFence::AcqRel : TypedFence::None);
    const auto after = acquire || acquire_on_failure ? TypedFence::AcqRel : TypedFence::None;
    if (op.failure == AtomicOrdering::NotAtomic || acquire == acquire_on_failure)
        return {before, after, FencePredicate::Always};
    return {before, after, acquire ? FencePredicate::CasSuccess : FencePredicate::CasFailure};
}

TypedAtomicOperation operation(const AtomicInstruction& access, AtomicScope scope)
{
    const auto fences = fence_order(access);
    const auto space = access.address->getType()->getPointerAddressSpace();
    const unsigned bits = access.word->getIntegerBitWidth();
    if (space == TypedSharedSpace || scope == AtomicScope::WorkGroup)
        return {space, bits, 0, "sm", fences.before, fences.after, fences.after_predicate};
    const bool system = scope == AtomicScope::System;
    return {space, bits, system ? 1u : 0u, system ? "sys" : "gpu",
            fences.before, fences.after, fences.after_predicate};
}

bool valid(const AtomicInstruction& access)
{
    if (!access.word->isIntegerTy()) return false;
    const auto space = access.address->getType()->getPointerAddressSpace();
    const unsigned bits = access.word->getIntegerBitWidth();
    return (space == TypedGlobalSpace || space == TypedSharedSpace) &&
           (bits == 32 || bits == 64) && access.alignment.value() >= bits / 8 &&
           legal_order(access.order);
}

bool wide_fence(const std::optional<TypedAtomicOperation>& operation)
{
    return operation && operation->scope != "sm" &&
           (operation->before != TypedFence::None || operation->after != TypedFence::None);
}
} // namespace

std::optional<TypedAtomicOperation> analyzeTypedAtomic(const llvm::Instruction& instruction)
{
    const auto access = classify(instruction);
    if (!access || !valid(*access)) return std::nullopt;
    const auto scope = lookupScope(instruction.getContext(), access->scope);
    if (!scope) return std::nullopt;
    return operation(*access, *scope);
}

bool needsTypedMemoryOrder(const llvm::Function& kernel)
{
    for (const auto& block : kernel)
        for (const auto& instruction : block)
            if (const auto* fence = llvm::dyn_cast<llvm::FenceInst>(&instruction)) {
                if (analyzeTypedWorkItemFence(*fence)) return true;
            } else if (wide_fence(analyzeTypedAtomic(instruction))) {
                return true;
            }
    return false;
}

} // namespace pocl::cuda
