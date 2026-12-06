#include "pocl-ptx-typed-cfg.h"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SCCIterator.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Instructions.h>

namespace pocl::cuda::typed {
namespace {

bool backward_edge(const llvm::BasicBlock& block, const ControlFlow& flow)
{
    const unsigned current = flow.index.lookup(&block);
    return llvm::any_of(llvm::successors(&block), [&](const auto* successor) {
        return flow.index.lookup(successor) <= current;
    });
}

bool work_group_barrier(const llvm::Instruction& instruction)
{
    const auto* call = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction);
    return call && call->getIntrinsicID() == llvm::Intrinsic::nvvm_barrier0;
}

std::optional<llvm::DenseSet<const llvm::BasicBlock*>> find_collectives(const ControlFlow& flow)
{
    llvm::DenseSet<const llvm::BasicBlock*> barriers;
    for (const auto* block : flow.order) {
        const auto found = llvm::find_if(*block, work_group_barrier);
        if (found == block->end()) continue;
        // Only a rendezvous at block entry can defer that block without
        // withholding an earlier lane's effects from the other participants.
        if (&*found != block->getFirstNonPHI() ||
            std::any_of(std::next(found), block->end(), work_group_barrier))
            return std::nullopt;
        barriers.insert(block);
    }
    return barriers;
}

bool in_source_loop(const llvm::Function& function,
                    const llvm::DenseSet<const llvm::BasicBlock*>& barriers)
{
    for (auto group = llvm::scc_begin(&function); !group.isAtEnd(); ++group)
        if (group.hasCycle() && llvm::any_of(*group, [&](const auto* block) {
                return barriers.contains(block);
            }))
            return true;
    return false;
}

bool ordered_collectives(const llvm::Function& function, const ControlFlow& flow)
{
    if (flow.collective.empty()) return true;
    if (in_source_loop(function, flow.collective)) return false;

    auto& ir = const_cast<llvm::Function&>(function); // Analyses read the existing function.
    const llvm::DominatorTree dominators(ir);
    const llvm::PostDominatorTree postdom(ir);
    const llvm::BasicBlock* prior = &function.getEntryBlock();
    for (const auto* block : flow.order) {
        if (!flow.collective.contains(block)) continue;
        // Each site is mandatory, there is no re-entry, and every active
        // work-item encounters the sites in this same order.
        if (!postdom.dominates(block, &function.getEntryBlock()) || !dominators.dominates(prior, block))
            return false;
        prior = block;
    }
    return true;
}

bool observable(const llvm::Instruction& instruction)
{
    return instruction.isTerminator() || instruction.isAtomic() || instruction.mayHaveSideEffects();
}

llvm::DenseSet<const llvm::Instruction*> dependencies(const ControlFlow& flow)
{
    std::vector<const llvm::Instruction*> pending;
    for (const auto* block : flow.order)
        for (const auto& instruction : *block)
            if (observable(instruction)) pending.push_back(&instruction);

    llvm::DenseSet<const llvm::Instruction*> seen;
    while (!pending.empty()) {
        const auto* instruction = pending.back();
        pending.pop_back();
        if (!seen.insert(instruction).second) continue;
        for (const auto& input : instruction->operands())
            if (const auto* operand = llvm::dyn_cast<llvm::Instruction>(input.get()))
                pending.push_back(operand);
    }
    return seen;
}

} // namespace

std::optional<ControlFlow> planControlFlow(const llvm::Function& function)
{
    const llvm::ReversePostOrderTraversal<const llvm::Function*> reachable(&function);
    ControlFlow flow;
    for (const auto* block : reachable) {
        const auto index = flow.order.size();
        flow.index.insert({block, index});
        flow.order.push_back(block);
    }
    for (const auto* block : flow.order) {
        if (!llvm::isa<llvm::ReturnInst, llvm::BranchInst>(block->getTerminator()))
            return std::nullopt;
        flow.cyclic |= backward_edge(*block, flow);
    }
    auto collectives = find_collectives(flow);
    if (!collectives) return std::nullopt;
    flow.collective = std::move(*collectives);
    if (!ordered_collectives(function, flow)) return std::nullopt;
    flow.live = dependencies(flow);
    return flow;
}

} // namespace pocl::cuda::typed
