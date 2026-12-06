#include "pocl-ptx-typed-cfg.h"
#include "pocl-ptx-typed-atomic-contract.h"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/LowerSwitch.h>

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
    // NVVM IR requires all CTA threads to reach the same barrier0 operation.
    // The dispatcher waits for the warp's full entry mask at that exact block.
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

template<class Function>
auto interior_barriers(Function& function)
{
    using Site = decltype(&*function.begin()->begin());
    llvm::SmallVector<Site> sites;
    for (auto& block : function) {
        auto tail = llvm::make_range(std::next(block.getFirstNonPHI()->getIterator()), block.end());
        for (auto& instruction : tail)
            if (work_group_barrier(instruction)) sites.push_back(&instruction);
    }
    return sites;
}

bool needs_collective_control(const llvm::Function& function)
{
    if (function.getCallingConv() != llvm::CallingConv::SPIR_KERNEL) return false;
    const bool has_switch = llvm::any_of(function, [](const auto& block) {
        return llvm::isa<llvm::SwitchInst>(block.getTerminator());
    });
    return (has_switch || !interior_barriers(function).empty())
           && pocl::cuda::needsTypedMemoryOrder(function);
}

} // namespace

std::unique_ptr<llvm::Module> normalizeTypedControl(const llvm::Module& module)
{
    if (!llvm::any_of(module, needs_collective_control)) return {};
    auto owned = llvm::CloneModule(module);
    llvm::FunctionAnalysisManager analyses;
    llvm::PassBuilder{}.registerFunctionAnalyses(analyses);
    for (auto& function : *owned) {
        if (!needs_collective_control(function)) continue;
        llvm::LowerSwitchPass{}.run(function, analyses);
        for (auto* site : interior_barriers(function))
            site->getParent()->splitBasicBlock(site);
    }
    return owned;
}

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
    flow.live = dependencies(flow);
    return flow;
}

} // namespace pocl::cuda::typed
