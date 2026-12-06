#include "pocl-ptx-typed-cfg.h"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Function.h>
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
    flow.live = dependencies(flow);
    return flow;
}

} // namespace pocl::cuda::typed
