#include "pocl-ptx-typed-control-emitter.h"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Instructions.h>

namespace pocl::cuda::typed {
namespace {

constexpr unsigned UsableUniformRegisters = 63;
constexpr unsigned EntryMask = 2;
constexpr unsigned FirstCyclicMask = 4;

std::string label(unsigned index)
{
    return "block_" + std::to_string(index);
}

std::string mask(unsigned index, bool cyclic)
{
    return "UR" + std::to_string(index + (cyclic ? FirstCyclicMask : EntryMask));
}

} // namespace

ControlEmitter::ControlEmitter(ControlFlow plan) : flow(std::move(plan)) {}

void ControlEmitter::emit_predicated_fence(std::string_view fence, bool on_success)
{
    // P0 is the CAS result. UR0 is only live as edge scratch between blocks.
    // Uniform fences still execute with EXEC=0, so branch around an empty cohort.
    const auto done = "cas_fence_done_" + std::to_string(next_fence_label++);
    out << "    mset___x_p dst=UR0, src0=P0, mod.mask_op="
        << (on_success ? "and" : "andn1") << '\n'
        << "    mbz__i target=" << done << '\n' << fence
        << done << ":\n"
        << "    mset___x_x dst=URZ, src0=UR0, mod.mask_op=nop\n";
}

void ControlEmitter::enqueue_edge(const llvm::BasicBlock& source, const llvm::BasicBlock& target)
{
    inherit_phi(source, target);
    const auto destination = flow.index.lookup(&target);
    const auto target_mask = mask(destination, flow.cyclic);
    out << "    mset___x_x dst=UR1, src0=URZ, mod.mask_op=or\n";
    out << "    ulop3__x_xxxi dst=" << target_mask << ", src0=" << target_mask
        << ", src1=UR1, src2=URZ, lut=252\n";
    if (flow.cyclic && destination <= flow.index.lookup(&source))
        out << "    ulop3__x_xxxi dst=UR3, src0=UR3, src1=UR1, src2=URZ, lut=252\n";
}

void ControlEmitter::emit_branch(const llvm::BranchInst& instruction)
{
    const auto& block = *instruction.getParent();
    const auto index = flow.index.lookup(&block);
    if (instruction.isUnconditional()) {
        enqueue_edge(block, *instruction.getSuccessor(0));
        return;
    }
    set_predicate(input(instruction.getCondition()));
    const auto other = label(index) + "_false";
    out << "    mset___x_p dst=UR0, src0=P0, mod.mask_op=and\n";
    out << "    mbz__i target=" << other << '\n';
    enqueue_edge(block, *instruction.getSuccessor(0));
    out << other << ":\n";
    out << "    mset___x_x dst=URZ, src0=UR0, mod.mask_op=andn2\n";
    out << "    mbz__i target=" << label(index + 1) << '\n';
    enqueue_edge(block, *instruction.getSuccessor(1));
}

void ControlEmitter::await_group(const std::string& token, unsigned index)
{
    const auto ready = label(index) + "_collective";
    out << "    ulop3__x_xxxi dst=UR1, src0=" << token << ", src1=UR2, src2=URZ, lut=60\n";
    out << "    mset___x_x dst=URZ, src0=UR1, mod.mask_op=nop\n";
    out << "    mbz__i target=" << ready << '\n';
    out << "    bra__i target=" << label(index + 1) << '\n';
    out << ready << ":\n";
}

void ControlEmitter::emit_block(const llvm::BasicBlock& block)
{
    const auto index = flow.index.lookup(&block);
    const auto token = mask(index, flow.cyclic);
    out << label(index) << ":\n";
    if (flow.collective.contains(&block)) await_group(token, index);
    out << "    mset___x_x dst=URZ, src0=" << token << ", mod.mask_op=nop\n";
    out << "    mbz__i target=" << label(index + 1) << '\n';
    if (flow.cyclic) out << "    umov__x_i dst=" << token << ", src0=0\n";
    for (const auto& instruction : block)
        if (!instruction.isTerminator() && flow.live.contains(&instruction)) lower(instruction);
    if (const auto* transfer = llvm::dyn_cast<llvm::BranchInst>(block.getTerminator()))
        emit_branch(*transfer);
}

void ControlEmitter::start_schedule()
{
    // UR0/1 are edge scratch. UR2 keeps the entry mask until exit.
    out << "    mset___x_x dst=UR2, src0=URZ, mod.mask_op=or\n";
    const unsigned first = flow.cyclic ? FirstCyclicMask : EntryMask;
    require(flow.order.size() <= UsableUniformRegisters - first);
    if (flow.cyclic)
        out << "    umov__x_x dst=UR4, src0=UR2\n";
    for (unsigned index = 1; index < flow.order.size(); ++index)
        out << "    umov__x_i dst=" << mask(index, flow.cyclic) << ", src0=0\n";
    if (flow.cyclic)
        out << "dispatch_round:\n    umov__x_i dst=UR3, src0=0\n";
}

void ControlEmitter::finish_schedule()
{
    out << label(flow.order.size()) << ":\n";
    // Targets already visited in this sweep carry the next round's lanes.
    if (flow.cyclic) {
        out << "    mset___x_x dst=URZ, src0=UR3, mod.mask_op=nop\n";
        out << "    mbz__i target=retire_entry\n";
        out << "    bra__i target=dispatch_round\nretire_entry:\n";
    }
    out << "    mset___x_x dst=URZ, src0=UR2, mod.mask_op=nop\n";
    out << "    exit__u\n.end\n";
}

void ControlEmitter::emit_cfg()
{
    start_schedule();
    for (const auto* block : flow.order) emit_block(*block);
    finish_schedule();
}

} // namespace pocl::cuda::typed
