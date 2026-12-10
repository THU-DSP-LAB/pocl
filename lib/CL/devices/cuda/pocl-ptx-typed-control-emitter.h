#ifndef POCL_PTX_TYPED_CONTROL_EMITTER_H
#define POCL_PTX_TYPED_CONTROL_EMITTER_H

#include "pocl-ptx-typed-cfg.h"
#include "pocl-ptx-typed-scalar-emitter.h"

namespace llvm {
class BranchInst;
class Value;
}

namespace pocl::cuda::typed {

class ControlEmitter : protected ScalarEmitter {
    unsigned next_fence_label = 0;

    void emit_block(const llvm::BasicBlock& block);
    void await_group(const std::string& token, unsigned index);
    void emit_branch(const llvm::BranchInst& instruction);
    void enqueue_edge(const llvm::BasicBlock& source, const llvm::BasicBlock& target);
    void start_schedule();
    void finish_schedule();

    virtual void lower(const llvm::Instruction& instruction) = 0;
    virtual Scalar input(const llvm::Value* value) = 0;
    virtual void inherit_phi(const llvm::BasicBlock& source, const llvm::BasicBlock& target) = 0;

protected:
    const ControlFlow flow;

    explicit ControlEmitter(ControlFlow plan);
    ~ControlEmitter() = default;
    void emit_predicated_fence(std::string_view fence, bool on_success);
    void emit_cfg();
};

} // namespace pocl::cuda::typed

#endif
