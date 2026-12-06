#ifndef POCL_PTX_TYPED_FENCE_IR_H
#define POCL_PTX_TYPED_FENCE_IR_H

#include "pocl-ptx-scoped-atomics.h"
#include "pocl-ptx-typed-atomic-contract.h"

namespace llvm {
class FenceInst;
}

namespace pocl::cuda {

struct TypedFenceOperation {
    AtomicScope scope;
    TypedFence order;
};

bool hasTypedWorkItemFences(const llvm::Module& module);
std::optional<TypedFenceOperation> analyzeTypedWorkItemFence(const llvm::FenceInst& fence);
std::unique_ptr<llvm::Module> materializeTypedWorkItemFences(std::unique_ptr<llvm::Module> owned);
std::unique_ptr<llvm::Module> restorePtxWorkItemFences(std::unique_ptr<llvm::Module> owned);

} // namespace pocl::cuda
#endif
