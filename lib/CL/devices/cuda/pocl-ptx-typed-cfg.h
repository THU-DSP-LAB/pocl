#ifndef POCL_PTX_TYPED_CFG_H
#define POCL_PTX_TYPED_CFG_H

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>

#include <optional>
#include <vector>

namespace llvm {
class BasicBlock;
class Function;
class Instruction;
}

namespace pocl::cuda::typed {

struct ControlFlow {
    std::vector<const llvm::BasicBlock*> order;
    llvm::DenseMap<const llvm::BasicBlock*, unsigned> index;
    llvm::DenseSet<const llvm::Instruction*> live;
    llvm::DenseSet<const llvm::BasicBlock*> collective;
    bool cyclic = false;
};

std::optional<ControlFlow> planControlFlow(const llvm::Function& function);

} // namespace pocl::cuda::typed

#endif
