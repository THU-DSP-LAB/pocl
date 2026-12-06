#ifndef POCL_PTX_TYPED_KERNEL_H
#define POCL_PTX_TYPED_KERNEL_H

#include "pocl-cuda-typed-abi.h"

#include <memory>

namespace llvm { class Module; }

namespace pocl::cuda {

struct DeleteTypedKernels {
  void operator()(pocl_typed_kernels *kernels) const {
    pocl_cuda_free_typed_kernels(kernels);
  }
};

using TypedKernels = std::unique_ptr<pocl_typed_kernels, DeleteTypedKernels>;
struct TypedLoweringResult {
  int status;
  TypedKernels kernels;
};

TypedLoweringResult lowerTypedKernels(const llvm::Module &module, uint32_t profile);

} // namespace pocl::cuda

#endif
