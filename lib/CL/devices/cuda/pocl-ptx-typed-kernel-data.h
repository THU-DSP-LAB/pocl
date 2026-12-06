#ifndef POCL_PTX_TYPED_KERNEL_DATA_H
#define POCL_PTX_TYPED_KERNEL_DATA_H

#include "pocl-cuda-typed-abi.h"
#include <string>
#include <vector>

struct TypedArtifact {
    std::string entry;
    std::string assembly;
    std::vector<pocl_typed_kernel_argument> arguments;
    unsigned shared;
};

struct pocl_typed_kernels {
    std::vector<TypedArtifact> entries;
};

#endif
