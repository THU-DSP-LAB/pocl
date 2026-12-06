#include "pocl-ptx-typed-kernel-data.h"

void pocl_cuda_free_typed_kernels(pocl_typed_kernels* kernels)
{
    delete kernels;
}

int pocl_cuda_install_typed_kernels(const pocl_typed_kernels* kernels, void* owner,
                                  pocl_typed_kernel_installer install)
{
    if (kernels == nullptr) return 0;
    for (const auto& artifact : kernels->entries) {
        const pocl_typed_kernel_registration input{
            POCL_TYPED_KERNEL_V1, POCL_TYPED_GPIDL_ASSEMBLY, artifact.entry.c_str(),
            artifact.assembly.data(), artifact.assembly.size(), artifact.arguments.data(),
            artifact.arguments.size(), artifact.shared
        };
        const int status = install(owner, &input);
        if (status != 0) return status;
    }
    return 0;
}
