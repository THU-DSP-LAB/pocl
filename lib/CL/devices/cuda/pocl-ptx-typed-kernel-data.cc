#include "pocl-ptx-typed-kernel-data.h"
#include <cuda.h>
#include <new>

void pocl_cuda_free_typed_kernels(pocl_typed_kernels* kernels)
{
    delete kernels;
}

namespace {

int install_kernel(const TypedArtifact& artifact, void* owner, pocl_typed_kernel_installer install)
{
    const auto version = artifact.symbols.empty() ? POCL_TYPED_KERNEL_V1 : POCL_TYPED_KERNEL_V2;
    const pocl_typed_kernel_registration kernel{
        static_cast<uint32_t>(version), POCL_TYPED_GPIDL_ASSEMBLY_V03, artifact.entry.c_str(),
        artifact.assembly.data(), artifact.assembly.size(), artifact.arguments.data(),
        artifact.arguments.size(), artifact.shared
    };
    std::vector<pocl_typed_module_symbol> symbols;
    try {
        symbols.reserve(artifact.symbols.size());
        for (const auto& symbol : artifact.symbols)
            symbols.push_back({symbol.name.c_str(), symbol.bytes, symbol.alignment, symbol.slot});
    } catch (const std::bad_alloc&) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    const pocl_typed_kernel_registration_v2 input{kernel, symbols.data(), symbols.size()};
    return install(owner, &input);
}

} // namespace

int pocl_cuda_install_typed_kernels(const pocl_typed_kernels* kernels, void* owner,
                                  pocl_typed_kernel_installer install)
{
    if (kernels == nullptr) return 0;
    for (const auto& artifact : kernels->entries) {
        const int status = install_kernel(artifact, owner, install);
        if (status != 0) return status;
    }
    return 0;
}
