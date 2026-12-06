#ifndef POCL_CUDA_TYPED_ABI_H
#define POCL_CUDA_TYPED_ABI_H

#include <stddef.h>
#include <stdint.h>

enum
{
  POCL_TYPED_KERNEL_V1 = 1,
  POCL_TYPED_KERNEL_V2 = 2,
  POCL_TYPED_GPIDL_ASSEMBLY_V03 = 2,
  POCL_TYPED_C0_SLOT_BYTES = 8
};

typedef struct
{
  uint32_t index;
  uint32_t bytes;
} pocl_typed_kernel_argument;

typedef struct
{
  uint32_t version;
  uint32_t kind;
  const char *entry;
  const char *source;
  size_t source_size;
  const pocl_typed_kernel_argument *arguments;
  size_t argument_count;
  size_t static_shared_bytes;
} pocl_typed_kernel_registration;

typedef struct
{
  const char *name;
  size_t bytes;
  size_t alignment;
  uint32_t slot;
} pocl_typed_module_symbol;

typedef struct
{
  pocl_typed_kernel_registration kernel;
  const pocl_typed_module_symbol *symbols;
  size_t symbol_count;
} pocl_typed_kernel_registration_v2;

typedef struct pocl_typed_kernels pocl_typed_kernels;
typedef int (*pocl_typed_kernel_installer) (
    void *owner, const pocl_typed_kernel_registration_v2 *input);

#ifdef __cplusplus
extern "C" {
#endif

void pocl_cuda_free_typed_kernels (pocl_typed_kernels *kernels);
int pocl_cuda_install_typed_kernels (const pocl_typed_kernels *kernels, void *owner,
                                   pocl_typed_kernel_installer install);

#ifdef __cplusplus
}
#endif

#endif
