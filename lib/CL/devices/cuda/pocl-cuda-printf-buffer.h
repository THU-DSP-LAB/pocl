#ifndef POCL_CUDA_PRINTF_BUFFER_H
#define POCL_CUDA_PRINTF_BUFFER_H

#define POCL_CUDA_PRINTF_BUFFER "__pocl_cuda_printf_buffer"

#include <stdint.h>

typedef struct
{
  uint64_t cursor;
  uint32_t cutoff;
  uint32_t reserved;
} pocl_cuda_printf_header;

#ifdef __cplusplus
#include <cstddef>

namespace llvm {
class Module;
}

bool pocl_cuda_define_printf_buffer(llvm::Module *Module, std::size_t Capacity);
#endif

#endif
