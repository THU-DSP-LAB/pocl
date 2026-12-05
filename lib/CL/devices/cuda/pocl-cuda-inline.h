/* One progress executor for the queues sharing a CUDA context. */
#ifndef POCL_CUDA_INLINE_H
#define POCL_CUDA_INLINE_H

#include "pocl_cl.h"

#include <pthread.h>
#include <stdbool.h>

typedef struct pocl_cuda_inline_executor pocl_cuda_inline_executor;

typedef struct
{
  cl_device_id device;
  pocl_cuda_inline_executor *executor;
} pocl_cuda_inline_owner;

typedef struct
{
  cl_int status;
  pocl_cuda_inline_executor *executor;
} pocl_cuda_inline_attachment;

typedef enum
{
  POCL_CUDA_INLINE_READY,
  POCL_CUDA_INLINE_SUBMITTED,
} pocl_cuda_inline_stage;

pocl_cuda_inline_attachment pocl_cuda_inline_attach (pocl_cuda_inline_owner *);
void pocl_cuda_inline_detach (pocl_cuda_inline_owner *);
bool pocl_cuda_inline_on_worker (const pocl_cuda_inline_executor *);
void pocl_cuda_inline_publish (pocl_cuda_inline_executor *, _cl_command_node *,
                               pocl_cuda_inline_stage);
void pocl_cuda_inline_wake (pocl_cuda_inline_executor *);

#endif
