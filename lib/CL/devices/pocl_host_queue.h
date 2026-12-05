#ifndef POCL_HOST_QUEUE_H
#define POCL_HOST_QUEUE_H

#include "pocl_cl.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct pocl_host_queue pocl_host_queue;
typedef struct
{
  cl_int status;
  void *execution;
} pocl_host_prepared_command;

typedef pocl_host_prepared_command (*pocl_host_queue_prepare) (
    const _cl_command_node *command);

typedef struct
{
  cl_int status;
  pocl_host_queue *owner;
} pocl_host_queue_start;

POCL_EXPORT pocl_host_queue_start pocl_host_queue_create (pocl_host_queue_prepare prepare);
POCL_EXPORT void pocl_host_queue_release (pocl_host_queue *owner);
POCL_EXPORT void pocl_host_queue_publish (pocl_host_queue *owner,
                                          _cl_command_node *claimed);
POCL_EXPORT void pocl_host_queue_wait_event (cl_event event);
POCL_EXPORT void pocl_host_queue_join (cl_command_queue queue);
POCL_EXPORT void pocl_host_queue_completed (pocl_host_queue *owner);
POCL_EXPORT void *pocl_host_queue_printf_storage (pocl_host_queue *owner,
                                                 size_t capacity);

#ifdef HOST_CPU_ENABLE_STACK_SIZE_CHECK
typedef struct
{
  cl_int status;
  size_t size;
} pocl_host_stack_size;

POCL_EXPORT pocl_host_stack_size pocl_host_worker_stack_size (void);
#endif

#ifdef __cplusplus
}
#endif
#endif
