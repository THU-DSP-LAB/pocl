#ifndef POCL_SEMAPHORE_H
#define POCL_SEMAPHORE_H

#include "pocl_cl.h"

typedef struct pocl_semaphore_command pocl_semaphore_command;
typedef struct pocl_semaphore_link pocl_semaphore_link;

struct _cl_semaphore_khr
{
  POCL_ICD_OBJECT
  POCL_OBJECT;
  cl_context context;
  cl_device_id device;
  cl_semaphore_properties_khr *properties;
  size_t properties_size;
  cl_semaphore_payload_khr payload;
  pocl_semaphore_link *signals;
  pocl_semaphore_link *waits;
};

struct pocl_semaphore_link
{
  pocl_semaphore_command *operation;
  cl_semaphore_khr semaphore;
  pocl_semaphore_link *prev;
  pocl_semaphore_link *next;
};

struct pocl_semaphore_command
{
  cl_event event;
  uint64_t references;
  cl_uint count;
  cl_bool signal;
  cl_bool poisoned;
  cl_bool wake_pending;
  pocl_semaphore_command *wake_next;
  pocl_semaphore_link links[];
};

POdeclsym (clCreateSemaphoreWithPropertiesKHR)
POdeclsym (clGetSemaphoreInfoKHR)
POdeclsym (clRetainSemaphoreKHR)
POdeclsym (clReleaseSemaphoreKHR)
POdeclsym (clEnqueueWaitSemaphoresKHR)
POdeclsym (clEnqueueSignalSemaphoresKHR)
POdeclsym (clGetSemaphoreHandleForTypeKHR)

static inline int
pocl_is_semaphore_command (cl_command_type type)
{
  return type == CL_COMMAND_SEMAPHORE_SIGNAL_KHR
         || type == CL_COMMAND_SEMAPHORE_WAIT_KHR;
}

void pocl_register_semaphore_command (pocl_semaphore_command *operation);
POCL_EXPORT int pocl_semaphore_command_ready (pocl_semaphore_command *operation);
POCL_EXPORT int pocl_finish_semaphore_command (
    pocl_semaphore_command *operation, int success,
    void (*notify) (cl_event event));
void pocl_release_semaphore_command (pocl_semaphore_command *operation);

#endif
