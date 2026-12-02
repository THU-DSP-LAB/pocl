#ifndef POCL_SEMAPHORE_H
#define POCL_SEMAPHORE_H

#include "pocl_cl.h"
#include "pocl_semaphore_opaque_fd.h"

typedef struct pocl_semaphore_command pocl_semaphore_command;
typedef struct pocl_semaphore_link pocl_semaphore_link;

struct _cl_semaphore_khr
{
#ifdef BUILD_ICD
  POCL_ICD_OBJECT
#else
  const void *semaphore_type;
#endif
  POCL_OBJECT;
  cl_context context;
  cl_device_id device;
  cl_semaphore_properties_khr *properties;
  size_t properties_size;
  cl_semaphore_payload_khr payload;
  pocl_semaphore_opaque_fd *opaque_fd;
  cl_bool export_opaque_fd;
  pocl_semaphore_link *signals;
  pocl_semaphore_link *waits;
};

struct pocl_semaphore_link
{
  pocl_semaphore_command *operation;
  cl_semaphore_khr semaphore;
  pocl_semaphore_link *prev;
  pocl_semaphore_link *next;
  pocl_semaphore_link *failed_wait;
  pocl_semaphore_link *watch_next;
  int watch_id;
};

struct pocl_semaphore_command
{
  cl_event event;
  uint64_t references;
  cl_uint count;
  cl_bool signal;
  cl_bool poisoned;
  cl_bool wake_pending;
  cl_bool external_reserved;
  cl_bool external_monitor;
  uint64_t watch_generation;
  pocl_semaphore_link *reservation_blocker;
  pocl_semaphore_command *wake_next;
  event_node *reserved_edges;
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

typedef struct
{
  cl_uint count;
  const cl_event *events;
} pocl_semaphore_dependencies;

cl_int pocl_enqueue_semaphore_command (
    _cl_command_node *command, const pocl_semaphore_dependencies *dependencies);
cl_int pocl_reserve_semaphore_edges (pocl_semaphore_command *operation,
                                     size_t dependencies);
event_node *pocl_take_semaphore_edge (pocl_semaphore_command *operation);
void pocl_release_semaphore_edges (pocl_semaphore_command *operation);
void pocl_register_semaphore_command (pocl_semaphore_command *operation);
POCL_EXPORT int pocl_semaphore_command_ready (pocl_semaphore_command *operation);
POCL_EXPORT int pocl_semaphore_monitor_external (pocl_semaphore_command *operation);
cl_semaphore_payload_khr pocl_semaphore_payload (cl_semaphore_khr semaphore);
pocl_semaphore_command *pocl_finish_semaphore_command (
    pocl_semaphore_command *operation, cl_int status);
void pocl_publish_semaphore_wakeups (pocl_semaphore_command *pending);
void pocl_release_semaphore_command (pocl_semaphore_command *operation);

#endif
