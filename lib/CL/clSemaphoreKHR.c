#include "pocl_host_witness.h"
#define POCL_GETINFO_RESULT(status)                                           \
  POCL_WITNESS_INFO (param_name, status, "devices=%u props=%zu",              \
                     semaphore->context->num_create_devices,                  \
                     semaphore->properties_size)
#include "pocl_semaphore.h"
#include "pocl_mem_management.h"
#include "pocl_util.h"

#include <limits.h>
#include <errno.h>
#ifdef __linux__
#include <unistd.h>
#endif

static const char semaphore_type_token;

static int
valid_semaphore (cl_semaphore_khr semaphore)
{
  if (semaphore == NULL)
    return 0;
  const void *type;
#ifdef BUILD_ICD
  /* Extension entry points are resolved at the platform and receive the
     vendor handle. Keep its ICD dispatch and identify its vendor object type. */
  memcpy (&type, &semaphore->disp_data, sizeof (type));
#else
  memcpy (&type, &semaphore->semaphore_type, sizeof (type));
#endif
  return type == &semaphore_type_token && IS_CL_OBJECT_VALID (semaphore);
}

typedef struct
{
  cl_device_id device;
  size_t properties_size;
  int import_fd;
  cl_bool export_opaque_fd;
} semaphore_properties;

static int
context_has_device (cl_context context, cl_device_id device)
{
  for (cl_uint i = 0; i < context->num_create_devices; ++i)
    if (context->create_devices[i] == device)
      return 1;
  return 0;
}

static cl_int
parse_export_types (const cl_semaphore_properties_khr **prop,
                    semaphore_properties *parsed)
{
  if (parsed->export_opaque_fd || **prop != CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR)
    return CL_INVALID_VALUE;
  ++*prop;
  if (**prop != CL_SEMAPHORE_EXPORT_HANDLE_TYPES_LIST_END_KHR)
    return CL_INVALID_VALUE;
  ++*prop;
  parsed->export_opaque_fd = CL_TRUE;
  return CL_SUCCESS;
}

static cl_int
parse_properties (cl_context context, const cl_semaphore_properties_khr *list,
                  semaphore_properties *parsed)
{
  POCL_RETURN_ERROR_COND (list == NULL, CL_INVALID_VALUE);
  const cl_semaphore_properties_khr *prop = list;
  int has_type = 0;
  parsed->import_fd = -1;
  for (; *prop != 0;)
    {
      const cl_semaphore_properties_khr name = *prop++;
      switch (name)
        {
        case CL_SEMAPHORE_TYPE_KHR:
          POCL_RETURN_ERROR_COND (has_type || *prop != CL_SEMAPHORE_TYPE_BINARY_KHR,
                                  CL_INVALID_PROPERTY);
          has_type = 1;
          ++prop;
          break;
        case CL_SEMAPHORE_DEVICE_HANDLE_LIST_KHR:
          POCL_RETURN_ERROR_COND (parsed->device != NULL, CL_INVALID_PROPERTY);
          parsed->device = (cl_device_id)(uintptr_t)*prop++;
          POCL_RETURN_ERROR_COND (
              parsed->device == NULL || *prop != CL_SEMAPHORE_DEVICE_HANDLE_LIST_END_KHR
              || !context_has_device (context, parsed->device), CL_INVALID_DEVICE);
          ++prop;
          break;
        case CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR:
          POCL_RETURN_ERROR_COND (parsed->import_fd >= 0 || *prop < 0 || *prop > INT_MAX,
                                  CL_INVALID_VALUE);
          parsed->import_fd = (int)*prop++;
          break;
        case CL_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR:
          {
            cl_int status = parse_export_types (&prop, parsed);
            if (status != CL_SUCCESS)
              return status;
            break;
          }
        default:
          return CL_INVALID_PROPERTY;
        }
    }
  POCL_RETURN_ERROR_COND (!has_type, CL_INVALID_VALUE);
  if (parsed->device == NULL)
    {
      POCL_RETURN_ERROR_COND (context->num_create_devices != 1, CL_INVALID_PROPERTY);
      parsed->device = context->create_devices[0];
    }
  POCL_RETURN_ERROR_COND (!pocl_real_dev (parsed->device)->binary_semaphores,
                          CL_INVALID_DEVICE);
  if (parsed->import_fd >= 0 || parsed->export_opaque_fd)
    {
      POCL_RETURN_ERROR_COND (!parsed->device->opaque_fd_semaphores, CL_INVALID_DEVICE);
      POCL_RETURN_ERROR_COND (parsed->import_fd >= 0 && parsed->export_opaque_fd,
                              CL_INVALID_OPERATION);
    }
  parsed->properties_size = (size_t)(prop + 1 - list) * sizeof (*prop);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_semaphore_khr CL_API_CALL
POname (clCreateSemaphoreWithPropertiesKHR) (
    cl_context context, const cl_semaphore_properties_khr *properties,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_2
{
  cl_int errcode = CL_SUCCESS;
  cl_semaphore_khr semaphore = NULL;
  semaphore_properties parsed = { 0 };
  POCL_GOTO_ERROR_COND (!IS_CL_OBJECT_VALID (context), CL_INVALID_CONTEXT);
  errcode = parse_properties (context, properties, &parsed);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  semaphore = calloc (1, sizeof (*semaphore));
  POCL_GOTO_ERROR_COND (semaphore == NULL, CL_OUT_OF_HOST_MEMORY);
  semaphore->properties = malloc (parsed.properties_size);
  POCL_GOTO_ERROR_COND (semaphore->properties == NULL, CL_OUT_OF_HOST_MEMORY);
  memcpy (semaphore->properties, properties, parsed.properties_size);
  semaphore->properties_size = parsed.properties_size;
  semaphore->export_opaque_fd = parsed.export_opaque_fd;
  if (parsed.import_fd >= 0)
    {
      semaphore->opaque_fd = pocl_semaphore_fd_import (parsed.import_fd);
      POCL_GOTO_ERROR_COND (semaphore->opaque_fd == NULL,
                           errno == ENOMEM ? CL_OUT_OF_HOST_MEMORY : CL_INVALID_VALUE);
    }
  else if (parsed.export_opaque_fd)
    {
      semaphore->opaque_fd = pocl_semaphore_fd_create ();
      POCL_GOTO_ERROR_COND (semaphore->opaque_fd == NULL, CL_OUT_OF_RESOURCES);
    }
  semaphore->context = context;
  semaphore->device = parsed.device;
  POCL_INIT_OBJECT (semaphore, context);
#ifdef BUILD_ICD
  semaphore->disp_data = (void *)&semaphore_type_token;
#else
  semaphore->semaphore_type = &semaphore_type_token;
#endif
  POname (clRetainContext) (context);
#ifdef __linux__
  if (parsed.import_fd >= 0)
    close (parsed.import_fd);
#endif

ERROR:
  if (errcode != CL_SUCCESS)
    {
      if (semaphore != NULL)
        {
          pocl_semaphore_fd_release (semaphore->opaque_fd);
          free (semaphore->properties);
          free (semaphore);
        }
      semaphore = NULL;
    }
  if (errcode_ret != NULL)
    *errcode_ret = errcode;
  return semaphore;
}
POsym (clCreateSemaphoreWithPropertiesKHR)

CL_API_ENTRY cl_int CL_API_CALL
POname (clRetainSemaphoreKHR) (cl_semaphore_khr semaphore)
    CL_API_SUFFIX__VERSION_1_2
{
  POCL_RETURN_ERROR_COND (!valid_semaphore (semaphore),
                          CL_INVALID_SEMAPHORE_KHR);
  POCL_RETAIN_OBJECT (semaphore);
  return CL_SUCCESS;
}
POsym (clRetainSemaphoreKHR)

CL_API_ENTRY cl_int CL_API_CALL
POname (clReleaseSemaphoreKHR) (cl_semaphore_khr semaphore)
    CL_API_SUFFIX__VERSION_1_2
{
  POCL_RETURN_ERROR_COND (!valid_semaphore (semaphore),
                          CL_INVALID_SEMAPHORE_KHR);
  int references;
  POCL_RELEASE_OBJECT (semaphore, references);
  if (references == 0)
    {
      cl_context context = semaphore->context;
      POCL_DESTROY_OBJECT (semaphore);
      pocl_semaphore_fd_release (semaphore->opaque_fd);
      free (semaphore->properties);
      free (semaphore);
      POname (clReleaseContext) (context);
    }
  return CL_SUCCESS;
}
POsym (clReleaseSemaphoreKHR)

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetSemaphoreInfoKHR) (cl_semaphore_khr semaphore,
                               cl_semaphore_info_khr param_name,
                               size_t param_value_size, void *param_value,
                               size_t *param_value_size_ret)
    CL_API_SUFFIX__VERSION_1_2
{
  POCL_RETURN_ERROR_COND (!valid_semaphore (semaphore),
                          CL_INVALID_SEMAPHORE_KHR);
  switch (param_name)
    {
    case CL_SEMAPHORE_CONTEXT_KHR:
      POCL_RETURN_GETINFO (cl_context, semaphore->context);
    case CL_SEMAPHORE_DEVICE_HANDLE_LIST_KHR:
      POCL_RETURN_GETINFO (cl_device_id, semaphore->device);
    case CL_SEMAPHORE_TYPE_KHR:
      POCL_RETURN_GETINFO (cl_semaphore_type_khr, CL_SEMAPHORE_TYPE_BINARY_KHR);
    case CL_SEMAPHORE_EXPORTABLE_KHR:
      POCL_RETURN_GETINFO (cl_bool, semaphore->export_opaque_fd);
    case CL_SEMAPHORE_EXPORT_HANDLE_TYPES_KHR:
      if (!semaphore->export_opaque_fd)
        POCL_RETURN_GETINFO_INNER (0, (void)0);
      POCL_RETURN_GETINFO (cl_external_semaphore_handle_type_khr,
                           CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR);
    case CL_SEMAPHORE_PROPERTIES_KHR:
      POCL_RETURN_GETINFO_SIZE (semaphore->properties_size, semaphore->properties);
    case CL_SEMAPHORE_REFERENCE_COUNT_KHR:
      {
        POCL_LOCK_OBJ (semaphore);
        cl_uint references = semaphore->pocl_refcount;
        POCL_UNLOCK_OBJ (semaphore);
        POCL_RETURN_GETINFO (cl_uint, references);
      }
    case CL_SEMAPHORE_PAYLOAD_KHR:
      {
        POCL_LOCK (semaphore->context->semaphore_lock);
        cl_semaphore_payload_khr payload = pocl_semaphore_payload (semaphore);
        POCL_UNLOCK (semaphore->context->semaphore_lock);
        POCL_RETURN_GETINFO (cl_semaphore_payload_khr, payload);
      }
    default:
      return CL_INVALID_VALUE;
    }
}
POsym (clGetSemaphoreInfoKHR)

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetSemaphoreHandleForTypeKHR) (
    cl_semaphore_khr semaphore, cl_device_id device,
    cl_external_semaphore_handle_type_khr handle_type, size_t handle_size,
    void *handle_ptr, size_t *handle_size_ret) CL_API_SUFFIX__VERSION_1_2
{
  POCL_RETURN_ERROR_COND (!valid_semaphore (semaphore),
                          CL_INVALID_SEMAPHORE_KHR);
  POCL_RETURN_ERROR_COND (device != semaphore->device, CL_INVALID_DEVICE);
  POCL_RETURN_ERROR_COND (handle_type != CL_SEMAPHORE_HANDLE_OPAQUE_FD_KHR
                              || !semaphore->export_opaque_fd,
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (handle_ptr != NULL && handle_size < sizeof (int),
                          CL_INVALID_VALUE);
  if (handle_size_ret != NULL)
    *handle_size_ret = sizeof (int);
  if (handle_ptr == NULL)
    return CL_SUCCESS;
  int fd = pocl_semaphore_fd_export (semaphore->opaque_fd);
  POCL_RETURN_ERROR_COND (fd < 0, CL_OUT_OF_RESOURCES);
  memcpy (handle_ptr, &fd, sizeof (fd));
  return CL_SUCCESS;
}
POsym (clGetSemaphoreHandleForTypeKHR)

typedef struct
{
  cl_command_type type;
  cl_uint count;
  const cl_semaphore_khr *semaphores;
  cl_uint num_events;
  const cl_event *wait_list;
  cl_event *event;
} semaphore_request;

static cl_int
validate_enqueue (cl_command_queue queue, const semaphore_request *request)
{
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (queue), CL_INVALID_COMMAND_QUEUE);
  POCL_RETURN_ERROR_COND (request->count == 0 || request->semaphores == NULL,
                          CL_INVALID_VALUE);
  for (cl_uint i = 0; i < request->count; ++i)
    {
      cl_semaphore_khr semaphore = request->semaphores[i];
      POCL_RETURN_ERROR_COND (!valid_semaphore (semaphore),
                              CL_INVALID_SEMAPHORE_KHR);
      POCL_RETURN_ERROR_COND (queue->device != semaphore->device,
                              CL_INVALID_COMMAND_QUEUE);
      POCL_RETURN_ERROR_COND (queue->context != semaphore->context,
                              CL_INVALID_CONTEXT);
      for (cl_uint j = 0; j < i; ++j)
        if (request->semaphores[j] == semaphore
            || pocl_semaphore_fd_same (request->semaphores[j]->opaque_fd,
                                       semaphore->opaque_fd))
          return CL_INVALID_VALUE;
    }
  cl_int status = pocl_check_event_wait_list (queue, request->num_events,
                                             request->wait_list);
  if (status != CL_SUCCESS)
    return status;
  for (cl_uint i = 0; i < request->num_events; ++i)
    {
      cl_event event = request->wait_list[i];
      POCL_LOCK_OBJ (event);
      const cl_int event_status = event->status;
      POCL_UNLOCK_OBJ (event);
      if (event_status < CL_COMPLETE)
        {
          status = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
          POCL_WITNESS ("type=0x%x event=%d status=%d", request->type,
                        event_status, status);
          return status;
        }
    }
  return CL_SUCCESS;
}

static cl_int
enqueue_semaphores (cl_command_queue queue, const semaphore_request *request)
{
  cl_int status = validate_enqueue (queue, request);
  if (status != CL_SUCCESS)
    return status;

  const size_t limit = (SIZE_MAX - sizeof (pocl_semaphore_command))
                       / sizeof (pocl_semaphore_link);
  POCL_RETURN_ERROR_COND (request->count > limit, CL_OUT_OF_HOST_MEMORY);
  pocl_semaphore_command *operation
      = calloc (1, sizeof (*operation) + request->count * sizeof (operation->links[0]));
  POCL_RETURN_ERROR_COND (operation == NULL, CL_OUT_OF_HOST_MEMORY);

  _cl_command_node *command = NULL;
  status = pocl_create_command (&command, queue, request->type, NULL, 0,
                                NULL, NULL);
  if (status != CL_SUCCESS)
    {
      free (operation);
      return status;
    }

  operation->event = command->sync.event.event;
  operation->references = 1;
  operation->count = request->count;
  operation->signal = request->type == CL_COMMAND_SEMAPHORE_SIGNAL_KHR;
  POname (clRetainEvent) (operation->event);
  for (cl_uint i = 0; i < request->count; ++i)
    {
      cl_semaphore_khr semaphore = request->semaphores[i];
      POname (clRetainSemaphoreKHR) (semaphore);
      operation->links[i].operation = operation;
      operation->links[i].semaphore = semaphore;
    }
  command->command.semaphore = operation;
  cl_event result = operation->event;
  const pocl_semaphore_dependencies dependencies = {
    request->num_events, request->wait_list
  };
  if (request->event != NULL)
    {
      POname (clRetainEvent) (result);
      result->implicit_event = 0;
    }

  status = pocl_enqueue_semaphore_command (command, &dependencies);
  if (status == CL_SUCCESS)
    {
      if (request->event != NULL)
        *request->event = result;
      return CL_SUCCESS;
    }

  result->command = NULL;
  pocl_mem_manager_free_command (command);
  pocl_release_semaphore_command (operation);
  if (request->event != NULL)
    POname (clReleaseEvent) (result);
  POname (clReleaseEvent) (result);
  return status;
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueSignalSemaphoresKHR) (
    cl_command_queue queue, cl_uint count, const cl_semaphore_khr *semaphores,
    const cl_semaphore_payload_khr *payloads, cl_uint num_events,
    const cl_event *wait_list, cl_event *event) CL_API_SUFFIX__VERSION_1_2
{
  (void)payloads;
  const semaphore_request request = { CL_COMMAND_SEMAPHORE_SIGNAL_KHR, count,
                                      semaphores, num_events, wait_list, event };
  return enqueue_semaphores (queue, &request);
}
POsym (clEnqueueSignalSemaphoresKHR)

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueWaitSemaphoresKHR) (
    cl_command_queue queue, cl_uint count, const cl_semaphore_khr *semaphores,
    const cl_semaphore_payload_khr *payloads, cl_uint num_events,
    const cl_event *wait_list, cl_event *event) CL_API_SUFFIX__VERSION_1_2
{
  (void)payloads;
  const semaphore_request request = { CL_COMMAND_SEMAPHORE_WAIT_KHR, count,
                                      semaphores, num_events, wait_list, event };
  return enqueue_semaphores (queue, &request);
}
POsym (clEnqueueWaitSemaphoresKHR)
