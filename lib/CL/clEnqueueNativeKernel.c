/* OpenCL runtime library: clEnqueueNativeKernel()

   Copyright (c) 2010-2023 PoCL developers
                 2024 Pekka Jääskeläinen / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include "config.h"
#include "pocl_buffer_aliases.h"
#include "pocl_cl.h"
#include "pocl_util.h"

#include <string.h>

typedef struct
{
  const void *data;
  size_t size;
  cl_uint count;
  const cl_mem *buffers;
  const void *const *locations;
} native_arguments;

typedef struct
{
  cl_int status;
  pocl_native_buffer_binding *bindings;
  pocl_buffer_migration_info *usage;
} native_buffer_capture;

static cl_int
validate_native_enqueue (cl_command_queue queue,
                         void (CL_CALLBACK *user_func) (void *),
                         const native_arguments *args)
{
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (queue),
                          CL_INVALID_COMMAND_QUEUE);
  POCL_RETURN_ERROR_COND (*queue->device->available == CL_FALSE,
                          CL_DEVICE_NOT_AVAILABLE);
  POCL_RETURN_ERROR_COND (user_func == NULL, CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND ((args->data == NULL) != (args->size == 0),
                          CL_INVALID_VALUE);

  const int has_bindings = args->count != 0;
  POCL_RETURN_ERROR_COND (has_bindings != (args->buffers != NULL),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (has_bindings != (args->locations != NULL),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_COND (has_bindings && args->data == NULL,
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_ON (
      !(queue->device->execution_capabilities & CL_EXEC_NATIVE_KERNEL),
      CL_INVALID_OPERATION,
      "command queue device cannot execute native kernels\n");
  return CL_SUCCESS;
}

static cl_int
validate_native_buffer (cl_mem buffer, cl_context context)
{
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (buffer)
                              || buffer->type != CL_MEM_OBJECT_BUFFER,
                          CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_COND (buffer->context != context, CL_INVALID_CONTEXT);
  return CL_SUCCESS;
}

static native_buffer_capture
capture_native_buffers (const native_arguments *args, cl_context context)
{
  native_buffer_capture result = { .status = CL_SUCCESS };
  if (args->count == 0)
    return result;
  if (args->size < sizeof (void *))
    return (native_buffer_capture){ .status = CL_INVALID_VALUE };

  result.bindings = calloc (args->count, sizeof (*result.bindings));
  if (result.bindings == NULL)
    return (native_buffer_capture){ .status = CL_OUT_OF_HOST_MEMORY };

  const uintptr_t base = (uintptr_t)args->data;
  for (cl_uint i = 0; i < args->count; ++i)
    {
      cl_mem buffer = args->buffers[i];
      result.status = validate_native_buffer (buffer, context);
      if (result.status != CL_SUCCESS)
        break;

      const uintptr_t location = (uintptr_t)args->locations[i];
      if (location < base || location - base > args->size - sizeof (void *))
        {
          result.status = CL_INVALID_VALUE;
          break;
        }

      result.bindings[i]
          = (pocl_native_buffer_binding){ buffer, location - base };
      result.status = pocl_append_buffer_usage (
          &result.usage, buffer, !!(buffer->flags & CL_MEM_READ_ONLY));
      if (result.status != CL_SUCCESS)
        break;
    }

  if (result.status == CL_SUCCESS)
    return result;
  pocl_discard_alias_migrations (result.usage);
  free (result.bindings);
  return (native_buffer_capture){ .status = result.status };
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueNativeKernel) (
    cl_command_queue command_queue, void (CL_CALLBACK *user_func) (void *),
    void *args, size_t cb_args, cl_uint num_mem_objects,
    const cl_mem *mem_list, const void **args_mem_loc,
    cl_uint num_events_in_wait_list, const cl_event *event_wait_list,
    cl_event *event) CL_API_SUFFIX__VERSION_1_0
{
  const native_arguments input
      = { args, cb_args, num_mem_objects, mem_list, args_mem_loc };
  cl_int errcode = validate_native_enqueue (command_queue, user_func, &input);
  if (errcode != CL_SUCCESS)
    return errcode;
  errcode = pocl_check_event_wait_list (command_queue, num_events_in_wait_list,
                                        event_wait_list);
  if (errcode != CL_SUCCESS)
    return errcode;

  const native_buffer_capture captured
      = capture_native_buffers (&input, command_queue->context);
  if (captured.status != CL_SUCCESS)
    return captured.status;

  void *args_copy = NULL;
  if (cb_args != 0)
    {
      args_copy = malloc (cb_args);
      POCL_GOTO_ERROR_COND (args_copy == NULL, CL_OUT_OF_HOST_MEMORY);
      memcpy (args_copy, args, cb_args);
    }

  _cl_command_node *command_node = NULL;
  errcode = pocl_create_command (
      &command_node, command_queue, CL_COMMAND_NATIVE_KERNEL, event,
      num_events_in_wait_list, event_wait_list, captured.usage);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  command_node->command.native = (_cl_command_native){
    .args = args_copy,
    .num_bindings = num_mem_objects,
    .bindings = captured.bindings,
    .user_func = user_func,
  };
  pocl_command_enqueue (command_queue, command_node);
  return CL_SUCCESS;

ERROR:
  pocl_discard_alias_migrations (captured.usage);
  free (captured.bindings);
  free (args_copy);
  return errcode;
}
POsym (clEnqueueNativeKernel)
