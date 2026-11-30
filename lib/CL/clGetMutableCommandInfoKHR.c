/* OpenCL runtime library: clGetMutableCommandInfoKHR()

   Copyright (c) 2024 Michal Babej / Intel Finland Oy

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

#include "pocl_mutable_dispatch.h"

typedef struct
{
  size_t capacity;
  void *value;
  size_t *size;
} mutable_info_output;

static cl_int
write_info (const mutable_info_output *output, size_t size, const void *value)
{
  if (output->value != NULL && output->capacity < size)
    return CL_INVALID_VALUE;
  if (output->value != NULL && size > 0)
    memcpy (output->value, value, size);
  if (output->size != NULL)
    *output->size = size;
  return CL_SUCCESS;
}

static cl_int
dispatch_info (const _cl_command_node *node, cl_mutable_command_info_khr param,
               const mutable_info_output *output)
{
  if (node->type != CL_COMMAND_NDRANGE_KERNEL)
    return write_info (output, 0, NULL);

  const _cl_command_run *run = &node->command.run;
  const pocl_mutable_dispatch *dispatch = node->mutable_dispatch;
  const pocl_dispatch_geometry *shape
      = dispatch != NULL ? &dispatch->geometry : NULL;
  size_t array_size = run->pc.work_dim * sizeof (size_t);
  switch (param)
    {
    case CL_MUTABLE_DISPATCH_KERNEL_KHR:
      return write_info (output, sizeof (cl_kernel),
                         dispatch != NULL ? &dispatch->original : &run->kernel);
    case CL_MUTABLE_DISPATCH_DIMENSIONS_KHR:
      return write_info (output, sizeof (cl_uint), &run->pc.work_dim);
    case CL_MUTABLE_DISPATCH_GLOBAL_WORK_OFFSET_KHR:
      return write_info (output, array_size,
                         shape != NULL ? shape->offset : run->pc.global_offset);
    case CL_MUTABLE_DISPATCH_GLOBAL_WORK_SIZE_KHR:
      return write_info (output, array_size,
                         shape != NULL ? shape->global : run->global_size);
    case CL_MUTABLE_DISPATCH_LOCAL_WORK_SIZE_KHR:
      return write_info (output, array_size,
                         shape != NULL ? shape->local : run->pc.local_size);
    default:
      return CL_INVALID_VALUE;
    }
}

static cl_int
mutable_command_info (const _cl_command_node *node,
                      cl_mutable_command_info_khr param,
                      const mutable_info_output *output)
{
  cl_command_buffer_khr buffer = node->cmd_buffer;
  const pocl_mutable_dispatch *dispatch = node->mutable_dispatch;
  switch (param)
    {
    case CL_MUTABLE_COMMAND_COMMAND_QUEUE_KHR:
      return write_info (output, sizeof (cl_command_queue),
                         &buffer->queues[node->queue_idx]);
    case CL_MUTABLE_COMMAND_COMMAND_BUFFER_KHR:
      return write_info (output, sizeof (cl_command_buffer_khr), &buffer);
    case CL_MUTABLE_COMMAND_COMMAND_TYPE_KHR:
      return write_info (output, sizeof (cl_command_type), &node->type);
    case CL_MUTABLE_COMMAND_PROPERTIES_ARRAY_KHR:
      if (dispatch != NULL)
        return write_info (output,
                           dispatch->property_count * sizeof (cl_command_properties_khr),
                           dispatch->properties);
      return write_info (
          output, buffer->num_properties == 0 ? 0
                      : (2 * buffer->num_properties + 1)
                            * sizeof (cl_command_buffer_properties_khr),
          buffer->properties);
    default:
      return dispatch_info (node, param, output);
    }
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetMutableCommandInfoKHR) (cl_mutable_command_khr command,
                                     cl_mutable_command_info_khr param_name,
                                     size_t param_value_size,
                                     void *param_value,
                                     size_t *param_value_size_ret)
{
  cl_command_buffer_khr buffer = pocl_retain_mutable_handle_owner (command);
  if (buffer == NULL)
    return CL_INVALID_MUTABLE_COMMAND_KHR;

  const mutable_info_output output = {
    param_value_size, param_value, param_value_size_ret
  };
  POCL_LOCK (buffer->mutex);
  cl_int status = mutable_command_info (command, param_name, &output);
  POCL_UNLOCK (buffer->mutex);
  POname (clReleaseCommandBufferKHR) (buffer);
  return status;
}
POsym (clGetMutableCommandInfoKHR)
