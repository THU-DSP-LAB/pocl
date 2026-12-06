/* OpenCL runtime library: clEnqueueSVMMemFill()

   Copyright (c) 2015 Michal Babej / Tampere University of Technology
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

#include "pocl_buffer_fill.h"
#include "pocl_cl.h"
#include "pocl_svm_fill.h"
#include "pocl_util.h"

static cl_int
check_svm_fill_queue (const pocl_svm_fill_request *request)
{
  if (!IS_CL_OBJECT_VALID (request->queue))
    return CL_INVALID_COMMAND_QUEUE;
  if (request->queue->context->svm_allocdev == NULL)
    return CL_INVALID_OPERATION;
  if (request->command_buffer == NULL)
    return pocl_check_event_wait_list (request->queue, request->wait_count,
                                       request->event_wait_list);
  return CL_SUCCESS;
}

static cl_int
check_svm_fill_range (const pocl_svm_fill_request *request)
{
  const size_t width = request->pattern_size;
  if (request->svm_ptr == NULL || request->pattern == NULL || width == 0
      || width > 128 || (width & (width - 1)) != 0)
    return CL_INVALID_VALUE;
  if ((uintptr_t)request->svm_ptr % width != 0 || request->size % width != 0)
    return CL_INVALID_VALUE;
  return CL_SUCCESS;
}

static cl_int
enqueue_svm_system_fill (const pocl_svm_fill_request *request, cl_event *event)
{
  if (*request->queue->device->available == CL_FALSE)
    return CL_DEVICE_NOT_AVAILABLE;
  if (!(request->queue->device->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM))
    return CL_INVALID_OPERATION;

  void *pattern = pocl_aligned_malloc (request->pattern_size,
                                       request->pattern_size);
  if (pattern == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  memcpy (pattern, request->pattern, request->pattern_size);

  _cl_command_node *node = NULL;
  cl_int status = pocl_create_command (
      &node, request->queue, CL_COMMAND_SVM_MEMFILL, event, request->wait_count,
      request->event_wait_list, NULL);
  if (status != CL_SUCCESS)
    {
      pocl_aligned_free (pattern);
      return status;
    }

  node->command.svm_fill = (_cl_command_svm_fill){
    .svm_ptr = request->svm_ptr, .size = request->size, .pattern = pattern,
    .pattern_size = request->pattern_size
  };
  pocl_command_enqueue (request->queue, node);
  return CL_SUCCESS;
}

static cl_int
enqueue_svm_shadow_fill (const pocl_svm_fill_request *request,
                         const pocl_raw_ptr *backing, cl_event *event)
{
  if (*request->queue->device->available == CL_FALSE)
    return CL_DEVICE_NOT_AVAILABLE;
  const pocl_buffer_fill_request fill = {
    .queue = request->queue, .buffer = backing->shadow_cl_mem,
    .event_type = request->event_type, .pattern = request->pattern,
    .pattern_size = request->pattern_size,
    .offset = (uintptr_t)request->svm_ptr - (uintptr_t)backing->vm_ptr,
    .size = request->size, .wait_count = request->wait_count,
    .event_wait_list = request->event_wait_list
  };
  pocl_buffer_command_result command = pocl_prepare_buffer_fill (fill, event);
  if (command.status != CL_SUCCESS)
    return command.status;
  pocl_command_enqueue (request->queue, command.node);
  return CL_SUCCESS;
}

cl_int
pocl_svm_memfill_common (pocl_svm_fill_request request, cl_event *event,
                         cl_sync_point_khr *sync_point)
{
  cl_int status = check_svm_fill_queue (&request);
  if (status == CL_SUCCESS)
    status = check_svm_fill_range (&request);
  if (status != CL_SUCCESS)
    return status;

  const pocl_raw_ptr *backing = pocl_find_raw_ptr_with_vm_ptr (
      request.queue->context, request.svm_ptr);
  if (backing == NULL && request.command_buffer == NULL
      && request.event_type == CL_COMMAND_SVM_MEMFILL)
    return enqueue_svm_system_fill (&request, event);

  if (request.size == 0)
    return CL_INVALID_VALUE;
  status = pocl_svm_check_pointer (request.queue->context, request.svm_ptr,
                                   request.size, NULL);
  if (status != CL_SUCCESS)
    return status;
  if (request.command_buffer == NULL)
    return enqueue_svm_shadow_fill (&request, backing, event);

  const size_t offset = (uintptr_t)request.svm_ptr - (uintptr_t)backing->vm_ptr;
  return POname (clCommandFillBufferKHR) (
      request.command_buffer, NULL, NULL, backing->shadow_cl_mem,
      request.pattern, request.pattern_size, offset, request.size,
      request.wait_count, request.sync_point_wait_list, sync_point, NULL);
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueSVMMemFill) (cl_command_queue command_queue, void *svm_ptr,
                              const void *pattern, size_t pattern_size,
                              size_t size, cl_uint num_events_in_wait_list,
                              const cl_event *event_wait_list,
                              cl_event *event) CL_API_SUFFIX__VERSION_2_0
{
  const pocl_svm_fill_request request = {
    .queue = command_queue, .event_type = CL_COMMAND_SVM_MEMFILL,
    .svm_ptr = svm_ptr, .pattern = pattern, .size = size,
    .pattern_size = pattern_size, .wait_count = num_events_in_wait_list,
    .event_wait_list = event_wait_list
  };
  return pocl_svm_memfill_common (request, event, NULL);
}
POsym (clEnqueueSVMMemFill)
