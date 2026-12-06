/* OpenCL runtime library: clEnqueueSVMUnmap()

   Copyright (c) 2015 Michal Babej / Tampere University of Technology
                 2023-2024 Pekka Jääskeläinen / Intel Finland Oy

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

#include "pocl_buffer_unmap.h"
#include "pocl_cl.h"
#include "pocl_util.h"

typedef struct
{
  cl_command_queue queue;
  void *pointer;
  cl_uint wait_count;
  const cl_event *wait_list;
} pocl_svm_unmap_request;

static cl_int
check_svm_unmap (const pocl_svm_unmap_request *request)
{
  cl_command_queue queue = request->queue;
  if (!IS_CL_OBJECT_VALID (queue))
    return CL_INVALID_COMMAND_QUEUE;
  if (queue->context->svm_allocdev == NULL)
    return CL_INVALID_OPERATION;
  if (*queue->device->available == CL_FALSE)
    return CL_DEVICE_NOT_AVAILABLE;
  if (request->pointer == NULL)
    return CL_INVALID_VALUE;
  return pocl_check_event_wait_list (queue, request->wait_count,
                                     request->wait_list);
}

static cl_int
enqueue_svm_system_unmap (const pocl_svm_unmap_request *request, cl_event *event)
{
  if (!(request->queue->device->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM))
    return CL_INVALID_OPERATION;

  _cl_command_node *node = NULL;
  cl_int status = pocl_create_command (
      &node, request->queue, CL_COMMAND_SVM_UNMAP, event, request->wait_count,
      request->wait_list, NULL);
  if (status != CL_SUCCESS)
    return status;

  node->command.svm_unmap.svm_ptr = request->pointer;
  pocl_command_enqueue (request->queue, node);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueSVMUnmap) (cl_command_queue command_queue, void *svm_ptr,
                            cl_uint num_events_in_wait_list,
                            const cl_event *event_wait_list,
                            cl_event *event) CL_API_SUFFIX__VERSION_2_0
{
  const pocl_svm_unmap_request request = {
    .queue = command_queue, .pointer = svm_ptr,
    .wait_count = num_events_in_wait_list, .wait_list = event_wait_list
  };
  cl_int status = check_svm_unmap (&request);
  if (status != CL_SUCCESS)
    return status;

  cl_context context = command_queue->context;
  const pocl_raw_ptr *backing = pocl_find_raw_ptr_with_vm_ptr (context, svm_ptr);
  if (backing == NULL)
    return enqueue_svm_system_unmap (&request, event);

  status = pocl_svm_check_pointer (context, svm_ptr, 1, NULL);
  if (status != CL_SUCCESS)
    return status;

  assert (backing->shadow_cl_mem != NULL);
  const pocl_buffer_unmap_request registered = {
    .queue = command_queue, .buffer = backing->shadow_cl_mem,
    .mapped_ptr = svm_ptr, .event_type = CL_COMMAND_SVM_UNMAP,
    .wait_count = num_events_in_wait_list, .wait_list = event_wait_list
  };
  return pocl_enqueue_unmap_buffer (registered, event);
}
POsym (clEnqueueSVMUnmap)
