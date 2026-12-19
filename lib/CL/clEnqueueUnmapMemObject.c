/* OpenCL runtime library: clEnqueueUnmapMemObject()

   Copyright (c) 2012 Pekka Jääskeläinen / Tampere University of Technology
                 2024 Pekka Jääskeläinen / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#include "pocl_buffer_aliases.h"
#include "pocl_buffer_unmap.h"
#include "pocl_command_create.h"
#include "pocl_compiler_macros.h"
#include "pocl_image_layout.h"
#include "pocl_image_util.h"
#include "pocl_mem_management.h"
#include "pocl_util.h"
#include "utlist.h"

static cl_int
validate_buffer_unmap (const pocl_buffer_unmap_request *request)
{
  cl_command_queue queue = request->queue;
  cl_mem buffer = request->buffer;
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (queue)),
                          CL_INVALID_COMMAND_QUEUE);
  POCL_RETURN_ERROR_COND ((*queue->device->available == CL_FALSE),
                          CL_DEVICE_NOT_AVAILABLE);
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (buffer)
                           || buffer->type == CL_MEM_OBJECT_PIPE),
                          CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_ON ((queue->context != buffer->context), CL_INVALID_CONTEXT,
                        "buffer and command_queue are not from the same context\n");

  cl_int status = pocl_check_event_wait_list (queue, request->wait_count,
                                              request->wait_list);
  if (status != CL_SUCCESS)
    return status;
  POCL_RETURN_ERROR_ON ((buffer->flags & CL_MEM_HOST_NO_ACCESS),
                        CL_INVALID_OPERATION,
                        "buffer has been created with CL_MEM_HOST_NO_ACCESS\n");
  return CL_SUCCESS;
}

/* The buffer owner holds its object lock while selecting a live mapping. */
static mem_mapping_t *
find_unmap_mapping (cl_mem view, const void *mapped_ptr)
{
  cl_mem buffer = POCL_MEM_BS (view);
  mem_mapping_t *mapping = NULL;
  DL_FOREACH (buffer->mappings, mapping)
    {
      POCL_MSG_PRINT_MEMORY ("UnMap %p search Mapping: host_ptr %p offset %zu "
                             "requested: %i flags: %zu\n",
                             mapped_ptr, mapping->host_ptr, mapping->offset,
                             mapping->unmap_requested, mapping->map_flags);
      if (mapping->host_ptr == mapped_ptr && mapping->unmap_requested == 0
          && pocl_mapping_matches (mapping, view))
        return mapping;
    }
  return NULL;
}

cl_int
pocl_enqueue_unmap_buffer (pocl_buffer_unmap_request request, cl_event *event)
{
  cl_int status = validate_buffer_unmap (&request);
  if (status != CL_SUCCESS)
    return status;

  cl_command_queue command_queue = request.queue;
  cl_device_id device;
  unsigned i;
  POCL_CHECK_DEV_IN_CMDQ;

  cl_mem backing = POCL_MEM_BS (request.buffer);
  cl_mem view = request.buffer;
  POCL_LOCK_OBJ (backing);
  mem_mapping_t *mapping = find_unmap_mapping (view, request.mapped_ptr);
  if (mapping != NULL)
    mapping->unmap_requested = 1;
  POCL_UNLOCK_OBJ (backing);
  POCL_RETURN_ERROR_ON ((mapping == NULL), CL_INVALID_VALUE,
                        "Could not find a mapping for this memobj (id %zu)\n",
                        backing->id);

  const pocl_buffer_command_request command = {
    .queue = command_queue, .buffer = backing,
    .node_type = CL_COMMAND_UNMAP_MEM_OBJECT, .event_type = request.event_type,
    .read_only = mapping->map_flags == CL_MAP_READ,
    .wait_count = request.wait_count, .wait_list = request.wait_list
  };
  pocl_buffer_command_result result = pocl_create_buffer_command (command, event);
  if (result.status != CL_SUCCESS)
    {
      pocl_cancel_unmap (device, backing, mapping);
      return result.status;
    }

  /* The enqueued command now owns the buffer reference. */
  POCL_UNUSED int newrefc;
  POCL_RELEASE_OBJECT (backing, newrefc);
  result.node->command.unmap.mapping = mapping;
  /* Migration and retirement use the backing, transfers need the view. */
  result.node->command.unmap.buffer = pocl_mapping_target (view, device);
  pocl_hold_image_wrappers (result.node, view, NULL);
  pocl_command_enqueue (command_queue, result.node);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clEnqueueUnmapMemObject) (cl_command_queue command_queue, cl_mem memobj,
                                  void *mapped_ptr, cl_uint num_events_in_wait_list,
                                  const cl_event *event_wait_list, cl_event *event)
  CL_API_SUFFIX__VERSION_1_0
{
  const pocl_buffer_unmap_request request = {
    .queue = command_queue, .buffer = memobj, .mapped_ptr = mapped_ptr,
    .event_type = CL_COMMAND_UNMAP_MEM_OBJECT, .wait_count = num_events_in_wait_list,
    .wait_list = event_wait_list
  };
  return pocl_enqueue_unmap_buffer (request, event);
}
POsym (clEnqueueUnmapMemObject)
