/* OpenCL runtime library: clEnqueueMapBuffer()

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
#include "pocl_buffer_map.h"
#include "pocl_cl.h"
#include "pocl_image_layout.h"
#include "pocl_image_util.h"
#include "pocl_mem_management.h"
#include "pocl_shared.h"
#include "pocl_util.h"
#include "utlist.h"
#include <assert.h>

cl_int
pocl_check_map_objects (cl_command_queue queue, cl_mem view)
{
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (queue), CL_INVALID_COMMAND_QUEUE);
  POCL_RETURN_ERROR_COND (*queue->device->available == CL_FALSE,
                          CL_DEVICE_NOT_AVAILABLE);
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (view), CL_INVALID_MEM_OBJECT);
  return CL_SUCCESS;
}

const char *
pocl_map_access_error (cl_mem view, cl_map_flags flags)
{
  if ((flags & CL_MAP_READ)
      && (view->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)))
    return "CL_MAP_READ conflicts with CL_MEM_HOST_WRITE_ONLY or CL_MEM_HOST_NO_ACCESS";
  if (flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION))
    {
      if (view->flags & CL_MEM_IMMUTABLE_EXT)
        return "Cannot map immutable storage for writing";
      if (view->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS))
        return "Write mapping conflicts with CL_MEM_HOST_READ_ONLY or CL_MEM_HOST_NO_ACCESS";
    }
  return NULL;
}

/* Only publish a mapping after the backend has provided its host pointer.
   Its storage reference survives the map command until unmap or rollback. */
cl_int
pocl_register_mapping (cl_device_id device, cl_mem backing,
                       mem_mapping_t *mapping)
{
  pocl_mem_identifier *mem = &backing->device_ptrs[device->global_mem_id];
  POCL_LOCK_OBJ (backing);
  if (pocl_has_conflicting_mapping (backing, mapping))
    {
      POCL_UNLOCK_OBJ (backing);
      return CL_INVALID_OPERATION;
    }
  cl_int status = CL_SUCCESS;
  if (mem->mem_ptr == NULL)
    status = device->ops->alloc_mem_obj (device, backing, NULL);
  if (status == CL_SUCCESS)
    status = device->ops->get_mapping_ptr (device->data, mem, backing, mapping);
  if (status == CL_SUCCESS)
    {
      POCL_RETAIN_OBJECT_UNLOCKED (backing);
      DL_APPEND (backing->mappings, mapping);
      ++backing->map_count;
    }
  else if (mapping->host_ptr)
    device->ops->free_mapping_ptr (device->data, mem, backing, mapping);
  POCL_UNLOCK_OBJ (backing);
  return status;
}

/* Command creation failed. The caller still owns the mapping record. */
void
pocl_rollback_mapping (cl_device_id device, cl_mem backing,
                       mem_mapping_t *mapping)
{
  pocl_mem_identifier *mem = &backing->device_ptrs[device->global_mem_id];
  POCL_LOCK_OBJ (backing);
  if (mapping->host_ptr)
    device->ops->free_mapping_ptr (device->data, mem, backing, mapping);
  DL_DELETE (backing->mappings, mapping);
  --backing->map_count;
  POCL_UNLOCK_OBJ (backing);
  POname (clReleaseMemObject) (backing);
}

static cl_int
validate_buffer_map (const pocl_buffer_map_request *request)
{
  const cl_command_queue queue = request->queue;
  const cl_mem buffer = request->buffer;
  cl_int status = pocl_check_map_objects (queue, buffer);
  if (status != CL_SUCCESS)
    return status;
  POCL_RETURN_ON_SUB_MISALIGN (buffer, queue);
  POCL_RETURN_ERROR_COND (!request->size || !pocl_valid_map_flags (request->flags),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_ON (buffer->type != CL_MEM_OBJECT_BUFFER,
                        CL_INVALID_MEM_OBJECT, "Expected a buffer object\n");
  POCL_RETURN_ERROR_ON (queue->context != buffer->context, CL_INVALID_CONTEXT,
                        "Buffer and queue contexts differ\n");
  status = pocl_check_event_wait_list (queue, request->wait_count,
                                       request->wait_list);
  if (status == CL_SUCCESS)
    status = pocl_buffer_boundcheck (buffer, request->offset, request->size);
  return status;
}

static cl_int
buffer_map_status (cl_int status, cl_mem_flags flags)
{
  /* Host-pointer buffers cannot report CL_MAP_FAILURE. */
  if (status == CL_FAILED
      || (status == CL_MAP_FAILURE
          && (flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR))))
    return CL_OUT_OF_RESOURCES;
  return status;
}

void *
pocl_enqueue_map_buffer (const pocl_buffer_map_request *request,
                         cl_event *event, cl_int *errcode_ret)
{
  const cl_command_queue command_queue = request->queue;
  const cl_mem buffer = request->buffer;
  cl_int errcode = validate_buffer_map (request);
  cl_device_id device;
  unsigned i;
  mem_mapping_t *mapping_info = NULL;
  pocl_buffer_migration_info *usage = NULL;
  cl_mem_flags buffer_flags = 0;
  void *mapped_address = NULL;
  _cl_command_node *cmd = NULL;
  cl_event completion;
  if (errcode != CL_SUCCESS)
    goto ERROR;
  const char *denied = pocl_map_access_error (buffer, request->flags);
  POCL_GOTO_ERROR_ON (denied != NULL, CL_INVALID_OPERATION,
                      "Cannot map buffer %p (flags %#llx): %s\n", buffer,
                      (unsigned long long)request->flags, denied);
  buffer_flags = buffer->flags;
  POCL_CHECK_DEV_IN_CMDQ;

  POCL_GOTO_ERROR_ON((buffer->size > command_queue->device->max_mem_alloc_size),
                        CL_OUT_OF_RESOURCES,
                        "buffer is larger than device's MAX_MEM_ALLOC_SIZE\n");

  mapping_info = pocl_new_mapping (buffer);
  POCL_GOTO_ERROR_COND ((mapping_info == NULL), CL_OUT_OF_HOST_MEMORY);

  mapping_info->map_flags = request->flags;
  mapping_info->offset = request->offset;
  mapping_info->size = request->size;
  mapping_info->map_pending = request->blocking || buffer->mem_host_ptr_is_svm;
  errcode = pocl_register_mapping (device, buffer, mapping_info);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  errcode = pocl_append_buffer_usage (&usage, buffer,
                                      request->flags == CL_MAP_READ);
  if (errcode == CL_SUCCESS)
    errcode = pocl_create_map_buffer_command (
        &cmd, command_queue, request->event_type,
        request->blocking ? &completion : event, request->wait_count,
        request->wait_list, usage);
  if (errcode != CL_SUCCESS)
    {
      pocl_rollback_mapping (device, buffer, mapping_info);
      goto ERROR;
    }

  cmd->command.map.mapping = mapping_info;
  cmd->command.map.buffer = buffer;
  cmd->command.map.blocking = request->blocking;

  POCL_MSG_PRINT_MEMORY ("Buffer %p New Mapping: host_ptr %p offset %zu\n",
                         buffer, mapping_info->host_ptr, mapping_info->offset);

  mapped_address = mapping_info->host_ptr;
  errcode = pocl_enqueue_command_with_wait (cmd, request->blocking, event);
  goto FINISH;

ERROR:
  POCL_MEM_FREE (mapping_info);
  pocl_discard_alias_migrations (usage);

FINISH:
  errcode = buffer_map_status (errcode, buffer_flags);
  if (errcode_ret)
    *errcode_ret = errcode;

  return errcode == CL_SUCCESS ? mapped_address : NULL;
}
CL_API_ENTRY void * CL_API_CALL
POname(clEnqueueMapBuffer)(cl_command_queue command_queue,
                   cl_mem           buffer,
                   cl_bool          blocking_map,
                   cl_map_flags     map_flags,
                   size_t           offset,
                   size_t           size,
                   cl_uint          num_events_in_wait_list,
                   const cl_event * event_wait_list,
                   cl_event *       event,
                   cl_int *         errcode_ret) CL_API_SUFFIX__VERSION_1_0
{
  const pocl_buffer_map_request request = {
    .queue = command_queue, .buffer = buffer, .blocking = blocking_map,
    .flags = map_flags, .offset = offset, .size = size,
    .wait_count = num_events_in_wait_list, .wait_list = event_wait_list,
    .event_type = CL_COMMAND_MAP_BUFFER
  };
  return pocl_enqueue_map_buffer (&request, event, errcode_ret);
}
POsym(clEnqueueMapBuffer)
