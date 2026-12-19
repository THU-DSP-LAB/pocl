/* OpenCL runtime library: clEnqueueMapImage()

   Copyright (c) 2011 Ville Korhonen / Tampere Univ. of Tech.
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
#include "pocl_buffer_map.h"
#include "pocl_cl.h"
#include "pocl_command_create.h"
#include "pocl_image_util.h"
#include "pocl_image_layout.h"
#include "pocl_mem_management.h"
#include "pocl_util.h"
#include <stdlib.h>
#include <string.h>

static cl_int
validate_image_object (cl_command_queue queue, cl_mem image)
{
  cl_int status = pocl_check_map_objects (queue, image);
  if (status != CL_SUCCESS)
    return status;
  POCL_RETURN_ERROR_ON (queue->context != image->context, CL_INVALID_CONTEXT,
                        "Image and queue contexts differ\n");
  POCL_RETURN_ERROR_ON (!image->is_image, CL_INVALID_MEM_OBJECT,
                        "Expected an image object\n");
  POCL_RETURN_ERROR_ON (image->is_gl_texture, CL_INVALID_MEM_OBJECT,
                        "Image is a GL texture\n");
  POCL_RETURN_ON_UNSUPPORTED_IMAGE (image, queue->device);
  return CL_SUCCESS;
}

typedef struct
{
  cl_mem image;
  cl_map_flags flags;
  pocl_image_box box;
  size_t *row_pitch, *slice_pitch;
  cl_uint wait_count;
  const cl_event *wait_list;
} image_map_request;

static cl_int
validate_image_layout (const image_map_request *request, pocl_image_rect *rect)
{
  const cl_mem image = request->image;
  POCL_RETURN_ERROR_COND (!request->row_pitch
                              || !pocl_valid_map_flags (request->flags),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_ON (!pocl_image_device_rect (image, request->box, rect),
                        CL_INVALID_VALUE, "Invalid image mapping region\n");
  POCL_RETURN_ERROR_ON (!request->slice_pitch
                            && pocl_image_has_slice_pitch (image->type),
                        CL_INVALID_VALUE, "Missing image slice pitch output\n");
  return CL_SUCCESS;
}

static cl_int
validate_image_target (cl_command_queue queue, cl_mem image)
{
  cl_device_id device = pocl_real_dev (queue->device);
  cl_mem target = pocl_mapping_target (image, device);
  if (target != image)
    {
      POCL_RETURN_ON_SUB_MISALIGN (target, queue);
      POCL_RETURN_ERROR_COND (target->size > device->max_mem_alloc_size,
                              CL_OUT_OF_RESOURCES);
    }
  return CL_SUCCESS;
}

typedef struct
{
  cl_int status;
  const char *denied;
  pocl_image_rect rect;
} image_map_validation;

static image_map_validation
validate_image_map (cl_command_queue queue, const image_map_request *request)
{
  const cl_mem image = request->image;
  cl_int status = validate_image_object (queue, image);
  if (status == CL_SUCCESS)
    status = pocl_check_event_wait_list (queue, request->wait_count,
                                         request->wait_list);
  if (status != CL_SUCCESS)
    return (image_map_validation){ .status = status };

  const cl_map_flags writes = CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION;
  if ((request->flags & writes)
      && ((image->flags | POCL_MEM_BS (image)->flags) & CL_MEM_IMMUTABLE_EXT))
    return (image_map_validation){
      .status = CL_INVALID_OPERATION,
      .denied = "Cannot map immutable image for writing"
    };

  pocl_image_rect rect;
  status = validate_image_layout (request, &rect);
  if (status != CL_SUCCESS)
    return (image_map_validation){ .status = status };
  const char *denied = pocl_map_access_error (image, request->flags);
  if (denied)
    return (image_map_validation){ .status = CL_INVALID_OPERATION,
                                   .denied = denied };
  return (image_map_validation){ .status = validate_image_target (queue, image),
                                 .rect = rect };
}

static mem_mapping_t *
create_image_mapping (const image_map_request *request, pocl_image_rect rect)
{
  const cl_mem image = request->image;
  mem_mapping_t *mapping = pocl_new_mapping (image);
  if (!mapping)
    return NULL;
  mapping->map_flags = request->flags;
  mapping->map_pending = CL_TRUE;
  memcpy (mapping->origin, request->box.origin, sizeof (mapping->origin));
  memcpy (mapping->region, request->box.region, sizeof (mapping->region));
  mapping->row_pitch = image->image_row_pitch;
  mapping->slice_pitch = image->image_slice_pitch;
  mapping->offset = rect.offset;
  mapping->size = rect.span;
  return mapping;
}

CL_API_ENTRY void * CL_API_CALL
POname(clEnqueueMapImage)(cl_command_queue   command_queue,
                          cl_mem             image,
                          cl_bool            blocking_map, 
                          cl_map_flags       map_flags, 
                          const size_t *     origin,
                          const size_t *     region,
                          size_t *           image_row_pitch,
                          size_t *           image_slice_pitch,
                          cl_uint            num_events_in_wait_list,
                          const cl_event *   event_wait_list,
                          cl_event *         event,
                          cl_int *           errcode_ret ) 
CL_API_SUFFIX__VERSION_1_0
{
  const image_map_request request = {
    .image = image, .flags = map_flags, .box = { origin, region },
    .row_pitch = image_row_pitch, .slice_pitch = image_slice_pitch,
    .wait_count = num_events_in_wait_list, .wait_list = event_wait_list
  };
  cl_device_id device;
  unsigned i;
  void *mapped = NULL;
  mem_mapping_t *mapping_info = NULL;
  cl_event blocking_event = NULL;
  const image_map_validation validation = validate_image_map (command_queue, &request);
  cl_int errcode = validation.status;
  POCL_GOTO_ERROR_ON (validation.denied != NULL, CL_INVALID_OPERATION,
                      "Cannot map image %p (flags %#llx): %s\n", image,
                      (unsigned long long)map_flags, validation.denied);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  POCL_CHECK_DEV_IN_CMDQ;
  cl_mem backing = POCL_MEM_BS (image);
  cl_mem target = pocl_mapping_target (image, device);
  mapping_info = create_image_mapping (&request, validation.rect);
  POCL_GOTO_ERROR_COND (!mapping_info, CL_OUT_OF_HOST_MEMORY);
  errcode = pocl_register_mapping (device, backing, mapping_info);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  const pocl_buffer_command_request command = {
    .queue = command_queue, .buffer = backing,
    .node_type = target == image ? CL_COMMAND_MAP_IMAGE : CL_COMMAND_MAP_BUFFER,
    .event_type = CL_COMMAND_MAP_IMAGE, .read_only = map_flags == CL_MAP_READ,
    .wait_count = num_events_in_wait_list, .wait_list = event_wait_list
  };
  pocl_buffer_command_result result = pocl_create_buffer_command (
      command, blocking_map ? &blocking_event : event);
  errcode = result.status;
  if (errcode != CL_SUCCESS)
    {
      pocl_rollback_mapping (device, backing, mapping_info);
      goto ERROR;
    }

  _cl_command_node *cmd = result.node;
  cmd->command.map.mapping = mapping_info;
  cmd->command.map.buffer = target;
  cmd->command.map.blocking = blocking_map;

  POCL_MSG_PRINT_MEMORY (
    "MapImage %p, Mapping: host_ptr %p offset %zu | FLAGS: %zu\n",
    image, mapping_info->host_ptr, mapping_info->offset, map_flags);

  mapped = mapping_info->host_ptr;
  *image_row_pitch = mapping_info->row_pitch;
  if (image_slice_pitch)
    *image_slice_pitch = mapping_info->slice_pitch;
  pocl_hold_image_wrappers (cmd, image, NULL);
  pocl_command_enqueue (command_queue, cmd);
  if (blocking_map)
    errcode = pocl_wait_image_command (blocking_event, event);
  goto FINISH;

ERROR:
  POCL_MEM_FREE (mapping_info);
FINISH:
  if (errcode_ret)
    *errcode_ret = errcode;
  return errcode == CL_SUCCESS ? mapped : NULL;
}
POsym(clEnqueueMapImage)
