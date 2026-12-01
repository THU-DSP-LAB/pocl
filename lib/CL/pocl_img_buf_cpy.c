/* pocl_img_buf_cpy.c: common parts of image and buffer copying

   Copyright (c) 2011 Universidad Rey Juan Carlos
   Copyright (c) 2015 Giuseppe Bilotta
   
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

#include "pocl_cl.h"
#include "pocl_image_layout.h"
#include "pocl_cmdbuf.h"
#include "pocl_mem_management.h"
#include "pocl_shared.h"
#include "pocl_util.h"

/* Copies between images and rectangular buffer copies share most of the code,
   with specializations only needed for specific checks. The actual API calls
   thus defer to this function, with the additional information of which of src
   and/or dst is an image and which is a buffer.
 */

cl_int
pocl_validate_rect_copy (cl_command_queue command_queue,
                         cl_command_type command_type,
                         cl_mem src,
                         cl_int src_is_image,
                         cl_mem dst,
                         cl_int dst_is_image,
                         const size_t *src_origin,
                         const size_t *dst_origin,
                         const size_t *region,
                         size_t *src_row_pitch,
                         size_t *src_slice_pitch,
                         size_t *dst_row_pitch,
                         size_t *dst_slice_pitch,
                         size_t mod_region[3],
                         size_t mod_src_origin[3],
                         size_t mod_dst_origin[3])
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (src)), CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (dst)), CL_INVALID_MEM_OBJECT);
  POCL_RETURN_ERROR_COND ((!src_origin || !dst_origin || !region),
                          CL_INVALID_VALUE);
  POCL_RETURN_ERROR_ON (
      (command_queue->context != src->context
       || command_queue->context != dst->context),
      CL_INVALID_CONTEXT,
      "src, dst and command_queue are not from the same context\n");

  pocl_image_rect src_rect, dst_rect;
  if (src_is_image)
    {
      POCL_RETURN_ERROR_ON ((!src->is_image), CL_INVALID_MEM_OBJECT,
                            "src is not an image\n");
      POCL_RETURN_ERROR_ON ((src->is_gl_texture), CL_INVALID_MEM_OBJECT,
                            "src is a GL texture\n");
      POCL_RETURN_ON_UNSUPPORTED_IMAGE (src, command_queue->device);
      POCL_RETURN_ERROR_COND (
          !pocl_image_device_rect (
              src, (pocl_image_box){ src_origin, region }, &src_rect),
          CL_INVALID_VALUE);
    }
  else
    {
      POCL_RETURN_ERROR_ON((src->type != CL_MEM_OBJECT_BUFFER),
        CL_INVALID_MEM_OBJECT, "src is not a CL_MEM_OBJECT_BUFFER\n");
      POCL_RETURN_ON_SUB_MISALIGN (src, command_queue);
      POCL_RETURN_ERROR_ON((src->size > command_queue->device->max_mem_alloc_size),
                           CL_OUT_OF_RESOURCES,
                           "src is larger than device's MAX_MEM_ALLOC_SIZE\n");
    }

  if (dst_is_image)
    {
      POCL_RETURN_ERROR_ON ((!dst->is_image), CL_INVALID_MEM_OBJECT,
                            "dst is not an image\n");
      POCL_RETURN_ERROR_ON ((dst->is_gl_texture), CL_INVALID_MEM_OBJECT,
                            "dst is a GL texture\n");
      POCL_RETURN_ON_UNSUPPORTED_IMAGE (dst, command_queue->device);
      POCL_RETURN_ERROR_COND (
          !pocl_image_device_rect (
              dst, (pocl_image_box){ dst_origin, region }, &dst_rect),
          CL_INVALID_VALUE);
    }
  else
    {
      POCL_RETURN_ERROR_ON((dst->type != CL_MEM_OBJECT_BUFFER),
        CL_INVALID_MEM_OBJECT, "dst is not a CL_MEM_OBJECT_BUFFER\n");
      POCL_RETURN_ON_SUB_MISALIGN (dst, command_queue);
      POCL_RETURN_ERROR_ON((dst->size > command_queue->device->max_mem_alloc_size),
                           CL_OUT_OF_RESOURCES,
                           "dst is larger than device's MAX_MEM_ALLOC_SIZE\n");
    }

  if (src_is_image && dst_is_image)
    {
      POCL_RETURN_ERROR_ON((src->image_channel_order != dst->image_channel_order),
        CL_IMAGE_FORMAT_MISMATCH, "src and dst have different image channel order\n");
      POCL_RETURN_ERROR_ON((src->image_channel_data_type != dst->image_channel_data_type),
        CL_IMAGE_FORMAT_MISMATCH, "src and dst have different image channel data type\n");
    }

  memcpy (mod_region, region, 3 * sizeof (size_t));
  memcpy (mod_src_origin, src_origin, 3 * sizeof (size_t));
  memcpy (mod_dst_origin, dst_origin, 3 * sizeof (size_t));

  if (src_is_image)
    {
      mod_region[0] = src_rect.extent.width;
      const size_t pixel_bytes = src->image_elem_size * src->image_channels;
      if (!pocl_image_pixel_span (src->image_channel_data_type, pixel_bytes,
                                  src_origin[0], &mod_src_origin[0]))
        return CL_INVALID_VALUE;
      *src_row_pitch = src_rect.pitch.row;
      *src_slice_pitch = src_rect.pitch.slice;
    }
  if (dst_is_image)
    {
      mod_region[0] = dst_rect.extent.width;
      const size_t pixel_bytes = dst->image_elem_size * dst->image_channels;
      if (!pocl_image_pixel_span (dst->image_channel_data_type, pixel_bytes,
                                  dst_origin[0], &mod_dst_origin[0]))
        return CL_INVALID_VALUE;
      *dst_row_pitch = dst_rect.pitch.row;
      *dst_slice_pitch = dst_rect.pitch.slice;
    }

  if (!src_is_image && pocl_buffer_boundcheck_3d (
          src->size, mod_src_origin, mod_region, src_row_pitch,
          src_slice_pitch, "src_") != CL_SUCCESS)
    return CL_INVALID_VALUE;
  if (!dst_is_image && pocl_buffer_boundcheck_3d (
          dst->size, mod_dst_origin, mod_region, dst_row_pitch,
          dst_slice_pitch, "dst_") != CL_SUCCESS)
    return CL_INVALID_VALUE;

  if (src == dst)
    {
      POCL_RETURN_ERROR_ON((*src_slice_pitch != *dst_slice_pitch),
        CL_INVALID_VALUE, "src and dst are the same object,"
        " but the given dst & src slice pitch differ\n");

      POCL_RETURN_ERROR_ON((*src_row_pitch != *dst_row_pitch),
        CL_INVALID_VALUE, "src and dst are the same object,"
        " but the given dst & src row pitch differ\n");
      // TODO
      POCL_RETURN_ERROR_ON (
          (check_copy_overlap (mod_src_origin, mod_dst_origin, mod_region,
                               *src_row_pitch, *src_slice_pitch)),
          CL_MEM_COPY_OVERLAP,
          "src and dst are the same object,"
          "and source and destination regions overlap\n");
    }

  return CL_SUCCESS;
}

cl_int
pocl_rect_copy (cl_command_buffer_khr command_buffer,
                cl_command_queue command_queue, cl_command_type command_type,
                cl_mem src, cl_int src_is_image, cl_mem dst,
                cl_int dst_is_image, const size_t *src_origin,
                const size_t *dst_origin, const size_t *region,
                size_t *src_row_pitch, size_t *src_slice_pitch,
                size_t *dst_row_pitch, size_t *dst_slice_pitch,
                cl_uint num_items_in_wait_list,
                const cl_event *event_wait_list, cl_event *event,
                const cl_sync_point_khr *sync_point_wait_list,
                cl_sync_point_khr *sync_point, _cl_command_node **cmd)
{
  cl_int errcode;
  unsigned i;
  cl_device_id device;
  *cmd = NULL;

  POCL_VALIDATE_WAIT_LIST_PARAMS;
  POCL_CHECK_DEV_IN_CMDQ;

  size_t mod_region[3], mod_src_origin[3], mod_dst_origin[3];
  errcode = pocl_validate_rect_copy (
    command_queue, command_type, src, src_is_image, dst, dst_is_image,
    src_origin, dst_origin, region, src_row_pitch, src_slice_pitch,
    dst_row_pitch, dst_slice_pitch, mod_region, mod_src_origin,
    mod_dst_origin);

  if (errcode != CL_SUCCESS)
    return errcode;

  POCL_RETURN_ERROR_ON (
      ((dst->flags | POCL_MEM_BS (dst)->flags) & CL_MEM_IMMUTABLE_EXT),
      CL_INVALID_OPERATION, "Cannot modify immutable destination\n");
  if (command_buffer == NULL
      && !command_queue->device->ops->image_buffer_commands)
    {
      if (IS_IMAGE1D_BUFFER (src) && IS_IMAGE1D_BUFFER (dst))
        {
          src = src->buffer;
          dst = dst->buffer;
          /* TODO handle command buffer. */
          return POname (clEnqueueCopyBuffer) (
            command_queue, src, dst, mod_src_origin[0], mod_dst_origin[0],
            mod_region[0], num_items_in_wait_list, event_wait_list, event);
        }

      if (IS_IMAGE1D_BUFFER (src))
        {
          src = src->buffer;
          /* TODO handle command buffer. */
          return POname (clEnqueueCopyBufferToImage) (
            command_queue, src, dst, mod_src_origin[0], dst_origin, region,
            num_items_in_wait_list, event_wait_list, event);
        }

      if (IS_IMAGE1D_BUFFER (dst))
        {
          dst = dst->buffer;
          /* TODO handle command buffer. */
          return POname (clEnqueueCopyImageToBuffer) (
            command_queue, src, dst, src_origin, region, mod_dst_origin[0],
            num_items_in_wait_list, event_wait_list, event);
        }
    }

  if (IS_IMAGE1D_BUFFER (src) && IS_IMAGE1D_BUFFER (dst))
    {
      errcode = pocl_buffers_overlap (src->buffer, dst->buffer,
                                      mod_src_origin[0], mod_dst_origin[0],
                                      mod_region[0]);
      if (errcode != CL_SUCCESS)
        return errcode;
    }

  pocl_buffer_migration_info *migr_infos
    = pocl_append_unique_migration_info (NULL, src, 1);
  pocl_append_unique_migration_info (migr_infos, dst, 0);
  if (src->size_buffer != NULL)
    {
      pocl_append_unique_migration_info (migr_infos, src->size_buffer, 1);
    }

  if (command_buffer == NULL)
    {
      errcode = pocl_check_event_wait_list (
          command_queue, num_items_in_wait_list, event_wait_list);
      if (errcode != CL_SUCCESS)
        {
          POCL_MEM_FREE (migr_infos->prev);
          POCL_MEM_FREE (migr_infos);
          return errcode;
        }

      errcode = pocl_create_command (cmd, command_queue, command_type, event,
                                     num_items_in_wait_list, event_wait_list,
                                     migr_infos);
    }
  else
    {
      errcode = pocl_cmdbuf_create_command (
        cmd, command_buffer, command_queue, command_type,
        num_items_in_wait_list, sync_point_wait_list, migr_infos);
    }

  return errcode;
}

