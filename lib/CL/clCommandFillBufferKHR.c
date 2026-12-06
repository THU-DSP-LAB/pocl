/* OpenCL runtime library: clCommandFillBufferKHR()

   Copyright (c) 2022 Jan Solanti / Tampere University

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
#include "pocl_cmdbuf.h"
#include "pocl_util.h"
#include "pocl_mem_management.h"
#include "pocl_shared.h"

CL_API_ENTRY cl_int
POname (clCommandFillBufferKHR) (
    cl_command_buffer_khr command_buffer, cl_command_queue command_queue,
    const cl_command_properties_khr* properties,
    cl_mem buffer, const void *pattern, size_t pattern_size, size_t offset,
    size_t size, cl_uint num_sync_points_in_wait_list,
    const cl_sync_point_khr *sync_point_wait_list,
    cl_sync_point_khr *sync_point,
    cl_mutable_command_khr *mutable_handle) CL_API_SUFFIX__VERSION_1_2
{
  cl_int errcode = pocl_cmdbuf_validate_common_handles (
    command_buffer, &command_queue, mutable_handle);
  if (errcode != CL_SUCCESS)
    return errcode;
  errcode = pocl_cmdbuf_validate_non_dispatch_properties (
      command_buffer, properties, mutable_handle);
  if (errcode != CL_SUCCESS)
    return errcode;
  const pocl_buffer_fill_request request = {
    .command_buffer = command_buffer, .queue = command_queue, .buffer = buffer,
    .pattern = pattern, .pattern_size = pattern_size, .offset = offset,
    .size = size, .wait_count = num_sync_points_in_wait_list,
    .sync_point_wait_list = sync_point_wait_list
  };
  pocl_buffer_command_result fill = pocl_prepare_buffer_fill (request, NULL);
  if (fill.status != CL_SUCCESS)
    return fill.status;

  errcode = pocl_cmdbuf_record_command (command_buffer, fill.node, sync_point);
  if (errcode == CL_SUCCESS)
    {
      if (mutable_handle != NULL)
        *mutable_handle = fill.node;
      return CL_SUCCESS;
    }

  pocl_aligned_free (fill.node->command.memfill.pattern);
  pocl_mem_manager_free_command (fill.node);
  return errcode;
}
POsym (clCommandFillBufferKHR)
