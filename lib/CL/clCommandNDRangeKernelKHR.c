/* OpenCL runtime library: clCommandNDRangeKernelKHR()

   Copyright (c) 2022-2024 Jan Solanti / Tampere University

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

#include "pocl_host_witness.h"
#include "pocl_cl.h"
#include "pocl_cmdbuf.h"
#include "pocl_mutable_dispatch.h"
#include "pocl_shared.h"

CL_API_ENTRY cl_int
POname (clCommandNDRangeKernelKHR) (
    cl_command_buffer_khr command_buffer, cl_command_queue command_queue,
    const cl_command_properties_khr* properties,
    cl_kernel kernel, cl_uint work_dim, const size_t *global_work_offset,
    const size_t *global_work_size, const size_t *local_work_size,
    cl_uint num_sync_points_in_wait_list,
    const cl_sync_point_khr *sync_point_wait_list,
    cl_sync_point_khr *sync_point,
    cl_mutable_command_khr *mutable_handle) CL_API_SUFFIX__VERSION_1_2
{
  cl_int errcode = pocl_cmdbuf_validate_common_handles (
    command_buffer, &command_queue, mutable_handle);
  if (errcode != CL_SUCCESS)
    return errcode;
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (kernel)), CL_INVALID_KERNEL);
  if (command_queue->device->cmdbuf_khr_1_0
      && (command_buffer->is_mutable || properties != NULL
          || mutable_handle != NULL
          || command_buffer->assert_no_more_wgs))
    {
      const pocl_recorded_dispatch request = {
        work_dim, global_work_offset, global_work_size, local_work_size,
        properties, num_sync_points_in_wait_list, sync_point_wait_list,
        sync_point, mutable_handle
      };
      errcode = pocl_record_mutable_dispatch (command_buffer, kernel, &request);
      POCL_WITNESS ("properties=%d status=%d", properties != NULL, errcode);
      return errcode;
    }

  _cl_command_node *recorded = NULL;
  errcode = pocl_record_ndrange_kernel (
      command_buffer, command_queue, properties, kernel, kernel->dyn_arguments,
      work_dim, global_work_offset, global_work_size, local_work_size,
      num_sync_points_in_wait_list, sync_point_wait_list, sync_point, &recorded);
  if (errcode == CL_SUCCESS && mutable_handle != NULL)
    *mutable_handle = recorded;
  return errcode;
}
POsym (clCommandNDRangeKernelKHR)
