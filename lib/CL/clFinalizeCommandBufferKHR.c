/* OpenCL runtime library: clFinalizeCommandBufferKHR()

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

#include "pocl_host_witness.h"
#include "pocl_mutable_dispatch.h"

CL_API_ENTRY cl_int CL_API_CALL
POname (clFinalizeCommandBufferKHR) (cl_command_buffer_khr command_buffer)
    CL_API_SUFFIX__VERSION_1_2
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (command_buffer)),
                          CL_INVALID_COMMAND_BUFFER_KHR);

  POCL_LOCK (command_buffer->mutex);
  cl_int status = CL_INVALID_OPERATION;
  if (command_buffer->state == CL_COMMAND_BUFFER_STATE_RECORDING_KHR)
    {
      cl_device_id device = command_buffer->queues[0]->device;
      status = CL_SUCCESS;
      if (!command_buffer->is_multi_device
          && device->ops->create_finalized_command_buffer != NULL)
        status = device->ops->create_finalized_command_buffer (device,
                                                                command_buffer);
      if (status == CL_SUCCESS)
        command_buffer->state
            = device->cmdbuf_khr_1_0 && command_buffer->is_mutable
                  && pocl_has_unset_dispatch_arguments (command_buffer)
              ? CL_COMMAND_BUFFER_STATE_FINALIZED_KHR
              : CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR;
    }
  POCL_WITNESS ("state=%u status=%d", command_buffer->state, status);
  POCL_UNLOCK (command_buffer->mutex);
  return status;
}
POsym (clFinalizeCommandBufferKHR)
