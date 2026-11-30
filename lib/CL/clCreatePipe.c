/* OpenCL runtime library: clCreatePipe

   Copyright (c) 2021 Väinö Liukko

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

#include "pocl_shared.h"
#include "pocl_util.h"
#include "../kernel/cuda/pipe_layout.h"

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreatePipe) (
    cl_context context, cl_mem_flags flags, cl_uint pipe_packet_size,
    cl_uint pipe_max_packets, const cl_pipe_properties *properties,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_2_0
{
  cl_mem mem = NULL;

  if (!IS_CL_OBJECT_VALID (context))
    {
      POCL_ERROR (CL_INVALID_CONTEXT);
    }

  cl_uint max_packet_size = 0;
  cl_bool context_pipe_support = CL_FALSE;
  for (unsigned i = 0; i < context->num_devices; ++i)
    {
      cl_device_id device = context->devices[i];
      if (device->pipe_support)
        {
          context_pipe_support = CL_TRUE;
          if (device->max_pipe_packet_size > max_packet_size)
            max_packet_size = device->max_pipe_packet_size;
        }
    }

  if (!context_pipe_support)
    {
      POCL_ERROR (CL_INVALID_OPERATION);
    }

  int errcode = CL_SUCCESS;
  const cl_mem_flags allowed_flags = CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS;
  POCL_GOTO_ERROR_COND ((flags & ~allowed_flags) || properties != NULL,
                       CL_INVALID_VALUE);
  POCL_GOTO_ERROR_COND ((pipe_packet_size == 0 || pipe_max_packets == 0
                        || pipe_packet_size > max_packet_size),
                       CL_INVALID_PIPE_SIZE);

  size_t slot_bytes;
  size_t allocation_bytes;
  POCL_GOTO_ERROR_COND (
      (__builtin_add_overflow ((size_t)pipe_packet_size,
                               sizeof (pocl_cuda_pipe_slot), &slot_bytes)
       || __builtin_mul_overflow (slot_bytes, (size_t)pipe_max_packets,
                                  &allocation_bytes)
       || __builtin_add_overflow (allocation_bytes,
                                  sizeof (pocl_cuda_pipe_header),
                                  &allocation_bytes)),
      CL_MEM_OBJECT_ALLOCATION_FAILURE);
  if (flags == 0)
    flags = allowed_flags;

  const pocl_pipe_create_info description = {
    .flags = flags, .allocation_size = allocation_bytes,
    .packet_size = pipe_packet_size, .capacity = pipe_max_packets,
  };
  mem = pocl_create_pipe_memobject (context, &description, &errcode);
  if (mem == NULL)
    {
      if (errcode == CL_INVALID_BUFFER_SIZE)
        errcode = CL_MEM_OBJECT_ALLOCATION_FAILURE;
      goto ERROR;
    }

  POname (clRetainContext) (context);
  POCL_ATOMIC_INC (buffer_c);

ERROR:
  if (errcode_ret)
    {
      *errcode_ret = errcode;
    }
  return mem;
}
POsym (clCreatePipe)
