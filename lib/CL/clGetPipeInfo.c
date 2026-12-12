/* OpenCL runtime library: clGetPipeInfo.c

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

#include "pocl_host_witness.h"
#define POCL_GETINFO_RESULT(status)                                           \
  POCL_WITNESS_INFO (param_name, status, "props=%u",                          \
                     (unsigned)pipe->num_properties)
#include "pocl_util.h"

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetPipeInfo) (cl_mem pipe, cl_pipe_info param_name,
                        size_t param_value_size, void *param_value,
                        size_t *param_value_size_ret)
    CL_API_SUFFIX__VERSION_2_0
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (pipe)
                           || pipe->type != CL_MEM_OBJECT_PIPE),
                          CL_INVALID_MEM_OBJECT);

  switch (param_name)
    {
    case CL_PIPE_PACKET_SIZE:
      POCL_RETURN_GETINFO (cl_uint, (cl_uint)pipe->pipe_packet_size);
    case CL_PIPE_MAX_PACKETS:
      POCL_RETURN_GETINFO (cl_uint, (cl_uint)pipe->pipe_max_packets);
    case CL_PIPE_PROPERTIES:
      POCL_RETURN_GETINFO_ARRAY (cl_pipe_properties, pipe->num_properties,
                                 pipe->properties);
    default:
      return CL_INVALID_VALUE;
    }
}
POsym (clGetPipeInfo)
