/* OpenCL runtime library: clGetEventProfilingInfo()

   Copyright (c) 2011 Erik Schnetter
                 2012-2024 PoCL Developers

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

#include "pocl_util.h"
#include <string.h>

typedef struct
{
  cl_int status;
  cl_ulong value;
} pocl_profiling_value;

/* The caller holds the event lock. */
static cl_int
pocl_check_profiling_available (cl_event event)
{
  POCL_RETURN_ERROR_ON ((event->queue == NULL),
                        CL_PROFILING_INFO_NOT_AVAILABLE,
                        "Cannot return profiling info for user events\n");
  POCL_RETURN_ERROR_ON (
      (event->command_type == CL_COMMAND_COMMAND_BUFFER_KHR
       && !event->profiling_available),
      CL_PROFILING_INFO_NOT_AVAILABLE,
      "Profiling info from command buffers is only available if "
      "profiling is enabled on all queues used in the buffer.\n");
  POCL_RETURN_ERROR_ON ((!event->profiling_available),
                        CL_PROFILING_INFO_NOT_AVAILABLE,
                        "Cannot return profiling info when profiling "
                        "is disabled on the queue\n");
  POCL_RETURN_ERROR_ON ((event->status != CL_COMPLETE),
                        CL_PROFILING_INFO_NOT_AVAILABLE,
                        "Cannot return profiling info on events not CL_COMPLETE yet\n");
  return CL_SUCCESS;
}

static pocl_profiling_value
pocl_read_profiling_value (cl_event event, cl_profiling_info param_name)
{
  switch (param_name)
    {
    case CL_PROFILING_COMMAND_QUEUED:
      return (pocl_profiling_value){ CL_SUCCESS, event->time_queue };
    case CL_PROFILING_COMMAND_SUBMIT:
      return (pocl_profiling_value){ CL_SUCCESS, event->time_submit };
    case CL_PROFILING_COMMAND_START:
      return (pocl_profiling_value){ CL_SUCCESS, event->time_start };
    case CL_PROFILING_COMMAND_END:
    case CL_PROFILING_COMMAND_COMPLETE:
      /* Child commands are not supported. */
      return (pocl_profiling_value){ CL_SUCCESS, event->time_end };
    default:
      return (pocl_profiling_value){ CL_INVALID_VALUE, 0 };
    }
}

static pocl_profiling_value
pocl_get_profiling_snapshot (cl_event event, cl_profiling_info param_name,
                             cl_bool read_value)
{
  POCL_LOCK_OBJ (event);
  const cl_int availability = pocl_check_profiling_available (event);
  const pocl_profiling_value result
      = availability == CL_SUCCESS && read_value
          ? pocl_read_profiling_value (event, param_name)
          : (pocl_profiling_value){ availability, 0 };
  POCL_UNLOCK_OBJ (event);
  return result;
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetEventProfilingInfo) (cl_event event, cl_profiling_info param_name,
                                size_t param_value_size, void *param_value,
                                size_t *param_value_size_ret)
    CL_API_SUFFIX__VERSION_1_0
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (event)), CL_INVALID_EVENT);
  const pocl_profiling_value result
      = pocl_get_profiling_snapshot (event, param_name, param_value != NULL);
  if (result.status != CL_SUCCESS)
    return result.status;
  POCL_RETURN_GETINFO (cl_ulong, result.value);
}
POsym (clGetEventProfilingInfo)
