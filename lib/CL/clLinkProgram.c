/* OpenCL runtime library: clLinkProgram()

   Copyright (c) 2017 Michal Babej / Tampere University of Technology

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
#include "pocl_shared.h"
#include "pocl_util.h"

static cl_bool
has_linkable_binary (cl_program program, cl_device_id device)
{
  cl_uint slot = pocl_program_device_index (program, device);
  if (slot == CL_UINT_MAX)
    return CL_FALSE;
  const pocl_program_device_state *state = &program->device_state[slot];
  cl_program_binary_type type = state->status == CL_BUILD_SUCCESS
                                    ? state->output_type : state->input_type;
  return type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT
         || type == CL_PROGRAM_BINARY_TYPE_LIBRARY;
}

typedef struct
{
  cl_uint count;
  const cl_program *programs;
} link_inputs;

static cl_int
collect_link_devices (cl_context context, cl_uint count,
                      const cl_device_id *devices, link_inputs inputs,
                      cl_device_id *selected, cl_uint *selected_count)
{
  for (cl_uint i = 0; i < count; ++i)
    {
      cl_device_id device = devices[i];
      cl_uint j = 0;
      while (j < context->num_create_devices
             && context->create_devices[j] != device)
        ++j;
      if (j == context->num_create_devices)
        return CL_INVALID_DEVICE;
      for (j = 0; j < i; ++j)
        if (devices[j] == device)
          return CL_INVALID_DEVICE;

      cl_uint linkable = 0;
      for (j = 0; j < inputs.count; ++j)
        linkable += has_linkable_binary (inputs.programs[j], device);
      if (linkable == inputs.count)
        selected[(*selected_count)++] = device;
      else if (linkable)
        return CL_INVALID_OPERATION;
    }
  return *selected_count ? CL_SUCCESS : CL_INVALID_OPERATION;
}

CL_API_ENTRY cl_program CL_API_CALL
POname (clLinkProgram) (cl_context context,
                        cl_uint num_devices,
                        const cl_device_id *device_list,
                        const char *options,
                        cl_uint num_input_programs,
                        const cl_program *input_programs,
                        void (CL_CALLBACK *pfn_notify) (cl_program program, void *user_data),
                        void *user_data,
                        cl_int *errcode_ret)
CL_API_SUFFIX__VERSION_1_2
{
  int errcode; unsigned i;
  cl_program program = NULL;
  cl_device_id *selected = NULL;
  cl_uint selected_count = 0;

  POCL_GOTO_LABEL_COND (PFN_NOTIFY, (!IS_CL_OBJECT_VALID (context)),
                        CL_INVALID_CONTEXT);

  POCL_GOTO_LABEL_COND (PFN_NOTIFY, (num_input_programs == 0),
                        CL_INVALID_VALUE);

  POCL_GOTO_LABEL_COND (PFN_NOTIFY, (input_programs == NULL),
                        CL_INVALID_VALUE);

  POCL_GOTO_LABEL_COND (PFN_NOTIFY, (num_devices > 0 && device_list == NULL),
                        CL_INVALID_VALUE);
  POCL_GOTO_LABEL_COND (PFN_NOTIFY, (num_devices == 0 && device_list != NULL),
                        CL_INVALID_VALUE);

  for (i = 0; i < num_input_programs; ++i)
    {
      cl_program input = input_programs[i];
      POCL_GOTO_LABEL_COND (PFN_NOTIFY, !IS_CL_OBJECT_VALID (input),
                            CL_INVALID_PROGRAM);
      POCL_GOTO_LABEL_COND (PFN_NOTIFY, input->context != context,
                            CL_INVALID_CONTEXT);
    }

  if (num_devices == 0)
    {
      num_devices = context->num_create_devices;
      device_list = context->create_devices;
    }
  selected = calloc (num_devices, sizeof (*selected));
  POCL_GOTO_LABEL_COND (PFN_NOTIFY, !selected, CL_OUT_OF_HOST_MEMORY);
  link_inputs inputs = { num_input_programs, input_programs };
  errcode = collect_link_devices (context, num_devices, device_list, inputs,
                                  selected, &selected_count);
  if (errcode != CL_SUCCESS)
    goto PFN_NOTIFY;

  program = create_program_skeleton (context, selected_count, selected,
                                     NULL, NULL, NULL, &errcode, 1);
  if (errcode != CL_SUCCESS)
    goto PFN_NOTIFY;

  /* link the program */
  errcode = compile_and_link_program (0, 1, program,
                                      0, NULL, options,
                                      0, NULL, NULL,
                                      num_input_programs, input_programs,
                                      pfn_notify, user_data);

  /* compile_and_link_program already called the callback */
  goto ERROR;

PFN_NOTIFY:
  if (pfn_notify)
    pfn_notify (program, user_data);

ERROR:
  POCL_MEM_FREE (selected);

  if (errcode_ret)
    *errcode_ret = errcode;

  if (errcode == CL_SUCCESS || errcode == CL_LINK_PROGRAM_FAILURE)
    {
      return program;
    }
  else
    {
      if (program)
        POname (clReleaseProgram) (program);
      return NULL;
    }
}
POsym (clLinkProgram)
