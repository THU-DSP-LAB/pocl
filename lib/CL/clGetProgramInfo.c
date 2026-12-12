/* OpenCL runtime library: clGetProgramInfo()

   Copyright (c) 2011 Erik Schnetter
   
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

#include "pocl_host_witness.h"
#define POCL_GETINFO_RESULT(status)                                           \
  POCL_WITNESS_INFO (param_name, status, "devices=%u", device_count)
#include <string.h>
#include "pocl_llvm.h"
#include "pocl_util.h"
#include "pocl_cache.h"
#include "pocl_binary.h"
#include "pocl_shared.h"

/******************************************************************************/

/* Source programs compile for the backing devices, while the public
 * device list and binary slots correspond to the original context devices. */
const cl_device_id *
pocl_program_query_devices (cl_program program, cl_uint *count)
{
  cl_context context = program->context;
  if (program->associated_devices == context->devices)
    {
      *count = context->num_create_devices;
      return context->create_devices;
    }
  *count = program->associated_num_devices;
  return program->associated_devices;
}

static cl_int
prepare_program_binary (cl_program program, cl_uint slot)
{
  const pocl_program_device_state *state = &program->device_state[slot];
  if (state->status != CL_BUILD_SUCCESS
      || program->pocl_binaries[slot] || !program->binaries[slot])
    return CL_SUCCESS;

  cl_device_id device = program->devices[slot];
  if (device->ops->build_poclbinary)
    {
      cl_int err = device->ops->build_poclbinary (program, slot);
      if (err != CL_SUCCESS)
        return err;
    }
  if (!program->pocl_binaries[slot] && !pocl_binary_sizeof_binary (program, slot))
    return CL_OUT_OF_HOST_MEMORY;
  return CL_SUCCESS;
}

static cl_int
get_program_binaries (cl_program program, size_t *sizes,
                      unsigned char **destinations)
{
  cl_uint count;
  const cl_device_id *devices = pocl_program_query_devices (program, &count);
  for (cl_uint i = 0; i < count; ++i)
    {
      if (destinations && !destinations[i])
        continue;
      cl_uint slot = pocl_program_device_index (program, devices[i]);
      assert (slot != CL_UINT_MAX);
      cl_int err = prepare_program_binary (program, slot);
      if (err != CL_SUCCESS)
        return err;

      const pocl_program_device_state *state = &program->device_state[slot];
      const unsigned char *binary = NULL;
      size_t size = 0;
      if (state->status == CL_BUILD_SUCCESS || state->input_is_pocl)
        {
          binary = program->pocl_binaries[slot];
          size = binary ? program->pocl_binary_sizes[slot] : 0;
        }
      else if (state->input_binary)
        {
          binary = state->input_binary;
          size = state->input_size;
        }

      if (sizes)
        sizes[i] = size;
      else if (binary)
        memcpy (destinations[i], binary, size);
    }
  return CL_SUCCESS;
}

/******************************************************************************/

CL_API_ENTRY cl_int CL_API_CALL
POname(clGetProgramInfo)(cl_program program,
                 cl_program_info param_name,
                 size_t param_value_size,
                 void *param_value,
                 size_t *param_value_size_ret) CL_API_SUFFIX__VERSION_1_0
{
  unsigned i;

  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (program)), CL_INVALID_PROGRAM);

  cl_uint device_count;
  const cl_device_id *devices = pocl_program_query_devices (program, &device_count);
  switch (param_name)
  {
  case CL_PROGRAM_REFERENCE_COUNT:
    POCL_RETURN_GETINFO(cl_uint, (cl_uint)program->pocl_refcount);
  case CL_PROGRAM_CONTEXT:
    POCL_RETURN_GETINFO(cl_context, program->context);

  case CL_PROGRAM_SOURCE:
    {
      const char *source = program->source;
      if (source == NULL)
        source = "";

      POCL_RETURN_GETINFO_STR(source);
    }

  case CL_PROGRAM_BINARY_SIZES:
    {
      size_t const value_size
          = sizeof (size_t) * device_count;
      POCL_RETURN_GETINFO_SIZE_CHECK (value_size);
      return param_value ? get_program_binaries (program, param_value, NULL)
                         : CL_SUCCESS;
    }

  case CL_PROGRAM_BINARIES:
    {
      size_t const value_size
          = sizeof (unsigned char *) * device_count;
      POCL_RETURN_GETINFO_SIZE_CHECK (value_size);
      return param_value ? get_program_binaries (program, NULL, param_value)
                         : CL_SUCCESS;
    }

  case CL_PROGRAM_IL:
    {
      POCL_MSG_PRINT_LLVM ("Query CL_PROGRAM_IL for program %" PRId64
                           " size=%zu\n",
                           program->id, program->program_il_size);
      POCL_RETURN_GETINFO_INNER (
          program->program_il_size,
          memcpy (param_value, program->program_il, program->program_il_size));
    }

  case CL_PROGRAM_NUM_DEVICES:
    POCL_RETURN_GETINFO (cl_uint, device_count);

  case CL_PROGRAM_DEVICES:
    {
      size_t const value_size
          = sizeof (cl_device_id) * device_count;
      POCL_RETURN_GETINFO_SIZE (value_size, devices);
    }

  case CL_PROGRAM_NUM_KERNELS:
    {
      POCL_RETURN_ERROR_ON((!pocl_program_has_executable (program)),
                           CL_INVALID_PROGRAM_EXECUTABLE,
                           "This information is only available after a "
                           "successful program executable has been built\n");
      POCL_RETURN_GETINFO(size_t, program->num_kernels);
    }

  case CL_PROGRAM_SCOPE_GLOBAL_CTORS_PRESENT:
    {
      POCL_RETURN_GETINFO(cl_bool, CL_FALSE);
    }

  case CL_PROGRAM_SCOPE_GLOBAL_DTORS_PRESENT:
    {
      POCL_RETURN_GETINFO(cl_bool, CL_FALSE);
    }

  case CL_PROGRAM_KERNEL_NAMES:
    {
      POCL_RETURN_ERROR_ON((!pocl_program_has_executable (program)),
                           CL_INVALID_PROGRAM_EXECUTABLE,
                           "This information is only available after a "
                           "successful program executable has been built\n");

       /* Note: In the specification (2.0) of the other XXXInfo
         functions, param_value_size_ret is described as follows:

         > param_value_size_ret returns the actual size in bytes of data
         > being *queried* by param_value.

         while in GetProgramInfo and APIs defined later in the
         documentation, it is:

         > param_value_size_ret returns the actual size in bytes of data
         > *copied* to param_value.

         it reads as if the spec allows the implementation to stop copying
         the string at an arbitrary point where the limit
         (param_value_size) is reached, but that's not the case. When it
         happens, it should instead raise an error CL_INVALID_VALUE.

         Also note the specification of the param_value_size_ret to param_name
         CL_PROGRAM_SOURCE.  It says "The actual number of characters that
         represents[sic] the program source code including the null terminator
         is returned in param_value_size_ret." By an analogy, it is sane to
         return the size of entire concatenated string, not the size of
         bytes copied (partially).

         Also note the specification of GetPlatformInfo +
         CL_PLATFORM_EXTENSIONS.  it refers to "param_value_size_ret" as
         the actual size in bytes of data being *queried*, and its
         description of param_value_size is the same.

         --- guicho271828
      */
      size_t num_kernels = program->num_kernels;
      size_t size = 0;

      /* optimized for clarity */
      for (i = 0; i < num_kernels; ++i)
        {
          size += strlen (program->kernel_meta[i].name);
          if (i != num_kernels - 1)
            size += 1;          /* a semicolon */
        }
      size += 1;                /* a NULL */
      if (param_value_size_ret)
        *param_value_size_ret = size;
      if (param_value)
        {
          /* only when param_value is non-NULL */
          if (size > param_value_size)
            return CL_INVALID_VALUE;
          for (i = 0; i < num_kernels; ++i)
            {
              if (i == 0)
                strcpy (
                    (char *)param_value,
                    program->kernel_meta[i].name); /* copy including NULL */
              else
                strcat ((char*)param_value, program->kernel_meta[i].name);
              if (i != num_kernels - 1)
                strcat ((char*)param_value, ";");
            }
        }
      return CL_SUCCESS;
    }
  default:
    POCL_RETURN_ERROR (CL_INVALID_VALUE, "Parameter %i not implemented\n",
                       param_name);
  }

}
POsym(clGetProgramInfo)
