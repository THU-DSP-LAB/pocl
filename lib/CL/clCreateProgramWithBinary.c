/* OpenCL runtime library: clCreateProgramWithBinary()

   Copyright (c) 2012 Pekka Jääskeläinen / Tampere University of Technology
   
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

#include "pocl_binary.h"
#include "pocl_cache.h"
#include "pocl_cl.h"
#include "pocl_file_util.h"
#include "pocl_llvm.h"
#include "pocl_shared.h"
#include "pocl_util.h"
#include <string.h>

static int
validate_devices (cl_context context, cl_uint count,
                  const cl_device_id *devices)
{
  for (cl_uint i = 0; i < count; ++i)
    {
      cl_device_id device = devices[i];
      if (!IS_CL_OBJECT_VALID (device))
        return CL_INVALID_DEVICE;
      cl_uint j = 0;
      while (j < context->num_create_devices
             && context->create_devices[j] != device)
        ++j;
      if (j == context->num_create_devices)
        {
          j = 0;
          while (j < context->num_devices && context->devices[j] != device)
            ++j;
          if (j == context->num_devices)
            return CL_INVALID_DEVICE;
        }
      for (j = 0; j < i; ++j)
        if (devices[j] == device)
          return CL_INVALID_DEVICE;
      if (!*device->available)
        return CL_DEVICE_NOT_AVAILABLE;
    }
  return CL_SUCCESS;
}

typedef struct
{
  const unsigned char *bytes;
  size_t length;
} binary_input;

static cl_int
set_binary_input (cl_program program, cl_uint i, binary_input input)
{
  cl_device_id device = program->devices[i];
  pocl_program_device_state *state = &program->device_state[i];
  if (pocl_binary_check_binary (device, input.bytes, input.length))
    {
      program->pocl_binaries[i] = malloc (input.length);
      if (!program->pocl_binaries[i])
        return CL_OUT_OF_HOST_MEMORY;
      memcpy (program->pocl_binaries[i], input.bytes, input.length);
      program->pocl_binary_sizes[i] = input.length;
      state->input_is_pocl = CL_TRUE;
      cl_int err = pocl_binary_set_program_buildhash (program, i);
      if (err != CL_SUCCESS)
        return err;

      char path[POCL_MAX_PATHNAME_LENGTH];
      if (pocl_cache_create_program_cachedir (program, i, NULL, 0, path))
        return CL_OUT_OF_RESOURCES;
      err = pocl_binary_deserialize (program, i);
      if (err != CL_SUCCESS)
        return err;
      if (!program->binaries[i] && pocl_exists (path))
        {
          uint64_t size = 0;
          if (pocl_read_file (path, (char **)&program->binaries[i], &size))
            return CL_OUT_OF_RESOURCES;
          program->binary_sizes[i] = size;
        }
      return CL_SUCCESS;
    }

  if (!device->ops->supports_binary
      || !device->ops->supports_binary (device, input.length,
                                        (const char *)input.bytes))
    return CL_INVALID_BINARY;

  state->input_binary = malloc (input.length);
  if (!state->input_binary)
    return CL_OUT_OF_HOST_MEMORY;
  memcpy (state->input_binary, input.bytes, input.length);
  state->input_size = input.length;
#ifdef ENABLE_LLVM
  if (device->supported_spir_versions
      && pocl_bitcode_is_legacy_spir64 ((const char *)input.bytes, input.length))
    state->input_type = CL_PROGRAM_BINARY_TYPE_INTERMEDIATE;
#endif
  return CL_SUCCESS;
}

/* Used by binary, IL, builtin and link program creation. */
cl_program
create_program_skeleton (cl_context context, cl_uint num_devices,
                         const cl_device_id *device_list,
                         const size_t *lengths, const unsigned char **binaries,
                         cl_int *binary_status, cl_int *errcode_ret,
                         int allow_empty_binaries)
{
  cl_program program = NULL;
  cl_device_id *associated = NULL;
  unsigned i;
  int errcode = CL_SUCCESS;

  POCL_GOTO_ERROR_COND ((!IS_CL_OBJECT_VALID (context)), CL_INVALID_CONTEXT);
  POCL_GOTO_ERROR_COND (!device_list || num_devices == 0, CL_INVALID_VALUE);
  POCL_GOTO_ERROR_COND (!allow_empty_binaries && (!lengths || !binaries),
                        CL_INVALID_VALUE);

  errcode = validate_devices (context, num_devices, device_list);
  if (errcode != CL_SUCCESS)
    goto ERROR;
  if (binaries)
    for (i = 0; i < num_devices; ++i)
      POCL_GOTO_ERROR_COND (!binaries[i] || lengths[i] == 0, CL_INVALID_VALUE);

  associated = calloc (num_devices, sizeof (*associated));
  POCL_GOTO_ERROR_COND (!associated, CL_OUT_OF_HOST_MEMORY);
  memcpy (associated, device_list, num_devices * sizeof (*associated));

  if ((program = (cl_program) calloc (1, sizeof (struct _cl_program))) == NULL)
    {
      errcode = CL_OUT_OF_HOST_MEMORY;
      goto ERROR;
    }

  POCL_INIT_OBJECT (program, context);
  program->context = context;
  program->associated_num_devices = program->num_devices = num_devices;
  program->associated_devices = program->devices = associated;
  program->has_binary_inputs = binaries != NULL;

  if ((program->binary_sizes = (size_t *)calloc (num_devices, sizeof (size_t)))
          == NULL
      || (program->binaries
          = (unsigned char **)calloc (num_devices, sizeof (unsigned char *)))
             == NULL
      || (program->device_state
          = calloc (num_devices, sizeof (*program->device_state))) == NULL
      || (program->pocl_binaries
          = (unsigned char **)calloc (num_devices, sizeof (unsigned char *)))
             == NULL
      || (program->pocl_binary_sizes
          = (size_t *)calloc (num_devices, sizeof (size_t)))
             == NULL
      || (program->build_log = (char **)calloc (num_devices, sizeof (char *)))
             == NULL
      || ((program->data = (void **)calloc (num_devices, sizeof (void *)))
          == NULL)
      || ((program->global_var_total_size
           = (size_t *)calloc (num_devices, sizeof (size_t)))
          == NULL)
      || ((program->llvm_irs
           = (void *)calloc (num_devices, sizeof (void *)))
          == NULL)
      || ((program->gvar_storage
           = (void *)calloc (num_devices, sizeof (void *)))
          == NULL)
      || ((program->build_hash
           = (SHA1_digest_t *)calloc (num_devices, sizeof (SHA1_digest_t)))
          == NULL))
    {
      errcode = CL_OUT_OF_HOST_MEMORY;
      goto ERROR;
    }

  TP_CREATE_PROGRAM (context->id, program->id);

  for (i = 0; i < num_devices; ++i)
    program->device_state[i].status = CL_BUILD_NONE;
  if (binaries)
    {
      cl_int result = CL_SUCCESS;
      for (i = 0; i < num_devices; ++i)
        {
          binary_input input = { binaries[i], lengths[i] };
          errcode = set_binary_input (program, i, input);
          if (binary_status && (errcode == CL_SUCCESS || errcode == CL_INVALID_BINARY))
            binary_status[i] = errcode;
          if (errcode != CL_SUCCESS && errcode != CL_INVALID_BINARY)
            goto ERROR;
          if (errcode == CL_INVALID_BINARY)
            result = errcode;
        }
      if (result != CL_SUCCESS)
        {
          errcode = result;
          goto ERROR;
        }
    }

  POname(clRetainContext)(context);

  POCL_ATOMIC_INC (program_c);

  if (errcode_ret != NULL)
    *errcode_ret = CL_SUCCESS;
  return program;

ERROR:
  if (program)
    {
      if (program->binaries)
        for (i = 0; i < num_devices; ++i)
          POCL_MEM_FREE (program->binaries[i]);
      POCL_MEM_FREE (program->binaries);
      POCL_MEM_FREE (program->binary_sizes);
      pocl_free_program_device_states (program);
      if (program->build_hash)
        pocl_cache_cleanup_cachedir (program);
      if (program->pocl_binaries)
        for (i = 0; i < num_devices; ++i)
          POCL_MEM_FREE (program->pocl_binaries[i]);
      POCL_MEM_FREE (program->pocl_binaries);
      POCL_MEM_FREE (program->pocl_binary_sizes);
      POCL_MEM_FREE (program->data);
      POCL_MEM_FREE (program->global_var_total_size);
      POCL_MEM_FREE (program->llvm_irs);
      POCL_MEM_FREE (program->gvar_storage);
      POCL_MEM_FREE (program->build_log);
      POCL_MEM_FREE (program->build_hash);
      POCL_DESTROY_OBJECT (program);
      POCL_MEM_FREE (program);
    }
  POCL_MEM_FREE (associated);
  if (errcode_ret != NULL)
    *errcode_ret = errcode;
  return NULL;
}

CL_API_ENTRY cl_program CL_API_CALL POname (clCreateProgramWithBinary) (
    cl_context context, cl_uint num_devices, const cl_device_id *device_list,
    const size_t *lengths, const unsigned char **binaries,
    cl_int *binary_status, cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_0
{
  return create_program_skeleton (context, num_devices, device_list, lengths,
                                  binaries, binary_status, errcode_ret, 0);
}
POsym(clCreateProgramWithBinary)
