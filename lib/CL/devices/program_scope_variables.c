/* program_scope_variables.c - common code that can be reused between device driver
   implementations

   Copyright (c) 2011-2021 pocl developers
                 2024 Pekka Jääskeläinen / Intel Finland Oy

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

#include "pocl_cl.h"
#include "common.h"
#include "common_driver.h"
#include "pocl_cache.h"
#include "pocl_util.h"
#include "pocl_workgroup_func.h"

#ifdef ENABLE_HOST_CPU_DEVICES

typedef struct
{
  cl_program program;
  cl_uint device_index;
  cl_device_id device;
  gvar_init_callback_t execute;
} initializer_request;

typedef struct
{
  pocl_kernel_hash_t bytes;
} initializer_key;

static initializer_key
initializer_hash (const initializer_request request)
{
  initializer_key key;
  SHA1_CTX sha;
  pocl_SHA1_Init (&sha);
  pocl_SHA1_Update (&sha, (const uint8_t *)request.program->build_hash[
                            request.device_index], sizeof (SHA1_digest_t));
  pocl_SHA1_Update (&sha, (const uint8_t *)POCL_GVAR_INIT_KERNEL_NAME,
                    strlen (POCL_GVAR_INIT_KERNEL_NAME));
  pocl_SHA1_Final (&sha, key.bytes);
  return key;
}

static cl_int
run_initializer (const initializer_request request, _cl_command_node command)
{
  /* The compile hook may return an unretained workgroup address. Resolve its
     real entry again under the cache lock and hold the lease through use. */
  void *handle = pocl_check_kernel_dlhandle_cache (&command, CL_TRUE, CL_FALSE);
  if (handle == NULL)
    return CL_INVALID_OPERATION;
  request.execute (request.program, request.device_index, &command);
  pocl_release_dlhandle_cache (handle);
  return CL_SUCCESS;
}

static cl_int
build_initializer (const initializer_request request, void *storage)
{
  initializer_key key = initializer_hash (request);
  pocl_kernel_metadata_t metadata = { 0 };
  metadata.build_hash = &key.bytes;

  struct _cl_kernel kernel = { 0 };
  kernel.meta = &metadata;
  kernel.name = POCL_GVAR_INIT_KERNEL_NAME;
  kernel.context = request.program->context;
  kernel.program = request.program;

  _cl_command_node command = { 0 };
  command.program_device_i = request.device_index;
  command.device = request.device;
  command.type = CL_COMMAND_NDRANGE_KERNEL;
  command.command.run.kernel = &kernel;
  command.command.run.hash = metadata.build_hash;
  command.command.run.pc.work_dim = 3;
  for (unsigned i = 0; i < 3; ++i)
    {
      command.command.run.pc.local_size[i] = 1;
      command.command.run.pc.num_groups[i] = 1;
    }
  command.command.run.pc.global_var_buffer = storage;

  if (request.device->ops->compile_kernel (&command, &kernel, request.device, 0)
      != CL_SUCCESS)
    return CL_INVALID_OPERATION;
  if (request.execute != NULL)
    return run_initializer (request, command);
  return CL_SUCCESS;
}

typedef struct
{
  cl_int status;
  void *storage;
} initializer_result;

static initializer_result
initialize_storage (const initializer_request request)
{
  const size_t size = request.program->global_var_total_size[request.device_index];
  void *storage = pocl_aligned_malloc (MAX_EXTENDED_ALIGNMENT, size);
  if (storage == NULL)
    return (initializer_result){ CL_OUT_OF_HOST_MEMORY, NULL };
  const cl_int status = build_initializer (request, storage);
  if (status == CL_SUCCESS)
    return (initializer_result){ status, storage };

  pocl_aligned_free (storage);
  return (initializer_result){ status, NULL };
}

static cl_int
prepare_program_globals (const initializer_request request)
{
  cl_program program = request.program;
  const cl_uint dev_i = request.device_index;
  if (!request.device->run_program_scope_variables_pass
      || program->global_var_total_size[dev_i] == 0)
    return CL_SUCCESS;

  /* Serializing a program requires its initializer code. It must never
     publish execution storage that has yet to run that initializer. */
  if (request.execute == NULL)
    return build_initializer (request, NULL);

  POCL_LOCK_OBJ (program);
  cl_int status = CL_SUCCESS;
  if (program->gvar_storage[dev_i] == NULL)
    {
      const initializer_result initialized = initialize_storage (request);
      status = initialized.status;
      if (status == CL_SUCCESS)
        program->gvar_storage[dev_i] = initialized.storage;
    }
  POCL_UNLOCK_OBJ (program);
  return status;
}
#endif

int
pocl_driver_build_gvar_init_kernel (cl_program program, cl_uint dev_i,
                                    cl_device_id device,
                                    gvar_init_callback_t callback)
{
#ifdef ENABLE_HOST_CPU_DEVICES
  return prepare_program_globals (
      (initializer_request){ program, dev_i, device, callback });
#else
  return CL_SUCCESS;
#endif
}

/**
* \brief  Callback (for CPU devices only), to be used with
* pocl_driver_build_gvar_init_kernel, to actually run the program-scope
* initialization kernel.
*
* \param [in] Program the cl_program used
* \param [in] dev_i index into program->devices[]
* \param [in] fake_cmd temporary _cl_command_node for the
*/
void
pocl_cpu_gvar_init_callback(cl_program program, cl_uint dev_i,
                            _cl_command_node *fake_cmd)
{
#ifdef ENABLE_HOST_CPU_DEVICES
  uint8_t arguments[1];
  pocl_workgroup_func gvar_init_wg
      = (pocl_workgroup_func)fake_cmd->command.run.wg;
  gvar_init_wg ((uint8_t *)arguments, (uint8_t *)&fake_cmd->command.run.pc,
                0, 0, 0);
#endif
}
