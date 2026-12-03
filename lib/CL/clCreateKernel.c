/* OpenCL runtime library: clCreateKernel()

   Copyright (c) 2011 Universidad Rey Juan Carlos and
                 2012-2019 Pekka Jääskeläinen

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

#include <string.h>
#include <sys/stat.h>
#ifndef _WIN32
#  include <unistd.h>
#else
#  include "vccompat.hpp"
#endif

#include "pocl_cl.h"
#include "pocl_file_util.h"
#include "pocl_cache.h"
#include "pocl_binary.h"
#include "pocl_util.h"
#include "utlist.h"

static cl_int
create_device_kernels (cl_program program, cl_kernel kernel)
{
  cl_uint *created = malloc (program->num_devices * sizeof (*created));
  if (!created)
    return CL_OUT_OF_HOST_MEMORY;
  cl_uint count = 0;
  cl_int status = CL_SUCCESS;

  POCL_LOCK_OBJ (program);
  for (cl_uint slot = 0; slot < program->num_devices; ++slot)
    {
      cl_device_id device = program->devices[slot];
      if (!pocl_program_device_executable (program, slot)
          || !device->ops->create_kernel || !*device->available)
        continue;
      status = device->ops->create_kernel (device, program, kernel, slot);
      if (status != CL_SUCCESS)
        {
          POCL_MSG_ERR ("Device %s failed to create kernel %s (%d)\n",
                        device->short_name, kernel->name, status);
          status = CL_OUT_OF_RESOURCES;
          break;
        }
      created[count++] = slot;
    }
  if (status != CL_SUCCESS)
    while (count)
      {
        cl_uint slot = created[--count];
        cl_device_id device = program->devices[slot];
        if (device->ops->free_kernel)
          device->ops->free_kernel (device, program, kernel, slot);
      }
  POCL_UNLOCK_OBJ (program);
  free (created);
  return status;
}

CL_API_ENTRY cl_kernel CL_API_CALL
POname(clCreateKernel)(cl_program program,
               const char *kernel_name,
               cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_0
{
  cl_kernel kernel = NULL;
  int errcode = CL_SUCCESS;
  size_t i;

  POCL_GOTO_ERROR_COND((kernel_name == NULL), CL_INVALID_VALUE);

  POCL_GOTO_ERROR_COND ((!IS_CL_OBJECT_VALID (program)), CL_INVALID_PROGRAM);


  POCL_GOTO_ERROR_ON((!pocl_program_has_executable (program)),
    CL_INVALID_PROGRAM_EXECUTABLE, "Last BuildProgram() was not successful\n");

  assert (program->num_devices != 0);

  kernel = (cl_kernel) calloc(1, sizeof(struct _cl_kernel));
  POCL_GOTO_ERROR_ON((kernel == NULL), CL_OUT_OF_HOST_MEMORY,
                     "clCreateKernel couldn't allocate memory");

  POCL_INIT_OBJECT (kernel, program);

  for (i = 0; i < program->num_kernels; ++i)
    if (strcmp (program->kernel_meta[i].name, kernel_name) == 0)
      break;

  POCL_GOTO_ERROR_ON ((i >= program->num_kernels), CL_INVALID_KERNEL_NAME,
                      "Can't find a kernel with name %s in this program\n",
                      kernel_name);

  kernel->meta = &program->kernel_meta[i];
  kernel->data = (void **)calloc (program->num_devices, sizeof (void *));
  POCL_GOTO_ERROR_COND (kernel->data == NULL, CL_OUT_OF_HOST_MEMORY);
  kernel->name = kernel->meta->name;
  kernel->context = program->context;
  kernel->program = program;
  kernel->can_access_all_raw_buffers_indirectly = 0;

  kernel->dyn_arguments = (pocl_argument *)calloc (
      (kernel->meta->num_args), sizeof (struct pocl_argument));
  POCL_GOTO_ERROR_COND ((kernel->dyn_arguments == NULL),
                        CL_OUT_OF_HOST_MEMORY);

  if (kernel->meta->total_argument_storage_size)
    {
      kernel->dyn_argument_storage
          = (char *)calloc (1, kernel->meta->total_argument_storage_size);
      kernel->dyn_argument_offsets
          = (void **)malloc (kernel->meta->num_args * sizeof (void *));
      POCL_GOTO_ERROR_COND (
          !kernel->dyn_argument_storage || !kernel->dyn_argument_offsets,
          CL_OUT_OF_HOST_MEMORY);

      size_t offset = 0;
      for (i = 0; i < kernel->meta->num_args; ++i)
        {
          unsigned type_size = kernel->meta->arg_info[i].type_size;
          assert (type_size > 0);
          size_t alignment = pocl_size_ceil2 (type_size);
          if (offset & (alignment - 1))
            offset = (offset | (alignment - 1)) + 1;

          kernel->dyn_argument_offsets[i]
            = kernel->dyn_argument_storage + offset;

          offset += type_size;
        }
      assert (offset == kernel->meta->total_argument_storage_size);
    }

  errcode = create_device_kernels (program, kernel);
  POCL_GOTO_ERROR_ON (errcode != CL_SUCCESS, errcode,
                      "could not create device-specific data for kernel %s\n",
                      kernel->name);

  TP_CREATE_KERNEL (kernel->context->id, kernel->id, kernel->name);

  POCL_LOCK_OBJ (program);
  LL_PREPEND (program->kernels, kernel);
  POCL_RETAIN_OBJECT_UNLOCKED (program);
  POCL_UNLOCK_OBJ (program);

  POCL_ATOMIC_INC (kernel_c);

  errcode = CL_SUCCESS;

  POCL_MSG_PRINT_GENERAL ("Created Kernel %s (%p)\n", kernel->name, kernel);
  POCL_MSG_PRINT_LLVM ("Kernel %s belongs to program %" PRId64 "\n",
                      kernel->name, program->id);
  goto EXIT_NO_ERROR;

ERROR:
  if (kernel)
    {
      POCL_MEM_FREE (kernel->dyn_arguments);
      POCL_MEM_FREE (kernel->data);
      POCL_MEM_FREE (kernel->dyn_argument_storage);
      POCL_MEM_FREE (kernel->dyn_argument_offsets);
      POCL_DESTROY_OBJECT (kernel);
    }
  POCL_MEM_FREE (kernel);
  kernel = NULL;

EXIT_NO_ERROR:
  if(errcode_ret != NULL)
  {
    *errcode_ret = errcode;
  }
  return kernel;
}
POsym(clCreateKernel)
