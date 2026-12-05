/* basic_extensions.c - a minimalistic single core pocl device driver layer implementation

   Copyright (c) 2011-2013 Universidad Rey Juan Carlos and
                 2011-2021 Pekka Jääskeläinen
                 2023-2024 Pekka Jääskeläinen / Intel Finland Oy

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

#include "basic.h"
#include "common.h"
#include "common_driver.h"
#include "common_utils.h"
#include "pocl_builtin_kernels.h"
#include "pocl_util.h"
#include "topology/pocl_topology.h"
#include "utlist.h"

#ifdef ENABLE_LLVM
#include "pocl_llvm.h"
#endif

typedef struct _pocl_basic_usm_allocation_t
{
  void *ptr;
  size_t size;
  cl_mem_alloc_flags_intel flags;
  unsigned alloc_type;

  struct _pocl_basic_usm_allocation_t *next, *prev;
} pocl_basic_usm_allocation_t;

cl_int
pocl_basic_get_device_info_ext (cl_device_id device, cl_device_info param_name,
                            size_t param_value_size, void *param_value,
                            size_t *param_value_size_ret)
{
  switch (param_name)
    {
    case CL_DEVICE_SUB_GROUP_SIZES_INTEL:
      {
        /* We can basically support fixing any WG size with the CPU devices,
           but let's report something semi-sensible here for vectorization aid.
         */
        size_t sizes[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };
        POCL_RETURN_GETINFO_ARRAY (size_t, sizeof (sizes) / sizeof (size_t),
                                   sizes);
      }
    default:
      POCL_MSG_ERR ("Unknown param_name for get_device_info_ext: %u\n",
                    param_name);
      return CL_INVALID_VALUE;
    }
}

cl_int
pocl_basic_get_subgroup_info_ext (cl_device_id device,
                                  cl_kernel kernel,
                                  unsigned program_device_i,
                                  cl_kernel_sub_group_info param_name,
                                  size_t input_value_size,
                                  const void *input_value,
                                  size_t param_value_size,
                                  void *param_value,
                                  size_t *param_value_size_ret)
{
  /* The SG size is the size required with the intel_reqd_sub_group_size
     kernel attribute, otherwise WG_x. This must be kept in sync with the
     device-side implementation in lib/kernel/subgroups.cl. */
  size_t sg_size
      = pocl_kernel_layout (kernel->meta, program_device_i)->reqd_sub_group_size;
  if (sg_size == 0 && input_value != NULL && input_value_size >= sizeof (size_t))
    sg_size = ((size_t *)input_value)[0];

  switch (param_name)
    {
    case CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE:
      {
        POCL_RETURN_GETINFO (size_t, sg_size);
      }
    case CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE:
      {
        size_t wg_size = ((size_t *)input_value)[0]
                         * (input_value_size > sizeof (size_t)
                              ? ((size_t *)input_value)[1]
                              : 1)
                         * (input_value_size > sizeof (size_t) * 2
                              ? ((size_t *)input_value)[2]
                              : 1);
        /* Round up to account for a possibly smaller last SG. */
        size_t sg_count = sg_size ? (wg_size + sg_size - 1) / sg_size : 0;
        POCL_RETURN_GETINFO (size_t,
                             min (device->max_num_sub_groups, sg_count));
      }
    case CL_KERNEL_LOCAL_SIZE_FOR_SUB_GROUP_COUNT:
      {
        POCL_RETURN_ERROR_ON ((input_value == NULL), CL_INVALID_VALUE,
                              "SG size wish not given.");
        size_t n_wish = *(size_t *)input_value;
        /* For now assume SG == WG_x and the simplest way of looping only at
           y dimension. Use magic number 32 as the preferred SG size for now.
         */
        size_t nd[3];
        if (n_wish > device->max_num_sub_groups
            || (n_wish > 1 && param_value_size / sizeof (size_t) == 1))
          {
            nd[0] = nd[1] = nd[2] = 0;
            POCL_RETURN_GETINFO_ARRAY (size_t,
                                       param_value_size / sizeof (size_t), nd);
          }
        else
          {
            nd[0] = device->max_work_group_size / n_wish;
            nd[1] = n_wish;
            nd[2] = 1;
            POCL_RETURN_GETINFO_ARRAY (size_t,
                                       param_value_size / sizeof (size_t), nd);
          }
      }
    default:
      POCL_RETURN_ERROR (CL_INVALID_VALUE, "Unknown param_name: %u\n",
                         param_name);
    }
}

cl_int
pocl_basic_set_kernel_exec_info_ext (cl_device_id dev,
                                     unsigned program_device_i,
                                     cl_kernel kernel, cl_uint param_name,
                                     size_t param_value_size,
                                     const void *param_value)
{

  switch (param_name)
    {
    case CL_KERNEL_EXEC_INFO_SVM_PTRS:
    case CL_KERNEL_EXEC_INFO_USM_PTRS_INTEL:
      {
        return CL_SUCCESS;
      }
    case CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM:
    case CL_KERNEL_EXEC_INFO_DEVICE_PTRS_EXT:
    case CL_KERNEL_EXEC_INFO_INDIRECT_HOST_ACCESS_INTEL:
    case CL_KERNEL_EXEC_INFO_INDIRECT_DEVICE_ACCESS_INTEL:
    case CL_KERNEL_EXEC_INFO_INDIRECT_SHARED_ACCESS_INTEL:
      return CL_SUCCESS;
    default:
      return CL_INVALID_VALUE;
    }
}

/**
 * Find the index in cl_program p's builtin_kernel_names of cl_kernel k.
 *
 * \return -1 if k is not a DBK of p and otherwise a valid index.
 */
static int
get_dbk_index (cl_program p, cl_kernel k)
{

  size_t dbk_index = SIZE_MAX;
  for (size_t i = 0; i < p->num_builtin_kernels; ++i)
    {
      if (strcmp (p->builtin_kernel_names[i], k->name) == 0)
        {
          dbk_index = i;
          return dbk_index;
        }
    }
  return dbk_index;
}

int
pocl_basic_create_kernel (cl_device_id device,
                          cl_program p,
                          cl_kernel k,
                          unsigned device_i)
{
  /* no dbks, nothing to do */
  if (p->num_builtin_kernels < 1)
    return CL_SUCCESS;

  int dbk_index = get_dbk_index (p, k);

  if (dbk_index < 0)
    return CL_INVALID_KERNEL_NAME;

  int status = CL_SUCCESS;
  cl_dbk_id_exp dbk_id = p->builtin_kernel_ids[dbk_index];
  switch (dbk_id)
    {
#ifdef HAVE_LIBXSMM
    case CL_DBK_GEMM_EXP:
    case CL_DBK_MATMUL_EXP:
      return status;
#endif
#ifdef HAVE_LIBJPEG_TURBO
    case CL_DBK_JPEG_ENCODE_EXP:
      {
        k->data[device_i] = pocl_cpu_init_dbk_khr_jpeg_encode (
          p->builtin_kernel_attributes[dbk_index], &status);
        return status;
      }
    case CL_DBK_JPEG_DECODE_EXP:
      {
        k->data[device_i] = pocl_cpu_init_dbk_khr_jpeg_decode (
          p->builtin_kernel_attributes[dbk_index], &status);
        return status;
      }
#endif
#ifdef HAVE_ONNXRT
    case CL_DBK_ONNX_INFERENCE_EXP:
      {
        status = pocl_create_ort_instance (
            p->builtin_kernel_attributes[dbk_index],
            (onnxrt_instance_t **)&k->data[device_i]);
        return status;
      }
#endif
    case CL_DBK_IMG_COLOR_CONVERT_EXP:
      return CL_SUCCESS;
#ifdef HAVE_OPENCV
    case CL_DBK_NMS_BOX_EXP:
      return CL_SUCCESS;
#endif
    default:
      POCL_RETURN_ERROR (CL_DBK_INVALID_ID_EXP,
                         "pocl_basic_create_kernel called with "
                         "unknown/unimplemented "
                         "DBK kernel.\n");
    }
  assert (!"UNREACHABLE!");
  return CL_DBK_INVALID_ID_EXP;
}

int
pocl_basic_free_kernel (cl_device_id device,
                        cl_program p,
                        cl_kernel k,
                        unsigned device_i)
{
  /* no dbks, nothing to do */
  if (p->num_builtin_kernels < 1)
    return CL_SUCCESS;

  int dbk_index = get_dbk_index (p, k);

  if (dbk_index < 0)
    return CL_INVALID_KERNEL_NAME;

  int status = CL_SUCCESS;
  cl_dbk_id_exp dbk_id = p->builtin_kernel_ids[dbk_index];
  switch (dbk_id)
    {
#ifdef HAVE_LIBXSMM
    case CL_DBK_GEMM_EXP:
    case CL_DBK_MATMUL_EXP:
      return status;
#endif
#ifdef HAVE_LIBJPEG_TURBO
    case CL_DBK_JPEG_ENCODE_EXP:
      {
        status = pocl_cpu_destroy_dbk_khr_jpeg_encode (&(k->data[device_i]));
        return status;
      }
    case CL_DBK_JPEG_DECODE_EXP:
      {
        status = pocl_cpu_destroy_dbk_khr_jpeg_decode (&(k->data[device_i]));
        return status;
      }
#endif
#ifdef HAVE_ONNXRT
    case CL_DBK_ONNX_INFERENCE_EXP:
      {
        status = pocl_destroy_ort_instance (
            (onnxrt_instance_t **)&(k->data[device_i]));
        return status;
      }
#endif
    case CL_DBK_IMG_COLOR_CONVERT_EXP:
      return CL_SUCCESS;
#ifdef HAVE_OPENCV
    case CL_DBK_NMS_BOX_EXP:
      return CL_SUCCESS;
#endif
    default:
      POCL_RETURN_ERROR (CL_DBK_INVALID_ID_EXP,
                         "pocl_basic_free_kernel called with "
                         "unknown/unimplemented DBK kernel.\n");
    }
  assert (!"UNREACHABLE");
  return CL_DBK_INVALID_ID_EXP;
}
