/* OpenCL runtime library: clGetExtensionFunctionAddressForPlatform()

   Copyright (c) 2017 Michal Babej / Tampere University of Technology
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

#include "pocl_host_witness.h"
#include "pocl_cl.h"
#include "devices/devices.h"
#include "pocl_semaphore.h"
#include "pocl_util.h"

#include <string.h>
#include "pocl_cooperative_matrix.h"

enum matrix_component
{
  MATRIX_FP16 = 0, MATRIX_FP32 = 1, MATRIX_SINT8 = 3, MATRIX_SINT32 = 5,
  MATRIX_UINT8 = 7, MATRIX_UINT32 = 9
};

struct matrix_variant
{
  cl_uint m, n, k, a, b, c, result;
  cl_bool saturating;
};

#define MATRIX_VARIANT(A, C, SAT)                                               \
  { POCL_COOPMAT_SIDE, POCL_COOPMAT_SIDE, POCL_COOPMAT_SIDE, A, A, C, C, SAT }
static const struct matrix_variant matrix_variants[] = {
  MATRIX_VARIANT (MATRIX_FP32, MATRIX_FP32, CL_FALSE),
  MATRIX_VARIANT (MATRIX_FP16, MATRIX_FP32, CL_FALSE),
  MATRIX_VARIANT (MATRIX_SINT8, MATRIX_SINT32, CL_FALSE),
  MATRIX_VARIANT (MATRIX_SINT8, MATRIX_SINT32, CL_TRUE),
  MATRIX_VARIANT (MATRIX_UINT8, MATRIX_UINT32, CL_FALSE),
  MATRIX_VARIANT (MATRIX_UINT8, MATRIX_UINT32, CL_TRUE)
};
#undef MATRIX_VARIANT

enum { MATRIX_VARIANT_COUNT = sizeof (matrix_variants) / sizeof (matrix_variants[0]) };

struct matrix_variant_list
{
  struct matrix_variant variants[MATRIX_VARIANT_COUNT];
  size_t count;
};

static struct matrix_variant_list
get_supported_matrix_variants (cl_device_fp_config half_config)
{
  struct matrix_variant_list result = { 0 };
  for (size_t index = 0; index < MATRIX_VARIANT_COUNT; ++index)
    {
      const struct matrix_variant variant = matrix_variants[index];
      if (variant.a == MATRIX_FP16 && half_config == 0)
        continue;
      result.variants[result.count++] = variant;
    }
  return result;
}

static cl_int CL_API_CALL
get_cooperative_matrix_info (cl_device_id device, cl_uint param_name,
                             size_t input_value_size, const void *input_value,
                             size_t param_value_size, void *param_value,
                             size_t *param_value_size_ret)
{
  if (!IS_CL_OBJECT_VALID (device))
    return CL_INVALID_DEVICE;
  if (!strstr (device->extensions, POCL_COOPMAT_EXTENSION))
    return CL_INVALID_OPERATION;
  switch (param_name)
    {
    case POCL_COOPMAT_DEFAULT_VARIANTS:
      if (input_value_size != 0 || input_value)
        return CL_INVALID_VALUE;
      break;
    case POCL_COOPMAT_SUBGROUP_VARIANTS:
      {
        cl_uint subgroup_size;
        if (input_value_size != sizeof (subgroup_size) || !input_value)
          return CL_INVALID_VALUE;
        memcpy (&subgroup_size, input_value, sizeof (subgroup_size));
        if (subgroup_size != POCL_COOPMAT_SUBGROUP)
          return CL_INVALID_VALUE;
        break;
      }
    default:
      return CL_INVALID_VALUE;
    }
  const struct matrix_variant_list available
      = get_supported_matrix_variants (device->half_fp_config);
  POCL_RETURN_GETINFO_ARRAY (struct matrix_variant, available.count, available.variants);
}


CL_API_ENTRY void * CL_API_CALL
POname (clGetExtensionFunctionAddressForPlatform) (cl_platform_id  platform,
                                                   const char *func_name)
CL_API_SUFFIX__VERSION_1_2
{
  cl_platform_id pocl_platform;
  cl_uint actual_num = 0;
  POname (clGetPlatformIDs) (1, &pocl_platform, &actual_num);
  if (actual_num != 1)
    {
      POCL_MSG_WARN ("Couldn't get the platform ID of PoCL platform\n");
      return NULL;
    }

  assert (pocl_platform);
  if (platform != pocl_platform)
    {
      POCL_MSG_WARN ("Requested Function Address not "
                     "for PoCL platform, ignoring\n");
      return NULL;
    }

  if (strcmp (func_name, "clGetDeviceCooperativeMatrixInfoKHR") == 0)
    return pocl_platform_has_device_extension (platform, POCL_COOPMAT_EXTENSION)
               ? (void *)&get_cooperative_matrix_info : NULL;

  if (strcmp (func_name, "clGetImageRequirementsInfoEXT") == 0)
    return (void *)&POname (clGetImageRequirementsInfoEXT);

#ifdef BUILD_ICD
  if (strcmp (func_name, "clIcdGetPlatformIDsKHR") == 0)
    return (void *)&POname(clIcdGetPlatformIDsKHR);

  if (strcmp (func_name, "clIcdGetFunctionAddressForPlatformKHR") == 0)
    return (void *)&POname (clIcdGetFunctionAddressForPlatformKHR);

  if (strcmp (func_name, "clIcdSetPlatformDispatchDataKHR") == 0)
    return (void *)&POname (clIcdSetPlatformDispatchDataKHR);
#endif

#ifdef BUILD_PROXY
  if (strcmp (func_name, "clGetGLContextInfoKHR") == 0)
    return (void *)&POname (clGetGLContextInfoKHR);
#endif

  if (strcmp (func_name, "clSetContentSizeBufferPoCL") == 0)
    return (void *)&POname (clSetContentSizeBufferPoCL);

  if (strcmp (func_name, "clGetPlatformInfo") == 0)
    return (void *)&POname(clGetPlatformInfo);

  if (strcmp (func_name, "clCreateProgramWithILKHR") == 0)
    return (void *)&POname(clCreateProgramWithIL);

  if (strcmp (func_name, "clGetKernelSubGroupInfoKHR") == 0)
    return (void *)&POname (clGetKernelSubGroupInfo);

  /* cl_khr_command_buffer */
  if (strcmp (func_name, "clCreateCommandBufferKHR") == 0)
    return (void *)&POname (clCreateCommandBufferKHR);

  if (strcmp (func_name, "clRetainCommandBufferKHR") == 0)
    return (void *)&POname (clRetainCommandBufferKHR);

  if (strcmp (func_name, "clReleaseCommandBufferKHR") == 0)
    return (void *)&POname (clReleaseCommandBufferKHR);

  if (strcmp (func_name, "clFinalizeCommandBufferKHR") == 0)
    return (void *)&POname (clFinalizeCommandBufferKHR);

  if (strcmp (func_name, "clEnqueueCommandBufferKHR") == 0)
    return (void *)&POname (clEnqueueCommandBufferKHR);

  if (strcmp (func_name, "clCommandBarrierWithWaitListKHR") == 0)
    return (void *)&POname (clCommandBarrierWithWaitListKHR);

  if (strcmp (func_name, "clCommandCopyBufferKHR") == 0)
    return (void *)&POname (clCommandCopyBufferKHR);

  if (strcmp (func_name, "clCommandCopyBufferRectKHR") == 0)
    return (void *)&POname (clCommandCopyBufferRectKHR);

  if (strcmp (func_name, "clCommandCopyBufferToImageKHR") == 0)
    return (void *)&POname (clCommandCopyBufferToImageKHR);

  if (strcmp (func_name, "clCommandCopyImageKHR") == 0)
    return (void *)&POname (clCommandCopyImageKHR);

  if (strcmp (func_name, "clCommandCopyImageToBufferKHR") == 0)
    return (void *)&POname (clCommandCopyImageToBufferKHR);

  if (strcmp (func_name, "clCommandFillBufferKHR") == 0)
    return (void *)&POname (clCommandFillBufferKHR);

  if (strcmp (func_name, "clCommandFillImageKHR") == 0)
    return (void *)&POname (clCommandFillImageKHR);

  if (strcmp (func_name, "clCommandNDRangeKernelKHR") == 0)
    return (void *)&POname (clCommandNDRangeKernelKHR);

  if (strcmp (func_name, "clGetCommandBufferInfoKHR") == 0)
    return (void *)&POname (clGetCommandBufferInfoKHR);
  /* end of cl_khr_command_buffer */

  /* cl_khr_command_buffer_multi_device */
  if (strcmp (func_name, "clRemapCommandBufferKHR") == 0)
    return pocl_platform_has_device_extension (
        platform, CL_KHR_COMMAND_BUFFER_MULTI_DEVICE_EXTENSION_NAME)
               ? (void *)&POname (clRemapCommandBufferKHR) : NULL;
  /* end of cl_khr_command_buffer_multi_device */

  /* cl_intel_unified_shared_memory */
  if (strcmp (func_name, "clHostMemAllocINTEL") == 0)
    return (void *)&POname (clHostMemAllocINTEL);

  if (strcmp (func_name, "clDeviceMemAllocINTEL") == 0)
    return (void *)&POname (clDeviceMemAllocINTEL);

  if (strcmp (func_name, "clSharedMemAllocINTEL") == 0)
    return (void *)&POname (clSharedMemAllocINTEL);

  if (strcmp (func_name, "clMemFreeINTEL") == 0)
    return (void *)&POname (clMemFreeINTEL);

  if (strcmp (func_name, "clMemBlockingFreeINTEL") == 0)
    return (void *)&POname (clMemBlockingFreeINTEL);

  if (strcmp (func_name, "clGetMemAllocInfoINTEL") == 0)
    return (void *)&POname (clGetMemAllocInfoINTEL);

  if (strcmp (func_name, "clSetKernelArgMemPointerINTEL") == 0)
    return (void *)&POname (clSetKernelArgMemPointerINTEL);

  if (strcmp (func_name, "clEnqueueMemFillINTEL") == 0)
    return (void *)&POname (clEnqueueMemFillINTEL);

  if (strcmp (func_name, "clEnqueueMemcpyINTEL") == 0)
    return (void *)&POname (clEnqueueMemcpyINTEL);

  if (strcmp (func_name, "clEnqueueMigrateMemINTEL") == 0)
    return (void *)&POname (clEnqueueMigrateMemINTEL);

  if (strcmp (func_name, "clEnqueueMemAdviseINTEL") == 0)
    return (void *)&POname (clEnqueueMemAdviseINTEL);
  /* end of cl_intel_unified_shared_memory */

  if (strcmp (func_name, "clCommandSVMMemFillKHR") == 0)
    return (void *)&POname (clCommandSVMMemFillKHR);

  if (strcmp (func_name, "clCommandSVMMemcpyKHR") == 0)
    return (void *)&POname (clCommandSVMMemcpyKHR);

  /* cl_pocl_command_buffer_svm */
  if (strcmp (func_name, "clCommandSVMMemcpyPOCL") == 0)
    return (void *)&POname (clCommandSVMMemcpyPOCL);

  if (strcmp (func_name, "clCommandSVMMemcpyRectPOCL") == 0)
    return (void *)&POname (clCommandSVMMemcpyRectPOCL);

  if (strcmp (func_name, "clCommandSVMMemfillPOCL") == 0)
    return (void *)&POname (clCommandSVMMemfillPOCL);

  if (strcmp (func_name, "clCommandSVMMemfillRectPOCL") == 0)
    return (void *)&POname (clCommandSVMMemfillRectPOCL);

  /* cl_pocl_command_buffer_host_buffer */
  if (strcmp (func_name, "clCommandReadBufferPOCL") == 0)
    return (void *)&POname (clCommandReadBufferPOCL);

  if (strcmp (func_name, "clCommandReadBufferRectPOCL") == 0)
    return (void *)&POname (clCommandReadBufferRectPOCL);

  if (strcmp (func_name, "clCommandReadImagePOCL") == 0)
    return (void *)&POname (clCommandReadImagePOCL);

  if (strcmp (func_name, "clCommandWriteBufferPOCL") == 0)
    return (void *)&POname (clCommandWriteBufferPOCL);

  if (strcmp (func_name, "clCommandWriteBufferRectPOCL") == 0)
    return (void *)&POname (clCommandWriteBufferRectPOCL);

  if (strcmp (func_name, "clCommandWriteImagePOCL") == 0)
    return (void *)&POname (clCommandWriteImagePOCL);

  /* cl_pocl_svm_rect */
  if (strcmp (func_name, "clEnqueueSVMMemcpyRectPOCL") == 0)
    return (void *)&POname (clEnqueueSVMMemcpyRectPOCL);

  if (strcmp (func_name, "clEnqueueSVMMemFillRectPOCL") == 0)
    return (void *)&POname (clEnqueueSVMMemFillRectPOCL);

  /* cl_khr_semaphore */
  if (strcmp (func_name, "clCreateSemaphoreWithPropertiesKHR") == 0)
    return (void *)&POname (clCreateSemaphoreWithPropertiesKHR);
  if (strcmp (func_name, "clEnqueueWaitSemaphoresKHR") == 0)
    return (void *)&POname (clEnqueueWaitSemaphoresKHR);
  if (strcmp (func_name, "clEnqueueSignalSemaphoresKHR") == 0)
    return (void *)&POname (clEnqueueSignalSemaphoresKHR);
  if (strcmp (func_name, "clGetSemaphoreInfoKHR") == 0)
    return (void *)&POname (clGetSemaphoreInfoKHR);
  if (strcmp (func_name, "clRetainSemaphoreKHR") == 0)
    return (void *)&POname (clRetainSemaphoreKHR);
  if (strcmp (func_name, "clReleaseSemaphoreKHR") == 0)
    return (void *)&POname (clReleaseSemaphoreKHR);
  if (strcmp (func_name, "clGetSemaphoreHandleForTypeKHR") == 0)
    return (void *)&POname (clGetSemaphoreHandleForTypeKHR);

  /* cl_ext_buffer_device_address */
  if (strcmp (func_name, "clSetKernelArgDevicePointerEXT") == 0)
    return (void *)&POname (clSetKernelArgDevicePointerEXT);

  /* cl_intel_create_buffer_with_properties */
  /* Some applications want to use clCreateBufferWithPropertiesINTEL even
     with 2.0+ OpenCL targets. */
  if (strcmp (func_name, "clCreateBufferWithPropertiesINTEL") == 0)
    return (void *)&POname (clCreateBufferWithProperties);

  if (strcmp (func_name, "clCreateCommandQueueWithPropertiesKHR") == 0)
    {
      POCL_WITNESS ("resolved=%s", func_name);
      return (void *)&POname (clCreateCommandQueueWithProperties);
    }

  if (strcmp (func_name, "clUpdateMutableCommandsKHR") == 0)
    return pocl_platform_has_device_extension (
        platform, CL_KHR_COMMAND_BUFFER_MUTABLE_DISPATCH_EXTENSION_NAME)
               ? (void *)&POname (clUpdateMutableCommandsKHR) : NULL;

  if (strcmp (func_name, "clGetMutableCommandInfoKHR") == 0)
    return pocl_platform_has_device_extension (
        platform, CL_KHR_COMMAND_BUFFER_MUTABLE_DISPATCH_EXTENSION_NAME)
               ? (void *)&POname (clGetMutableCommandInfoKHR) : NULL;

  if (strcmp (func_name, "clGetKernelSuggestedLocalWorkSizeKHR") == 0)
    return (void *)&POname (clGetKernelSuggestedLocalWorkSizeKHR);

  if (strcmp (func_name, "clCreateProgramWithDefinedBuiltInKernelsEXP") == 0)
    return (void *)&POname (clCreateProgramWithDefinedBuiltInKernelsEXP);

  POCL_MSG_ERR ("unknown platform extension requested: %s\n", func_name);
  return NULL;
}
POsymAlways (clGetExtensionFunctionAddressForPlatform)
