/* OpenCL runtime library: clGetKernelSubGroupInfo()

   Copyright (c) 2021 Väinö Liukko
                 2022 Pekka Jääskeläinen / Intel Finland Oy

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

CL_API_ENTRY cl_int CL_API_ENTRY POname (clGetKernelSubGroupInfo) (
    cl_kernel kernel, cl_device_id device, cl_kernel_sub_group_info param_name,
    size_t input_value_size, const void *input_value, size_t param_value_size,
    void *param_value, size_t *param_value_size_ret) CL_API_SUFFIX__VERSION_2_1
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (kernel)), CL_INVALID_KERNEL);

  cl_program program = kernel->program;
  /* Check that program is associated with device, or that there is no
   risk of confusion. */
  if (device != NULL)
    {
      POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (device)),
                              CL_INVALID_DEVICE);

      POCL_RETURN_ERROR_ON (
        !pocl_program_has_associated_device (program, device),
        CL_INVALID_DEVICE, "The kernel is not associated with the device\n");
    }
  else
    {
      cl_uint count;
      const cl_device_id *devices = pocl_program_query_devices (program, &count);
      POCL_RETURN_ERROR_ON (count != 1,
                            CL_INVALID_DEVICE,
                            "No device given and program has multiple devices\n");
      device = devices[0];
    }

  POCL_MSG_PRINT_INFO ("clGetKernelSubGroupInfo: %u \n", param_name);
  cl_device_id realdev = pocl_real_dev (device);
  /* Check device for subgroup support */
  const cl_bool core_subgroups
      = (realdev->features != NULL
         && strstr (realdev->features, "__opencl_c_subgroups") != NULL);
  POCL_RETURN_ERROR_ON (
    (!core_subgroups
     && strstr (realdev->extensions, "cl_khr_subgroup") == NULL),
    CL_INVALID_OPERATION, "device does not support subgroups\n");
  POCL_RETURN_ERROR_ON ((realdev->max_num_sub_groups == 0),
                        CL_INVALID_OPERATION,
                        "device does not support any subgroup sizes\n");

  // find device index
  cl_uint dev_i = pocl_program_device_index (program, device);
  POCL_RETURN_ERROR_ON (!pocl_program_device_executable (program, dev_i),
                        CL_INVALID_KERNEL,
                        "the kernel was not built for this device\n");

  if (param_name == CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE
      || param_name == CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE)
    {
      POCL_RETURN_ERROR_ON ((input_value == NULL
                             || input_value_size < sizeof (size_t)
                             || input_value_size > sizeof (size_t) * 3
                             || input_value_size % sizeof (size_t) != 0),
                            CL_INVALID_VALUE, "NDRange not given.");
      if (pocl_kernel_layout (kernel->meta, dev_i)->reqd_sub_group_size)
        {
          size_t offset[3], local[3], groups[3];
          const cl_int status = pocl_kernel_calc_wg_size (
              device, kernel, dev_i, input_value_size / sizeof (size_t),
              NULL, input_value, input_value, offset, local, groups);
          if (status != CL_SUCCESS)
            return status;
        }
    }

  /************************************************************************/

  switch (param_name)
    {
    /************ these are NOT dependent on NDRANGE ***********************/
    case CL_KERNEL_MAX_NUM_SUB_GROUPS:
      if (kernel->meta->max_subgroups && kernel->meta->max_subgroups[dev_i])
        POCL_RETURN_GETINFO (size_t, kernel->meta->max_subgroups[dev_i]);
      else
        POCL_RETURN_GETINFO (size_t, realdev->max_num_sub_groups);

    case CL_KERNEL_COMPILE_NUM_SUB_GROUPS:
      if (kernel->meta->compile_subgroups)
        POCL_RETURN_GETINFO (size_t, kernel->meta->compile_subgroups[dev_i]);
      else
        POCL_RETURN_GETINFO (size_t, 0);

    case CL_KERNEL_COMPILE_SUB_GROUP_SIZE_INTEL:
      /* Returns 0 if the intel_reqd_sub_group_size attribute is not set. */
      POCL_RETURN_GETINFO (
          size_t, pocl_kernel_layout (kernel->meta, dev_i)->reqd_sub_group_size);

    default:
      POCL_RETURN_ERROR_ON ((realdev->ops->get_subgroup_info_ext == NULL),
                            CL_INVALID_VALUE,
                            "clGetKernelSubGroupInfo for param_name value %u "
                            "is not implemented\n",
                            (unsigned)param_name);
      return realdev->ops->get_subgroup_info_ext (
        realdev, kernel, dev_i, param_name, input_value_size, input_value,
        param_value_size, param_value, param_value_size_ret);
    }
}
POsym(clGetKernelSubGroupInfo)
