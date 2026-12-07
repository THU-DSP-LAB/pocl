#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
#include "pocl_cooperative_matrix.h"

enum {
  GPIDL_PIPE_KERNEL_ARGS = 16,
  GPIDL_PIPE_ACTIVE_RESERVATIONS = 16,
  GPIDL_PIPE_PACKET_BYTES = 1024
};

#define GPIDL_SBT_EXTENSIONS CUDA_DEVICE_EXTENSIONS \
  " cl_khr_extended_bit_ops cl_khr_integer_dot_product" \
  " cl_khr_async_work_group_copy_fence cl_khr_extended_async_copies" \
  " cl_khr_3d_image_writes cl_khr_image2d_from_buffer cl_ext_image_raw10_raw12" \
  " cl_ext_image_requirements_info cl_ext_image_from_buffer"
#define GPIDL_OPTIONAL_EXTENSIONS GPIDL_SBT_EXTENSIONS \
  " cl_khr_kernel_clock cl_khr_subgroup_extended_types cl_khr_subgroups" \
  " cl_khr_subgroup_clustered_reduce cl_khr_subgroup_non_uniform_arithmetic" \
  " cl_khr_subgroup_shuffle cl_khr_subgroup_shuffle_relative" \
  " cl_khr_subgroup_rotate cl_khr_subgroup_non_uniform_vote cl_khr_subgroup_ballot"
#define GPIDL_CXX_EXTENSIONS GPIDL_OPTIONAL_EXTENSIONS " cl_ext_cxx_for_opencl"
#define GPIDL_FP16_CXX_EXTENSIONS GPIDL_OPTIONAL_EXTENSIONS " cl_khr_fp16 cl_ext_cxx_for_opencl"
#define GPIDL_SBT_C_FEATURES CUDA_DEVICE_FEATURES_30 " " CUDA_DOT_VECTOR_FEATURE \
  " " CUDA_DOT_PACKED_FEATURE \
  " __opencl_c_images __opencl_c_read_write_images __opencl_c_3d_image_writes"
#define GPIDL_OPTIONAL_C_FEATURES GPIDL_SBT_C_FEATURES " __opencl_c_subgroups " \
  CUDA_CLOCK_DEVICE_FEATURE " " CUDA_CLOCK_GROUP_FEATURE " " CUDA_CLOCK_SUBGROUP_FEATURE
#define GPIDL_GENERIC_C_FEATURES GPIDL_OPTIONAL_C_FEATURES \
  " __opencl_c_program_scope_global_variables __opencl_c_generic_address_space"
#define GPIDL_REGISTERED_SVM_C_FEATURES GPIDL_GENERIC_C_FEATURES \
  " __opencl_c_atomic_order_acq_rel __opencl_c_atomic_order_seq_cst" \
  " __opencl_c_atomic_scope_device __opencl_c_atomic_scope_all_devices"

static const char *
pocl_cuda_opencl_svm_features (const struct _cl_device_id *device)
{
  const bool fp16 = device->half_fp_config != 0;
  if (device->pipe_support)
    return fp16 ? GPIDL_REGISTERED_SVM_C_FEATURES " __opencl_c_fp16 __opencl_c_pipes"
                : GPIDL_REGISTERED_SVM_C_FEATURES " __opencl_c_pipes";
  return fp16 ? GPIDL_REGISTERED_SVM_C_FEATURES " __opencl_c_fp16"
              : GPIDL_REGISTERED_SVM_C_FEATURES;
}

typedef struct
{
  bool fp16;
  bool optional;
  bool generic;
  bool pipes;
} sm89_compiler_features;

static sm89_compiler_features
pocl_cuda_sm89_compiler_features (bool fp16_available)
{
  const bool fp16 = fp16_available
                    && !pocl_get_bool_option ("POCL_CUDA_DISABLE_FP16", 0);
  const bool optional = !pocl_get_bool_option (
      "POCL_CUDA_WAVE1_OPTIONAL_FEATURES_DISABLED", 0);
  const bool generic = optional && sizeof (void *) == 8;
  const bool pipes = generic && !pocl_get_bool_option ("POCL_CUDA_DISABLE_PIPES", 0);
  return (sm89_compiler_features){ fp16, optional, generic, pipes };
}

static bool
pocl_cuda_has_sm89_sbt (const pocl_cuda_device_data_t *data)
{
  int enabled = 0;
  return data->sm == 89 && cuGPIDLDeviceIsSm89Sbt != NULL
         && cuGPIDLDeviceIsSm89Sbt (&enabled, data->device) == CUDA_SUCCESS
         && enabled == 1;
}

static cl_int
pocl_cuda_query_opencl_fp16 (CUdevice device, int *supported)
{
  if (cuGPIDLDeviceGetOpenclFp16Support == NULL)
    return CL_SUCCESS;
  const CUresult result = cuGPIDLDeviceGetOpenclFp16Support (supported, device);
  return CUDA_CHECK_ERROR (result, "cuGPIDLDeviceGetOpenclFp16Support")
             ? CL_DEVICE_NOT_AVAILABLE : CL_SUCCESS;
}

static const char *
pocl_cuda_sm89_extensions (sm89_compiler_features features, bool cooperative_matrix)
{
#if LLVM_MAJOR == 18
  if (features.generic)
    {
      if (cooperative_matrix)
        return features.fp16
                   ? GPIDL_FP16_CXX_EXTENSIONS " cl_khr_cooperative_matrix"
                   : GPIDL_CXX_EXTENSIONS " cl_khr_cooperative_matrix";
      return features.fp16 ? GPIDL_FP16_CXX_EXTENSIONS
                           : GPIDL_CXX_EXTENSIONS;
    }
#else
  (void) cooperative_matrix;
#endif
  if (features.optional)
    return features.fp16 ? GPIDL_OPTIONAL_EXTENSIONS " cl_khr_fp16"
                         : GPIDL_OPTIONAL_EXTENSIONS;
  return features.fp16 ? GPIDL_SBT_EXTENSIONS " cl_khr_fp16" : GPIDL_SBT_EXTENSIONS;
}

static const char *
pocl_cuda_sm89_opencl_c_features (sm89_compiler_features features)
{
  if (features.pipes)
    return features.fp16 ? GPIDL_GENERIC_C_FEATURES " __opencl_c_fp16 __opencl_c_pipes"
                         : GPIDL_GENERIC_C_FEATURES " __opencl_c_pipes";
  if (features.generic)
    return features.fp16 ? GPIDL_GENERIC_C_FEATURES " __opencl_c_fp16"
                         : GPIDL_GENERIC_C_FEATURES;
  if (features.optional)
    return features.fp16 ? GPIDL_OPTIONAL_C_FEATURES " __opencl_c_fp16"
                         : GPIDL_OPTIONAL_C_FEATURES;
  return features.fp16 ? GPIDL_SBT_C_FEATURES " __opencl_c_fp16" : GPIDL_SBT_C_FEATURES;
}

static bool
pocl_cuda_sm89_cooperative_matrix (const struct _cl_device_id *dev,
                                  const pocl_cuda_device_data_t *data)
{
#if defined(ENABLE_SPIRV) && defined(HAVE_LLVM_SPIRV) \
    && !defined(HAVE_LLVM_SPIRV_LIB)
  return dev->spirv_optnone_supported && data->warp_size == POCL_COOPMAT_SUBGROUP;
#else
  (void) dev;
  (void) data;
  return false;
#endif
}

static void
pocl_cuda_setup_sm89_compiler_base (cl_device_id dev,
                                   pocl_cuda_device_data_t *data)
{
  if (dev->address_bits == 64 && dev->endian_little)
    dev->supported_spir_versions = "1.2";

  dev->single_fp_config |= CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT;
  data->integer_dot_product = true;
  pocl_cuda_setup_software_images (dev);
#if defined(ENABLE_SPIRV) && defined(HAVE_LLVM_SPIRV) \
    && !defined(HAVE_LLVM_SPIRV_LIB)
  if (pocl_llvm_has_modern_spirv_translator ())
    {
      dev->supported_spir_v_versions
          = "SPIR-V_1.0 SPIR-V_1.1 SPIR-V_1.2 SPIR-V_1.3 "
            "SPIR-V_1.4 SPIR-V_1.5 SPIR-V_1.6";
      dev->spirv_optnone_supported = CL_TRUE;
    }
#endif
}

static void
pocl_cuda_setup_sm89_optional_features (cl_device_id dev,
                                       pocl_cuda_device_data_t *data,
                                       sm89_compiler_features features)
{
  if (features.optional)
    {
      data->kernel_clock = true;
      dev->kernel_clock_caps = CL_DEVICE_KERNEL_CLOCK_SCOPE_DEVICE_KHR
                               | CL_DEVICE_KERNEL_CLOCK_SCOPE_WORK_GROUP_KHR
                               | CL_DEVICE_KERNEL_CLOCK_SCOPE_SUB_GROUP_KHR;
      /* GPIDL yields to other warps in this CTA at taken loop back edges. */
      dev->sub_group_independent_forward_progress = CL_TRUE;
      dev->max_num_sub_groups
          = (dev->max_work_group_size + data->warp_size - 1) / data->warp_size;
    }
  if (features.generic)
    {
      dev->generic_as_support = CL_TRUE;
      dev->global_var_max_size = GPIDL_CUDA_PROGRAM_GLOBAL_MAX_BYTES;
      dev->kernellib_name = GPIDL_CUDA_GENERIC_KERNEL_LIBRARY;
      dev->kernellib_fallback_name = NULL;
    }
  if (features.pipes)
    {
      dev->pipe_support = CL_TRUE;
      dev->device_aux_functions = cuda_pipe_device_aux_funcs;
      dev->max_pipe_args = GPIDL_PIPE_KERNEL_ARGS;
      dev->max_pipe_active_res = GPIDL_PIPE_ACTIVE_RESERVATIONS;
      dev->max_pipe_packet_size = GPIDL_PIPE_PACKET_BYTES;
    }
}

static cl_int
pocl_cuda_setup_sm89_sbt_features (cl_device_id dev,
                                  pocl_cuda_device_data_t *data)
{
  if (!pocl_cuda_has_sm89_sbt (data))
    return CL_SUCCESS;

  dev->extensions = CUDA_DEVICE_EXTENSIONS " cl_khr_extended_bit_ops";
  if (!dev->compiler_available)
    return CL_SUCCESS;

  int fp16_available = 0;
  const cl_int status = pocl_cuda_query_opencl_fp16 (data->device, &fp16_available);
  if (status != CL_SUCCESS)
    return status;

  pocl_cuda_setup_sm89_compiler_base (dev, data);
  const sm89_compiler_features features
      = pocl_cuda_sm89_compiler_features (fp16_available != 0);
  const bool cooperative_matrix
      = pocl_cuda_sm89_cooperative_matrix (dev, data);
  dev->extensions = pocl_cuda_sm89_extensions (features, cooperative_matrix);
  dev->features = pocl_cuda_sm89_opencl_c_features (features);
  dev->half_fp_config
      = features.fp16 ? (CL_FP_ROUND_TO_NEAREST | CL_FP_INF_NAN) : 0;
  dev->preferred_vector_width_half = features.fp16;
  dev->native_vector_width_half = features.fp16;
  pocl_cuda_setup_sm89_optional_features (dev, data, features);
  // The device library provides a generic implementation.
  dev->dot_product_caps = CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_KHR
                          | CL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED_KHR;
  return CL_SUCCESS;
}
#undef GPIDL_GENERIC_C_FEATURES
#undef GPIDL_REGISTERED_SVM_C_FEATURES
#undef GPIDL_OPTIONAL_C_FEATURES
#undef GPIDL_SBT_C_FEATURES
#undef GPIDL_FP16_CXX_EXTENSIONS
#undef GPIDL_CXX_EXTENSIONS
#undef GPIDL_OPTIONAL_EXTENSIONS
#undef GPIDL_SBT_EXTENSIONS
#endif
