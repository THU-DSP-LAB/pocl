#include "pocl_build_identity.h"
#include "pocl_version.h"
#include "static-probe-init.h"

#include "pocl-cuda-gpidl-features.inc"

#include "pocl-cuda-device-profile.inc"

typedef struct
{
  cl_int status;
  CUcontext handle;
  enum
  {
    CUDA_CONTEXT_REGULAR,
    CUDA_CONTEXT_REJECTED_RELEASED,
    CUDA_CONTEXT_REJECTED_HELD
  } state;
  pocl_cuda_registered_host_atomics registered_host_atomics;
  uint32_t typed_kernel_profile;
} cuda_device_context;

static cuda_device_context
pocl_cuda_check_context_contract (cuda_device_context created)
{
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  const registered_host_atomic_result result
      = pocl_cuda_probe_registered_host_atomics (created.handle);
  const pocl_cuda_typed_profile typed
      = result.status == CL_SUCCESS ? pocl_cuda_query_typed_profile (created.handle)
                                    : (pocl_cuda_typed_profile){ result.status, 0 };
  if (typed.status != CL_SUCCESS)
    {
      const CUresult cleanup = cuCtxDestroy (created.handle);
      if (CUDA_CHECK_ERROR (cleanup, "cuCtxDestroy after registered host atomic probe"))
        return (cuda_device_context){ typed.status, created.handle,
                                      CUDA_CONTEXT_REJECTED_HELD };
      return (cuda_device_context){ typed.status, NULL, CUDA_CONTEXT_REJECTED_RELEASED };
    }
  return (cuda_device_context){ CL_SUCCESS, created.handle, created.state,
                                result.profile, typed.version };
#else
  return created;
#endif
}

static cuda_device_context
pocl_cuda_initialize_context (CUdevice device, cl_int device_status)
{
  if (device_status != CL_SUCCESS)
    return (cuda_device_context){ device_status, NULL, CUDA_CONTEXT_REGULAR };

  CUcontext context = NULL;
#if CUDA_VERSION >= 13000
  const CUresult result = cuCtxCreate (&context, NULL, CU_CTX_MAP_HOST, device);
#else
  const CUresult result = cuCtxCreate (&context, CU_CTX_MAP_HOST, device);
#endif
  if (CUDA_CHECK_ERROR (result, "cuCtxCreate"))
    return (cuda_device_context){ CL_INVALID_DEVICE, NULL, CUDA_CONTEXT_REGULAR };
  return pocl_cuda_check_context_contract (
      (cuda_device_context){ CL_SUCCESS, context, CUDA_CONTEXT_REGULAR });
}

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
static pocl_static_probe_init_result
pocl_cuda_handle_context_rejection (cl_device_id dev, cuda_device_context created)
{
  if (created.state == CUDA_CONTEXT_REJECTED_RELEASED)
    {
      free ((void *)dev->long_name);
      free ((void *)dev->llvm_cpu);
      POCL_MEM_FREE (dev->data);
      dev->long_name = dev->short_name = NULL;
      dev->llvm_cpu = NULL;
      dev->available = NULL;
      return (pocl_static_probe_init_result){ created.status,
                                             POCL_STATIC_PROBE_BACKEND_RELEASED };
    }
  return (pocl_static_probe_init_result){ created.status, POCL_STATIC_PROBE_BACKEND_HELD };
}
#endif

static cl_int
pocl_cuda_setup_epoch (pocl_cuda_device_data_t *data)
{
  CUresult result = cuEventCreate (&data->epoch_event, CU_EVENT_DEFAULT);
  CUDA_CHECK_ERROR (result, "cuEventCreate");

  data->epoch = pocl_gettimemono_ns ();

  result = cuEventRecord (data->epoch_event, 0);
  result = cuEventSynchronize (data->epoch_event);
  return CUDA_CHECK_ERROR (result, "cuEventSynchronize") ? CL_INVALID_DEVICE
                                                         : CL_SUCCESS;
}

static pocl_static_probe_init_result
pocl_cuda_initialize_device (unsigned index, cl_device_id dev)
{
  assert (dev->data == NULL);
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  const cl_int provider_status = pocl_cuda_verify_device_providers ();
  if (provider_status != CL_SUCCESS)
    return (pocl_static_probe_init_result){ provider_status,
                                           POCL_STATIC_PROBE_BACKEND_RELEASED };
#endif
  pocl_cuda_device_defaults (dev);

  pocl_cuda_device_data_t *data = calloc (1, sizeof (*data));
  dev->data = data;

  cl_int status = pocl_cuda_read_hardware_profile (dev, data, index);
  int driver_version = 0;
  if (status == CL_SUCCESS)
    {
      const cuda_driver_profile profile
          = pocl_cuda_read_driver_profile (data->device);
      status = profile.status;
      driver_version = profile.version;
      data->supports_cu_mem_host_register = profile.supports_host_register;
    }
  pocl_cuda_setup_numeric_profile (dev, data);
  if (status == CL_SUCCESS)
    status = pocl_cuda_initialize_target (dev, data, driver_version);
  const cl_int compiler_status = status;
  const cuda_device_context created
      = pocl_cuda_initialize_context (data->device, status);
  data->context = created.handle;
  data->registered_host_atomics = created.registered_host_atomics;
  data->typed_kernel_profile = created.typed_kernel_profile;
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  if (created.state != CUDA_CONTEXT_REGULAR)
    return pocl_cuda_handle_context_rejection (dev, created);
#endif
  status = created.status;
  pocl_cuda_setup_compiler_profile (dev, data, compiler_status);
  if (status == CL_SUCCESS)
    status = pocl_cuda_setup_epoch (data);

  pocl_cuda_setup_language_and_memory (dev, data, status);
#if GPIDL_CUDA_FUNCTIONAL_MODEL
  if (status == CL_SUCCESS)
    status = pocl_cuda_setup_simulator_profile (dev, data, index);
#endif
  return (pocl_static_probe_init_result){
    pocl_cuda_finish_device_profile (dev, data, status),
    POCL_STATIC_PROBE_OWNERSHIP_UNREPORTED
  };
}

cl_int
pocl_cuda_init (unsigned index, cl_device_id dev, const char *parameters)
{
  return pocl_cuda_initialize_device (index, dev).status;
}

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
pocl_static_probe_init_result
pocl_init_static_probe_v1 (unsigned index, cl_device_id dev, const char *parameters)
{
  return pocl_cuda_initialize_device (index, dev);
}
#endif

cl_int
pocl_cuda_init_queue (cl_device_id device, cl_command_queue queue)
{
  pocl_cuda_device_data_t *device_data
      = (pocl_cuda_device_data_t *)device->data;
  const pocl_cuda_queue_config config = {
    device_data->context,
    device_data->use_queue_threads ? NULL : &device_data->inline_progress,
  };
  return pocl_cuda_create_queue (queue, config);
}

enum { CUDA_BUILD_IDENTITY_CAPACITY = 1000 };

typedef struct
{
  char value[CUDA_BUILD_IDENTITY_CAPACITY];
} cuda_build_identity;

static cuda_build_identity
pocl_cuda_format_build_identity (const struct _cl_device_id *device,
                                 const char *atomic_suffix, const char *typed_suffix)
{
  cuda_build_identity identity = { 0 };
  const char *dot_suffix = "";
  const char *clock_suffix = "";
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  /* Separate the source cache and PoCL program binaries by DOT support. */
  const pocl_cuda_device_data_t *data = device->data;
  if (data->kernel_clock)
    clock_suffix = "-kernel-clock";
  if (data->integer_dot_product)
    dot_suffix = device->generic_as_support
      ? "-integer-dot-product-copy-fence-subgroups-ifp-extended-types-arithmetic-generic-extended-copy-subgroup-shuffle-rotate-vote-ballot"
      : "-integer-dot-product-copy-fence-subgroups-ifp-extended-types-arithmetic-extended-copy-subgroup-shuffle-rotate-vote-ballot";
#endif
  snprintf (identity.value, sizeof (identity.value), "CUDA-%s-v%s%s%s%s%s%s%s",
            device->llvm_cpu, CUDA_BINARY_FORMAT_VERSION, dot_suffix, clock_suffix,
            device->pipe_support ? "-pipes" : "",
            device->device_side_printf ? "-buffered-printf" : "", atomic_suffix, typed_suffix);
  return identity;
}

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
#define CUDA_TYPED_MODULE_IDENTITY "+requires=gpidl-typed-module-v4"
#define CUDA_WORK_GROUP_INT64_IDENTITY "+requires=opencl-work-group-int64-v1"

static cl_bool
pocl_cuda_has_registered_binary_profile (const struct _cl_device_id *device)
{
  const pocl_cuda_device_data_t *data = device->data;
  return data != NULL
         && data->registered_host_atomics == CUDA_OPENCL_SVM_ATOMICS_V1
         && (device->svm_caps & CL_DEVICE_SVM_ATOMICS) != 0;
}

pocl_legacy_binary_identity
pocl_cuda_legacy_binary_identity_v1 (const struct _cl_device_id *device)
{
  if (!pocl_cuda_has_registered_binary_profile (device))
    return (pocl_legacy_binary_identity){ CL_FALSE, 0 };
  const cuda_build_identity old = pocl_cuda_format_build_identity (device, "", "");
  return (pocl_legacy_binary_identity){ CL_TRUE,
                                       pocl_hash_build_identity (old.value) };
}
cl_bool
pocl_cuda_legacy_binary_matches_v2 (const struct _cl_device_id *device,
                                   uint64_t identity)
{
  const pocl_legacy_binary_identity old = pocl_cuda_legacy_binary_identity_v1 (device);
  if (old.available && identity == old.identity)
    return CL_TRUE;
  const pocl_cuda_device_data_t *data = device->data;
  if (data == NULL || data->typed_kernel_profile == 0)
    return CL_FALSE;
  const char *atomic_suffix = old.available ? POCL_REGISTERED_SVM_ATOMICS_V1_SUFFIX : "";
  const cuda_build_identity previous
      = pocl_cuda_format_build_identity (device, atomic_suffix, "");
  if (identity == pocl_hash_build_identity (previous.value))
    return CL_TRUE;
  if (!pocl_cuda_has_work_group_int64_atomics (device))
    return CL_FALSE;
  const cuda_build_identity typed
      = pocl_cuda_format_build_identity (device, atomic_suffix, CUDA_TYPED_MODULE_IDENTITY);
  return identity == pocl_hash_build_identity (typed.value);
}
#endif

char *
pocl_cuda_build_hash (cl_device_id device)
{
  const char *atomic_suffix = "";
  const char *typed_suffix = "";
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  if (pocl_cuda_has_registered_binary_profile (device))
    atomic_suffix = POCL_REGISTERED_SVM_ATOMICS_V1_SUFFIX;
  const pocl_cuda_device_data_t *data = device->data;
  if (data != NULL && data->typed_kernel_profile == POCL_TYPED_KERNEL_V2)
    typed_suffix = pocl_cuda_has_work_group_int64_atomics (device)
        ? CUDA_TYPED_MODULE_IDENTITY CUDA_WORK_GROUP_INT64_IDENTITY
        : CUDA_TYPED_MODULE_IDENTITY;
  else if (data != NULL && data->typed_kernel_profile == POCL_TYPED_KERNEL_V1)
    typed_suffix = "+requires=gpidl-typed-atomics-v4";
#endif
  const cuda_build_identity identity
      = pocl_cuda_format_build_identity (device, atomic_suffix, typed_suffix);
  return strdup (identity.value);
}

unsigned int
pocl_cuda_probe (struct pocl_device_ops *ops)
{
  int env_count = pocl_device_get_env_count (ops->device_name);

  int probe_count = 0;
  CUresult ret = cuInit (0);
  if (ret == CUDA_SUCCESS)
    {
      ret = cuDeviceGetCount (&probe_count);
      if (ret != CUDA_SUCCESS)
        probe_count = 0;
    }

  /* If the user requested a specific number of CUDA devices,
   * pretend we only have that many, if we can. If they requested
   * more than there are, abort informing the user of the issue.
   */
  if (env_count >= 0)
    {
      if (env_count > probe_count)
        POCL_ABORT ("[CUDA] %d devices requested, but only %d are available\n",
          env_count, probe_count);
      probe_count = env_count;
    }

  return probe_count;
}

cl_int
pocl_cuda_uninit (unsigned j, cl_device_id device)
{
  pocl_cuda_device_data_t *data = device->data;

  if (*(device->available) == CL_TRUE)
    {
      assert (data->inline_progress.executor == NULL);
      CUDA_CHECK_ABORT (cuCtxSetCurrent (data->context), "cuCtxSetCurrent");
      CUDA_CHECK_ABORT (cuEventDestroy (data->epoch_event), "cuEventDestroy epoch");
      CUDA_CHECK_ABORT (cuCtxDestroy (data->context), "cuCtxDestroy");
    }

  POCL_MEM_FREE (data->optional_extensions);
  POCL_MEM_FREE (data);
  device->data = NULL;

  char *name = (char*)device->long_name;
  POCL_MEM_FREE (name);
  device->long_name = device->short_name = NULL;

#ifdef ENABLE_CUDNN
  CUDNN_CALL (cudnnDestroy (cudnn));
#endif

  return CL_SUCCESS;
}
