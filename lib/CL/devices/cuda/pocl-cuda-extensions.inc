/* SPDX-License-Identifier: MIT */

#if GPIDL_CUDA_FUNCTIONAL_MODEL
#include "pocl_mutable_dispatch.h"
#ifdef __linux__
#include <dlfcn.h>
#include "pocl_image_util.h"
#include "pocl-cuda-image-formats.inc"
#include "pocl-cuda-typed-abi.h"
/* Private profile probe exported by the GPIDL shim. */
extern CUresult cuGPIDLDeviceIsSm89Sbt (int *enabled, CUdevice device)
    __attribute__ ((weak));
extern CUresult cuGPIDLDeviceGetOpenclFp16Support (int *supported, CUdevice device)
    __attribute__ ((weak));
extern CUresult cuGPIDLContextGetRegisteredHostAtomicProfile (CUcontext context,
                                                             uint32_t *profile)
    __attribute__ ((weak));

typedef struct
{
  CUresult status;
  uint32_t version;
} cuda_opencl_svm_atomic_reply;

extern cuda_opencl_svm_atomic_reply cuGPIDLContextGetOpenCLSvmAtomicProfile (
    CUcontext context) __attribute__ ((weak));

static cl_int
pocl_cuda_verify_atomic_provider (void)
{
  const void *const legacy = (const void *)cuGPIDLContextGetRegisteredHostAtomicProfile;
  const void *const active = (const void *)cuGPIDLContextGetOpenCLSvmAtomicProfile;
  if (legacy == NULL && active == NULL)
    return CL_SUCCESS;

  Dl_info provider;
  POCL_RETURN_ERROR_ON (
      legacy == NULL || !dladdr (legacy, &provider),
      CL_INVALID_DEVICE, "Cannot identify the CUDA registered atomic provider\n");
  const void *const runtime[] = {
    active != NULL ? active : legacy,
    (const void *)cuCtxCreate, (const void *)cuCtxDestroy,
    (const void *)cuMemAllocManaged, (const void *)cuMemFree,
  };
  for (size_t i = 0; i < sizeof (runtime) / sizeof (runtime[0]); ++i)
    {
      Dl_info symbol;
      POCL_RETURN_ERROR_ON (!dladdr (runtime[i], &symbol)
                                || symbol.dli_fbase != provider.dli_fbase,
                            CL_INVALID_DEVICE,
                            "CUDA context, backing and atomic query providers differ\n");
    }
  return CL_SUCCESS;
}

typedef struct
{
  cl_int status;
  pocl_cuda_registered_host_atomics profile;
} registered_host_atomic_result;

static cl_int
pocl_cuda_validate_legacy_host_atomics (CUcontext context)
{
  if (cuGPIDLContextGetRegisteredHostAtomicProfile == NULL)
    {
      POCL_MSG_PRINT_CUDA ("Registered host atomics: legacy CUDA driver\n");
      return CL_SUCCESS;
    }
  enum { HOST_ATOMICS_NONE = 0, HOST_ATOMICS_V1 = 1 };
  uint32_t profile = HOST_ATOMICS_NONE;
  const CUresult result
      = cuGPIDLContextGetRegisteredHostAtomicProfile (context, &profile);
  if (CUDA_CHECK_ERROR (result, "cuGPIDLContextGetRegisteredHostAtomicProfile"))
    return CL_INVALID_DEVICE;
  POCL_RETURN_ERROR_ON (profile != HOST_ATOMICS_NONE && profile != HOST_ATOMICS_V1,
                        CL_INVALID_DEVICE,
                        "Unknown registered host atomic profile %u\n", profile);
  POCL_MSG_PRINT_CUDA ("Registered host atomic profile: %u\n", profile);
  return CL_SUCCESS;
}

static registered_host_atomic_result
pocl_cuda_probe_registered_host_atomics (CUcontext context)
{
  if (cuGPIDLContextGetOpenCLSvmAtomicProfile == NULL)
    return (registered_host_atomic_result){
      pocl_cuda_validate_legacy_host_atomics (context), CUDA_OPENCL_SVM_ATOMICS_NONE
    };

  const cuda_opencl_svm_atomic_reply reply
      = cuGPIDLContextGetOpenCLSvmAtomicProfile (context);
  const registered_host_atomic_result invalid = {
    CL_INVALID_DEVICE, CUDA_OPENCL_SVM_ATOMICS_NONE
  };
  if (CUDA_CHECK_ERROR (reply.status, "cuGPIDLContextGetOpenCLSvmAtomicProfile"))
    return invalid;
  POCL_RETURN_ERROR_ON (reply.version > CUDA_OPENCL_SVM_ATOMICS_V1, invalid,
                        "Unknown OpenCL SVM atomic profile %u\n", reply.version);
  POCL_MSG_PRINT_CUDA ("OpenCL SVM atomic profile: %u\n", reply.version);
  return (registered_host_atomic_result){ CL_SUCCESS, reply.version };
}

typedef struct
{
  cl_int status;
  cl_device_svm_capabilities capabilities;
} registered_svm_profile;

static cl_device_svm_capabilities
pocl_cuda_registered_svm_capabilities (const struct _cl_device_id *device,
                                       const pocl_cuda_device_data_t *data)
{
  const cl_device_svm_capabilities fine
    = device->svm_caps | CL_DEVICE_SVM_FINE_GRAIN_BUFFER;
  if (data->registered_host_atomics != CUDA_OPENCL_SVM_ATOMICS_V1
      || !device->compiler_available || device->kernellib_name == NULL
      || strcmp (device->kernellib_name, GPIDL_CUDA_GENERIC_KERNEL_LIBRARY))
    return fine;
  return fine | CL_DEVICE_SVM_ATOMICS;
}

static registered_svm_profile
pocl_cuda_registered_svm_profile (const struct _cl_device_id *device,
                                 const pocl_cuda_device_data_t *data,
                                 cl_bool single_root)
{
  const registered_svm_profile coarse = { CL_SUCCESS, device->svm_caps };
  if (!(device->svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) || data->sm != 89
      || cuGPIDLDeviceIsSm89Sbt == NULL)
    return coarse;

  /* One root's PoCL subdevices share its CUDA context and backing. */
  if (!single_root)
    return coarse;

  int sm89_sbt = 0;
  CUresult result = cuGPIDLDeviceIsSm89Sbt (&sm89_sbt, data->device);
  if (CUDA_CHECK_ERROR (result, "cuGPIDLDeviceIsSm89Sbt for registered SVM"))
    return (registered_svm_profile){ CL_INVALID_DEVICE, device->svm_caps };
  if (sm89_sbt != 1)
    return coarse;

  return (registered_svm_profile){
    CL_SUCCESS, pocl_cuda_registered_svm_capabilities (device, data)
  };
}
#endif

typedef struct
{
  const char *name;
  cl_command_queue_properties required;
  cl_command_queue_properties unsupported;
  cl_device_command_buffer_capabilities_khr disabled;
  cl_bool mutable_dispatch;
} command_buffer_profile;

static cl_int
pocl_cuda_set_command_buffer_profile (cl_device_id device)
{
  static const command_buffer_profile profiles[] = {
    { "default", 0, 0, 0, CL_TRUE },
    { "required-profiling", CL_QUEUE_PROFILING_ENABLE, 0, 0, CL_TRUE },
    { "no-OOO-replay", 0, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0, CL_TRUE },
    { "no-command-buffer-printf", 0, 0,
      CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR, CL_TRUE },
    { "no-simultaneous", 0, 0,
      CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR, CL_TRUE },
    { "mutable-disabled", 0, 0, 0, CL_FALSE },
  };
  const char *name = pocl_get_string_option ("POCL_CUDA_COMMAND_BUFFER_PROFILE",
                                             "default");
  for (size_t i = 0; i < sizeof (profiles) / sizeof (profiles[0]); ++i)
    {
      const command_buffer_profile *profile = &profiles[i];
      if (strcmp (profile->name, name) != 0)
        continue;
      device->cmdbuf_required_properties = profile->required;
      device->cmdbuf_supported_properties
          = device->on_host_queue_props & ~profile->unsupported;
      device->cmdbuf_capabilities = CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR;
      if (profile->mutable_dispatch)
        {
          device->cmdbuf_capabilities |= CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR;
          device->cmdbuf_mutable_dispatch_capabilities
              = POCL_MUTABLE_DISPATCH_ALL_FIELDS;
        }
      device->cmdbuf_capabilities &= ~profile->disabled;
      return CL_SUCCESS;
    }
  POCL_RETURN_ERROR (CL_INVALID_VALUE,
                     "Unknown POCL_CUDA_COMMAND_BUFFER_PROFILE '%s'\n", name);
}

static cl_int
pocl_cuda_validate_recorded_kernel (cl_kernel kernel, unsigned device_i)
{
  cl_device_id device = kernel->program->devices[device_i];
  if (device->cmdbuf_capabilities & CL_COMMAND_BUFFER_CAPABILITY_KERNEL_PRINTF_KHR)
    return CL_SUCCESS;

  cl_bool uses_printf = CL_FALSE;
  cl_int status = pocl_llvm_kernel_calls_printf (kernel, device_i, &uses_printf);
  if (status != CL_SUCCESS)
    return status;
  POCL_RETURN_ERROR_ON (uses_printf, CL_INVALID_OPERATION,
                        "printf is disabled for recorded kernels\n");
  return CL_SUCCESS;
}

static bool
pocl_cuda_has_work_group_int64_atomics (const struct _cl_device_id *device)
{
#ifdef __linux__
  const pocl_cuda_device_data_t *data = device->data;
  /* The live queries bind the SBT toolchain and typed ELF consumer.
     This profile exposes device memory atomics without shared host SVM. */
  return data && device->compiler_available && device->svm_caps == 0
         && data->typed_kernel_profile == POCL_TYPED_KERNEL_V2
         && data->registered_host_atomics == CUDA_OPENCL_SVM_ATOMICS_V1
         && device->kernellib_name
         && strcmp (device->kernellib_name, GPIDL_CUDA_GENERIC_KERNEL_LIBRARY) == 0;
#else
  (void) device;
  return false;
#endif
}

static char *
pocl_cuda_join_optional_extensions (const struct _cl_device_id *device)
{
  const char *extensions[] = {
    device->extensions,
    device->supported_spir_versions ? " cl_khr_spir" : "",
    device->binary_semaphores ? " " CL_KHR_SEMAPHORE_EXTENSION_NAME : "",
    device->opaque_fd_semaphores
        ? " " CL_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME
          " " CL_KHR_EXTERNAL_SEMAPHORE_OPAQUE_FD_EXTENSION_NAME
        : "",
    device->bda_single_device ? " " CL_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME : "",
    device->cmdbuf_khr_1_0 ? " " CL_KHR_COMMAND_BUFFER_EXTENSION_NAME : "",
    device->cmdbuf_mutable_dispatch_capabilities
        ? " " CL_KHR_COMMAND_BUFFER_MUTABLE_DISPATCH_EXTENSION_NAME : "",
    pocl_cuda_has_work_group_int64_atomics (device)
        ? " cl_khr_int64_base_atomics cl_khr_int64_extended_atomics" : "",
  };
  return pocl_strcatdup_v (
      sizeof (extensions) / sizeof (extensions[0]), extensions);
}

typedef struct
{
  char *strings;
  const char *compiler_features;
  const cl_name_version *versioned_features;
  size_t versioned_feature_count;
  const cl_name_version *replaced_features;
} cuda_capability_metadata;

static cuda_capability_metadata
pocl_cuda_device_capability_metadata (const struct _cl_device_id *device)
{
  char *extensions = pocl_cuda_join_optional_extensions (device);
  const cuda_capability_metadata base = {
    extensions, device->features, device->opencl_features_with_version,
    device->num_opencl_features_with_version, NULL
  };
#ifdef __linux__
  if (extensions && pocl_cuda_has_software_images (device))
    {
      const cuda_image_language_metadata image
          = pocl_cuda_image_language_features (device, extensions);
      free (extensions);
      return (cuda_capability_metadata){
        image.strings, image.compiler_features, image.versioned_features,
        base.versioned_feature_count + 1, base.versioned_features
      };
    }
#endif
  return base;
}

static cl_int
pocl_cuda_setup_optional_extensions (cl_device_id device,
                                     pocl_cuda_device_data_t *data)
{
  device->binary_semaphores = data->use_queue_threads;
  device->bda_single_device
      = sizeof (void *) == sizeof (cl_mem_device_address_ext)
        && !pocl_get_bool_option ("POCL_CUDA_DISABLE_BUFFER_DEVICE_ADDRESS", 0);
  const char *arch = pocl_get_string_option ("YANG_CUDA_ARCH", "");
  device->bda_isolated_devices = device->bda_single_device;
  if (data->device == 1
      && pocl_get_bool_option ("YANG_GPIDL_SECOND_DEVICE_DISABLE_SEMAPHORE", 0))
    device->binary_semaphores = CL_FALSE;
#ifdef __linux__
  device->opaque_fd_semaphores = device->binary_semaphores && strcmp (arch, "gpidl") == 0;
#endif
  device->cmdbuf_khr_1_0 = data->use_queue_threads && strcmp (arch, "gpidl") == 0;
  device->cmdbuf_mutable_dispatch_capabilities = 0;
  if (device->cmdbuf_khr_1_0)
    {
      cl_int status = pocl_cuda_set_command_buffer_profile (device);
      if (status != CL_SUCCESS)
        return status;
    }

  const cuda_capability_metadata metadata
      = pocl_cuda_device_capability_metadata (device);
  if (metadata.strings == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  data->optional_extensions = metadata.strings;
  device->extensions = data->optional_extensions;
  device->features = metadata.compiler_features;
  device->opencl_features_with_version = metadata.versioned_features;
  device->num_opencl_features_with_version = metadata.versioned_feature_count;
  free ((void *) metadata.replaced_features);
  return CL_SUCCESS;
}
#else
#include "pocl-cuda-pci.h"

static void
pocl_cuda_setup_pci_bus_info (cl_device_id device, CUdevice cuda_device)
{
  char bdf[32] = { 0 };
  CUresult result = cuDeviceGetPCIBusId (bdf, sizeof (bdf), cuda_device);
  if (CUDA_CHECK_ERROR (result, "cuDeviceGetPCIBusId"))
    return;

  pocl_cuda_pci_address address = { 0 };
  if (memchr (bdf, '\0', sizeof (bdf)))
    address = pocl_cuda_parse_pci_address (bdf);
  if (!address.valid)
    {
      POCL_MSG_ERR ("[CUDA] Invalid PCI address returned for device %d\n",
                    cuda_device);
      return;
    }

  device->pci_bus_info = address.info;
  device->has_pci_bus_info = CL_TRUE;
  device->extensions = CUDA_DEVICE_EXTENSIONS
      " " CL_KHR_PCI_BUS_INFO_EXTENSION_NAME;
}
#endif
