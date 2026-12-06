#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
#include "pocl-cuda-typed-abi.h"

typedef struct
{
  CUresult status;
  uint32_t version;
} pocl_cuda_typed_reply;

extern pocl_cuda_typed_reply cuGPIDLContextGetBaseIsaTypedKernelProfileV1 (
    CUcontext context) __attribute__ ((weak));

extern CUresult cuGPIDLModuleRegisterTypedKernelV1 (
    CUmodule module, const pocl_typed_kernel_registration *input)
    __attribute__ ((weak));

extern CUresult cuGPIDLModuleRegisterTypedKernelV2 (
    CUmodule module, const pocl_typed_kernel_registration_v2 *input)
    __attribute__ ((weak));

static cl_int
pocl_cuda_typed_provider_failure (const char *message)
{
  POCL_MSG_ERR ("%s\n", message);
  return CL_INVALID_DEVICE;
}

static cl_int
pocl_cuda_verify_typed_provider (void)
{
  const void *profile = (const void *)cuGPIDLContextGetBaseIsaTypedKernelProfileV1;
  const void *install = (const void *)cuGPIDLModuleRegisterTypedKernelV1;
  const void *symbols = (const void *)cuGPIDLModuleRegisterTypedKernelV2;
  if (!profile)
    return CL_SUCCESS;
  Dl_info provider;
  if (!install || !dladdr (profile, &provider))
    return pocl_cuda_typed_provider_failure ("Incomplete CUDA typed GPIDL kernel provider");
  const void *runtime[] = {
    install, symbols ? symbols : install,
    (const void *)cuCtxCreate, (const void *)cuCtxDestroy,
    (const void *)cuModuleLoad, (const void *)cuModuleLoadDataEx,
    (const void *)cuModuleUnload, (const void *)cuLaunchKernel,
  };
  for (size_t i = 0; i < sizeof (runtime) / sizeof (runtime[0]); ++i)
    {
      Dl_info symbol;
      if (!dladdr (runtime[i], &symbol) || symbol.dli_fbase != provider.dli_fbase)
        return pocl_cuda_typed_provider_failure ("CUDA typed program and launch providers differ");
    }
  return CL_SUCCESS;
}

static cl_int
pocl_cuda_verify_device_providers (void)
{
  const cl_int atomic = pocl_cuda_verify_atomic_provider ();
  return atomic == CL_SUCCESS ? pocl_cuda_verify_typed_provider () : atomic;
}

typedef struct
{
  cl_int status;
  uint32_t version;
} pocl_cuda_typed_profile;

static pocl_cuda_typed_profile
pocl_cuda_invalid_typed_abi (uint32_t version)
{
  POCL_MSG_ERR ("Unsupported CUDA typed GPIDL kernel ABI %u\n", version);
  return (pocl_cuda_typed_profile){ CL_INVALID_DEVICE, 0 };
}

static pocl_cuda_typed_profile
pocl_cuda_query_typed_profile (CUcontext context)
{
  if (cuGPIDLContextGetBaseIsaTypedKernelProfileV1 == NULL)
    return (pocl_cuda_typed_profile){ CL_SUCCESS, 0 };
  const pocl_cuda_typed_reply result = cuGPIDLContextGetBaseIsaTypedKernelProfileV1 (context);
  const int failed = CUDA_CHECK_ERROR (result.status, "CUDA typed kernel profile");
  if (failed)
    return (pocl_cuda_typed_profile){ CL_INVALID_DEVICE, 0 };
  if (result.version > POCL_TYPED_KERNEL_V1)
    return pocl_cuda_invalid_typed_abi (result.version);
  const uint32_t version
      = result.version == POCL_TYPED_KERNEL_V1 && cuGPIDLModuleRegisterTypedKernelV2
          ? POCL_TYPED_KERNEL_V2 : result.version;
  return (pocl_cuda_typed_profile){ CL_SUCCESS, version };
}

static int
pocl_cuda_install_typed_kernel (
    void *module, const pocl_typed_kernel_registration_v2 *input)
{
  const CUresult status = input->kernel.version == POCL_TYPED_KERNEL_V2
      ? cuGPIDLModuleRegisterTypedKernelV2 ((CUmodule)module, input)
      : cuGPIDLModuleRegisterTypedKernelV1 ((CUmodule)module, &input->kernel);
  CUDA_CHECK_ERROR (status, "install GPIDL typed kernel");
  return status;
}
#endif
