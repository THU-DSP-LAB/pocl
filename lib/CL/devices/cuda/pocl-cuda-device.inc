#include "pocl-cuda-gpidl-profile.h"
#include "pocl_version.h"

#include "pocl-cuda-gpidl-features.inc"

#include "pocl-cuda-device-profile.inc"

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
static void
pocl_cuda_discard_unpublished_device (cl_device_id dev)
{
  char *name = (char *)dev->long_name;
  char *arch = (char *)dev->llvm_cpu;
  POCL_MEM_FREE (name);
  POCL_MEM_FREE (arch);
  POCL_MEM_FREE (dev->builtin_kernel_list);
  POCL_MEM_FREE (dev->data);
  dev->long_name = dev->short_name = NULL;
  dev->llvm_cpu = NULL;
  dev->available = NULL;
}

static cl_int
pocl_cuda_check_context_contract (cl_device_id dev, CUcontext context)
{
  const cl_int status = pocl_cuda_probe_registered_host_atomics (context);
  if (status != CL_SUCCESS)
    {
      const CUresult cleanup = cuCtxDestroy (context);
      CUDA_CHECK_ERROR (cleanup, "cuCtxDestroy after registered host atomic probe");
      pocl_cuda_discard_unpublished_device (dev);
    }
  return status;
}
#endif

static cl_int
pocl_cuda_create_device_context (pocl_cuda_device_data_t *data)
{
#if CUDA_VERSION >= 13000
  const CUresult result
      = cuCtxCreate (&data->context, NULL, CU_CTX_MAP_HOST, data->device);
#else
  const CUresult result
      = cuCtxCreate (&data->context, CU_CTX_MAP_HOST, data->device);
#endif
  return CUDA_CHECK_ERROR (result, "cuCtxCreate") ? CL_INVALID_DEVICE
                                                  : CL_SUCCESS;
}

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

cl_int
pocl_cuda_init (unsigned index, cl_device_id dev, const char *parameters)
{
  assert (dev->data == NULL);
  pocl_cuda_device_defaults (dev);

  pocl_cuda_device_data_t *data = calloc (1, sizeof (*data));
  dev->data = data;

  cl_int status = pocl_cuda_read_hardware_profile (dev, data, index);
  pocl_cuda_setup_compiler_profile (dev, data, status);
  if (status == CL_SUCCESS)
    status = pocl_cuda_create_device_context (data);
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  if (status == CL_SUCCESS)
    {
      const cl_int contract = pocl_cuda_check_context_contract (dev, data->context);
      if (contract != CL_SUCCESS)
        return contract;
    }
#endif
  if (status == CL_SUCCESS)
    status = pocl_cuda_setup_epoch (data);

  pocl_cuda_setup_language_and_memory (dev, data, status);
#if GPIDL_CUDA_FUNCTIONAL_MODEL
  if (status == CL_SUCCESS)
    pocl_cuda_setup_simulator_profile (dev, data, index);
#endif
  return pocl_cuda_finish_device_profile (dev, data, status);
}

cl_int
pocl_cuda_init_queue (cl_device_id device, cl_command_queue queue)
{
  pocl_cuda_device_data_t *device_data
      = (pocl_cuda_device_data_t *)device->data;
  return pocl_cuda_create_queue (queue, device_data->context, device_data->use_queue_threads);
}

char *
pocl_cuda_build_hash (cl_device_id device)
{
  char *res = calloc (1000, sizeof (char));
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
  snprintf (res, 1000, "CUDA-%s-v%s%s%s%s%s", device->llvm_cpu,
            CUDA_BINARY_FORMAT_VERSION, dot_suffix, clock_suffix,
            device->pipe_support ? "-pipes" : "",
            device->device_side_printf ? "-buffered-printf" : "");
  return res;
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
