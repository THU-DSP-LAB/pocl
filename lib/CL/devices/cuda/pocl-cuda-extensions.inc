/* SPDX-License-Identifier: MIT */

#if GPIDL_CUDA_FUNCTIONAL_MODEL
static cl_int
pocl_cuda_setup_optional_extensions (cl_device_id device,
                                     pocl_cuda_device_data_t *data)
{
  device->binary_semaphores = data->use_queue_threads;
  device->bda_single_device
      = sizeof (void *) == sizeof (cl_mem_device_address_ext)
        && !pocl_get_bool_option ("POCL_CUDA_DISABLE_BUFFER_DEVICE_ADDRESS", 0);
  const char *arch = pocl_get_string_option ("YANG_CUDA_ARCH", "");
  device->cmdbuf_khr_1_0 = data->use_queue_threads && strcmp (arch, "gpidl") == 0;
  device->cmdbuf_capabilities = 0;
  device->cmdbuf_mutable_dispatch_capabilities = 0;
  device->cmdbuf_supported_properties
      = device->on_host_queue_props
        & (CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE);
  device->cmdbuf_required_properties = 0;

  const char *extensions[] = {
    device->extensions,
    device->binary_semaphores ? " " CL_KHR_SEMAPHORE_EXTENSION_NAME : "",
    device->bda_single_device ? " " CL_EXT_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME : "",
    device->cmdbuf_khr_1_0 ? " " CL_KHR_COMMAND_BUFFER_EXTENSION_NAME : "",
  };
  data->optional_extensions = pocl_strcatdup_v (
      sizeof (extensions) / sizeof (extensions[0]), extensions);
  if (data->optional_extensions == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  device->extensions = data->optional_extensions;
  return CL_SUCCESS;
}
#endif
