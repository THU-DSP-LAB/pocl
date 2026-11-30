/* Image descriptors are enqueued with the kernel and owned by its event. */
static size_t
pocl_cuda_prepare_samplers (const _cl_command_run *run,
                            pocl_cuda_launch_arguments *frame)
{
  const pocl_kernel_metadata_t *meta = run->kernel->meta;
  size_t image_count = 0;
  for (size_t i = 0; i < meta->num_args; ++i)
    {
      if (meta->arg_info[i].type == POCL_ARG_TYPE_IMAGE)
        ++image_count;
      else if (meta->arg_info[i].type == POCL_ARG_TYPE_SAMPLER)
        pocl_fill_dev_sampler_t (frame->sampler_values + i, run->arguments + i);
    }
  return image_count;
}

static void
pocl_cuda_pack_descriptors (const pocl_cuda_launch_inputs *input,
                             pocl_cuda_launch_arguments *frame,
                             const pocl_cuda_event_data_t *event_data)
{
  const _cl_command_run *run = &input->command->command.run;
  const pocl_kernel_metadata_t *meta = run->kernel->meta;
  dev_image_t *descriptors = event_data->image_descriptor_upload;
  size_t slot = 0;
  for (size_t i = 0; i < meta->num_args; ++i)
    {
      if (meta->arg_info[i].type != POCL_ARG_TYPE_IMAGE)
        continue;
      pocl_fill_dev_image_t (descriptors + slot, run->arguments + i,
                            input->device);
      frame->image_pointers[i] = event_data->image_descriptors
                                 + slot * sizeof (dev_image_t);
      ++slot;
    }
}

static cl_int
pocl_cuda_prepare_images (const pocl_cuda_launch_inputs *input,
                          pocl_cuda_launch_arguments *frame)
{
  const size_t images
      = pocl_cuda_prepare_samplers (&input->command->command.run, frame);
  if (!images)
    return CL_SUCCESS;

  pocl_cuda_event_data_t *event_data = input->event->data;
  const size_t bytes = images * sizeof (dev_image_t);
  CUresult result = cuMemAllocHost (&event_data->image_descriptor_upload, bytes);
  if (CUDA_CHECK_ERROR (result, "allocate image descriptor staging"))
    return CL_OUT_OF_HOST_MEMORY;

  event_data->has_image_descriptors = true;
  result = cuMemAlloc (&event_data->image_descriptors, bytes);
  if (CUDA_CHECK_ERROR (result, "allocate device image descriptors"))
    return CL_OUT_OF_RESOURCES;

  memset (event_data->image_descriptor_upload, 0, bytes);
  pocl_cuda_pack_descriptors (input, frame, event_data);
  result = cuMemcpyHtoDAsync (event_data->image_descriptors,
                             event_data->image_descriptor_upload, bytes,
                             input->stream);
  if (CUDA_CHECK_ERROR (result, "upload device image descriptors"))
    return CL_OUT_OF_RESOURCES;
  return CL_SUCCESS;
}

static void
pocl_cuda_release_image_descriptors (cl_event event)
{
  pocl_cuda_event_data_t *event_data = event->data;
  if (!event_data->has_image_descriptors)
    return;

  POCL_LOCK_OBJ (event);
  const CUdeviceptr device = event_data->image_descriptors;
  void *const upload = event_data->image_descriptor_upload;
  event_data->image_descriptors = 0;
  event_data->image_descriptor_upload = NULL;
  POCL_UNLOCK_OBJ (event);

  if (device)
    CUDA_CHECK_ABORT (cuMemFree (device), "free device image descriptors");
  if (upload)
    CUDA_CHECK_ABORT (cuMemFreeHost (upload), "free image descriptor staging");
}
