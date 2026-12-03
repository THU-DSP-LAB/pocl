/* Software images share this full-profile table across all six types. */
#define POCL_CUDA_RW_CHANNEL_TYPES(order)                                      \
  { order, CL_UNORM_INT8 }, { order, CL_SIGNED_INT8 },                          \
  { order, CL_SIGNED_INT16 }, { order, CL_SIGNED_INT32 },                       \
  { order, CL_UNSIGNED_INT8 }, { order, CL_UNSIGNED_INT16 },                   \
  { order, CL_UNSIGNED_INT32 }, { order, CL_HALF_FLOAT }, { order, CL_FLOAT }

static const cl_image_format pocl_cuda_image_formats[] = {
  POCL_CUDA_RW_CHANNEL_TYPES (CL_RGBA),
  { CL_RGBA, CL_UNORM_INT16 },
  { CL_BGRA, CL_UNORM_INT8 },
  { CL_R, CL_SIGNED_INT32 },
  { CL_R, CL_UNSIGNED_INT32 },
  { CL_R, CL_FLOAT },
  /* Only the 2D table includes the final three entries. */
  { CL_R, CL_UNSIGNED_INT8 },
  { CL_R, CL_UNSIGNED_INT_RAW10_EXT },
  { CL_R, CL_UNSIGNED_INT_RAW12_EXT }
};

static const cl_image_format pocl_cuda_image_rw_formats[] = {
  POCL_CUDA_RW_CHANNEL_TYPES (CL_R), POCL_CUDA_RW_CHANNEL_TYPES (CL_RGBA)
};
#undef POCL_CUDA_RW_CHANNEL_TYPES

static void
pocl_cuda_setup_software_images (cl_device_id dev)
{
  const size_t format_count
      = sizeof (pocl_cuda_image_formats) / sizeof (cl_image_format);
  const size_t rw_count
      = sizeof (pocl_cuda_image_rw_formats) / sizeof (cl_image_format);
  const cl_int image2d = pocl_opencl_image_type_to_index (CL_MEM_OBJECT_IMAGE2D);
  dev->image_support = CL_TRUE;
  dev->image2d_max_width = dev->image2d_max_height = 16384;
  dev->max_read_image_args = 128;
  dev->max_write_image_args = 64;
  dev->max_read_write_image_args = 64;
  for (cl_int index = 0; index < NUM_OPENCL_IMAGE_TYPES; ++index)
    {
      dev->image_formats[index] = pocl_cuda_image_formats;
      dev->num_image_formats[index] = format_count - (index == image2d ? 0 : 3);
      dev->image_rw_formats[index] = pocl_cuda_image_rw_formats;
      dev->num_image_rw_formats[index] = rw_count;
    }
}
