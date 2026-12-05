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

static const cl_name_version pocl_cuda_raw_image_c_feature = {
  CL_MAKE_VERSION (3, 0, 0), "__opencl_c_ext_image_raw10_raw12"
};

typedef struct
{
  char *strings;
  const char *compiler_features;
  cl_name_version *versioned_features;
} cuda_image_language_metadata;

static bool
pocl_cuda_has_software_images (const struct _cl_device_id *dev)
{
  const cl_int image2d = pocl_opencl_image_type_to_index (CL_MEM_OBJECT_IMAGE2D);
  return dev->image_formats[image2d] == pocl_cuda_image_formats;
}

static cuda_image_language_metadata
pocl_cuda_image_language_features (const struct _cl_device_id *dev,
                                  const char *extensions)
{
  const char *compiler_features = dev->features;
  const char *raw_feature = pocl_cuda_raw_image_c_feature.name;
  const size_t extensions_bytes = strlen (extensions) + 1;
  const size_t features_bytes
      = strlen (compiler_features) + strlen (raw_feature) + 2;
  char *strings = malloc (extensions_bytes + features_bytes);
  const size_t count = dev->num_opencl_features_with_version;
  cl_name_version *features = malloc ((count + 1) * sizeof (*features));
  if (strings == NULL || features == NULL)
    {
      free (strings);
      free (features);
      return (cuda_image_language_metadata){ 0 };
    }
  memcpy (strings, extensions, extensions_bytes);
  char *combined_features = strings + extensions_bytes;
  snprintf (combined_features, features_bytes, "%s %s", compiler_features,
            raw_feature);
  if (count != 0)
    memcpy (features, dev->opencl_features_with_version,
            count * sizeof (*features));
  features[count] = pocl_cuda_raw_image_c_feature;
  return (cuda_image_language_metadata){ strings, combined_features,
                                        features };
}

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
