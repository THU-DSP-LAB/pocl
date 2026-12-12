#include "pocl_host_witness.h"
#define POCL_GETINFO_RESULT(status)                                           \
  POCL_WITNESS_INFO (param, status, "type=0x%x", type)
#include "pocl_image_layout.h"
#include "pocl_image_util.h"
#include "pocl_util.h"

static int
valid_query_flags (cl_mem_flags flags)
{
  return flags == 0 || flags == CL_MEM_READ_ONLY || flags == CL_MEM_WRITE_ONLY
         || flags == CL_MEM_READ_WRITE || flags == CL_MEM_KERNEL_READ_AND_WRITE;
}

static size_t
device_image_limit (cl_device_id device, cl_mem_object_type type,
                    cl_image_requirements_info_ext param)
{
  switch (param)
    {
    case CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT:
      if (type == CL_MEM_OBJECT_IMAGE3D)
        return device->image3d_max_width;
      if (type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
        return device->image_max_buffer_size;
      if (!type)
        return min (device->image3d_max_width,
                    min (device->image2d_max_width, device->image_max_buffer_size));
      return device->image2d_max_width;
    case CL_IMAGE_REQUIREMENTS_MAX_HEIGHT_EXT:
      if (type && type != CL_MEM_OBJECT_IMAGE2D
          && type != CL_MEM_OBJECT_IMAGE2D_ARRAY
          && type != CL_MEM_OBJECT_IMAGE3D)
        return 0;
      if (!type)
        return min (device->image2d_max_height, device->image3d_max_height);
      return type == CL_MEM_OBJECT_IMAGE3D ? device->image3d_max_height
                                           : device->image2d_max_height;
    case CL_IMAGE_REQUIREMENTS_MAX_DEPTH_EXT:
      return (!type || type == CL_MEM_OBJECT_IMAGE3D)
                 ? device->image3d_max_depth : 0;
    case CL_IMAGE_REQUIREMENTS_MAX_ARRAY_SIZE_EXT:
      return (!type || type == CL_MEM_OBJECT_IMAGE1D_ARRAY
              || type == CL_MEM_OBJECT_IMAGE2D_ARRAY)
                 ? device->image_max_array_size : 0;
    default:
      return 0;
    }
}

static cl_uint
context_image_limit (cl_context context, cl_mem_object_type type,
                     cl_image_requirements_info_ext param)
{
  size_t value = UINT32_MAX;
  int found = 0;
  for (cl_uint i = 0; i < context->num_devices; ++i)
    {
      const cl_device_id device = context->devices[i];
      if (device->image_support)
        {
          found = 1;
          value = min (value, device_image_limit (device, type, param));
        }
    }
  return found ? (cl_uint)value : 0;
}

static size_t
alignment_for_format (const cl_image_format *format)
{
  if (format->image_channel_data_type == CL_UNSIGNED_INT_RAW10_EXT
      || format->image_channel_data_type == CL_UNSIGNED_INT_RAW12_EXT)
    return 1;
  int channels, bytes;
  pocl_get_image_information (format->image_channel_order,
                              format->image_channel_data_type,
                              &channels, &bytes);
  return channels * bytes;
}

static size_t
context_image_alignment (cl_context context, cl_mem_object_type type,
                         const cl_image_format *format)
{
  if (format)
    return alignment_for_format (format);
  const cl_int index = type ? pocl_opencl_image_type_to_index (type) : -1;
  size_t alignment = 1;
  for (cl_int i = 0; i < NUM_OPENCL_IMAGE_TYPES; ++i)
    {
      if (index >= 0 && index != i)
        continue;
      for (cl_uint j = 0; j < context->num_image_formats[i]; ++j)
        alignment = max (alignment, alignment_for_format (&context->image_formats[i][j]));
      for (cl_uint j = 0; j < context->num_image_rw_formats[i]; ++j)
        alignment = max (alignment, alignment_for_format (&context->image_rw_formats[i][j]));
    }
  return alignment;
}

typedef struct
{
  cl_mem_object_type type;
  cl_mem_flags flags;
} image_query_access;

static int
context_supports_format (cl_context context, image_query_access access,
                         const cl_image_format *format)
{
  const cl_int index = access.type ? pocl_opencl_image_type_to_index (access.type) : -1;
  for (cl_int i = 0; i < NUM_OPENCL_IMAGE_TYPES; ++i)
    {
      if (index >= 0 && i != index)
        continue;
      if (pocl_image_format_contains (
              pocl_image_context_formats (context, i, access.flags), format))
        return 1;
    }
  return 0;
}

typedef struct
{
  const cl_image_desc *desc;
  const cl_image_format *format;
} image_query_geometry;

static int
context_supports_geometry (cl_context context, image_query_geometry geometry,
                           cl_mem_flags flags)
{
  const cl_int index = pocl_opencl_image_type_to_index (geometry.desc->image_type);
  if (index < 0)
    return 0;
  const pocl_image_access access = { index, 0, flags };
  for (cl_uint i = 0; i < context->num_devices; ++i)
    {
      int support;
      if (pocl_check_device_supports_image (context->devices[i], geometry.format,
                                            geometry.desc, &access,
                                            &support) == CL_SUCCESS)
        return 1;
    }
  return 0;
}

static int
context_supports_slice_alignment (cl_context context)
{
  for (cl_uint i = 0; i < context->num_devices; ++i)
    {
      const char *extensions = context->devices[i]->extensions;
      if (extensions && strstr (extensions, "cl_ext_image_from_buffer"))
        return 1;
    }
  return 0;
}

static int
descriptor_geometry_valid (cl_context context, const cl_image_desc *desc,
                           cl_image_requirements_info_ext queried_axis)
{
  if (!desc)
    return 1;
  if (desc->num_mip_levels || desc->num_samples)
    return 0;
  if (desc->buffer
      && (!IS_CL_OBJECT_VALID (desc->buffer)
          || desc->buffer->type != CL_MEM_OBJECT_BUFFER
          || desc->buffer->context != context))
    return 0;
  const size_t extents[] = { desc->image_width, desc->image_height,
                             desc->image_depth, desc->image_array_size };
  for (unsigned axis = 0; axis < sizeof (extents) / sizeof (extents[0]); ++axis)
    {
      const cl_image_requirements_info_ext param
          = CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT + axis;
      if (param == queried_axis)
        continue;
      const size_t limit = context_image_limit (context, desc->image_type, param);
      if (limit && extents[axis] > limit)
        return 0;
      if (!queried_axis && limit && !extents[axis] && desc->image_type)
        return 0;
    }
  return 1;
}

typedef struct
{
  cl_image_desc desc;
  cl_image_requirements_info_ext axis;
  cl_uint limit;
} image_extent_query;

static cl_bool
nonmonotone_row_pitch (const image_extent_query *query)
{
  return query->axis == CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT
         && !query->desc.image_row_pitch && query->desc.image_slice_pitch;
}

static cl_uint
buffer_extent_limit (image_extent_query query, const cl_image_format *format)
{
  size_t *extents[] = { &query.desc.image_width, &query.desc.image_height,
                        &query.desc.image_depth, &query.desc.image_array_size };
  size_t *extent = extents[query.axis - CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT];
  const size_t capacity = query.desc.buffer->size;
  cl_uint upper = min ((size_t)query.limit, capacity);
  if (nonmonotone_row_pitch (&query))
    {
      /* An implicit row pitch must divide the explicit slice pitch. */
      upper = min ((size_t)upper, query.desc.image_slice_pitch);
      for (; upper; --upper)
        {
          size_t bytes;
          *extent = upper;
          if (pocl_image_required_bytes (format, &query.desc, &bytes)
                  == CL_SUCCESS
              && bytes <= capacity)
            return upper;
        }
      return 0;
    }

  cl_uint lower = 0;
  while (lower < upper)
    {
      const cl_uint probe = lower + (upper - lower) / 2 + 1;
      size_t bytes;
      *extent = probe;
      if (pocl_image_required_bytes (format, &query.desc, &bytes)
              == CL_SUCCESS
          && bytes <= capacity)
        lower = probe;
      else
        upper = probe - 1;
    }
  return lower;
}

static cl_uint
typed_buffer_extent_limit (cl_context context, image_extent_query query,
                           image_query_access access)
{
  size_t *extents[] = { &query.desc.image_width, &query.desc.image_height,
                        &query.desc.image_depth, &query.desc.image_array_size };
  for (unsigned i = 0; i < sizeof (extents) / sizeof (extents[0]); ++i)
    if (*extents[i] == 0)
      *extents[i] = context_image_limit (
          context, access.type, CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT + i);

  const cl_int index = pocl_opencl_image_type_to_index (access.type);
  const pocl_image_formats formats
      = pocl_image_context_formats (context, index, access.flags);
  for (;;)
    {
      const cl_uint initial = query.limit;
      for (cl_uint i = 0; i < formats.count && query.limit; ++i)
        query.limit = buffer_extent_limit (query, &formats.entries[i]);
      /* Each format can have a different set of admissible divisors. An
         unchanged bound is supported by every format in the context. */
      if (query.limit == initial || !query.limit
          || !nonmonotone_row_pitch (&query))
        return query.limit;
    }
}

static cl_uint
backed_extent_limit_once (cl_context context, image_extent_query query,
                     image_query_geometry geometry, cl_mem_flags flags)
{
  const cl_mem_object_type types[] = {
    CL_MEM_OBJECT_IMAGE1D, CL_MEM_OBJECT_IMAGE1D_BUFFER,
    CL_MEM_OBJECT_IMAGE1D_ARRAY, CL_MEM_OBJECT_IMAGE2D,
    CL_MEM_OBJECT_IMAGE2D_ARRAY, CL_MEM_OBJECT_IMAGE3D
  };
  for (unsigned i = 0; i < sizeof (types) / sizeof (types[0]); ++i)
    {
      cl_mem_object_type type = types[i];
      if ((geometry.desc->image_type && geometry.desc->image_type != type)
          || context_image_limit (context, type, query.axis) == 0)
        continue;
      query.desc.image_type = type;
      if (geometry.format)
        {
          size_t *extents[] = {
            &query.desc.image_width, &query.desc.image_height,
            &query.desc.image_depth, &query.desc.image_array_size
          };
          for (unsigned axis = 0; axis < sizeof (extents) / sizeof (extents[0]); ++axis)
            if (*extents[axis] == 0)
              *extents[axis] = context_image_limit (
                  context, type, CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT + axis);
          query.limit = buffer_extent_limit (query, geometry.format);
        }
      else
        query.limit = typed_buffer_extent_limit (
            context, query, (image_query_access){ type, flags });
      query.desc = *geometry.desc;
    }
  return query.limit;
}

static cl_uint
backed_extent_limit (cl_context context, image_extent_query query,
                     const cl_image_format *format, cl_mem_flags flags)
{
  const image_query_geometry geometry = { &query.desc, format };
  for (;;)
    {
      const cl_uint limit
          = backed_extent_limit_once (context, query, geometry, flags);
      if (limit == query.limit || !limit || !nonmonotone_row_pitch (&query))
        return limit;
      query.limit = limit;
    }
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clGetImageRequirementsInfoEXT) (
    cl_context context, const cl_mem_properties *properties, cl_mem_flags flags,
    const cl_image_format *format, const cl_image_desc *desc,
    cl_image_requirements_info_ext param, size_t param_value_size,
    void *param_value, size_t *param_value_size_ret)
{
  POCL_RETURN_ERROR_COND (!IS_CL_OBJECT_VALID (context), CL_INVALID_CONTEXT);
  POCL_RETURN_ERROR_COND (properties && properties[0], CL_INVALID_PROPERTY);
  POCL_RETURN_ERROR_COND (!valid_query_flags (flags), CL_INVALID_VALUE);
  const cl_mem_object_type type = desc ? desc->image_type : 0;
  POCL_RETURN_ERROR_COND (
      type && pocl_opencl_image_type_to_index (type) < 0,
      CL_INVALID_IMAGE_DESCRIPTOR);
  POCL_RETURN_ERROR_COND (
      format && (!pocl_image_format_supports_access (format, flags)
                 || !context_supports_format (
                     context, (image_query_access){ type, flags }, format)),
      CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);

  if (param >= CL_IMAGE_REQUIREMENTS_MAX_WIDTH_EXT
      && param <= CL_IMAGE_REQUIREMENTS_MAX_ARRAY_SIZE_EXT)
    {
      POCL_RETURN_ERROR_COND (!descriptor_geometry_valid (context, desc, param),
                              CL_INVALID_IMAGE_DESCRIPTOR);
      cl_uint limit = context_image_limit (context, type, param);
      POCL_RETURN_ERROR_COND (limit == 0, CL_INVALID_IMAGE_DESCRIPTOR);
      if (desc && desc->buffer)
        limit = backed_extent_limit (
            context, (image_extent_query){ *desc, param, limit },
            format, flags);
      POCL_RETURN_GETINFO (cl_uint, limit);
    }

  POCL_RETURN_ERROR_COND (
      param == CL_IMAGE_REQUIREMENTS_SLICE_PITCH_ALIGNMENT_EXT
          && !context_supports_slice_alignment (context),
      CL_INVALID_VALUE);
  size_t result;
  if (param == CL_IMAGE_REQUIREMENTS_SIZE_EXT)
    {
      POCL_RETURN_ERROR_COND (!format || !desc, CL_INVALID_VALUE);
      if (!context_supports_geometry (
              context, (image_query_geometry){ desc, format }, flags)
          || pocl_image_required_bytes (format, desc, &result) != CL_SUCCESS)
        return CL_INVALID_IMAGE_DESCRIPTOR;
    }
  else if (param == CL_IMAGE_REQUIREMENTS_BASE_ADDRESS_ALIGNMENT_EXT
           || param == CL_IMAGE_REQUIREMENTS_ROW_PITCH_ALIGNMENT_EXT
           || param == CL_IMAGE_REQUIREMENTS_SLICE_PITCH_ALIGNMENT_EXT)
    {
      POCL_RETURN_ERROR_COND (!descriptor_geometry_valid (context, desc, 0),
                              CL_INVALID_IMAGE_DESCRIPTOR);
      size_t unused;
      if (desc && format
          && pocl_image_required_bytes (format, desc, &unused) != CL_SUCCESS)
        return CL_INVALID_IMAGE_DESCRIPTOR;
      result = context_image_alignment (context, type, format);
    }
  else
    return CL_INVALID_VALUE;
  POCL_RETURN_GETINFO (size_t, result);
}
POsym (clGetImageRequirementsInfoEXT)
