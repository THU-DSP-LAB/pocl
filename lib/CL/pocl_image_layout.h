#ifndef POCL_IMAGE_LAYOUT_H
#define POCL_IMAGE_LAYOUT_H

#include "pocl_cl.h"
#include <stdlib.h>

enum
{
  POCL_IMAGE2D_BUFFER_PITCH_ALIGNMENT_PIXELS = 1,
  POCL_IMAGE2D_BUFFER_BASE_ALIGNMENT_PIXELS = 1
};

static inline int
pocl_image2d_buffer_enabled (cl_device_id device)
{
  return device->image_support && device->extensions
         && strstr (device->extensions, "cl_khr_image2d_from_buffer");
}

typedef struct
{
  size_t width, rows, slices;
} pocl_image_extent;

typedef struct
{
  size_t row, slice;
} pocl_image_pitches;

typedef struct
{
  const size_t *origin;
  const size_t *region;
} pocl_image_box;

typedef struct
{
  pocl_image_extent extent; /* X is in bytes. */
  pocl_image_pitches pitch;
  size_t offset;
  size_t span;
} pocl_image_rect;

typedef struct
{
  const cl_image_format *entries;
  cl_uint count;
} pocl_image_formats;

static inline pocl_image_formats
pocl_image_context_formats (cl_context context, cl_uint index, cl_mem_flags flags)
{
  if (flags & CL_MEM_KERNEL_READ_AND_WRITE)
    return (pocl_image_formats){ context->image_rw_formats[index],
                                 context->num_image_rw_formats[index] };
  if (flags & (CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY))
    return (pocl_image_formats){ context->image_formats[index],
                                 context->num_image_formats[index] };
  return (pocl_image_formats){ context->image_read_write_mem_formats[index],
                               context->num_image_read_write_mem_formats[index] };
}

static inline int
pocl_is_packed_raw (cl_channel_type type)
{
  return type == CL_UNSIGNED_INT_RAW10_EXT || type == CL_UNSIGNED_INT_RAW12_EXT;
}

static inline int
pocl_image_format_supports_access (const cl_image_format *format,
                                   cl_mem_flags flags)
{
  /* The RAW extension defines unsigned sampling and packed host storage.
     OpenCL C does not define kernel writes to these channel types. */
  const cl_mem_flags kernel_access = CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY
      | CL_MEM_READ_WRITE | CL_MEM_KERNEL_READ_AND_WRITE;
  return !pocl_is_packed_raw (format->image_channel_data_type)
         || (flags & kernel_access) == CL_MEM_READ_ONLY;
}

static inline int
pocl_image_format_contains (pocl_image_formats formats,
                            const cl_image_format *format)
{
  for (cl_uint index = 0; index < formats.count; ++index)
    {
      const cl_image_format *entry = &formats.entries[index];
      if (entry->image_channel_order == format->image_channel_order
          && entry->image_channel_data_type == format->image_channel_data_type)
        return 1;
    }
  return 0;
}

static inline pocl_image_formats
pocl_image_device_formats (cl_device_id dev, cl_uint index, cl_mem_flags flags)
{
  if (flags & CL_MEM_KERNEL_READ_AND_WRITE)
    {
      if (dev->image_rw_formats[index])
        return (pocl_image_formats){ dev->image_rw_formats[index],
                                     dev->num_image_rw_formats[index] };
#ifdef ENABLE_CONFORMANCE
      return (pocl_image_formats){ 0 };
#endif
    }
  return (pocl_image_formats){ dev->image_formats[index],
                               dev->num_image_formats[index] };
}

/* Aliased images share the storage's mapping list, but each pointer must be
   unmapped through its original view. Keep this identity out of the device
   mapping ABI. The first member is also the address freed at retirement. */
typedef struct
{
  mem_mapping_t mapping;
  uint64_t view_id;
} pocl_mapping_record;

static inline mem_mapping_t *
pocl_new_mapping (cl_mem view)
{
  pocl_mapping_record *record = calloc (1, sizeof (*record));
  if (!record)
    return NULL;
  record->view_id = view->id;
  return &record->mapping;
}

static inline int
pocl_mapping_matches (const mem_mapping_t *mapping, cl_mem view)
{
  return ((const pocl_mapping_record *)mapping)->view_id == view->id;
}

/* Both command paths record the image box. Only the transfer operation
   depends on the queue's device, which can change between map and unmap. */
static inline cl_mem
pocl_mapping_target (cl_mem view, cl_device_id device)
{
  if (view->type == CL_MEM_OBJECT_IMAGE1D_BUFFER
      && !device->ops->image_buffer_commands)
    return view->buffer;
  return view;
}

static inline int
pocl_valid_map_flags (cl_map_flags flags)
{
  const cl_map_flags access = CL_MAP_READ | CL_MAP_WRITE;
  const cl_map_flags invalidate = CL_MAP_WRITE_INVALIDATE_REGION;
  return flags && !(flags & ~(access | invalidate))
         && !((flags & access) && (flags & invalidate));
}

static inline int
pocl_image_boxes_overlap (pocl_image_box a, pocl_image_box b)
{
  for (unsigned axis = 0; axis < 3; ++axis)
    if (a.origin[axis] + a.region[axis] <= b.origin[axis]
        || b.origin[axis] + b.region[axis] <= a.origin[axis])
      return 0;
  return 1;
}

static inline int
pocl_image_has_slice_pitch (cl_mem_object_type type)
{
  return type == CL_MEM_OBJECT_IMAGE1D_ARRAY
         || type == CL_MEM_OBJECT_IMAGE2D_ARRAY
         || type == CL_MEM_OBJECT_IMAGE3D;
}

static inline int
pocl_image_rect_span (pocl_image_rect *rect)
{
  size_t rows, slices, end;
  return !__builtin_mul_overflow (rect->extent.rows - 1, rect->pitch.row,
                                  &rows)
         && !__builtin_mul_overflow (rect->extent.slices - 1, rect->pitch.slice,
                                      &slices)
         && !__builtin_add_overflow (rows, slices, &end)
         && !__builtin_add_overflow (end, rect->extent.width, &rect->span);
}

/* Convert whole packed groups, or ordinary pixels, to storage bytes. */
static inline int
pocl_image_pixel_span (cl_channel_type type, size_t pixel_bytes, size_t pixels,
                       size_t *bytes)
{
  size_t group_pixels = 1;
  size_t group_bytes = pixel_bytes;
  if (type == CL_UNSIGNED_INT_RAW10_EXT)
    {
      group_pixels = 4;
      group_bytes = 5;
    }
  else if (type == CL_UNSIGNED_INT_RAW12_EXT)
    {
      group_pixels = 2;
      group_bytes = 3;
    }
  return group_bytes && pixels % group_pixels == 0
         && !__builtin_mul_overflow (pixels / group_pixels, group_bytes, bytes);
}

static inline int
pocl_image_device_rect (cl_mem image, pocl_image_box box, pocl_image_rect *out)
{
  size_t y_limit = image->image_height ? image->image_height : 1;
  size_t z_limit = image->image_depth ? image->image_depth : 1;
  size_t row = image->image_row_pitch;
  if (image->type == CL_MEM_OBJECT_IMAGE1D_ARRAY)
    {
      y_limit = image->image_array_size;
      row = image->image_slice_pitch;
    }
  if (image->type == CL_MEM_OBJECT_IMAGE2D_ARRAY)
    z_limit = image->image_array_size;

  const size_t limits[] = { image->image_width, y_limit, z_limit };
  size_t pixel = image->image_elem_size * image->image_channels;
  size_t x, y, z, xy;
  if (!box.origin || !box.region || !pixel)
    return 0;
  for (unsigned axis = 0; axis < 3; ++axis)
    if (box.origin[axis] >= limits[axis] || !box.region[axis]
        || box.region[axis] > limits[axis] - box.origin[axis])
      return 0;
  *out = (pocl_image_rect){ .extent = { 0, box.region[1], box.region[2] },
                           .pitch = { row, image->image_slice_pitch } };
  return pocl_image_pixel_span (image->image_channel_data_type, pixel,
                                 box.region[0], &out->extent.width)
         && pocl_image_pixel_span (image->image_channel_data_type, pixel,
                                   box.origin[0], &x)
         && !__builtin_mul_overflow (box.origin[1], out->pitch.row, &y)
         && !__builtin_mul_overflow (box.origin[2], out->pitch.slice, &z)
         && !__builtin_add_overflow (x, y, &xy)
         && !__builtin_add_overflow (xy, z, &out->offset)
         && pocl_image_rect_span (out)
         && out->offset <= image->size && out->span <= image->size - out->offset;
}

typedef struct
{
  cl_mem_object_type type;
  pocl_image_extent extent;
  pocl_image_pitches pitch;
} pocl_image_host_layout;

static inline int
pocl_image_host_rect (pocl_image_host_layout layout, pocl_image_rect *out)
{
  const int array1d = layout.type == CL_MEM_OBJECT_IMAGE1D_ARRAY;
  const int has_slices = pocl_image_has_slice_pitch (layout.type);
  const size_t height = array1d ? 1 : layout.extent.rows;
  size_t minimum_slice = 0;
  size_t row = layout.pitch.row ? layout.pitch.row : layout.extent.width;
  size_t slice = layout.pitch.slice;
  if (row < layout.extent.width)
    return 0;
  if (has_slices && __builtin_mul_overflow (row, height, &minimum_slice))
    return 0;
  if (slice && (!has_slices || slice < minimum_slice))
    return 0;
  if (!slice)
    slice = minimum_slice;
  *out = (pocl_image_rect){ .extent = layout.extent,
                           .pitch = { array1d ? slice : row, slice } };
  return pocl_image_rect_span (out);
}

#endif
