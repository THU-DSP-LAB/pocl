#include "pocl_image_layout.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void
require (int condition, const char *description)
{
  if (!condition)
    {
      fprintf (stderr, "%s\n", description);
      exit (EXIT_FAILURE);
    }
}

typedef struct
{
  cl_mem_object_type type;
  size_t height, depth, layers;
  size_t origin[3], region[3];
  size_t offset, span, row_pitch, slice_pitch;
} image_fixture;

static const image_fixture fixtures[] = {
  { CL_MEM_OBJECT_IMAGE1D, 0, 0, 0, { 2, 0, 0 }, { 3, 1, 1 },
    8, 12, 48, 0 },
  { CL_MEM_OBJECT_IMAGE1D_BUFFER, 0, 0, 0, { 2, 0, 0 }, { 3, 1, 1 },
    8, 12, 32, 0 },
  { CL_MEM_OBJECT_IMAGE1D_ARRAY, 0, 0, 4, { 2, 1, 0 }, { 3, 2, 1 },
    104, 108, 96, 96 },
  { CL_MEM_OBJECT_IMAGE2D, 5, 0, 0, { 2, 1, 0 }, { 3, 2, 1 },
    56, 60, 48, 0 },
  { CL_MEM_OBJECT_IMAGE2D_ARRAY, 5, 0, 4, { 2, 1, 1 }, { 3, 2, 2 },
    344, 348, 48, 288 },
  { CL_MEM_OBJECT_IMAGE3D, 5, 4, 0, { 2, 1, 1 }, { 3, 2, 2 },
    344, 348, 48, 288 },
};

static struct _cl_mem
fake_image (const image_fixture *f)
{
  return (struct _cl_mem){
    .type = f->type, .size = 1152, .image_width = 8,
    .image_height = f->height, .image_depth = f->depth,
    .image_array_size = f->layers,
    .image_row_pitch = f->type == CL_MEM_OBJECT_IMAGE1D_ARRAY ? 48
                                                              : f->row_pitch,
    .image_slice_pitch = f->slice_pitch,
    .image_channels = 4, .image_elem_size = 1
  };
}

static void
check_image_rect (const image_fixture *f)
{
  struct _cl_mem mem = fake_image (f);
  pocl_image_box box = { f->origin, f->region };
  pocl_image_rect rect;
  require (pocl_image_device_rect (&mem, box, &rect), "valid region rejected");
  require (rect.offset == f->offset, "byte offset");
  require (rect.span == f->span, "span must contain the whole last pixel");
  require (rect.extent.width == 12, "byte width");
  require (rect.pitch.row == f->row_pitch, "effective row pitch");
  require (rect.pitch.slice == f->slice_pitch, "stored slice pitch");
  mem.size = f->offset + f->span - 1;
  require (!pocl_image_device_rect (&mem, box, &rect), "backing store overrun");
}

static void
check_invalid_boxes (void)
{
  struct _cl_mem mem = fake_image (&fixtures[2]);
  pocl_image_rect rect;
  const size_t origin[3] = { 0, 0, 0 };
  const size_t outside[3] = { SIZE_MAX, 0, 0 };
  const size_t layer_overrun[3] = { 1, 5, 1 };
  const size_t valid[3] = { 1, 1, 1 };
  const size_t empty[3] = { 1, 0, 1 };
  require (!pocl_image_device_rect (
              &mem, (pocl_image_box){ outside, valid }, &rect),
           "overflowing origin accepted");
  require (!pocl_image_device_rect (
              &mem, (pocl_image_box){ origin, layer_overrun }, &rect),
           "array limit ignored");
  require (!pocl_image_device_rect (
              &mem, (pocl_image_box){ origin, empty }, &rect),
           "zero extent accepted");
}

static void
check_host_rects (void)
{
  pocl_image_rect rect;
  const pocl_image_host_layout image3d = {
    CL_MEM_OBJECT_IMAGE3D, { 12, 2, 2 }, { 13, 29 }
  };
  require (pocl_image_host_rect (image3d, &rect), "odd legal host pitches");
  require (rect.pitch.row == 13 && rect.pitch.slice == 29 && rect.span == 54,
           "odd host span");
  const pocl_image_host_layout array1d = {
    CL_MEM_OBJECT_IMAGE1D_ARRAY, { 12, 2, 1 }, { 16, 0 }
  };
  require (pocl_image_host_rect (array1d, &rect), "default 1D array slice");
  require (rect.pitch.row == 16 && rect.span == 28, "1D array host layers");
  const pocl_image_host_layout overflow = {
    CL_MEM_OBJECT_IMAGE3D, { 4, 2, 2 }, { SIZE_MAX, 0 }
  };
  require (!pocl_image_host_rect (overflow, &rect), "pitch overflow accepted");
}

static void
check_buffer_mapping_targets (void)
{
  struct pocl_device_ops native_ops = { .image_buffer_commands = CL_TRUE };
  struct pocl_device_ops linear_ops = { .image_buffer_commands = CL_FALSE };
  struct _cl_device_id native = { .ops = &native_ops };
  struct _cl_device_id linear = { .ops = &linear_ops };
  struct _cl_mem storage = { .type = CL_MEM_OBJECT_BUFFER, .id = 1 };
  struct _cl_mem image = {
    .type = CL_MEM_OBJECT_IMAGE1D_BUFFER, .id = 2, .buffer = &storage
  };
  mem_mapping_t *mapping = pocl_new_mapping (&image);
  require (mapping != NULL, "mapping allocation");
  require (pocl_mapping_target (&image, &native) == &image,
           "native 1D transfer needs the image");
  require (pocl_mapping_target (&image, &linear) == &storage,
           "linear 1D transfer needs the backing");
  require (pocl_mapping_matches (mapping, &image)
               && !pocl_mapping_matches (mapping, &storage),
           "mapping identity must be independent of transfer device");
  free (mapping);
}

static void
check_packed_rect (cl_channel_type type, size_t group_pixels, size_t group_bytes)
{
  struct _cl_mem mem = {
    .type = CL_MEM_OBJECT_IMAGE2D, .size = 32, .image_width = 8,
    .image_height = 2, .image_row_pitch = 16, .image_channels = 1,
    .image_elem_size = 2, .image_channel_data_type = type
  };
  const size_t origin[] = { group_pixels, 1, 0 };
  const size_t region[] = { group_pixels, 1, 1 };
  pocl_image_rect rect;
  require (pocl_image_device_rect (&mem, (pocl_image_box){ origin, region },
                                   &rect),
           "packed region rejected");
  require (rect.offset == 16 + group_bytes && rect.span == group_bytes,
           "packed rectangle uses storage bytes");
  require (!pocl_image_pixel_span (type, 2, group_pixels - 1,
                                   &rect.extent.width),
           "partial packed group accepted");
}

int
main (void)
{
  for (size_t i = 0; i < sizeof (fixtures) / sizeof (fixtures[0]); ++i)
    check_image_rect (&fixtures[i]);
  check_invalid_boxes ();
  check_host_rects ();
  check_buffer_mapping_targets ();
  check_packed_rect (CL_UNSIGNED_INT_RAW10_EXT, 4, 5);
  check_packed_rect (CL_UNSIGNED_INT_RAW12_EXT, 2, 3);
  return EXIT_SUCCESS;
}
