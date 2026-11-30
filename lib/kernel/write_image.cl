/* OpenCL built-in library: write_image()

   Copyright (c) 2013 Ville Korhonen 
   Copyright (c) 2017 Michal Babej / Tampere University of Technology
   
   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:
   
   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.
   
   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

/* NOTE: this file is NOT a generic implementation; it works with vectors
   in a lot of places and requires that either device supports unaligned
   vector operations, or that memory backing the images is properly aligned.
   The maximum required alignment is 16bytes (4channels * 32bit color)

   Not all CPUs support unaligned vector operations, but the pthread / basic
   drivers allocate properly aligned memory for backing buffers; therefore
   this should work for everything supported by pthread / basic.
*/

#include "templates.h"
#include "pocl_image_rw_utils.h"

static uint4
map_channels (uint4 color, int order)
{
  switch (order)
    {
    case CLK_ARGB:
      return color.wxyz;
    case CLK_BGRA:
      return color.zyxw;
    case CLK_RGBA:
    case CLK_RG:
    default:
      return color;
    }
}

/* only for CLK_FLOAT, CLK_SNORM_INT8, CLK_UNORM_INT8,
 * CLK_SNORM_INT16, CLK_UNORM_INT16 channel types */
static void
write_float4_pixel (float4 color, global void *data, size_t base_index, int type)
{
  if (type == CLK_FLOAT)
    {
      ((global float4 *)data)[base_index] = color;
      return;
    }
  if (type == CLK_HALF_FLOAT)
    {
      vstorea_half4(color, base_index, data);
    }
  const float4 f127 = ((float4) (SCHAR_MAX));
  const float4 f32767 = ((float4) (SHRT_MAX));
  const float4 f255 = ((float4) (UCHAR_MAX));
  const float4 f65535 = ((float4) (USHRT_MAX));
  if (type == CLK_SNORM_INT8)
    {
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float4 colorf = color * f127;
      char4 final_color = convert_char4_sat_rte (colorf);
      ((global char4 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_SNORM_INT16)
    {
      float4 colorf = color * f32767;
      short4 final_color = convert_short4_sat_rte (colorf);
      ((global short4 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT8)
    {
      /* <0, I*_MAX> to <0.0, 1.0> */
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float4 colorf = color * f255;
      uchar4 final_color = convert_uchar4_sat_rte (colorf);
      ((global uchar4 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT16)
    {
      float4 colorf = color * f65535;
      ushort4 final_color = convert_ushort4_sat_rte (colorf);
      ((global ushort4 *)data)[base_index] = final_color;
      return;
    }

  return;
}

/* only for CLK_FLOAT, CLK_SNORM_INT8, CLK_UNORM_INT8,
 * CLK_SNORM_INT16, CLK_UNORM_INT16 channel types */
static void
write_float2_pixel (float2 color, global void *data, size_t base_index, int type)
{
  if (type == CLK_FLOAT)
    {
      ((global float2 *)data)[base_index] = color;
      return;
    }
  if (type == CLK_HALF_FLOAT)
    {
      vstorea_half2(color, base_index, data);
    }
  const float2 f127 = ((float2) (SCHAR_MAX));
  const float2 f32767 = ((float2) (SHRT_MAX));
  const float2 f255 = ((float2) (UCHAR_MAX));
  const float2 f65535 = ((float2) (USHRT_MAX));
  if (type == CLK_SNORM_INT8)
    {
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float2 colorf = color * f127;
      char2 final_color = convert_char2_sat_rte (colorf);
      ((global char2 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_SNORM_INT16)
    {
      float2 colorf = color * f32767;
      short2 final_color = convert_short2_sat_rte (colorf);
      ((global short2 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT8)
    {
      /* <0, I*_MAX> to <0.0, 1.0> */
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float2 colorf = color * f255;
      uchar2 final_color = convert_uchar2_sat_rte (colorf);
      ((global uchar2 *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT16)
    {
      float2 colorf = color * f65535;
      ushort2 final_color = convert_ushort2_sat_rte (colorf);
      ((global ushort2 *)data)[base_index] = final_color;
      return;
    }

  return;
}

/* only for CLK_FLOAT, CLK_SNORM_INT8, CLK_UNORM_INT8,
 * CLK_SNORM_INT16, CLK_UNORM_INT16 channel types */
static void
write_float_pixel (float color, global void *data, size_t base_index, int type)
{
  if (type == CLK_FLOAT)
    {
      ((global float *)data)[base_index] = color;
      return;
    }
  if (type == CLK_HALF_FLOAT)
  {
    vstore_half (color, base_index, data);
    return;
  }
  const float f127 = ((float)SCHAR_MAX);
  const float f32767 = ((float)SHRT_MAX);
  const float f255 = ((float)UCHAR_MAX);
  const float f65535 = ((float)USHRT_MAX);
  if (type == CLK_SNORM_INT8)
    {
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float colorf = color * f127;
      char final_color = convert_char_sat_rte (colorf);
      ((global char *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_SNORM_INT16)
    {
      float colorf = color * f32767;
      short final_color = convert_short_sat_rte (colorf);
      ((global short *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT8)
    {
      /* <0, I*_MAX> to <0.0, 1.0> */
      /*  <-1.0, 1.0> to <I*_MIN, I*_MAX> */
      float colorf = color * f255;
      uchar final_color = convert_uchar_sat_rte (colorf);
      ((global uchar *)data)[base_index] = final_color;
      return;
    }
  if (type == CLK_UNORM_INT16)
    {
      float colorf = color * f65535;
      ushort final_color = convert_ushort_sat_rte (colorf);
      ((global ushort *)data)[base_index] = final_color;
      return;
    }

  return;
}

/* for use inside filter functions
 * no channel mapping
 * no pointers to img metadata */
static void
pocl_write_pixel_fast_ui (uint4 color, size_t base_index, int order,
                          int elem_size, global void *data)
{
  if (order == CLK_A)
    {
      if (elem_size == 1)
        ((global uchar *)data)[base_index] = convert_uchar_sat (color.w);
      else if (elem_size == 2)
        ((global ushort *)data)[base_index] = convert_ushort_sat (color.w);
      else if (elem_size == 4)
        ((global uint *)data)[base_index] = color.w;
      return;
    }

  if (order == CLK_R)
    {
      if (elem_size == 1)
        ((global uchar *)data)[base_index] = convert_uchar_sat (color.x);
      else if (elem_size == 2)
        ((global ushort *)data)[base_index] = convert_ushort_sat (color.x);
      else if (elem_size == 4)
        ((global uint *)data)[base_index] = color.x;
      return;
    }

  if (order == CLK_RG)
    {
      if (elem_size == 1)
        ((global uchar2 *)data)[base_index] = convert_uchar2_sat (color.xy);
      else if (elem_size == 2)
        ((global ushort2 *)data)[base_index] = convert_ushort2_sat (color.xy);
      else if (elem_size == 4)
        ((global uint2 *)data)[base_index] = color.xy;
      return;
    }

  if (elem_size == 1)
    {
      ((global uchar4 *)data)[base_index] = convert_uchar4_sat (color);
    }
  else if (elem_size == 2)
    {
      ((global ushort4 *)data)[base_index] = convert_ushort4_sat (color);
    }
  else if (elem_size == 4)
    {
      ((global uint4 *)data)[base_index] = color;
    }

  return;
}

/* for use inside filter functions
 * no channel mapping
 * no pointers to img metadata */
static void
pocl_write_pixel_fast_f (float4 color, size_t base_index, int channel_type,
                         int order, global void *data)
{
  if (order == CLK_A)
    {
      write_float_pixel (color.w, data, base_index, channel_type);
    }
  else if (order == CLK_R)
    {
      write_float_pixel (color.x, data, base_index, channel_type);
    }
  else if (order == CLK_RG)
    {
      write_float2_pixel (color.xy, data, base_index, channel_type);
    }
  else
    {
      write_float4_pixel (color, data, base_index, channel_type);
    }

  return;
}

/* for use inside filter functions
 * no channel mapping
 * no pointers to img metadata */
static void
pocl_write_pixel_fast_i (int4 color, size_t base_index, int order,
                         int elem_size, global void *data)
{
  if (order == CLK_A)
    {
      if (elem_size == 1)
        ((global char *)data)[base_index] = convert_char_sat (color.w);
      else if (elem_size == 2)
        ((global short *)data)[base_index] = convert_short_sat (color.w);
      else if (elem_size == 4)
        ((global int *)data)[base_index] = color.w;
      return;
    }

  if (order == CLK_R)
    {
      if (elem_size == 1)
        ((global char *)data)[base_index] = convert_char_sat (color.x);
      else if (elem_size == 2)
        ((global short *)data)[base_index] = convert_short_sat (color.x);
      else if (elem_size == 4)
        ((global int *)data)[base_index] = color.x;
      return;
    }

  if (order == CLK_RG)
    {
      if (elem_size == 1)
        ((global char2 *)data)[base_index] = convert_char2_sat (color.xy);
      else if (elem_size == 2)
        ((global short2 *)data)[base_index] = convert_short2_sat (color.xy);
      else if (elem_size == 4)
        ((global int2 *)data)[base_index] = color.xy;
      return;
    }

  if (elem_size == 1)
    {
      ((global char4 *)data)[base_index] = convert_char4_sat (color);
    }
  else if (elem_size == 2)
    {
      ((global short4 *)data)[base_index] = convert_short4_sat (color);
    }
  else if (elem_size == 4)
    {
      ((global int4 *)data)[base_index] = color;
    }
  return;
}

typedef struct
{
  int4 coord;
  size_t array_offset;
} pocl_image_write_location;

static inline __attribute__ ((always_inline)) bool
pocl_write_pixel_index (global dev_image_t *img, pocl_image_write_location loc,
                        size_t *index)
{
  const int4 coord = loc.coord;
  const int width = img->_width;
  const int height = img->_height;
  const int depth = img->_depth;
  if (pocl_image_out_of_bounds (coord, (int4)(width, height, depth, 0)))
    return false;

  *index = loc.array_offset + coord.x + coord.y * img->_row_pitch_pixels
           + coord.z * img->_slice_pitch_pixels;
  return true;
}

#ifdef POCL_CUDA_SOFTWARE_IMAGES
/* A row and slice contain whole pixels. Component vectors are therefore
   naturally aligned for every advertised one- and four-channel layout. */
static inline void
pocl_cuda_store_pixel (uint4 color, global dev_image_t *image, size_t index)
{
  const uint bytes = (uint)image->_elem_size;
  global void *data = image->_data;
  if (image->_num_channels == 1)
    {
      if (bytes == 1)
        ((global uchar *)data)[index] = (uchar)color.x;
      else if (bytes == 2)
        ((global ushort *)data)[index] = (ushort)color.x;
      else
        ((global uint *)data)[index] = color.x;
    }
  else if (bytes == 1)
    ((global uchar4 *)data)[index] = convert_uchar4 (color);
  else if (bytes == 2)
    ((global ushort4 *)data)[index] = convert_ushort4 (color);
  else
    ((global uint4 *)data)[index] = color;
}
static inline void
pocl_write_image_integer_pixel (uint4 color, global dev_image_t *image,
                                size_t index)
{
  const int type = image->_data_type;
  const int is_signed = -((type >= CLK_SIGNED_INT8) & (type <= CLK_SIGNED_INT32));
  const uint limit = UINT_MAX >> (32 - 8 * (uint)image->_elem_size);
  const int signed_limit = (int)(limit >> 1);
  const int4 signed_color = clamp (as_int4 (color), (int4)(-signed_limit - 1),
                                   (int4)signed_limit);
  const uint4 saturate = select (min (color, (uint4)limit),
                                  as_uint4 (signed_color), (int4)is_signed);
  pocl_cuda_store_pixel (saturate, image, index);
}
#endif

static inline __attribute__ ((always_inline)) void
pocl_write_pixel_ui (uint4 color, global dev_image_t *img,
                     pocl_image_write_location loc)
{
  size_t index;
  if (!pocl_write_pixel_index (img, loc, &index))
    return;
#ifdef POCL_CUDA_SOFTWARE_IMAGES
  pocl_write_image_integer_pixel (color, img, index);
#else
  pocl_write_pixel_fast_ui (map_channels (color, img->_order), index,
                            img->_order, img->_elem_size, img->_data);
#endif
}

static inline __attribute__ ((always_inline)) void
pocl_write_pixel_i (uint4 color, global dev_image_t *img,
                    pocl_image_write_location loc)
{
  size_t index;
  if (!pocl_write_pixel_index (img, loc, &index))
    return;
#ifdef POCL_CUDA_SOFTWARE_IMAGES
  pocl_write_image_integer_pixel (color, img, index);
#else
  pocl_write_pixel_fast_i (as_int4 (map_channels (color, img->_order)),
                           index, img->_order, img->_elem_size, img->_data);
#endif
}

static inline __attribute__ ((always_inline)) void
pocl_write_pixel_f (uint4 color, global dev_image_t *img,
                    pocl_image_write_location loc)
{
  size_t index;
  if (!pocl_write_pixel_index (img, loc, &index))
    return;
#ifdef POCL_CUDA_SOFTWARE_IMAGES
  const int swap = -(img->_order == CLK_BGRA);
  const float4 mapped = select (as_float4 (color), as_float4 (color.zyxw),
                                (int4)swap);
  const int data_type = img->_data_type;
  const uint limit = UINT_MAX >> (32 - 8 * (uint)img->_elem_size);
  const uint4 normalized = convert_uint4_sat_rte (
      clamp (mapped, (float4)0.f, (float4)1.f) * (float4)convert_float (limit));
  const uint4 fp16 = convert_uint4 (as_ushort4 (convert_half4_rte (mapped)));
  const uint4 bits = select (
      select (normalized, fp16, (int4)-(data_type == CLK_HALF_FLOAT)),
      as_uint4 (mapped), (int4)-(data_type == CLK_FLOAT));
  pocl_cuda_store_pixel (bits, img, index);
#else
  pocl_write_pixel_fast_f (as_float4 (map_channels (color, img->_order)),
                           index, img->_data_type, img->_order, img->_data);
#endif
}

#define pocl_write_pixel_h pocl_write_pixel_f

/*
write_imagei can only be used with image objects created with
image_channel_data_type set to one of the following values:
CLK_SIGNED_INT8, CLK_SIGNED_INT16, and CLK_SIGNED_INT32.

write_imageui functions can only be used with image objects created with
image_channel_data_type set to one of the following values:
CLK_UNSIGNED_INT8, CLK_UNSIGNED_INT16, or CLK_UNSIGNED_INT32.
*/

/*
 * write_imagef can only be used with image objects created with
 * image_channel_data_type set to one of the pre-defined packed formats,
 * or set to CLK_SNORM_INT8, CLK_UNORM_INT8, CLK_SNORM_INT16,
 * CLK_UNORM_INT16, CLK_HALF_FLOAT or CLK_FLOAT.
*/

#define IMPLEMENT_WRITE_IMAGE_INT_COORD(__IMGTYPE__, __POSTFIX__, __COORD__,  \
                                        __DTYPE__, __COLORF__)                \
  void _CL_OVERLOADABLE write_image##__POSTFIX__ (                            \
      __IMGTYPE__ image, __COORD__ coord, __DTYPE__ color)                    \
  {                                                                           \
    int4 coord4;                                                              \
    INITCOORD##__COORD__ (coord4, coord);                                     \
    global dev_image_t *i_ptr                                                 \
        = __builtin_astype (image, global dev_image_t *);                     \
    const pocl_image_write_location location = { coord4, 0 };                 \
    pocl_write_pixel_##__POSTFIX__ (__COLORF__, i_ptr, location);             \
  }

#define IMPLEMENT_WRITE_ARRAY_INT_COORD(__IMGTYPE__, __POSTFIX__, __COORD__,  \
                                        __DTYPE__, __COLORF__)                \
  void _CL_OVERLOADABLE write_image##__POSTFIX__ (                            \
      __IMGTYPE__ image, __COORD__ coord, __DTYPE__ color)                    \
  {                                                                           \
    int4 coord4;                                                              \
    INITCOORD##__COORD__ (coord4, coord);                                     \
    global dev_image_t *i_ptr                                                 \
        = __builtin_astype (image, global dev_image_t *);                     \
    const int last = i_ptr->_image_array_size - 1;                            \
    const bool array2d = i_ptr->_height > 0;                                  \
    const int layer = clamp (array2d ? coord4.z : coord4.y, 0, last);         \
    if (!array2d)                                                             \
      coord4.y = 0;                                                           \
    coord4.z = 0;                                                             \
    const pocl_image_write_location location = {                              \
      coord4, (size_t)layer * i_ptr->_slice_pitch_pixels                      \
    };                                                                        \
    pocl_write_pixel_##__POSTFIX__ (__COLORF__, i_ptr, location);             \
  }

#define COLORF as_uint4(color)
#define COLORF_HALF as_uint4(convert_float4(color))

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_t, ui, int, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_t, i, int, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_t, f, int, float4, COLORF)

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_buffer_t, ui, int, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_buffer_t, i, int, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_buffer_t, f, int, float4, COLORF)

IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image1d_array_t, ui, int2, uint4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image1d_array_t, i, int2, int4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image1d_array_t, f, int2, float4, COLORF)

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image2d_t, ui, int2, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image2d_t, i, int2, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image2d_t, f, int2, float4, COLORF)

IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image2d_array_t, ui, int4, uint4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image2d_array_t, i, int4, int4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image2d_array_t, f, int4, float4, COLORF)

#ifdef cl_khr_3d_image_writes
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image3d_t, ui, int4, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image3d_t, i, int4, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image3d_t, f, int4, float4, COLORF)
#endif

#ifdef cl_khr_fp16
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_t, h, int, half4, COLORF_HALF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image1d_buffer_t, h, int, half4, COLORF_HALF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image1d_array_t, h, int2, half4, COLORF_HALF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_WO_AQ image2d_t, h, int2, half4, COLORF_HALF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_WO_AQ image2d_array_t, h, int4, half4, COLORF_HALF)
#endif

#ifdef CLANG_HAS_RW_IMAGES

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_t, ui, int, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_t, i, int, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_t, f, int, float4, COLORF)

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_buffer_t, ui, int, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_buffer_t, i, int, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_buffer_t, f, int, float4, COLORF)

IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image1d_array_t, ui, int2, uint4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image1d_array_t, i, int2, int4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image1d_array_t, f, int2, float4, COLORF)

IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image2d_t, ui, int2, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image2d_t, i, int2, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image2d_t, f, int2, float4, COLORF)

IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image2d_array_t, ui, int4, uint4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image2d_array_t, i, int4, int4, COLORF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image2d_array_t, f, int4, float4, COLORF)

#ifdef cl_khr_3d_image_writes
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image3d_t, ui, int4, uint4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image3d_t, i, int4, int4, COLORF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image3d_t, f, int4, float4, COLORF)
#endif

#ifdef cl_khr_fp16
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_t, h, int, half4, COLORF_HALF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image1d_buffer_t, h, int, half4, COLORF_HALF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image1d_array_t, h, int2, half4, COLORF_HALF)
IMPLEMENT_WRITE_IMAGE_INT_COORD (IMG_RW_AQ image2d_t, h, int2, half4, COLORF_HALF)
IMPLEMENT_WRITE_ARRAY_INT_COORD (IMG_RW_AQ image2d_array_t, h, int4, half4, COLORF_HALF)
#endif

#endif
