/* OpenCL runtime library: clCreateImage()

   Copyright (c) 2012 Timo Viitanen, 2013 Ville Korhonen
   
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

#include "pocl_cl.h"
#include "pocl_image_util.h"
#include "pocl_image_layout.h"
#include "pocl_shared.h"
#include "pocl_util.h"

struct pocl_image_metadata_s
{
  const cl_image_format *format;
  const cl_image_desc *desc;
  size_t row_pitch;
  size_t slice_pitch;
  int channels;
  int elem_size;
  unsigned is_gl_texture;
  cl_GLenum gl_target;
  cl_GLint gl_miplevel;
  cl_GLuint gl_texture;
  CLeglDisplayKHR egl_display;
  CLeglImageKHR egl_image;
};

void
pocl_fill_memobj_image_metadata (cl_mem mem, const pocl_image_metadata_t *meta)
{
  mem->image_width = meta->desc->image_width;
  if (meta->desc->image_type == CL_MEM_OBJECT_IMAGE2D
      || meta->desc->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY
      || meta->desc->image_type == CL_MEM_OBJECT_IMAGE3D)
    mem->image_height = meta->desc->image_height;
  else
    mem->image_height = 0;
  if (meta->desc->image_type == CL_MEM_OBJECT_IMAGE3D)
    mem->image_depth = meta->desc->image_depth;
  else
    mem->image_depth = 0;
  if (meta->desc->image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY
      || meta->desc->image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY)
    mem->image_array_size = meta->desc->image_array_size;
  else
    mem->image_array_size = 0;
  mem->image_row_pitch = meta->row_pitch;
  mem->image_slice_pitch = meta->slice_pitch;
  mem->image_channel_data_type = meta->format->image_channel_data_type;
  mem->image_channel_order = meta->format->image_channel_order;
  mem->num_mip_levels = meta->desc->num_mip_levels;
  mem->num_samples = meta->desc->num_samples;
  mem->image_channels = meta->channels;
  mem->image_elem_size = meta->elem_size;
  mem->is_gl_texture = meta->is_gl_texture;
  if (meta->is_gl_texture)
    {
      mem->is_gl_acquired = 0;
      mem->target = meta->gl_target;
      mem->miplevel = meta->gl_miplevel;
      mem->texture = meta->gl_texture;
      mem->egl_display = meta->egl_display;
      mem->egl_image = meta->egl_image;
    }
}

static cl_int
pocl_image_creation_layout (pocl_image_metadata_t *meta, int external_layout,
                            size_t *size)
{
  const cl_image_desc *desc = meta->desc;
  const cl_mem_object_type type = desc->image_type;
  const int array = type == CL_MEM_OBJECT_IMAGE1D_ARRAY
                    || type == CL_MEM_OBJECT_IMAGE2D_ARRAY;
  const int has_height = type == CL_MEM_OBJECT_IMAGE2D
                         || type == CL_MEM_OBJECT_IMAGE2D_ARRAY
                         || type == CL_MEM_OBJECT_IMAGE3D;
  const int has_slices = pocl_image_has_slice_pitch (type);
  const size_t height = has_height ? desc->image_height : 1;
  const size_t slices = array ? desc->image_array_size
                       : type == CL_MEM_OBJECT_IMAGE3D ? desc->image_depth : 1;
  const size_t pixel = (size_t)meta->elem_size * meta->channels;

  const cl_channel_type channel_type = meta->format->image_channel_data_type;
  const int packed_raw = channel_type == CL_UNSIGNED_INT_RAW10_EXT
                         || channel_type == CL_UNSIGNED_INT_RAW12_EXT;
  size_t minimum_row, minimum_slice;
  if (!desc->image_width || !height || !slices || !pixel
      || !pocl_image_pixel_span (channel_type, pixel, desc->image_width,
                                 &minimum_row))
    return CL_INVALID_IMAGE_SIZE;

  /* Keep PoCL's legacy explicit scanline pitch for a 1D buffer image.
     The single logical row remains bounded by its associated backing buffer. */
  if (!external_layout && !meta->is_gl_texture && !desc->buffer
      && type != CL_MEM_OBJECT_IMAGE1D_BUFFER
      && (desc->image_row_pitch || desc->image_slice_pitch))
    return CL_INVALID_IMAGE_DESCRIPTOR;

  meta->row_pitch = desc->image_row_pitch ? desc->image_row_pitch : minimum_row;
  if (meta->row_pitch < minimum_row || (!packed_raw && meta->row_pitch % pixel))
    return CL_INVALID_IMAGE_DESCRIPTOR;
  if (__builtin_mul_overflow (meta->row_pitch, height, &minimum_slice))
    return CL_INVALID_IMAGE_SIZE;

  meta->slice_pitch = desc->image_slice_pitch
                          ? desc->image_slice_pitch
                          : has_slices ? minimum_slice : 0;
  if (meta->slice_pitch
      && (!has_slices || meta->slice_pitch < minimum_slice
          || meta->slice_pitch % meta->row_pitch))
    return CL_INVALID_IMAGE_DESCRIPTOR;

  if (__builtin_mul_overflow (has_slices ? meta->slice_pitch : minimum_slice,
                              slices, size))
    return CL_INVALID_IMAGE_SIZE;
  return CL_SUCCESS;
}

cl_int
pocl_image_required_bytes (const cl_image_format *format,
                           const cl_image_desc *desc, size_t *size)
{
  pocl_image_metadata_t meta = { .format = format, .desc = desc };
  pocl_get_image_information (format->image_channel_order,
                              format->image_channel_data_type,
                              &meta.channels, &meta.elem_size);
  return pocl_image_creation_layout (&meta, 1, size);
}

static int
pocl_device_accepts_image_buffer (cl_device_id device, cl_mem_object_type type)
{
  if (type == CL_MEM_OBJECT_IMAGE1D_BUFFER)
    return 1;
  const char *extensions = device->extensions;
  return extensions
         && (strstr (extensions, "cl_ext_image_from_buffer")
             || (type == CL_MEM_OBJECT_IMAGE2D
                 && pocl_image2d_buffer_enabled (device)));
}

static int
pocl_buffer_image_access_valid (cl_mem_flags backing, cl_mem_flags image)
{
  const cl_mem_flags kernel = CL_MEM_READ_WRITE | CL_MEM_READ_ONLY
                             | CL_MEM_WRITE_ONLY;
  const cl_mem_flags host = CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY
                           | CL_MEM_HOST_NO_ACCESS;
  const cl_mem_flags device_access = image & kernel;
  const cl_mem_flags host_access = image & host;
  if ((image & ~(kernel | host))
      || (device_access & (device_access - 1))
      || (host_access & (host_access - 1)))
    return 0;

  const cl_mem_flags kernel_rw = CL_MEM_READ_WRITE;
  if ((backing & CL_MEM_READ_ONLY)
      && (device_access & (kernel_rw | CL_MEM_WRITE_ONLY)))
    return 0;
  if ((backing & CL_MEM_WRITE_ONLY)
      && (device_access & (kernel_rw | CL_MEM_READ_ONLY)))
    return 0;
  if ((backing & CL_MEM_HOST_NO_ACCESS)
      && (host_access & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY)))
    return 0;
  return !((backing & CL_MEM_HOST_READ_ONLY && host_access & CL_MEM_HOST_WRITE_ONLY)
           || (backing & CL_MEM_HOST_WRITE_ONLY && host_access & CL_MEM_HOST_READ_ONLY));
}

cl_mem
pocl_create_image_internal (cl_context context, cl_mem_flags flags,
                            const cl_image_format *image_format,
                            const cl_image_desc *image_desc, void *host_ptr,
                            cl_int *errcode_ret,
                            cl_GLenum gl_target, cl_GLint gl_miplevel,
                            cl_GLuint gl_texture,
                            CLeglDisplayKHR egl_display,
                            CLeglImageKHR egl_image)
{
    cl_mem mem = NULL;
    unsigned i, num_devices_supporting_image = 0;
    size_t size = 0;
    int errcode = CL_SUCCESS;
    int *device_image_support = NULL;
    pocl_image_metadata_t meta
      = { image_format, image_desc,  0,          0,           0,        0, 0,
          gl_target,    gl_miplevel, gl_texture, egl_display, egl_image };
    cl_int image_type_idx;
    cl_mem_object_type image_type;

    POCL_GOTO_ERROR_COND ((!IS_CL_OBJECT_VALID (context)), CL_INVALID_CONTEXT);

    POCL_GOTO_ERROR_COND((image_format == NULL), CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);

    POCL_GOTO_ERROR_COND((image_desc == NULL), CL_INVALID_IMAGE_DESCRIPTOR);

    POCL_GOTO_ERROR_ON (
        (image_desc->num_mip_levels != 0 || image_desc->num_samples != 0),
        CL_INVALID_IMAGE_FORMAT_DESCRIPTOR,
        "Unimplemented: clCreateImage with image_desc->num_mip_levels != 0"
        " || image_desc->num_samples != 0 ");

    image_type = image_desc->image_type;
    image_type_idx = pocl_opencl_image_type_to_index (image_type);
    POCL_GOTO_ERROR_ON ((image_type_idx < 0),
                        CL_INVALID_VALUE, "unknown image type\n");

    /* CL_INVALID_IMAGE_SIZE if image dimensions specified in image_desc exceed
     * the minimum maximum image dimensions described in the table of allowed
     * values for param_name for clGetDeviceInfo FOR ALL DEVICES IN CONTEXT.
     */
    device_image_support = calloc (context->num_devices, sizeof (int));
    POCL_GOTO_ERROR_COND (!device_image_support, CL_OUT_OF_HOST_MEMORY);

#ifdef ENABLE_OPENGL_INTEROP
    meta.is_gl_texture
      |= (unsigned)((intptr_t)gl_target | (intptr_t)gl_miplevel
                    | (intptr_t)gl_texture);
#elif defined(ENABLE_EGL_INTEROP)
    meta.is_gl_texture
      |= (unsigned)((intptr_t)egl_display | (intptr_t)egl_image);
#endif

    const int buffer_backed = image_desc->buffer != NULL
                              || image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER;
    const cl_mem_flags kernel_access = CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY
        | CL_MEM_READ_WRITE | CL_MEM_KERNEL_READ_AND_WRITE;
    const cl_mem_flags access_flags
        = (buffer_backed && IS_CL_OBJECT_VALID (image_desc->buffer)
           && !(flags & kernel_access))
            ? flags | (image_desc->buffer->flags & kernel_access) : flags;
    POCL_GOTO_ERROR_COND (
        !pocl_image_format_supports_access (image_format, access_flags),
        CL_IMAGE_FORMAT_NOT_SUPPORTED);
    const pocl_image_access access = { image_type_idx, meta.is_gl_texture,
                                       access_flags };
    for (i = 0; i < context->num_devices; i++)
      {
        cl_device_id dev = context->devices[i];
        if (!dev->image_support || (*(dev->available) == CL_FALSE)
            || (buffer_backed && !pocl_device_accepts_image_buffer (dev,
                                                                    image_type)))
          continue;
        else
          {
            if (pocl_check_device_supports_image (
                  dev, image_format, image_desc, &access, &device_image_support[i])
                == CL_SUCCESS)
              {
                /* can't break here as we need device_image_support[]
                 * for all devices */
                ++num_devices_supporting_image;
              }
          }
      }
    POCL_GOTO_ERROR_ON ((num_devices_supporting_image == 0),
                        CL_INVALID_OPERATION,
                        "There are no devices in context that support this "
                        "image type + size \n");

    pocl_get_image_information (image_format->image_channel_order,
                                image_format->image_channel_data_type,
                                &meta.channels, &meta.elem_size);
    errcode = pocl_image_creation_layout (&meta, host_ptr != NULL, &size);
    if (errcode != CL_SUCCESS)
      {
        if (buffer_backed && errcode == CL_INVALID_IMAGE_DESCRIPTOR)
          errcode = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR;
        goto ERROR;
      }

    /* Create buffer and fill in missing parts */
    if (buffer_backed)
      {
        POCL_GOTO_ERROR_COND (!IS_CL_OBJECT_VALID (image_desc->buffer)
                              || image_desc->buffer->type != CL_MEM_OBJECT_BUFFER,
                              CL_INVALID_MEM_OBJECT);

        POCL_GOTO_ERROR_COND (image_desc->buffer->context != context,
                              CL_INVALID_CONTEXT);
        POCL_GOTO_ERROR_COND ((host_ptr != NULL), CL_INVALID_HOST_PTR);

        POCL_GOTO_ERROR_COND (
            !pocl_buffer_image_access_valid (image_desc->buffer->flags, flags),
            CL_INVALID_VALUE);

        int has_ext_backing = 0;
        for (i = 0; i < context->num_devices; ++i)
          {
            const char *extensions = context->devices[i]->extensions;
            has_ext_backing |= extensions
                               && strstr (extensions, "cl_ext_image_from_buffer");
          }
        POCL_GOTO_ERROR_COND (
            image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER && !has_ext_backing
                && image_desc->buffer->parent != NULL,
            CL_INVALID_MEM_OBJECT);
        POCL_GOTO_ERROR_ON ((image_desc->buffer->size < size),
                            image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER
                                    && !has_ext_backing
                                ? CL_INVALID_MEM_OBJECT : CL_INVALID_IMAGE_SIZE,
                            "Invalid buffer sizes: image_desc->buffer->size"
                            " %zu || Required size: %zu\n",
                            image_desc->buffer->size, size);

        cl_mem b = image_desc->buffer;
        const size_t pixel_bytes = meta.channels * meta.elem_size;
        const cl_channel_type channel_type = image_format->image_channel_data_type;
        const size_t base_alignment
            = (channel_type == CL_UNSIGNED_INT_RAW10_EXT
               || channel_type == CL_UNSIGNED_INT_RAW12_EXT)
                  ? 1 : pixel_bytes * POCL_IMAGE2D_BUFFER_BASE_ALIGNMENT_PIXELS;
        POCL_GOTO_ERROR_COND (
            (has_ext_backing || image_type == CL_MEM_OBJECT_IMAGE2D)
                && (b->origin % base_alignment
                    || ((b->flags & CL_MEM_USE_HOST_PTR)
                        && (uintptr_t)b->mem_host_ptr % base_alignment)),
            CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);

        mem = (cl_mem) calloc (1, sizeof (struct _cl_mem));
        POCL_GOTO_ERROR_COND ((mem == NULL), CL_OUT_OF_HOST_MEMORY);
        POCL_INIT_OBJECT (mem, context);

        mem->is_image = CL_TRUE;
        mem->type = image_type;
        mem->device_supports_this_image = device_image_support;
        device_image_support = NULL;
        mem->buffer = b;

        mem->size = size;
        mem->origin = 0;

        mem->context = context;

        mem->parent = b;
        mem->mem_host_ptr = b->mem_host_ptr;
        pocl_cl_mem_inherit_flags (mem, b, flags);
        pocl_fill_memobj_image_metadata (mem, &meta);

        /* Retain the buffer we're referencing */
        POname (clRetainMemObject) (b);

        POCL_MSG_PRINT_MEMORY ("Created Image:  %" PRId64
                               " (%p), Refbuffer: %" PRId64 " (%p) \n\n",
                               mem->id, mem, b->id, b);
      }
    else
      {
        int host_ptr_is_svm = CL_FALSE;

        if ((flags & CL_MEM_USE_HOST_PTR) && host_ptr != NULL)
          {
            pocl_raw_ptr *item
                = pocl_find_raw_ptr_with_vm_ptr (context, host_ptr);
            if (item)
              {
                POCL_GOTO_ERROR_ON ((item->size < size), CL_INVALID_BUFFER_SIZE,
                                    "The provided host_ptr is SVM pointer, "
                                    "but the allocated SVM size (%zu) is smaller "
                                    "then requested size (%zu)",
                                    item->size, size);
                host_ptr_is_svm = CL_TRUE;
              }
          }

        mem = pocl_create_memobject (
          context, flags, size, image_desc->image_type, &meta,
          &device_image_support, host_ptr, host_ptr_is_svm, &errcode);
        if (mem == NULL)
          goto ERROR;
      }

    TP_CREATE_IMAGE (context->id, mem->id);

    POCL_RETAIN_OBJECT (context);

    POCL_MSG_PRINT_MEMORY (
        "Created Image %" PRId64
        " (%p), HOST_PTR: %p, SIZE %zu RP %zu SP %zu FLAGS %u \n",
        mem->id, mem, mem->mem_host_ptr, size, mem->image_row_pitch,
        mem->image_slice_pitch, (unsigned)flags);

    POCL_ATOMIC_INC (image_c);

 ERROR:
   POCL_MEM_FREE (device_image_support);

   if (errcode_ret)
     {
       *errcode_ret = errcode;
     }

   return mem;
}

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateImage) (
    cl_context context, cl_mem_flags flags,
    const cl_image_format *image_format, const cl_image_desc *image_desc,
    void *host_ptr, cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_2
{
  return pocl_create_image_internal (context, flags, image_format, image_desc,
                                     host_ptr, errcode_ret,
                                     0, 0, 0, NULL, NULL);
}
POsym (clCreateImage)

CL_API_ENTRY cl_mem CL_API_CALL
POname(clCreateImageWithProperties)(cl_context                context,
                            const cl_mem_properties * properties,
                            cl_mem_flags              flags,
                            const cl_image_format *   image_format,
                            const cl_image_desc *     image_desc,
                            void *                    host_ptr,
                            cl_int *                  errcode_ret)
CL_API_SUFFIX__VERSION_3_0
{
  int errcode;

  /* pocl doesn't support any extra properties ATM */
  POCL_GOTO_ERROR_ON ((properties && properties[0] != 0), CL_INVALID_PROPERTY,
                      "PoCL doesn't support any properties on images yet\n");

  cl_mem mem_ret = POname (clCreateImage) (context, flags, image_format,
                                           image_desc, host_ptr, errcode_ret);

  if (mem_ret == NULL)
    return NULL;

  if (properties && properties[0] == 0)
    {
      mem_ret->num_properties = 1;
      mem_ret->properties[0] = 0;
    }

  return mem_ret;

ERROR:
  if (errcode_ret)
    {
      *errcode_ret = errcode;
    }
  return NULL;
}
POsym (clCreateImageWithProperties)
