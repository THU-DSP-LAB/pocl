/* OpenCL runtime library: context device setup

   Copyright (c) 2012-2019 Pekka Jääskeläinen
                 2020-2024 PoCL Developers
                 2024 Pekka Jääskeläinen / Intel Finland Oy
                 2024 Henry Linjamäki / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include "pocl_cl.h"
#include "pocl_image_layout.h"
#include "pocl_shared.h"
#include "pocl_util.h"

static void
image_format_union (const cl_image_format *dev_formats,
                    cl_uint               num_dev_formats,
                    cl_image_format       **context_formats,
                    cl_uint               *num_context_formats)
{
  if ((dev_formats == NULL) || (num_dev_formats == 0))
    return;

  if ((*num_context_formats == 0) || (*context_formats == NULL))
    {
      // alloc & copy
      *context_formats = (cl_image_format *)malloc (sizeof (cl_image_format)
                                                    * num_dev_formats);
      memcpy (*context_formats, dev_formats,
              sizeof (cl_image_format) * num_dev_formats);
      *num_context_formats = num_dev_formats;
    }
  else
    {
      // realloc & merge
      cl_uint i, j;
      cl_uint ncf = *num_context_formats;
      size_t size = sizeof (cl_image_format) * (num_dev_formats + ncf);
      cl_image_format *ctf
          = (cl_image_format *)realloc (*context_formats, size);
      assert (ctf);
      for (i = 0; i < num_dev_formats; ++i)
        {
          for (j = 0; j < ncf; ++j)
            if (memcmp (ctf + j, dev_formats + i, sizeof (cl_image_format))
                == 0)
              break;
          if (j < ncf)
            {
              // format already in context, skip
              continue;
            }
          else
            {
              memcpy (ctf + ncf, dev_formats + i, sizeof (cl_image_format));
              ++ncf;
            }
        }
      *context_formats = ctf;
      *num_context_formats = ncf;
    }
}

static void
pocl_collect_context_image_formats (cl_context context, cl_device_id dev)
{
  for (unsigned index = 0; index < NUM_OPENCL_IMAGE_TYPES; ++index)
    {
      image_format_union (dev->image_formats[index],
                          dev->num_image_formats[index],
                          &context->image_formats[index],
                          &context->num_image_formats[index]);
      const pocl_image_formats rw
          = pocl_image_device_formats (dev, index, CL_MEM_KERNEL_READ_AND_WRITE);
      image_format_union (rw.entries, rw.count,
                          &context->image_rw_formats[index],
                          &context->num_image_rw_formats[index]);
      cl_image_format **read_write_mem = &context->image_read_write_mem_formats[index];
      cl_uint *read_write_count = &context->num_image_read_write_mem_formats[index];
      image_format_union (dev->image_formats[index], dev->num_image_formats[index],
                          read_write_mem, read_write_count);
      image_format_union (rw.entries, rw.count, read_write_mem, read_write_count);
    }
}

typedef struct
{
  cl_command_queue queue;
  cl_int status;
} context_queue_result;

static context_queue_result
create_context_queue (cl_context context, cl_device_id device)
{
  const struct pocl_device_ops *ops = device->ops;
  cl_int status = CL_SUCCESS;
  if (ops->init_context)
    status = ops->init_context (device, context);
  if (status != CL_SUCCESS)
    return (context_queue_result){ NULL, status };

  cl_command_queue_properties properties = CL_QUEUE_HIDDEN
                                          | CL_QUEUE_PROFILING_ENABLE;
  properties |= device->on_host_queue_props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
  cl_command_queue queue
      = POname (clCreateCommandQueue) (context, device, properties, &status);
  if (queue != NULL)
    {
      queue->user_refcount = 0;
      return (context_queue_result){ queue, CL_SUCCESS };
    }

  if (ops->free_context)
    ops->free_context (device, context);
  return (context_queue_result){ NULL, status };
}

/* The context owns this unpublished queue prefix. Release the queues before
   their backend contexts. The public creation error path sees the cleared slots. */
static void
rollback_context_queues (cl_context context, unsigned initialized)
{
  while (initialized != 0)
    {
      --initialized;
      cl_command_queue queue = context->default_queues[initialized];
      cl_device_id device = context->devices[initialized];
      context->default_queues[initialized] = NULL;
      PoCLReleaseCommandQueue (queue);
      if (device->ops->free_context)
        device->ops->free_context (device, context);
    }

  for (unsigned i = 0; i < NUM_OPENCL_IMAGE_TYPES; ++i)
    {
      POCL_MEM_FREE (context->image_rw_formats[i]);
      POCL_MEM_FREE (context->image_read_write_mem_formats[i]);
    }
}

static cl_bool
prefer_svm_device (cl_device_id preferred, cl_device_id candidate)
{
  return candidate->svm_allocation_priority > 0
         && (preferred == NULL
             || preferred->svm_allocation_priority
                    < candidate->svm_allocation_priority);
}

/* Update the new context while it is still exclusively owned by its creator. */
static void
collect_device_properties (cl_context context, cl_device_id device)
{
  if (prefer_svm_device (context->svm_allocdev, device))
    {
      context->svm_allocdev = device;
      if (device->ops->usm_alloc && device->ops->usm_free)
        context->usm_allocdev = device;
    }

  context->min_buffer_alignment
      = min (context->min_buffer_alignment, device->mem_base_addr_align);
  context->max_mem_alloc_size
      = max (context->max_mem_alloc_size, device->max_mem_alloc_size);
  if (device->image_support == CL_TRUE)
    pocl_collect_context_image_formats (context, device);
  if (strstr (device->extensions, "cl_ext_buffer_device_address") != NULL)
    context->no_devices_support_bda = CL_FALSE;
}

int
pocl_setup_context (cl_context context)
{
  assert (context->default_queues);
  /* The arrays of the unpublished context start zeroed. */
  context->no_devices_support_bda = CL_TRUE;
  context->min_buffer_alignment = context->devices[0]->mem_base_addr_align;

  for (unsigned i = 0; i < context->num_devices; ++i)
    {
      cl_device_id device = context->devices[i];
      collect_device_properties (context, device);
      const context_queue_result created = create_context_queue (context, device);
      if (created.status != CL_SUCCESS)
        {
          rollback_context_queues (context, i);
          POCL_RETURN_ERROR (created.status,
                             "Could not create the default context queue\n");
        }
      context->default_queues[i] = created.queue;
    }

  assert (context->min_buffer_alignment > 0);
  return CL_SUCCESS;
}
