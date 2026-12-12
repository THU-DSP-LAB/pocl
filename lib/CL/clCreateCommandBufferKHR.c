/* OpenCL runtime library: clCreateCommandBufferKHR()

   Copyright (c) 2022-2024 Jan Solanti / Tampere University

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

#include "pocl_host_witness.h"
#include "pocl_cl.h"
#include "pocl_debug.h"
#include "pocl_util.h"
#include "pocl_shared.h"

#include <CL/cl_ext.h>

typedef struct
{
  cl_command_buffer_flags_khr flags;
  cl_mutable_dispatch_asserts_khr asserts;
  cl_uint count;
  cl_bool has_asserts;
} creation_properties;

static cl_int
validate_queue (cl_command_queue queue)
{
  if (!IS_CL_OBJECT_VALID (queue) || queue->device == NULL
      || queue->context == NULL)
    return CL_INVALID_COMMAND_QUEUE;
  return CL_SUCCESS;
}

static cl_int
validate_legacy_queues (cl_uint count, const cl_command_queue *queues)
{
  for (cl_uint i = 0; i < count; ++i)
    {
      cl_int status = validate_queue (queues[i]);
      if (status != CL_SUCCESS)
        return status;
      if (count > 1
          && strstr (queues[i]->device->extensions,
                     CL_KHR_COMMAND_BUFFER_MULTI_DEVICE_EXTENSION_NAME)
                 == NULL)
        return CL_INVALID_VALUE;
      if (queues[i]->context != queues[0]->context)
        return CL_INVALID_COMMAND_QUEUE;
    }

  for (cl_uint i = 0; i < count; ++i)
    {
      cl_device_id device = queues[i]->device;
      if (device->cmdbuf_capabilities
          & CL_COMMAND_BUFFER_CAPABILITY_MULTIPLE_QUEUE_KHR)
        continue;
      for (cl_uint j = 0; j < i; ++j)
        if (queues[j]->device == device)
          return CL_INCOMPATIBLE_COMMAND_QUEUE_KHR;
    }
  return CL_SUCCESS;
}

static cl_int
read_creation_properties (creation_properties *parsed,
                          const cl_command_buffer_properties_khr *list)
{
  const cl_command_buffer_flags_khr valid_flags
      = CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR | CL_COMMAND_BUFFER_MUTABLE_KHR;
  const cl_mutable_dispatch_asserts_khr valid_asserts
      = CL_MUTABLE_DISPATCH_ASSERT_NO_ADDITIONAL_WORK_GROUPS_KHR;
  cl_bool found_flags = CL_FALSE;
  for (; list != NULL && list[0] != 0; list += 2)
    {
      switch (list[0])
        {
        case CL_COMMAND_BUFFER_FLAGS_KHR:
          if (found_flags || (list[1] & ~valid_flags))
            return CL_INVALID_VALUE;
          found_flags = CL_TRUE;
          parsed->flags = list[1];
          break;
        case CL_COMMAND_BUFFER_MUTABLE_DISPATCH_ASSERTS_KHR:
          if (parsed->has_asserts || (list[1] & ~valid_asserts))
            return CL_INVALID_VALUE;
          parsed->has_asserts = CL_TRUE;
          parsed->asserts = list[1];
          break;
        default:
          return CL_INVALID_VALUE;
        }
      ++parsed->count;
    }
  return CL_SUCCESS;
}

static cl_int
validate_creation_flags (cl_device_id device,
                         const creation_properties *parsed)
{
  if ((parsed->flags & CL_COMMAND_BUFFER_MUTABLE_KHR)
      && device->cmdbuf_mutable_dispatch_capabilities == 0)
    return CL_INVALID_PROPERTY;
  if (device->cmdbuf_khr_1_0
      && (parsed->flags & CL_COMMAND_BUFFER_SIMULTANEOUS_USE_KHR)
      && !(device->cmdbuf_capabilities
           & CL_COMMAND_BUFFER_CAPABILITY_SIMULTANEOUS_USE_KHR))
    return CL_INVALID_PROPERTY;
  if (device->cmdbuf_khr_1_0 && parsed->has_asserts
      && device->cmdbuf_mutable_dispatch_capabilities == 0)
    return CL_INVALID_PROPERTY;
  return CL_SUCCESS;
}

static cl_int
validate_creation (cl_uint count, const cl_command_queue *queues,
                   const creation_properties *parsed)
{
  if (count == 0 || queues == NULL)
    return CL_INVALID_VALUE;
  cl_int status = validate_queue (queues[0]);
  if (status != CL_SUCCESS)
    return status;

  cl_device_id device = queues[0]->device;
  if (device->cmdbuf_khr_1_0)
    return count == 1 ? validate_creation_flags (device, parsed)
                      : CL_INVALID_VALUE;

  status = validate_legacy_queues (count, queues);
  if (status != CL_SUCCESS)
    return status;
  for (cl_uint i = 0; i < count; ++i)
    {
      device = queues[i]->device;
      status = validate_creation_flags (device, parsed);
      if (status != CL_SUCCESS)
        return status;
      const cl_command_queue_properties properties = queues[i]->properties;
      const cl_command_queue_properties supported
          = device->cmdbuf_supported_properties;
      const cl_command_queue_properties required
          = device->cmdbuf_required_properties;
      if ((supported && (properties & ~supported))
          || (properties & required) != required)
        return CL_INCOMPATIBLE_COMMAND_QUEUE_KHR;
    }
  return CL_SUCCESS;
}

typedef struct
{
  cl_uint count;
  const cl_command_queue *items;
} creation_queues;

static cl_command_buffer_khr
allocate_command_buffer (const creation_queues *queues,
                         const cl_command_buffer_properties_khr *properties,
                         const creation_properties *parsed)
{
  cl_command_queue first = queues->items[0];
  cl_command_buffer_khr buffer = calloc (1, sizeof (*buffer));
  if (buffer == NULL)
    return NULL;

  size_t property_size = (2 * parsed->count + 1) * sizeof (*properties);
  buffer->queues = calloc (queues->count, sizeof (*buffer->queues));
  buffer->data = calloc (first->context->num_devices, sizeof (*buffer->data));
  if (properties != NULL)
    buffer->properties = malloc (property_size);
  if (buffer->queues == NULL || buffer->data == NULL
      || (properties != NULL && buffer->properties == NULL))
    {
      free (buffer->queues);
      free (buffer->data);
      free (buffer->properties);
      free (buffer);
      return NULL;
    }

  POCL_INIT_OBJECT (buffer, first);
  POCL_INIT_LOCK (buffer->mutex);
  buffer->state = CL_COMMAND_BUFFER_STATE_RECORDING_KHR;
  buffer->num_queues = queues->count;
  buffer->num_properties = parsed->count;
  buffer->is_mutable = (parsed->flags & CL_COMMAND_BUFFER_MUTABLE_KHR) != 0;
  buffer->assert_no_more_wgs = parsed->asserts != 0;
  if (properties != NULL)
    memcpy (buffer->properties, properties, property_size);
  for (cl_uint i = 0; i < queues->count; ++i)
    {
      cl_command_queue queue = queues->items[i];
      PoCLRetainCommandQueue (queue);
      buffer->queues[i] = queue;
      buffer->is_multi_device |= queue->device != first->device;
    }
  return buffer;
}

CL_API_ENTRY cl_command_buffer_khr CL_API_CALL
POname (clCreateCommandBufferKHR) (
    cl_uint num_queues, const cl_command_queue *queues,
    const cl_command_buffer_properties_khr *properties,
    cl_int *errcode_ret) CL_API_SUFFIX__VERSION_1_2
{
  creation_properties parsed = { 0 };
  cl_int status = read_creation_properties (&parsed, properties);
  if (status == CL_SUCCESS)
    status = validate_creation (num_queues, queues, &parsed);

  cl_command_buffer_khr buffer = NULL;
  if (status == CL_SUCCESS)
    {
      const creation_queues list = { .count = num_queues, .items = queues };
      buffer = allocate_command_buffer (&list, properties, &parsed);
      if (buffer == NULL)
        status = CL_OUT_OF_HOST_MEMORY;
    }
  if (errcode_ret != NULL)
    *errcode_ret = status;
  POCL_WITNESS ("count=%u queues=%d props=%u flags=0x%llx status=%d",
                num_queues, queues != NULL, parsed.count,
                (unsigned long long)parsed.flags, status);
  return buffer;
}
POsym (clCreateCommandBufferKHR)
