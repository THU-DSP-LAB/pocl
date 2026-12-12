/* SPDX-License-Identifier: MIT */
#include "pocl_mutable_dispatch.h"
#include "pocl_cmdbuf.h"
#include "pocl_host_witness.h"
#include "pocl_mem_management.h"
#include "pocl_shared.h"
#include "pocl_util.h"

static cl_int
validate_dispatch_fields (const cl_command_properties_khr *property,
                          cl_mutable_dispatch_fields_khr supported)
{
  if (!supported)
    return CL_INVALID_VALUE;
  if (property[1] & ~POCL_MUTABLE_DISPATCH_ALL_FIELDS)
    {
      POCL_WITNESS ("reason=invalid_fields property=0x%llx fields=0x%llx status=%d",
                    (unsigned long long)property[0],
                    (unsigned long long)property[1], CL_INVALID_VALUE);
      return CL_INVALID_VALUE;
    }
  return (property[1] & ~supported) ? CL_INVALID_OPERATION : CL_SUCCESS;
}

static cl_int
record_property (pocl_mutable_dispatch *dispatch,
                 const cl_command_properties_khr *property,
                 cl_mutable_dispatch_fields_khr supported)
{
  for (size_t i = 0; i < dispatch->property_count; i += 2)
    if (dispatch->properties[i] == property[0])
      return CL_INVALID_VALUE;

  const cl_mutable_dispatch_asserts_khr no_groups
      = CL_MUTABLE_DISPATCH_ASSERT_NO_ADDITIONAL_WORK_GROUPS_KHR;
  switch (property[0])
    {
    case CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR:
      {
        cl_int status = validate_dispatch_fields (property, supported);
        if (status != CL_SUCCESS)
          return status;
        dispatch->fields = property[1];
        break;
      }
    case CL_MUTABLE_DISPATCH_ASSERTS_KHR:
      if (!supported || (property[1] & ~no_groups))
        return CL_INVALID_VALUE;
      dispatch->assert_no_more_groups |= (property[1] & no_groups) != 0;
      break;
    default:
      POCL_WITNESS ("reason=unknown_property property=0x%llx status=%d",
                    (unsigned long long)property[0], CL_INVALID_VALUE);
      return CL_INVALID_VALUE;
    }
  dispatch->properties[dispatch->property_count++] = property[0];
  dispatch->properties[dispatch->property_count++] = property[1];
  return CL_SUCCESS;
}

static cl_int
read_dispatch_properties (pocl_mutable_dispatch *dispatch,
                          cl_command_buffer_khr buffer,
                          const pocl_recorded_dispatch *request)
{
  cl_device_id device = buffer->queues[0]->device;
  cl_mutable_dispatch_fields_khr supported
      = device->cmdbuf_mutable_dispatch_capabilities;
  dispatch->fields = supported;
  dispatch->assert_no_more_groups = buffer->assert_no_more_wgs;
  const cl_command_properties_khr *property = request->properties;
  for (; property != NULL && *property != 0; property += 2)
    {
      cl_int status = record_property (dispatch, property, supported);
      if (status != CL_SUCCESS)
        return status;
    }
  if (request->properties != NULL)
    dispatch->properties[dispatch->property_count++] = 0;
  if (dispatch->assert_no_more_groups && request->local == NULL)
    return CL_INVALID_VALUE;
  if (!buffer->is_mutable)
    dispatch->fields = 0;
  return CL_SUCCESS;
}

static void
capture_geometry (pocl_dispatch_geometry *geometry,
                  const pocl_recorded_dispatch *request)
{
  geometry->dimensions = request->dimensions;
  geometry->explicit_local = request->local != NULL;
  size_t bytes = request->dimensions * sizeof (size_t);
  if (request->offset != NULL)
    memcpy (geometry->offset, request->offset, bytes);
  if (request->global != NULL)
    memcpy (geometry->global, request->global, bytes);
  if (request->local != NULL)
    memcpy (geometry->local, request->local, bytes);
}

cl_int
pocl_prepare_mutable_dispatch (const pocl_dispatch_prepare *request,
                               _cl_command_node **node)
{
  cl_device_id device = request->buffer->queues[0]->device;
  cl_ulong local_bytes = 0;
  cl_int status = POname (clGetKernelWorkGroupInfo) (
      request->kernel, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof (local_bytes),
      &local_bytes, NULL);
  if (status != CL_SUCCESS)
    return status;
  if (local_bytes > device->local_mem_size)
    return CL_OUT_OF_RESOURCES;

  const pocl_dispatch_geometry *shape = request->geometry;
  status = pocl_ndrange_kernel_common (
      request->buffer, request->buffer->queues[0], request->fields,
      request->kernel, request->kernel->dyn_arguments, shape->dimensions,
      shape->offset, shape->global, shape->explicit_local ? shape->local : NULL,
      request->wait_count, NULL, NULL, request->waits, NULL, node);
  return status;
}

cl_bool
pocl_has_unset_dispatch_arguments (cl_command_buffer_khr buffer)
{
  for (const _cl_command_node *node = buffer->cmds; node; node = node->next)
    if (node->type == CL_COMMAND_NDRANGE_KERNEL)
      {
        const _cl_command_run *run = &node->command.run;
        for (cl_uint i = 0; i < run->kernel->meta->num_args; ++i)
          if (!run->arguments[i].is_set)
            return CL_TRUE;
      }
  return CL_FALSE;
}

void
pocl_release_mutable_dispatch (_cl_command_node *node)
{
  if (node->mutable_dispatch == NULL)
    return;
  POname (clReleaseKernel) (node->mutable_dispatch->original);
  POCL_MEM_FREE (node->mutable_dispatch);
}

void
pocl_discard_recorded_dispatch (_cl_command_node *node)
{
  if (node == NULL)
    return;
  pocl_release_mutable_dispatch (node);
  pocl_ndrange_node_cleanup (node);
  pocl_mem_manager_free_command (node);
}

static cl_int
capture_dispatch (pocl_mutable_dispatch *dispatch,
                  cl_command_buffer_khr buffer,
                  const pocl_recorded_dispatch *request)
{
  if (request->dimensions < 1 || request->dimensions > 3)
    return CL_INVALID_WORK_DIMENSION;
  cl_int status = read_dispatch_properties (dispatch, buffer, request);
  if (status != CL_SUCCESS)
    return status;
  capture_geometry (&dispatch->geometry, request);
  dispatch->has_handle = request->handle != NULL;
  return CL_SUCCESS;
}

static cl_int
insert_dispatch (_cl_command_node *node, pocl_mutable_dispatch *dispatch,
                 const pocl_recorded_dispatch *request)
{
  memcpy (dispatch->original_groups, node->command.run.pc.num_groups,
          sizeof (dispatch->original_groups));
  node->mutable_dispatch = dispatch;
  POname (clRetainKernel) (dispatch->original);
  cl_int status = pocl_cmdbuf_record_command (
      node->cmd_buffer, node, request->sync_point);
  if (status != CL_SUCCESS)
    pocl_discard_recorded_dispatch (node);
  else if (request->handle != NULL)
    *request->handle = node;
  return status;
}

cl_int
pocl_record_mutable_dispatch (cl_command_buffer_khr buffer, cl_kernel kernel,
                              const pocl_recorded_dispatch *request)
{
  pocl_mutable_dispatch *dispatch = calloc (1, sizeof (*dispatch));
  if (dispatch == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  cl_int status = capture_dispatch (dispatch, buffer, request);
  cl_kernel captured = NULL;
  if (status == CL_SUCCESS)
    captured = POname (clCloneKernel) (kernel, &status);
  if (captured == NULL)
    {
      free (dispatch);
      return status;
    }

  dispatch->original = kernel;
  const pocl_dispatch_prepare prep = {
    buffer, captured, dispatch->fields, &dispatch->geometry,
    request->wait_count, request->waits
  };
  _cl_command_node *node = NULL;
  status = pocl_prepare_mutable_dispatch (&prep, &node);
  POname (clReleaseKernel) (captured);
  if (status != CL_SUCCESS)
    {
      free (dispatch);
      return status;
    }
  node->cmd_buffer = buffer;
  return insert_dispatch (node, dispatch, request);
}
