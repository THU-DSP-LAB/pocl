/* SPDX-License-Identifier: MIT */
#ifndef POCL_MUTABLE_DISPATCH_H
#define POCL_MUTABLE_DISPATCH_H

#include "pocl_cl.h"

#define POCL_MUTABLE_DISPATCH_ALL_FIELDS \
  (CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR | CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR \
   | CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR | CL_MUTABLE_DISPATCH_ARGUMENTS_KHR \
   | CL_MUTABLE_DISPATCH_EXEC_INFO_KHR)

typedef struct
{
  cl_uint dimensions;
  size_t offset[3];
  size_t global[3];
  size_t local[3];
  cl_bool explicit_local;
} pocl_dispatch_geometry;

typedef struct pocl_mutable_dispatch
{
  cl_kernel original;
  cl_mutable_dispatch_fields_khr fields;
  cl_bool has_handle;
  cl_bool assert_no_more_groups;
  size_t property_count;
  cl_command_properties_khr properties[5];
  size_t original_groups[3];
  pocl_dispatch_geometry geometry;
} pocl_mutable_dispatch;

typedef struct
{
  cl_uint dimensions;
  const size_t *offset;
  const size_t *global;
  const size_t *local;
  const cl_command_properties_khr *properties;
  cl_uint wait_count;
  const cl_sync_point_khr *waits;
  cl_sync_point_khr *sync_point;
  cl_mutable_command_khr *handle;
} pocl_recorded_dispatch;

typedef struct
{
  cl_command_buffer_khr buffer;
  cl_kernel kernel;
  cl_mutable_dispatch_fields_khr fields;
  const pocl_dispatch_geometry *geometry;
  cl_uint wait_count;
  const cl_sync_point_khr *waits;
} pocl_dispatch_prepare;

typedef struct
{
  cl_uint count;
  const cl_command_buffer_update_type_khr *types;
  const void **configs;
} pocl_dispatch_batch;

cl_int pocl_record_mutable_dispatch (cl_command_buffer_khr buffer,
                                    cl_kernel kernel,
                                    const pocl_recorded_dispatch *request);
cl_int pocl_prepare_mutable_dispatch (const pocl_dispatch_prepare *request,
                                     _cl_command_node **node);
cl_int pocl_update_dispatch_batch (cl_command_buffer_khr buffer,
                                   const pocl_dispatch_batch *batch);
cl_bool pocl_has_unset_dispatch_arguments (cl_command_buffer_khr buffer);
void pocl_release_mutable_dispatch (_cl_command_node *node);
void pocl_discard_recorded_dispatch (_cl_command_node *node);

void pocl_register_mutable_handle (_cl_command_node *node);
void pocl_unregister_mutable_handle (_cl_command_node *node);
cl_command_buffer_khr pocl_retain_mutable_handle_owner (
    cl_mutable_command_khr handle);

#endif
