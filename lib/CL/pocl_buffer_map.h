/* SPDX-License-Identifier: MIT */
#ifndef POCL_BUFFER_MAP_H
#define POCL_BUFFER_MAP_H

#include "pocl_cl.h"

typedef struct
{
  cl_command_queue queue;
  cl_mem buffer;
  cl_bool blocking;
  cl_map_flags flags;
  size_t offset, size;
  cl_uint wait_count;
  const cl_event *wait_list;
  cl_command_type event_type;
} pocl_buffer_map_request;

void *pocl_enqueue_map_buffer (const pocl_buffer_map_request *request,
                               cl_event *event, cl_int *errcode_ret);

cl_int pocl_check_map_objects (cl_command_queue queue, cl_mem view);
const char *pocl_map_access_error (cl_mem view, cl_map_flags flags);
cl_int pocl_register_mapping (cl_device_id device, cl_mem backing,
                              mem_mapping_t *mapping);
void pocl_rollback_mapping (cl_device_id device, cl_mem backing,
                            mem_mapping_t *mapping);

#endif
