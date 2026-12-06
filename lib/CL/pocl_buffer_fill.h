/* SPDX-License-Identifier: MIT */
#ifndef POCL_BUFFER_FILL_H
#define POCL_BUFFER_FILL_H

#include "pocl_command_create.h"

typedef struct
{
  cl_command_buffer_khr command_buffer;
  cl_command_queue queue;
  cl_mem buffer;
  cl_command_type event_type;
  const void *pattern;
  size_t pattern_size;
  size_t offset;
  size_t size;
  cl_uint wait_count;
  const cl_event *event_wait_list;
  const cl_sync_point_khr *sync_point_wait_list;
} pocl_buffer_fill_request;

pocl_buffer_command_result
pocl_prepare_buffer_fill (pocl_buffer_fill_request request, cl_event *event);

#endif
