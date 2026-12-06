/* SPDX-License-Identifier: MIT */
#ifndef POCL_BUFFER_FILL_H
#define POCL_BUFFER_FILL_H

#include "pocl_cl.h"

typedef struct
{
  cl_command_buffer_khr command_buffer;
  cl_command_queue queue;
  cl_mem buffer;
  const void *pattern;
  size_t pattern_size;
  size_t offset;
  size_t size;
  cl_uint wait_count;
  const cl_event *event_wait_list;
  const cl_sync_point_khr *sync_point_wait_list;
} pocl_buffer_fill_request;

typedef struct
{
  cl_int status;
  _cl_command_node *node;
} pocl_buffer_fill_result;

pocl_buffer_fill_result
pocl_prepare_buffer_fill (pocl_buffer_fill_request request, cl_event *event);

#endif
