/* SPDX-License-Identifier: MIT */
#ifndef POCL_COMMAND_CREATE_H
#define POCL_COMMAND_CREATE_H

#include "pocl_cl.h"

typedef struct
{
  cl_command_queue queue;
  cl_mem buffer;
  cl_command_type node_type;
  cl_command_type event_type;
  cl_bool read_only;
  cl_uint wait_count;
  const cl_event *wait_list;
} pocl_buffer_command_request;

typedef struct
{
  cl_int status;
  _cl_command_node *node;
} pocl_buffer_command_result;

pocl_buffer_command_result
pocl_create_buffer_command (pocl_buffer_command_request request, cl_event *event);
#endif
