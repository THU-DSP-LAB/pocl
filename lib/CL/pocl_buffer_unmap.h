/* SPDX-License-Identifier: MIT */
#ifndef POCL_BUFFER_UNMAP_H
#define POCL_BUFFER_UNMAP_H

#include "pocl_cl.h"

typedef struct
{
  cl_command_queue queue;
  cl_mem buffer;
  void *mapped_ptr;
  cl_command_type event_type;
  cl_uint wait_count;
  const cl_event *wait_list;
} pocl_buffer_unmap_request;

cl_int pocl_enqueue_unmap_buffer (pocl_buffer_unmap_request request,
                                 cl_event *event);
#endif
