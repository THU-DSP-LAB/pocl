/* SPDX-License-Identifier: MIT */
#ifndef POCL_SVM_FILL_H
#define POCL_SVM_FILL_H

#include "pocl_cl.h"

typedef struct
{
  cl_command_buffer_khr command_buffer;
  cl_command_queue queue;
  cl_command_type event_type;
  void *svm_ptr;
  const void *pattern;
  size_t size;
  size_t pattern_size;
  cl_uint wait_count;
  const cl_event *event_wait_list;
  const cl_sync_point_khr *sync_point_wait_list;
} pocl_svm_fill_request;

cl_int pocl_svm_memfill_common (pocl_svm_fill_request request, cl_event *event,
                               cl_sync_point_khr *sync_point);
#endif
