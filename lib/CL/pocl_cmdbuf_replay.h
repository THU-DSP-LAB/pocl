/* SPDX-License-Identifier: MIT */

#ifndef POCL_CMDBUF_REPLAY_H
#define POCL_CMDBUF_REPLAY_H

#include "pocl_util.h"

enum { POCL_REPLAY_GATE, POCL_REPLAY_READY, POCL_REPLAY_FIRST_COMMAND };

typedef struct
{
  cl_uint count;
  const cl_event *events;
} pocl_event_wait_list;

typedef struct
{
  cl_event before;
  cl_event after;
  pocl_event_sync_storage storage;
} pocl_replay_edge;

typedef struct
{
  _cl_command_node **nodes;
  size_t count;
  pocl_replay_edge *edges;
  size_t edge_count;
  size_t edge_capacity;
  pocl_buffer_migration_info *memory_use;
} pocl_cmdbuf_replay;

cl_int pocl_replay_add_edge (pocl_cmdbuf_replay *replay, cl_event before,
                             cl_event after);

typedef struct
{
  cl_uint queue_count;
  const cl_command_queue *queues;
  pocl_event_wait_list wait_list;
  cl_event *output;
} pocl_cmdbuf_submission;

cl_int pocl_enqueue_command_buffer_replay (
    cl_command_buffer_khr buffer, const pocl_cmdbuf_submission *submission);

#endif
