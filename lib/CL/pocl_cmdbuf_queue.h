/* SPDX-License-Identifier: MIT */

#ifndef POCL_CMDBUF_QUEUE_H
#define POCL_CMDBUF_QUEUE_H

#include "pocl_cmdbuf_replay.h"

typedef struct
{
  cl_command_queue queue;
  cl_event last;
} pocl_replay_queue;

typedef struct
{
  pocl_replay_queue *items;
  size_t count;
} pocl_replay_queues;

void pocl_add_replay_queue (pocl_replay_queues *queues, cl_command_queue queue);
void pocl_lock_replay_queues (pocl_replay_queues *queues);
void pocl_unlock_replay_queues (const pocl_replay_queues *queues);
cl_int pocl_stage_replay_order (pocl_cmdbuf_replay *replay,
                               pocl_replay_queues *queues, cl_event event);
void pocl_set_replay_queue_tail (pocl_replay_queues *queues, cl_event event);
void pocl_publish_replay_queue_order (const pocl_replay_queues *queues);

cl_int pocl_prepare_replay_event (cl_event event);
void pocl_register_replay_event (cl_event event);
void pocl_submit_replay_command (_cl_command_node *node);

#endif
