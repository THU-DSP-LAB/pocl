/* SPDX-License-Identifier: MIT */

#ifndef POCL_CMDBUF_MIGRATE_H
#define POCL_CMDBUF_MIGRATE_H

#include "pocl_cmdbuf_queue.h"

typedef struct pocl_replay_buffer_access pocl_replay_buffer_access;

typedef struct
{
  pocl_buffer_migration_info *roots;
  pocl_buffer_migration_info *aliases;
  pocl_replay_buffer_access *buffers;
  size_t count;
} pocl_replay_memory;

cl_int pocl_prepare_replay_memory (pocl_replay_memory *memory,
                                   pocl_cmdbuf_replay *replay,
                                   cl_command_queue queue);
void pocl_collect_replay_migration_queues (const pocl_replay_memory *memory,
                                           pocl_replay_queues *queues);
cl_int pocl_stage_replay_migrations (const pocl_replay_memory *memory,
                                     pocl_cmdbuf_replay *replay,
                                     pocl_replay_queues *queues);
void pocl_register_replay_migrations (const pocl_replay_memory *memory);
void pocl_commit_replay_memory (pocl_replay_memory *memory,
                                cl_event completion);
void pocl_submit_replay_migrations (pocl_replay_memory *memory);
void pocl_discard_replay_memory (pocl_replay_memory *memory);

#endif
