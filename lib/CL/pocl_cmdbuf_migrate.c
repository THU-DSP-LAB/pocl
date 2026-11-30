/* SPDX-License-Identifier: MIT */

#include "pocl_cmdbuf_migrate.h"

#include "pocl_buffer_aliases.h"
#include "pocl_mem_management.h"
#include "pocl_migration_queues.h"
#include "utlist.h"

struct pocl_replay_buffer_access
{
  cl_mem buffer;
  cl_event before;
  _cl_command_node *download;
  _cl_command_node *upload;
  cl_bool read_only;
};

typedef struct
{
  cl_device_id device;
  unsigned index;
  cl_bool direct;
} migration_source;

static migration_source
find_source (cl_mem buffer, cl_device_id target)
{
  migration_source source = { 0 };
  int best_priority = 0;
  for (unsigned i = 0; i < buffer->context->num_devices; ++i)
    {
      cl_device_id device = buffer->context->devices[i];
      if (device == target
          || buffer->device_ptrs[device->global_mem_id].version
                 != buffer->latest_version)
        continue;

      int priority = device->ops->can_migrate_d2d == NULL
                         ? 0
                         : device->ops->can_migrate_d2d (target, device);
      if (source.device == NULL || priority > best_priority)
        {
          source = (migration_source){ .device = device,
                                       .index = i,
                                       .direct = priority > 0 };
          best_priority = priority;
        }
    }
  return source;
}

static _cl_command_node *
create_migration (cl_command_queue queue, cl_mem buffer,
                  const _cl_command_migrate *operation)
{
  pocl_buffer_migration_info *usage = NULL;
  if (pocl_append_buffer_usage (&usage, buffer, 1) != CL_SUCCESS)
    return NULL;

  _cl_command_node *node = NULL;
  cl_int status = pocl_create_command_struct (
      &node, queue, CL_COMMAND_MIGRATE_MEM_OBJECTS, NULL, 0, NULL, NULL);
  if (status != CL_SUCCESS)
    {
      pocl_discard_alias_migrations (usage);
      return NULL;
    }
  pocl_retain_migration_buffer_unlocked (buffer);
  node->migr_infos = usage;
  node->command.migrate = *operation;
  return node;
}

static cl_int
retain_host_memory (_cl_command_node *migration)
{
  if (pocl_alloc_or_retain_mem_host_ptr (migration->migr_infos->buffer) != 0)
    return CL_OUT_OF_HOST_MEMORY;
  migration->command.migrate.replay_owns_host_ptr = CL_TRUE;
  return CL_SUCCESS;
}

static cl_int
prepare_upload (pocl_replay_buffer_access *access, cl_command_queue queue,
                migration_source source)
{
  const _cl_command_migrate operation = {
    .type = source.direct ? ENQUEUE_MIGRATE_TYPE_D2D : ENQUEUE_MIGRATE_TYPE_H2D,
    .implicit = 1,
    .src_device = source.device,
    .migration_size = access->buffer->size,
    .num_buffers = 1,
  };
  access->upload = create_migration (queue, access->buffer, &operation);
  if (access->upload == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  return source.direct ? CL_SUCCESS : retain_host_memory (access->upload);
}

static cl_int
prepare_download (pocl_replay_buffer_access *access, cl_command_queue queue)
{
  const _cl_command_migrate operation = {
    .type = ENQUEUE_MIGRATE_TYPE_D2H,
    .implicit = 1,
    .migration_size = access->buffer->size,
    .num_buffers = 1,
  };
  access->download = create_migration (queue, access->buffer, &operation);
  if (access->download == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  return retain_host_memory (access->download);
}

static cl_command_queue
destination_migration_queue (cl_command_queue queue)
{
  for (unsigned i = 0; i < queue->context->num_devices; ++i)
    if (queue->context->devices[i] == queue->device)
      return pocl_migration_queue (queue, i);
  return NULL;
}

static cl_int
prepare_transfers (pocl_replay_buffer_access *access, cl_command_queue queue)
{
  cl_mem buffer = access->buffer;
  cl_device_id target = queue->device;
  if (buffer->device_ptrs[target->global_mem_id].version >= buffer->latest_version)
    return CL_SUCCESS;

  migration_source source = find_source (buffer, target);
  if (!source.direct && buffer->mem_host_ptr_version != buffer->latest_version)
    {
      if (source.device == NULL)
        return CL_OUT_OF_RESOURCES;
      cl_int status = prepare_download (
          access, pocl_migration_queue (queue, source.index));
      if (status != CL_SUCCESS)
        return status;
    }

  return prepare_upload (access, destination_migration_queue (queue), source);
}

static inline cl_event
migration_event (_cl_command_node *node)
{
  return node == NULL ? NULL : node->sync.event.event;
}

static cl_int
prepare_buffer_access (pocl_cmdbuf_replay *replay,
                       pocl_replay_buffer_access *access,
                       cl_command_queue queue)
{
  cl_mem buffer = access->buffer;
  POCL_LOCK_OBJ (buffer);
  access->before = buffer->last_updater;
  if (access->before != NULL)
    POname (clRetainEvent) (access->before);
  cl_int status = prepare_transfers (access, queue);
  POCL_UNLOCK_OBJ (buffer);
  if (status != CL_SUCCESS)
    return status;

  cl_event ready = replay->nodes[POCL_REPLAY_READY]->sync.event.event;
  cl_event download = migration_event (access->download);
  cl_event upload = migration_event (access->upload);
  if (upload == NULL)
    {
      if (access->before != NULL
          && access->before->command_type == CL_COMMAND_MIGRATE_MEM_OBJECTS)
        return pocl_replay_add_edge (replay, access->before, ready);
      return CL_SUCCESS;
    }

  /* Coherence transfers fulfill the published buffer version even if the
     application's wait list later fails. The ready event joins both paths. */
  cl_event first = download == NULL ? upload : download;
  status = pocl_replay_add_edge (replay, access->before, first);
  if (status == CL_SUCCESS && download != NULL)
    status = pocl_replay_add_edge (replay, download, upload);
  if (status == CL_SUCCESS)
    status = pocl_replay_add_edge (replay, upload, ready);
  return status;
}

static cl_int
prepare_buffer_accesses (pocl_replay_memory *memory,
                         pocl_cmdbuf_replay *replay, cl_command_queue queue)
{
  pocl_buffer_migration_info *entry;
  size_t count = 0;
  LL_FOREACH (memory->aliases, entry)
    ++count;
  memory->buffers = calloc (count, sizeof (*memory->buffers));
  if (count != 0 && memory->buffers == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  LL_FOREACH (memory->aliases, entry)
    {
      pocl_replay_buffer_access *access = &memory->buffers[memory->count++];
      access->buffer = entry->buffer;
      access->read_only = entry->read_only;
      cl_int status = prepare_buffer_access (replay, access, queue);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

cl_int
pocl_prepare_replay_memory (pocl_replay_memory *memory,
                             pocl_cmdbuf_replay *replay, cl_command_queue queue)
{
  if (replay->memory_use == NULL)
    return CL_SUCCESS;
  if (!pocl_preallocate_buffers (queue->device, replay->memory_use))
    return CL_OUT_OF_RESOURCES;
  cl_int status = pocl_prepare_migration_queues (queue);
  if (status != CL_SUCCESS)
    return status;
  memory->roots = pocl_lock_buffer_roots (replay->memory_use, &status);
  if (status != CL_SUCCESS)
    return status;
  memory->aliases = pocl_buffer_alias_migrations (replay->memory_use, &status);
  if (status != CL_SUCCESS)
    return status;
  return prepare_buffer_accesses (memory, replay, queue);
}

static void
publish_buffer_use (const pocl_replay_buffer_access *access,
                    cl_event completion)
{
  cl_event migration = migration_event (access->upload);
  if (access->read_only && migration == NULL)
    return;
  cl_mem buffer = access->buffer;
  cl_event updater = access->read_only ? migration : completion;
  POname (clRetainEvent) (updater);
  POCL_LOCK_OBJ (buffer);
  pocl_mem_identifier *device_copy
      = &buffer->device_ptrs[completion->queue->device->global_mem_id];
  if (access->download != NULL)
    buffer->mem_host_ptr_version = buffer->latest_version;
  if (migration != NULL)
    device_copy->version = buffer->latest_version;
  if (!access->read_only)
    buffer->latest_version = ++device_copy->version;
  cl_event old = buffer->last_updater;
  buffer->last_updater = updater;
  POCL_UNLOCK_OBJ (buffer);
  if (old != NULL)
    POname (clReleaseEvent) (old);
}

void
pocl_commit_replay_memory (pocl_replay_memory *memory, cl_event completion)
{
  for (size_t i = 0; i < memory->count; ++i)
    publish_buffer_use (&memory->buffers[i], completion);
}

void
pocl_collect_replay_migration_queues (const pocl_replay_memory *memory,
                                     pocl_replay_queues *queues)
{
  for (size_t i = 0; i < memory->count; ++i)
    {
      const pocl_replay_buffer_access *access = &memory->buffers[i];
      if (access->download != NULL)
        pocl_add_replay_queue (queues, migration_event (access->download)->queue);
      if (access->upload != NULL)
        pocl_add_replay_queue (queues, migration_event (access->upload)->queue);
    }
}

static cl_int
stage_migration (cl_event event, pocl_cmdbuf_replay *replay,
                 pocl_replay_queues *queues)
{
  if (event == NULL)
    return CL_SUCCESS;
  cl_int status = pocl_stage_replay_order (replay, queues, event);
  if (status == CL_SUCCESS)
    status = pocl_prepare_replay_event (event);
  return status;
}

cl_int
pocl_stage_replay_migrations (const pocl_replay_memory *memory,
                              pocl_cmdbuf_replay *replay,
                              pocl_replay_queues *queues)
{
  for (size_t i = 0; i < memory->count; ++i)
    {
      const pocl_replay_buffer_access *access = &memory->buffers[i];
      cl_int status = stage_migration (migration_event (access->download), replay,
                                        queues);
      if (status == CL_SUCCESS)
        status = stage_migration (migration_event (access->upload), replay, queues);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

void
pocl_register_replay_migrations (const pocl_replay_memory *memory)
{
  for (size_t i = 0; i < memory->count; ++i)
    {
      const pocl_replay_buffer_access *access = &memory->buffers[i];
      if (access->download != NULL)
        pocl_register_replay_event (migration_event (access->download));
      if (access->upload != NULL)
        pocl_register_replay_event (migration_event (access->upload));
    }
}

static void
submit_migration (_cl_command_node **migration)
{
  if (*migration == NULL)
    return;
  pocl_submit_replay_command (*migration);
  *migration = NULL;
}

void
pocl_submit_replay_migrations (pocl_replay_memory *memory)
{
  pocl_unlock_buffer_roots (memory->roots);
  memory->roots = NULL;
  for (size_t i = 0; i < memory->count; ++i)
    {
      submit_migration (&memory->buffers[i].download);
      submit_migration (&memory->buffers[i].upload);
    }
}

void
pocl_discard_replay_memory (pocl_replay_memory *memory)
{
  pocl_unlock_buffer_roots (memory->roots);
  for (size_t i = 0; i < memory->count; ++i)
    {
      const pocl_replay_buffer_access *access = &memory->buffers[i];
      pocl_discard_unqueued_command (access->download);
      pocl_discard_unqueued_command (access->upload);
      if (access->before != NULL)
        POname (clReleaseEvent) (access->before);
    }
  pocl_discard_alias_migrations (memory->aliases);
  free (memory->buffers);
}
