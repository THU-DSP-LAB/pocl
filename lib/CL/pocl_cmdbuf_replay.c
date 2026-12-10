/* SPDX-License-Identifier: MIT */

#include "pocl_cmdbuf_replay.h"

#include "pocl_buffer_aliases.h"
#include "pocl_cmdbuf_migrate.h"
#include "pocl_cmdbuf_profiling.h"
#include "pocl_mem_management.h"
#include "utlist.h"

static cl_int
reserve_replay_edge (pocl_cmdbuf_replay *replay)
{
  if (replay->edge_count < replay->edge_capacity)
    return CL_SUCCESS;
  const size_t initial_capacity = 16;
  if (replay->edge_capacity > SIZE_MAX / (2 * sizeof (*replay->edges)))
    return CL_OUT_OF_RESOURCES;
  size_t capacity = max (initial_capacity, 2 * replay->edge_capacity);
  pocl_replay_edge *edges = realloc (replay->edges, capacity * sizeof (*edges));
  if (edges == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  replay->edges = edges;
  replay->edge_capacity = capacity;
  return CL_SUCCESS;
}

cl_int
pocl_replay_add_edge (pocl_cmdbuf_replay *replay, cl_event before,
                      cl_event after)
{
  if (before == NULL)
    return CL_SUCCESS;
  cl_int status = reserve_replay_edge (replay);
  if (status != CL_SUCCESS)
    return status;
  pocl_replay_edge edge = { .before = before, .after = after };
  status = pocl_reserve_event_sync (&edge.storage);
  if (status != CL_SUCCESS)
    return status;
  replay->edges[replay->edge_count++] = edge;
  return CL_SUCCESS;
}

static void
pocl_commit_replay_edges (pocl_cmdbuf_replay *replay)
{
  for (size_t i = 0; i < replay->edge_count; ++i)
    {
      pocl_replay_edge *edge = &replay->edges[i];
      pocl_commit_event_sync (edge->before, edge->after, &edge->storage);
    }
}

static cl_event
event_at (const pocl_cmdbuf_replay *replay, size_t index)
{
  return replay->nodes[index]->sync.event.event;
}

static cl_int
add_range_dependencies (pocl_cmdbuf_replay *replay, size_t first,
                        size_t target)
{
  for (size_t i = first; i < target; ++i)
    {
      cl_int status = pocl_replay_add_edge (replay, event_at (replay, i),
                                           event_at (replay, target));
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

static cl_int
add_sync_point_dependencies (pocl_cmdbuf_replay *replay,
                             const _cl_command_node *recorded,
                             size_t index)
{
  const cl_uint count = recorded->sync.syncpoint.num_sync_points_in_wait_list;
  const cl_sync_point_khr *points = recorded->sync.syncpoint.sync_point_wait_list;
  for (cl_uint i = 0; i < count; ++i)
    {
      assert (points[i] > 0 && points[i] < index - 1);
      cl_int status = pocl_replay_add_edge (replay, event_at (replay, points[i] + 1),
                                           event_at (replay, index));
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

typedef struct
{
  size_t index;
  size_t last_barrier;
} replay_position;

static cl_int
add_recorded_dependencies (pocl_cmdbuf_replay *replay,
                            const _cl_command_node *recorded,
                            const replay_position *position)
{
  size_t index = position->index;
  cl_int status = add_sync_point_dependencies (replay, recorded, index);
  if (status != CL_SUCCESS)
    return status;
  if (recorded->sync.syncpoint.queue_in_order)
    return pocl_replay_add_edge (replay, event_at (replay, index - 1),
                                 event_at (replay, index));
  if (recorded->type == CL_COMMAND_BARRIER
      && !recorded->command.barrier.has_wait_list)
    return add_range_dependencies (replay, POCL_REPLAY_READY, index);

  return pocl_replay_add_edge (replay, event_at (replay, position->last_barrier),
                               event_at (replay, index));
}

static cl_int
collect_buffer_accesses (pocl_cmdbuf_replay *replay,
                         const _cl_command_node *recorded)
{
  pocl_buffer_migration_info *entry;
  LL_FOREACH (recorded->migr_infos, entry)
    {
      cl_int status
          = pocl_append_buffer_usage (&replay->memory_use, entry->buffer,
                                      entry->read_only);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

static cl_int
build_replay_commands (pocl_cmdbuf_replay *replay,
                       cl_command_buffer_khr buffer, cl_command_queue queue)
{
  replay_position pos = { .index = POCL_REPLAY_FIRST_COMMAND,
                          .last_barrier = POCL_REPLAY_READY };
  _cl_command_node *recorded;
  LL_FOREACH (buffer->cmds, recorded)
    {
      _cl_command_node **node = &replay->nodes[pos.index];
      cl_int status = pocl_create_command_struct (
          node, queue, recorded->type, NULL, 0, NULL, NULL);
      if (status == CL_SUCCESS)
        status = pocl_copy_command_node (*node, recorded);
      if (status == CL_SUCCESS)
        status = add_recorded_dependencies (replay, recorded, &pos);
      if (status == CL_SUCCESS)
        status = collect_buffer_accesses (replay, recorded);
      if (status != CL_SUCCESS)
        return status;
      if (recorded->type == CL_COMMAND_BARRIER)
        pos.last_barrier = pos.index;
      ++pos.index;
    }
  return CL_SUCCESS;
}

static cl_int
prepare_gate_and_ready (pocl_cmdbuf_replay *replay, cl_command_queue queue)
{
  cl_int status = pocl_create_command_struct (
      &replay->nodes[POCL_REPLAY_GATE], queue, CL_COMMAND_MARKER, NULL, 0,
      NULL, NULL);
  if (status == CL_SUCCESS)
    status = pocl_create_command_struct (
        &replay->nodes[POCL_REPLAY_READY], queue, CL_COMMAND_MARKER, NULL, 0,
        NULL, NULL);
  if (status == CL_SUCCESS)
    status = pocl_replay_add_edge (replay, event_at (replay, POCL_REPLAY_GATE),
                                  event_at (replay, POCL_REPLAY_READY));
  return status;
}

static cl_int
pocl_prepare_command_buffer_replay (pocl_cmdbuf_replay *replay,
                                     cl_command_buffer_khr buffer,
                                     cl_command_queue queue)
{
  assert (buffer->num_queues == 1);
  size_t commands = buffer->num_syncpoints;
  const size_t metadata_nodes = POCL_REPLAY_FIRST_COMMAND + 1;
  if (commands > SIZE_MAX / sizeof (*replay->nodes) - metadata_nodes)
    return CL_OUT_OF_RESOURCES;
  replay->count = commands + metadata_nodes;
  replay->nodes = calloc (replay->count, sizeof (*replay->nodes));
  if (replay->nodes == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  cl_int status = prepare_gate_and_ready (replay, queue);
  if (status == CL_SUCCESS)
    status = build_replay_commands (replay, buffer, queue);
  if (status != CL_SUCCESS)
    return status;
  size_t tail = replay->count - 1;
  status = pocl_create_command_struct (
      &replay->nodes[tail], queue, CL_COMMAND_COMMAND_BUFFER_KHR, NULL, 0,
      NULL, NULL);
  if (status == CL_SUCCESS)
    status = add_range_dependencies (replay, POCL_REPLAY_READY, tail);
  return status;
}

static void
pocl_discard_command_buffer_replay (pocl_cmdbuf_replay *replay)
{
  for (size_t i = 0; i < replay->edge_count; ++i)
    pocl_free_event_sync (&replay->edges[i].storage);
  if (replay->nodes != NULL)
    for (size_t i = 0; i < replay->count; ++i)
      pocl_discard_unqueued_command (replay->nodes[i]);
  pocl_discard_alias_migrations (replay->memory_use);
  free (replay->edges);
  free (replay->nodes);
}

static cl_int
pocl_prepare_replay_waits (pocl_cmdbuf_replay *replay,
                            const pocl_event_wait_list *wait_list)
{
  cl_event gate = event_at (replay, POCL_REPLAY_GATE);
  for (cl_uint i = 0; i < wait_list->count; ++i)
    {
      cl_int status = pocl_replay_add_edge (replay, wait_list->events[i], gate);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

static cl_int
prepare_graph_events (const pocl_cmdbuf_replay *replay)
{
  for (size_t i = 0; i < replay->count; ++i)
    {
      cl_int status = pocl_prepare_replay_event (event_at (replay, i));
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

static void
pocl_register_replay (const pocl_cmdbuf_replay *replay)
{
  for (size_t i = 0; i < replay->count; ++i)
    pocl_register_replay_event (event_at (replay, i));
}

static void
pocl_submit_replay (pocl_cmdbuf_replay *replay)
{
  for (size_t i = 0; i < replay->count; ++i)
    {
      pocl_submit_replay_command (replay->nodes[i]);
      replay->nodes[i] = NULL;
    }
}

static cl_int
validate_replay_queue (cl_command_queue recorded, cl_command_queue execution)
{
  if (!IS_CL_OBJECT_VALID (execution) || execution->device == NULL
      || execution->context == NULL)
    return CL_INVALID_COMMAND_QUEUE;
  if (execution->context != recorded->context)
    return CL_INVALID_CONTEXT;
  POCL_RETURN_ERROR_ON (execution->device != recorded->device, CL_INVALID_DEVICE,
                        "Execution queue targets a different device than the recorded queue\n");
  cl_command_queue_properties properties = POCL_ATOMIC_LOAD (execution->properties);
  cl_command_queue_properties required = execution->device->cmdbuf_required_properties;
  cl_command_queue_properties supported = execution->device->cmdbuf_supported_properties;
  if ((properties & required) != required || (properties & ~supported))
    return CL_INCOMPATIBLE_COMMAND_QUEUE_KHR;
  return CL_SUCCESS;
}

static cl_int
capture_replay (pocl_cmdbuf_replay *replay, cl_command_buffer_khr buffer,
                cl_command_queue queue)
{
  POCL_LOCK (buffer->mutex);
  cl_int status = CL_INVALID_OPERATION;
  if (buffer->state == CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR)
    status = buffer->pending == CL_UINT_MAX
                 ? CL_OUT_OF_RESOURCES
                 : pocl_prepare_command_buffer_replay (replay, buffer, queue);
  if (status == CL_SUCCESS)
    {
      pocl_buffer_migration_info *entry;
      LL_FOREACH (replay->memory_use, entry)
        POname (clRetainMemObject) (entry->buffer);
      POname (clRetainCommandBufferKHR) (buffer);
      ++buffer->pending;
    }
  POCL_UNLOCK (buffer->mutex);
  return status;
}

typedef struct
{
  pocl_cmdbuf_replay graph;
  pocl_replay_memory memory;
  cl_command_buffer_khr buffer;
} replay_instance;

static void
publish_replay (replay_instance *instance, pocl_replay_queues *queues,
                cl_event *output)
{
  pocl_cmdbuf_replay *graph = &instance->graph;
  _cl_command_node *last = graph->nodes[graph->count - 1];
  cl_event event = last->sync.event.event;
  event->command_buffer = instance->buffer;
  event->reset_command_buffer = 1;
  last->migr_infos = graph->memory_use;
  graph->memory_use = NULL;
  pocl_commit_replay_edges (graph);
  pocl_commit_replay_memory (&instance->memory, event);
  pocl_register_replay_migrations (&instance->memory);
  pocl_register_replay (graph);
  /* The execution queue's ordering includes the whole replay. */
  pocl_set_replay_queue_tail (queues, event);
  pocl_publish_replay_queue_order (queues);
  if (output != NULL)
    {
      POname (clRetainEvent) (event);
      *output = event;
    }
}

static cl_int
stage_replay (replay_instance *instance, pocl_replay_queues *queues,
              const pocl_cmdbuf_submission *submission)
{
  pocl_cmdbuf_replay *graph = &instance->graph;
  cl_event gate = event_at (graph, POCL_REPLAY_GATE);
  cl_int status
      = validate_replay_queue (instance->buffer->queues[0], gate->queue);
  if (status == CL_SUCCESS)
    status = pocl_prepare_replay_waits (graph, &submission->wait_list);
  if (status == CL_SUCCESS)
    status = pocl_stage_replay_order (graph, queues, gate);
  if (status == CL_SUCCESS)
    status = pocl_stage_replay_migrations (&instance->memory, graph, queues);
  if (status == CL_SUCCESS)
    status = prepare_graph_events (graph);

  if (status == CL_SUCCESS)
    status = pocl_prepare_replay_profiling (graph);
  return status;
}

static cl_int
enqueue_replay (replay_instance *instance, cl_command_queue queue,
                const pocl_cmdbuf_submission *submission)
{
  pocl_cmdbuf_replay *graph = &instance->graph;
  cl_int status = pocl_prepare_replay_memory (&instance->memory, graph, queue);
  if (status != CL_SUCCESS)
    return status;

  size_t queue_capacity = (size_t)queue->context->num_devices + 1;
  pocl_replay_queues queues = { .items = calloc (queue_capacity,
                                                 sizeof (*queues.items)) };
  if (queues.items == NULL)
    return CL_OUT_OF_HOST_MEMORY;
  pocl_add_replay_queue (&queues, queue);
  pocl_collect_replay_migration_queues (&instance->memory, &queues);
  pocl_lock_replay_queues (&queues);
  status = stage_replay (instance, &queues, submission);
  if (status == CL_SUCCESS)
    publish_replay (instance, &queues, submission->output);
  pocl_unlock_replay_queues (&queues);
  free (queues.items);
  if (status == CL_SUCCESS)
    {
      pocl_submit_replay_migrations (&instance->memory);
      pocl_submit_replay (graph);
    }
  return status;
}

static void
release_captured_replay (pocl_cmdbuf_replay *replay, cl_command_buffer_khr buffer)
{
  pocl_buffer_migration_info *entry;
  LL_FOREACH (replay->memory_use, entry)
    POname (clReleaseMemObject) (entry->buffer);
  POCL_LOCK (buffer->mutex);
  --buffer->pending;
  POCL_UNLOCK (buffer->mutex);
  POname (clReleaseCommandBufferKHR) (buffer);
}

cl_int
pocl_enqueue_command_buffer_replay (cl_command_buffer_khr buffer,
                                    const pocl_cmdbuf_submission *submission)
{
  if ((submission->queue_count == 0) != (submission->queues == NULL)
      || submission->queue_count > 1)
    return CL_INVALID_VALUE;
  cl_command_queue recorded = buffer->queues[0];
  cl_command_queue queue = submission->queues ? submission->queues[0] : recorded;
  cl_int status = validate_replay_queue (recorded, queue);
  if (status == CL_SUCCESS)
    status = pocl_check_event_wait_list (queue, submission->wait_list.count,
                                         submission->wait_list.events);
  if (status != CL_SUCCESS)
    return status;

  replay_instance instance = { .buffer = buffer };
  status = capture_replay (&instance.graph, buffer, queue);
  if (status == CL_SUCCESS)
    {
      status = enqueue_replay (&instance, queue, submission);
      pocl_discard_replay_memory (&instance.memory);
      if (status != CL_SUCCESS)
        release_captured_replay (&instance.graph, buffer);
    }
  pocl_discard_command_buffer_replay (&instance.graph);
  return status;
}
