/* SPDX-License-Identifier: MIT */

#include "pocl-queue-finish.h"
#include "pocl_cmdbuf_queue.h"
#include "utlist.h"

void
pocl_add_replay_queue (pocl_replay_queues *queues, cl_command_queue queue)
{
  for (size_t i = 0; i < queues->count; ++i)
    if (queues->items[i].queue == queue)
      return;
  queues->items[queues->count++] = (pocl_replay_queue){ .queue = queue };
}

static int
compare_queues (const void *a, const void *b)
{
  const pocl_replay_queue *left = a;
  const pocl_replay_queue *right = b;
  return (left->queue->id > right->queue->id)
         - (left->queue->id < right->queue->id);
}

void
pocl_lock_replay_queues (pocl_replay_queues *queues)
{
  qsort (queues->items, queues->count, sizeof (*queues->items), compare_queues);
  for (size_t i = 0; i < queues->count; ++i)
    POCL_LOCK_OBJ (queues->items[i].queue);
}

void
pocl_unlock_replay_queues (const pocl_replay_queues *queues)
{
  for (size_t i = queues->count; i > 0; --i)
    POCL_UNLOCK_OBJ (queues->items[i - 1].queue);
}

static pocl_replay_queue *
find_replay_queue (pocl_replay_queues *queues, cl_command_queue queue)
{
  for (size_t i = 0; i < queues->count; ++i)
    if (queues->items[i].queue == queue)
      return &queues->items[i];
  assert (!"replay did not reserve a queue");
  return NULL;
}

static cl_int
stage_in_order_edges (pocl_cmdbuf_replay *replay,
                       const pocl_replay_queue *entry, cl_event event)
{
  cl_command_queue queue = entry->queue;
  if (queue->properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)
    return CL_SUCCESS;
  if (entry->last != NULL)
    return pocl_replay_add_edge (replay, entry->last, event);
  if (!queue->join_on_next_enqueue)
    return pocl_replay_add_edge (replay, queue->last_event.event, event);
  cl_event prior;
  DL_FOREACH (queue->events, prior)
    {
      cl_int status = pocl_replay_add_edge (replay, prior, event);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

cl_int
pocl_stage_replay_order (pocl_cmdbuf_replay *replay,
                         pocl_replay_queues *queues, cl_event event)
{
  pocl_replay_queue *queue = find_replay_queue (queues, event->queue);
  cl_int status = stage_in_order_edges (replay, queue, event);
  if (status == CL_SUCCESS)
    status = pocl_replay_add_edge (replay, queue->queue->barrier, event);
  if (status == CL_SUCCESS)
    queue->last = event;
  return status;
}

void
pocl_set_replay_queue_tail (pocl_replay_queues *queues, cl_event event)
{
  find_replay_queue (queues, event->queue)->last = event;
}

void
pocl_publish_replay_queue_order (const pocl_replay_queues *queues)
{
  for (size_t i = 0; i < queues->count; ++i)
    {
      const pocl_replay_queue *entry = &queues->items[i];
      cl_command_queue queue = entry->queue;
      if (!(queue->properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE))
        queue->join_on_next_enqueue = CL_FALSE;
      queue->last_event.event = entry->last;
    }
}

cl_int
pocl_prepare_replay_event (cl_event event)
{
  cl_command_queue queue = event->queue;
  event->profiling_available
      = (queue->properties & CL_QUEUE_PROFILING_ENABLE) != 0;
  return queue->device->ops->prepare_event == NULL
             ? CL_SUCCESS
             : queue->device->ops->prepare_event (event);
}

void
pocl_register_replay_event (cl_event event)
{
  cl_command_queue queue = event->queue;
  pocl_queue_register_pending_event (queue, event);
}

void
pocl_submit_replay_command (_cl_command_node *node)
{
  cl_event event = node->sync.event.event;
  cl_command_queue queue = event->queue;
  POCL_LOCK_OBJ (event);
  pocl_update_event_queued (event);
  queue->device->ops->submit (node, queue);
}
