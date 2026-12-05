/* OpenCL runtime library: command queue publication

   Copyright (c) 2012-2019 Pekka Jääskeläinen
                 2020-2024 PoCL Developers
                 2024 Pekka Jääskeläinen / Intel Finland Oy
                 2024 Henry Linjamäki / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include "pocl_cl.h"
#include "pocl_mem_management.h"
#include "pocl-queue-finish.h"
#include "pocl_semaphore.h"
#include "pocl_util.h"

static void
add_implicit_queue_dependencies (cl_command_queue command_queue,
                                 const _cl_command_node *node)
{
  cl_event event;
  cl_event event_to_enqueue = node->sync.event.event;
  /* In case of in-order queue, synchronize to the previously enqueued command,
     if available. */
  if (!(command_queue->properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    {
      POCL_MSG_PRINT_EVENTS ("In-order Q; adding event syncs\n");
      if (command_queue->join_on_next_enqueue)
        {
          DL_FOREACH (command_queue->events, event)
            pocl_create_event_sync (event, event_to_enqueue);
          command_queue->join_on_next_enqueue = CL_FALSE;
        }
      else if (command_queue->last_event.event)
        {
          pocl_create_event_sync (command_queue->last_event.event,
                                  event_to_enqueue);
        }
    }
  else if ((node->type == CL_COMMAND_BARRIER
            || node->type == CL_COMMAND_MARKER)
           && node->command.barrier.has_wait_list == 0)
    /* Command queue is out-of-order queue. If command type is a barrier, then
       synchronize to all previously enqueued commands to make sure they are
       executed before the barrier. */
    {
      POCL_MSG_PRINT_EVENTS ("Barrier; adding event syncs\n");
      DL_FOREACH (command_queue->events, event)
        {
          pocl_create_event_sync (event, event_to_enqueue);
        }
    }
}

/* The queue is locked and the node event is unlocked on entry. */
static void
pocl_command_enqueue_locked (cl_command_queue command_queue,
                             _cl_command_node *node)
{
  if (command_queue->device->mutable_host_queue_properties
      && node->sync.event.event->command_buffer == NULL)
    node->sync.event.event->profiling_available
      = (command_queue->properties & CL_QUEUE_PROFILING_ENABLE) != 0;

  add_implicit_queue_dependencies (command_queue, node);

  if (command_queue->barrier)
    pocl_create_event_sync (command_queue->barrier, node->sync.event.event);
  if (node->type == CL_COMMAND_BARRIER)
    command_queue->barrier = node->sync.event.event;
  if (pocl_is_semaphore_command (node->type))
    {
      pocl_release_semaphore_edges (node->command.semaphore);
      pocl_register_semaphore_command (node->command.semaphore);
    }
  pocl_queue_register_pending_event (command_queue, node->sync.event.event);

  POCL_MSG_PRINT_EVENTS ("Pushed Event %" PRIu64 " to CQ %" PRIu64 ".\n",
                         node->sync.event.event->id, command_queue->id);
  command_queue->last_event.event = node->sync.event.event;
  POCL_UNLOCK_OBJ (command_queue);
  /* Publish the actual in-order position before another enqueue may plan
   * migrations/version updates for any of this command's buffer roots. */
  pocl_release_command_buffer_locks (node);

  POCL_LOCK_OBJ (node->sync.event.event);
  assert (node->sync.event.event->status == CL_QUEUED);
  assert (command_queue == node->sync.event.event->queue);
  pocl_update_event_queued (node->sync.event.event);
  command_queue->device->ops->submit(node, command_queue);
  /* node->sync.event.event is unlocked by device_ops->submit */
}

void
pocl_command_enqueue (cl_command_queue command_queue, _cl_command_node *node)
{
  POCL_LOCK_OBJ (command_queue);
  pocl_command_enqueue_locked (command_queue, node);
}

cl_int
pocl_enqueue_semaphore_command (_cl_command_node *command,
                                const pocl_semaphore_dependencies *dependencies)
{
  cl_event event = command->sync.event.event;
  cl_command_queue queue = event->queue;
  POCL_LOCK_OBJ (queue);
  size_t implicit = queue->barrier != NULL;
  if (!(queue->properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE))
    implicit += queue->join_on_next_enqueue ? queue->command_count
                                            : queue->last_event.event != NULL;
  cl_int status = CL_OUT_OF_HOST_MEMORY;
  if (dependencies->count <= SIZE_MAX - implicit)
    status = pocl_reserve_semaphore_edges (command->command.semaphore,
                                            dependencies->count + implicit);
  if (status != CL_SUCCESS)
    {
      POCL_UNLOCK_OBJ (queue);
      return status;
    }
  for (cl_uint i = 0; i < dependencies->count; ++i)
    pocl_create_event_sync (dependencies->events[i], event);
  pocl_command_enqueue_locked (queue, command);
  return CL_SUCCESS;
}
