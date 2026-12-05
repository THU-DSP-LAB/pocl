/* OpenCL runtime library: command payload and event retirement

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

#include "pocl_util.h"
#include "pocl-queue-finish.h"
#include "pocl_cmdbuf_profiling.h"
#include "pocl_compiler_macros.h"
#include "pocl_image_util.h"
#include "pocl_mem_management.h"
#include "pocl_semaphore.h"
#include "pocl_shared.h"
#include "pocl_timing.h"
#include "utlist.h"

static void
pocl_remove_mapping_locked (cl_device_id dev, cl_mem backing,
                            mem_mapping_t *mapping)
{
  if (dev->ops->free_mapping_ptr)
    dev->ops->free_mapping_ptr (dev->data,
                                &backing->device_ptrs[dev->global_mem_id],
                                backing, mapping);
  DL_DELETE (backing->mappings, mapping);
  --backing->map_count;
  if (mapping->map_pending)
    mapping->unmap_finished = CL_TRUE;
  else
    free (mapping);
}

static void
pocl_unmap_command_finished (cl_device_id dev, _cl_command_t *cmd)
{
  cl_mem backing = POCL_MEM_BS (cmd->unmap.buffer);
  POCL_LOCK_OBJ (backing);
  assert (cmd->unmap.mapping->unmap_requested);
  pocl_remove_mapping_locked (dev, backing, cmd->unmap.mapping);
  POCL_UNLOCK_OBJ (backing);
}

void
pocl_cancel_unmap (cl_device_id dev, cl_mem backing, mem_mapping_t *mapping)
{
  POCL_LOCK_OBJ (backing);
  const int failed = mapping->command_failed;
  if (failed)
    pocl_remove_mapping_locked (dev, backing, mapping);
  else
    mapping->unmap_requested = 0;
  POCL_UNLOCK_OBJ (backing);
  if (failed)
    POname (clReleaseMemObject) (backing);
}

static void
pocl_finish_tracked_map (_cl_command_node *node, cl_int status)
{
  cl_mem backing = POCL_MEM_BS (node->command.map.buffer);
  mem_mapping_t *mapping = node->command.map.mapping;
  POCL_LOCK_OBJ (backing);
  mapping->map_pending = CL_FALSE;
  if (mapping->unmap_finished)
    {
      free (mapping);
      POCL_UNLOCK_OBJ (backing);
      return;
    }
  POCL_ATOMIC_STORE (mapping->command_failed, status < CL_COMPLETE);
  const cl_bool discard = mapping->command_failed && !mapping->unmap_requested;
  if (discard)
    pocl_remove_mapping_locked (node->device, backing, mapping);
  POCL_UNLOCK_OBJ (backing);
  if (discard)
    POname (clReleaseMemObject) (backing);
}

void
pocl_ndrange_node_cleanup (_cl_command_node *node)
{
  if (node == NULL)
    return;
  _cl_command_run *run = &node->command.run;
  if (run->owns_opaque_argument_refs)
    pocl_kernel_opaque_argument_refs (run, CL_FALSE);
  if (run->arguments)
    for (cl_uint i = 0; i < run->kernel->meta->num_args; ++i)
      pocl_aligned_free (run->arguments[i].value);
  POCL_MEM_FREE (run->arguments);
  if (run->kernel != NULL)
    POname (clReleaseKernel) (run->kernel);
}


/* Note: this must be kept in sync with pocl_copy_command_node */
static void pocl_free_event_node (_cl_command_node *node, cl_int status)
{
  pocl_release_replay_profiling (node->sync.event.event);
  if (node->type == CL_COMMAND_MIGRATE_MEM_OBJECTS
      && node->command.migrate.replay_owns_host_ptr)
    {
      cl_mem buffer = node->migr_infos->buffer;
      POCL_LOCK_OBJ (buffer);
      pocl_release_mem_host_ptr (buffer);
      POCL_UNLOCK_OBJ (buffer);
    }

  switch (node->type)
    {
    case CL_COMMAND_NDRANGE_KERNEL:
    case CL_COMMAND_TASK:
      pocl_ndrange_node_cleanup (node);
      break;

    case CL_COMMAND_FILL_BUFFER:
      pocl_aligned_free (node->command.memfill.pattern);
      break;

    case CL_COMMAND_SVM_MEMFILL:
      pocl_aligned_free (node->command.svm_fill.pattern);
      break;

    case CL_COMMAND_SVM_MEMFILL_RECT_POCL:
      pocl_aligned_free (node->command.svm_fill_rect.pattern);
      break;

    case CL_COMMAND_NATIVE_KERNEL:
      POCL_MEM_FREE (node->command.native.bindings);
      POCL_MEM_FREE (node->command.native.args);
      break;

    case CL_COMMAND_MAP_BUFFER:
      if (!node->command.map.blocking
          && !node->command.map.buffer->mem_host_ptr_is_svm)
        break;
      POCL_FALLTHROUGH;
    case CL_COMMAND_MAP_IMAGE:
      pocl_finish_tracked_map (node, status);
      break;

    case CL_COMMAND_UNMAP_MEM_OBJECT:
      pocl_unmap_command_finished (node->device, &node->command);
      break;

    case CL_COMMAND_SVM_MIGRATE_MEM:
      for (cl_uint i = 0; i < node->command.svm_migrate.num_svm_pointers; ++i)
        if (node->command.svm_migrate.backings[i] != NULL)
          POname (clReleaseMemObject) (node->command.svm_migrate.backings[i]);
      POCL_MEM_FREE (node->command.svm_migrate.backings);
      POCL_MEM_FREE (node->command.svm_migrate.sizes);
      POCL_MEM_FREE (node->command.svm_migrate.svm_pointers);
      break;

    case CL_COMMAND_SEMAPHORE_SIGNAL_KHR:
    case CL_COMMAND_SEMAPHORE_WAIT_KHR:
      pocl_release_semaphore_command (node->command.semaphore);
      break;

    case CL_COMMAND_SVM_FREE:
      POCL_MEM_FREE (node->command.svm_free.svm_pointers);
      break;
    }
  pocl_mem_manager_free_command (node);
}

void
pocl_discard_unqueued_command (_cl_command_node *node)
{
  if (node == NULL)
    return;
  cl_event event = node->sync.event.event;
  assert (event->wait_list == NULL && event->notify_list == NULL);
  event->command = NULL;
  pocl_free_event_node (node, CL_OUT_OF_RESOURCES);
  POname (clReleaseEvent) (event);
}


typedef struct
{
  cl_command_queue queue;
  cl_command_buffer_khr command_buffer;
  _cl_command_node *node;
  cl_int status;
  cl_bool semaphore;
  cl_bool active;
} pocl_event_finish_state;

typedef struct
{
  pocl_semaphore_command *semaphore_wakeups;
  cl_bool notify_command_queue;
} pocl_event_finish_notifications;

/* Older backend hooks read the requested timing phase from the event.
   Present it only while holding the event lock, then restore the pending
   status before taking any action that can expose it to another owner. */
static void
pocl_update_terminal_timing (cl_event event, cl_int status)
{
  cl_device_id device = event->queue->device;
  if (event->profiling_available && !device->has_own_timer)
    event->time_end = pocl_gettimemono_ns ();
  if (device->ops->update_event == NULL)
    return;

  const cl_int previous_status = event->status;
  event->status = status;
  device->ops->update_event (device, event);
  event->status = previous_status;
}

static void
pocl_capture_terminal_metadata (cl_event event, cl_int status)
{
  pocl_update_terminal_timing (event, status);
  pocl_record_replay_profiling (event, status);
  pocl_trace_event_update (event, status);
}

static pocl_event_finish_state
pocl_prepare_event_finish (cl_event event, cl_int status)
{
  cl_command_queue queue = event->queue;
  pocl_event_finish_state state = { .queue = queue, .status = status };
  POCL_LOCK_OBJ (queue);
  POCL_LOCK_OBJ (event);
  if (event->status > CL_COMPLETE && !event->completion_in_progress)
    {
      POCL_RETAIN_OBJECT_UNLOCKED (queue);
      event->completion_in_progress = CL_TRUE;
      state.active = CL_TRUE;
      state.node = event->command;
      state.command_buffer = event->command_buffer;
      state.semaphore
        = state.node != NULL && pocl_is_semaphore_command (event->command_type);
      if (!state.semaphore)
        pocl_capture_terminal_metadata (event, status);
      event->command = NULL;
    }
  POCL_UNLOCK_OBJ (event);
  POCL_UNLOCK_OBJ (queue);
  return state;
}

static pocl_semaphore_command *
pocl_publish_semaphore_terminal (cl_event event,
                                 const pocl_event_finish_state *state)
{
  /* Readiness and event status are one transaction under the semaphore
     lock. The retirement claim still owns the command and operation. */
  event->command = state->node;
  pocl_semaphore_command *const wakeups
      = pocl_finish_semaphore_command (state->node->command.semaphore, state->status);
  pocl_capture_terminal_metadata (event, state->status);
  event->command = NULL;
  return wakeups;
}

static pocl_event_finish_notifications
pocl_publish_event_finish (cl_event event,
                           const pocl_event_finish_state *state)
{
  cl_command_queue queue = state->queue;
  pocl_event_finish_notifications notify = { 0 };
  POCL_LOCK_OBJ (queue);
  POCL_LOCK_OBJ (event);
  if (state->semaphore)
    notify.semaphore_wakeups = pocl_publish_semaphore_terminal (event, state);
  else
    event->status = state->status;
  event->completion_in_progress = CL_FALSE;

  const char *outcome = event->status == CL_COMPLETE ? "complete" : "FAILED";
  POCL_MSG_PRINT_EVENTS ("%s: Command %s, event %" PRIu64 "\n",
                         queue->device->short_name, outcome, event->id);
  if (queue->barrier == event)
    queue->barrier = NULL;
  if (queue->last_event.event == event)
    queue->last_event.event = NULL;
  pocl_queue_retire_pending_event (queue, event);
  notify.notify_command_queue
    = queue->device->ops->notify_cmdq_finished != NULL
      && queue->command_count == 0 && queue->notification_waiting_threads;

  POCL_UNLOCK_OBJ (queue);
  if (event->callback_list)
    pocl_event_cb_push (event, event->status);
  POCL_UNLOCK_OBJ (event);
  return notify;
}

static void
pocl_reset_finished_command_buffer (cl_event event,
                                    const pocl_event_finish_state *state)
{
  if (!event->reset_command_buffer)
    return;

  assert (state->command_buffer != NULL);
  POCL_LOCK (state->command_buffer->mutex);
  --state->command_buffer->pending;
  if (state->command_buffer->pending == 0
      && !state->command_buffer->queues[0]->device->cmdbuf_khr_1_0)
    state->command_buffer->state = CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR;
  POCL_UNLOCK (state->command_buffer->mutex);
  POname (clReleaseCommandBufferKHR) (state->command_buffer);
}

static void
pocl_run_finished_event_notifications (
  cl_event event, cl_command_queue queue, cl_bool notify_command_queue)
{
  const struct pocl_device_ops *ops = queue->device->ops;
  POCL_LOCK_OBJ (event);
  if (ops->notify_event_finished != NULL)
    ops->notify_event_finished (event);
  POCL_UNLOCK_OBJ (event);

  if (!notify_command_queue)
    return;
  POCL_LOCK_OBJ (queue);
  ops->notify_cmdq_finished (queue);
  POCL_UNLOCK_OBJ (queue);
}

struct pocl_blocking_command_wait
{
  pocl_cond_t condition;
  cl_bool done;
};

static void
pocl_notify_blocking_wait (cl_event event)
{
  if (POCL_ATOMIC_LOAD (event->blocking_wait) == NULL)
    return;
  POCL_LOCK_OBJ (event);
  struct pocl_blocking_command_wait *wait = event->blocking_wait;
  wait->done = CL_TRUE;
  POCL_SIGNAL_COND (wait->condition);
  POCL_UNLOCK_OBJ (event);
}

cl_int
pocl_enqueue_command_with_wait (_cl_command_node *node, cl_bool blocking,
                                cl_event *destination)
{
  cl_event event = node->sync.event.event;
  cl_command_queue queue = event->queue;
  if (!blocking)
    {
      pocl_command_enqueue (queue, node);
      return CL_SUCCESS;
    }

  struct pocl_blocking_command_wait wait;
  POCL_INIT_COND (wait.condition);
  wait.done = CL_FALSE;
  POCL_ATOMIC_STORE (event->blocking_wait, &wait);
  pocl_command_enqueue (queue, node);

  /* Drive backends with an explicit event wait as clWaitForEvents does. The
   * common notification handles backends that have no per-event wait hook. */
  cl_device_id device = queue->device;
  if (device->ops->flush != NULL)
    device->ops->flush (device, queue);
  if (device->ops->wait_event != NULL)
    device->ops->wait_event (device, event);

  POCL_LOCK_OBJ (event);
  while (!wait.done)
    POCL_WAIT_COND (wait.condition, event->pocl_lock);
  POCL_ATOMIC_STORE (event->blocking_wait, NULL);
  cl_int status = event->status;
  if (status < CL_COMPLETE && event->failed_dependency)
    status = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  else if (status == CL_FAILED)
    status = CL_OUT_OF_RESOURCES;
  POCL_UNLOCK_OBJ (event);
  POCL_DESTROY_COND (wait.condition);

  if (status == CL_SUCCESS && destination != NULL)
    *destination = event;
  else
    POname (clReleaseEvent) (event);
  return status;
}

typedef struct
{
  cl_event event;
  cl_int status;
  const char *file;
  unsigned line;
  const char *message;
} pocl_terminal_request;

static void
pocl_retire_command (const pocl_terminal_request request)
{
  cl_event event = request.event;
  assert (event != NULL);
  assert (event->queue != NULL);
  const pocl_event_finish_state state = pocl_prepare_event_finish (event, request.status);
  if (!state.active)
    return;

  /* Release ordinary payloads before advertising completion. For example,
     an observer may use completed kernel work to rebuild its program. */
  if (state.node != NULL && !state.semaphore)
    pocl_free_event_node (state.node, state.status);
  pocl_reset_finished_command_buffer (event, &state);
  const pocl_event_finish_notifications notify
      = pocl_publish_event_finish (event, &state);
  if (state.semaphore)
    pocl_free_event_node (state.node, event->status);
  pocl_notify_blocking_wait (event);
  state.queue->device->ops->broadcast (event);
  pocl_publish_semaphore_wakeups (notify.semaphore_wakeups);

#ifdef POCL_DEBUG_MESSAGES
  if (request.message != NULL)
    pocl_debug_print_duration (
      request.file, request.line, request.message,
      (uint64_t) (event->time_end - event->time_start));
#endif

  pocl_run_finished_event_notifications (event, state.queue,
                                         notify.notify_command_queue);
  POname (clReleaseEvent) (event);
  PoCLReleaseCommandQueue (state.queue);
}


/* ABI entry used by the existing device update macros. */
void
pocl_update_event_finished (cl_int status, const char *func, unsigned line,
                            cl_event event, const char *msg)
{
  pocl_retire_command ((pocl_terminal_request){ event, status, func, line, msg });
}

void
pocl_update_event_failed (cl_int status,
                          const char *func,
                          unsigned line,
                          cl_event event,
                          const char *msg)
{
  /* Should only be used with error statuses. */
  assert (status < 0);
  pocl_update_event_finished (status, func, line, event, msg);
}


void
pocl_update_event_complete (const char *func, unsigned line,
                            cl_event event, const char *msg)
{
  pocl_update_event_finished (CL_COMPLETE, func, line, event, msg);
}
