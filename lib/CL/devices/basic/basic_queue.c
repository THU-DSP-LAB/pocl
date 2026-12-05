/* Basic command readiness and queue lifecycle hooks. */

#include "basic.h"
#include "pocl_host_queue.h"
#include "pocl_util.h"

int
pocl_basic_init_queue (cl_device_id device, cl_command_queue queue)
{
  const pocl_host_queue_start start
      = pocl_host_queue_create (pocl_basic_prepare_command);
  if (start.status == CL_SUCCESS)
    queue->data = start.owner;
  return start.status;
}

int
pocl_basic_free_queue (cl_device_id device, cl_command_queue queue)
{
  pocl_host_queue_release (queue->data);
  return CL_SUCCESS;
}

typedef enum
{
  BASIC_KEEP_WAITING,
  BASIC_EXECUTE,
  BASIC_RETIRE_FAILED,
} basic_handoff;

/* The caller holds the target event lock. */
static basic_handoff
basic_ready_command (cl_event event)
{
  if (event->status != CL_QUEUED || event->command->state != POCL_COMMAND_READY)
    return BASIC_KEEP_WAITING;
  if (event->failed_dependency)
    return BASIC_RETIRE_FAILED;
  return pocl_command_is_ready (event) ? BASIC_EXECUTE : BASIC_KEEP_WAITING;
}

void
pocl_basic_notify (cl_device_id device, cl_event event, cl_event finished)
{
  const basic_handoff handoff = basic_ready_command (event);
  if (handoff == BASIC_KEEP_WAITING)
    return;

  if (handoff == BASIC_RETIRE_FAILED)
    event->command->state = POCL_COMMAND_FAILED;
  else
    pocl_update_event_submitted (event);

  /* The existing runtime command reference now belongs to this queue's work
     list. The worker retires it only after releasing its private queue lock. */
  pocl_host_queue_publish (event->queue->data, event->command);
}

void
pocl_basic_submit (_cl_command_node *node, cl_command_queue queue)
{
  node->state = POCL_COMMAND_READY;
  cl_event event = node->sync.event.event;
  pocl_basic_notify (queue->device, event, NULL);
  POCL_UNLOCK_OBJ (event);
}

void
pocl_basic_flush (cl_device_id device, cl_command_queue queue)
{
  /* Ready commands are handed off and the worker is notified on submission. */
}

void
pocl_basic_join (cl_device_id device, cl_command_queue queue)
{
  pocl_host_queue_join (queue);
}

void
pocl_basic_wait_event (cl_device_id device, cl_event event)
{
  pocl_host_queue_wait_event (event);
}

void
pocl_basic_notify_event_finished (cl_event event)
{
  pocl_host_queue_completed (event->queue->data);
}
