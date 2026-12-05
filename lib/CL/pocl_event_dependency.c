/* OpenCL runtime library: event lifetime and dependency edges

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
#include "common.h"
#include "pocl_cmdbuf.h"
#include "pocl_mem_management.h"
#include "pocl_semaphore.h"
#include "pocl_shared.h"
#include "utlist.h"

/* #define DEBUG_EVENT_DEPS */

void
pocl_lock_events_inorder (cl_event ev1, cl_event ev2)
{
  assert (ev1 != ev2);
  assert (ev1->id != ev2->id);

  POCL_LOCK_OBJ (ev1);
  POCL_LOCK_OBJ (ev2);
}

void
pocl_unlock_events_inorder (cl_event ev1, cl_event ev2)
{
  assert (ev1 != ev2);
  assert (ev1->id != ev2->id);

  POCL_UNLOCK_OBJ (ev1);
  POCL_UNLOCK_OBJ (ev2);
}


cl_int
pocl_create_event (cl_event *event,
                   cl_command_queue command_queue,
                   cl_command_type command_type,
                   pocl_buffer_migration_info *migration_infos,
                   cl_context context)
{
  static uint64_t event_id_counter = 0;

  if (context == NULL)
    return CL_INVALID_CONTEXT;

  assert (event != NULL);
  *event = pocl_mem_manager_new_event (context);
  if (*event == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  (*event)->context = context;
  (*event)->queue = command_queue;
  if (command_queue)
    (*event)->profiling_available
      = (POCL_ATOMIC_LOAD (command_queue->properties)
         & CL_QUEUE_PROFILING_ENABLE) != 0;

  /* user events have a NULL command queue, don't retain it */
  if (command_queue)
    PoCLRetainCommandQueue (command_queue);
  else
    POname (clRetainContext) (context);

  (*event)->command_type = command_type;
  (*event)->id = POCL_ATOMIC_INC (event_id_counter);
  (*event)->status = CL_QUEUED;
  /* Events may be recycled from the mem-manager free list without a memset,
     so explicitly clear this flag here. */
  (*event)->failed_dependency = 0;
  (*event)->blocking_wait = NULL;
  (*event)->replay_profile = NULL;

  if (command_type == CL_COMMAND_USER)
    POCL_ATOMIC_INC (uevent_c);
  else
    POCL_ATOMIC_INC (event_c);

  POCL_MSG_PRINT_EVENTS ("Created event %" PRIu64 " (%p) for Command %s\n",
                         (*event)->id, (*event),
                         pocl_command_to_str (command_type));

  return CL_SUCCESS;
}

#ifdef DEBUG_EVENT_DEPS
static int
check_for_circular_dep (cl_event waiting_event, cl_event notifier_event)
{
  event_node *wait_list_item = NULL;
  LL_FOREACH (notifier_event->wait_list, wait_list_item)
  {
    if (wait_list_item->event == waiting_event)
      {
        POCL_MSG_ERR ("Circular event dependency detected!\n");
        abort ();
        return 1;
      }
    else if (check_for_circular_dep (waiting_event, wait_list_item->event))
      return 1;
  }
  return 0;
}
#endif

cl_int
pocl_reserve_event_sync (pocl_event_sync_storage *storage)
{
  storage->notifier = pocl_mem_manager_new_event_node ();
  storage->waiter = pocl_mem_manager_new_event_node ();
  if (storage->notifier != NULL && storage->waiter != NULL)
    return CL_SUCCESS;
  pocl_free_event_sync (storage);
  return CL_OUT_OF_HOST_MEMORY;
}

void
pocl_free_event_sync (pocl_event_sync_storage *storage)
{
  if (storage->notifier != NULL)
    pocl_mem_manager_free_event_node (storage->notifier);
  if (storage->waiter != NULL)
    pocl_mem_manager_free_event_node (storage->waiter);
  *storage = (pocl_event_sync_storage){ 0 };
}

static cl_int
acquire_event_sync (cl_event event, pocl_event_sync_storage *storage,
                    pocl_event_sync_storage *reserved)
{
  if (reserved != NULL)
    {
      assert (reserved->notifier != NULL && reserved->waiter != NULL);
      *storage = *reserved;
      *reserved = (pocl_event_sync_storage){ 0 };
      return CL_SUCCESS;
    }
  if (pocl_is_semaphore_command (event->command_type))
    {
      pocl_semaphore_command *semaphore = event->command->command.semaphore;
      storage->notifier = pocl_take_semaphore_edge (semaphore);
      storage->waiter = pocl_take_semaphore_edge (semaphore);
      if (storage->notifier != NULL && storage->waiter != NULL)
        return CL_SUCCESS;
      pocl_free_event_sync (storage);
      return CL_OUT_OF_HOST_MEMORY;
    }
  return pocl_reserve_event_sync (storage);
}

static int
create_event_sync (cl_event notifier_event, cl_event waiting_event,
                   pocl_event_sync_storage *reserved)
{
  event_node *notify_target = NULL;
  event_node *wait_list_item = NULL;

  if (notifier_event == NULL)
    return CL_SUCCESS;

  POCL_MSG_PRINT_EVENTS ("create event sync: waiting %" PRIu64
                         " , notifier %" PRIu64 "\n",
                         waiting_event->id, notifier_event->id);

  pocl_lock_events_inorder (notifier_event, waiting_event);

  assert (notifier_event->pocl_refcount != 0);
  assert (waiting_event != notifier_event);

  LL_FOREACH (waiting_event->wait_list, wait_list_item)
    {
      if (wait_list_item->event == notifier_event)
        {
          POCL_MSG_PRINT_EVENTS ("Skipping event sync creation \n");
          goto FINISH;
        }
    }

  /* If the notifier event is already complete, don't create an event sync.
     This is fine since if the wait event has no notifier events and gets
     submitted, it can start right away.
   */
  if (notifier_event->status == CL_COMPLETE)
    {
      POCL_MSG_PRINT_EVENTS (
        "notifier event %" PRIu64
        " already complete, not creating sync with event %" PRIu64 "\n",
        notifier_event->id, waiting_event->id);
      goto FINISH;
    }

  /* If the notifier event is already in a failed (negative) status, we must
     NOT run the waiting command: per the OpenCL spec a command whose wait-list
     event has a negative status must be terminated with the error cascade.
     We do not create a sync edge (the notifier has already broadcast and won't
     do so again, so the normal broadcast->notify failure path can't fire), and
     we cannot fail the waiting event inline because we hold the command-queue
     lock here (event retirement takes the queue lock). Instead we record
     the broken dependency on the waiting event; the device submit path checks
     this flag and fails the command via the error cascade. */
  if (notifier_event->status < 0)
    {
      POCL_MSG_PRINT_EVENTS (
        "notifier event %" PRIu64
        " already failed, marking waiting event %" PRIu64
        " as having a broken dependency\n",
        notifier_event->id, waiting_event->id);
      waiting_event->failed_dependency = 1;
      goto FINISH;
    }

  pocl_event_sync_storage storage = { 0 };
  cl_int status = acquire_event_sync (waiting_event, &storage, reserved);
  if (status != CL_SUCCESS)
    {
      pocl_unlock_events_inorder (notifier_event, waiting_event);
      return status;
    }
  notify_target = storage.notifier;
  wait_list_item = storage.waiter;

#ifdef DEBUG_EVENT_DEPS
  check_for_circular_dep (waiting_event, notifier_event);
#endif

  notify_target->event = waiting_event;
  wait_list_item->event = notifier_event;
  /* Retain the waiting_event since we hold a reference to it in the notify
     list. This is not needed for the wait_list since the only purpose is to
     keep a count of the number of events it's waiting on.
   */
  POCL_RETAIN_OBJECT_UNLOCKED (waiting_event);
  LL_PREPEND (notifier_event->notify_list, notify_target);
  LL_PREPEND (waiting_event->wait_list, wait_list_item);

  if (pocl_is_tracing_enabled ())
    {
      if (waiting_event->meta_data == NULL)
        waiting_event->meta_data = (pocl_event_md *) calloc (1, sizeof (pocl_event_md));
      pocl_event_md *md = waiting_event->meta_data;
      if (md != NULL && md->num_deps < MAX_EVENT_DEPS)
        md->dep_ids[md->num_deps++] = notifier_event->id;
    }

FINISH:
  pocl_unlock_events_inorder (notifier_event, waiting_event);
  return CL_SUCCESS;
}

int
pocl_create_event_sync (cl_event notifier_event, cl_event waiting_event)
{
  return create_event_sync (notifier_event, waiting_event, NULL);
}

void
pocl_commit_event_sync (cl_event notifier_event, cl_event waiting_event,
                        pocl_event_sync_storage *storage)
{
  assert (storage != NULL);
  create_event_sync (notifier_event, waiting_event, storage);
}


/* call with brc_event UNLOCKED. */
/* Both events remain live and the caller owns the target event lock. */
static event_node *
pocl_find_wait_edge (const struct _cl_event *target, const struct _cl_event *notifier)
{
  event_node *edge;
  LL_FOREACH (target->wait_list, edge)
    if (edge->event == notifier)
      return edge;
  return NULL;
}

static size_t
pocl_find_traced_dependency (const pocl_event_md *metadata, uint64_t notifier_id)
{
  for (size_t i = 0; i < metadata->num_deps; ++i)
    if (metadata->dep_ids[i] == notifier_id)
      return i;
  return metadata->num_deps;
}

void
pocl_broadcast (cl_event brc_event)
{
  event_node *target;

  POCL_LOCK_OBJ (brc_event);
  while ((target = brc_event->notify_list))
    {
      POCL_LOCK_OBJ (target->event);
      event_node *waiting = pocl_find_wait_edge (target->event, brc_event);
      if (waiting)
        {
          LL_DELETE (target->event->wait_list, waiting);
          pocl_mem_manager_free_event_node (waiting);
        }


      /* If the notifier finished in a failed (negative) status, the target
       * command must NOT run: per the OpenCL spec a command whose wait-list
       * event has a negative status must be terminated with the error cascade.
       * The device notify call below fails the target directly when it is in a
       * failable state. But the target may transiently be in another state
       * (e.g. a concurrent broadcast for a *different*, completed dependency is
       * mid-flight and about to submit/push it), so also record the failed
       * dependency on the target; the device submit/notify paths check the flag
       * and fail the command rather than execute it on freed/aborted memory.
       * We hold the target's event lock here, so this is safe against those
       * readers. */
      if (brc_event->status < 0)
        target->event->failed_dependency = 1;

      if (!target->event->completion_in_progress
          && (target->event->status == CL_SUBMITTED
              || target->event->status == CL_QUEUED))
        {
          target->event->command->device->ops->notify (
            target->event->command->device, target->event, brc_event);
        }

      if (pocl_is_tracing_enabled () && target->event->meta_data)
        {
          pocl_event_md *md = target->event->meta_data;
          const size_t dependency = pocl_find_traced_dependency (md, brc_event->id);
          if (dependency < md->num_deps)
            md->dep_ts[dependency] = brc_event->time_end;
        }
      LL_DELETE (brc_event->notify_list, target);
      POCL_UNLOCK_OBJ (target->event);
      /* Unlock and lock brc_event to prevent lock order violations with the
       * command queue when calling clReleaseEvent as it can call
       * clReleaseCommandQueue.
       */
      POCL_UNLOCK_OBJ (brc_event);
      /* Now that the event is deleted from the notify_list,
       * undo the retain done during pocl_create_event_sync. */
      POname (clReleaseEvent) (target->event);
      POCL_LOCK_OBJ (brc_event);
      pocl_mem_manager_free_event_node (target);
    }
  POCL_UNLOCK_OBJ (brc_event);
}
