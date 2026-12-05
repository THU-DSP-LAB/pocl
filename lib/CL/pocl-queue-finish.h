/* SPDX-License-Identifier: MIT */

#ifndef POCL_QUEUE_FINISH_H
#define POCL_QUEUE_FINISH_H

#include "pocl_cl.h"
#include "utlist.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The queue lock protects the waiter list and first_later. The pending event
   list owns the still-live event to which first_later points. */
struct pocl_queue_finish_frontier
{
  cl_event first_later;
  cl_bool complete;
  pocl_cond_t wakeup;
  struct pocl_queue_finish_frontier *prev, *next;
};

POCL_EXPORT
cl_int pocl_finish_autonomous_queue (cl_command_queue queue);

static inline void
pocl_queue_add_finish_frontier (cl_command_queue queue,
                                struct pocl_queue_finish_frontier *frontier)
{
  frontier->complete = queue->events == NULL;
  DL_APPEND (queue->finish_frontiers, frontier);
}

static inline void
pocl_queue_register_pending_event (cl_command_queue queue, cl_event event)
{
#ifdef POCL_DEBUG_MESSAGES
  const cl_ulong implicit_migration
    = event->command_type == CL_COMMAND_MIGRATE_MEM_OBJECTS
      && event->command && event->command->command.migrate.implicit;
  POCL_ATOMIC_STORE (event->graph_implicit_migration, implicit_migration);
#endif
  DL_APPEND (queue->events, event);
  ++queue->command_count;
  struct pocl_queue_finish_frontier *frontier;
  DL_FOREACH (queue->finish_frontiers, frontier)
    if (!frontier->complete && frontier->first_later == NULL)
      frontier->first_later = event;
}

static inline void
pocl_queue_retire_pending_event (cl_command_queue queue, cl_event event)
{
  cl_event successor = event->next;
  assert (queue->command_count > 0);
  --queue->command_count;
  DL_DELETE (queue->events, event);
  struct pocl_queue_finish_frontier *frontier;
  DL_FOREACH (queue->finish_frontiers, frontier)
    {
      if (frontier->complete)
        continue;
      /* When later work retires out of order, keep the next live boundary. */
      if (frontier->first_later == event)
        frontier->first_later = successor;
      if (queue->events == frontier->first_later)
        {
          frontier->complete = CL_TRUE;
          POCL_SIGNAL_COND (frontier->wakeup);
        }
    }
}

#ifdef __cplusplus
}
#endif
#endif
