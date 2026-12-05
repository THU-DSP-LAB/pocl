/* Shared ready-command and completion work for CUDA inline queues. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "config.h"

#include "common.h"
#include "pocl-cuda-queue.h"
#include "pocl_debug.h"

#include <errno.h>
#include <stdlib.h>
#include <time.h>

enum
{
  INITIAL_POLL_NS = 10000,
  MAX_POLL_NS = 500000,
  NANOSECONDS_PER_SECOND = 1000000000,
};

#if defined(__linux__)
static const clockid_t progress_clock = CLOCK_MONOTONIC;
#else
static const clockid_t progress_clock = CLOCK_REALTIME;
#endif

typedef struct
{
  _cl_command_node *ready;
  _cl_command_node *submitted;
  bool stop;
} inline_work;

struct pocl_cuda_inline_executor
{
  pthread_t thread;
  pthread_mutex_t lock;
  pthread_cond_t wake;
  inline_work work;
  unsigned queue_references;
};

static void
wait_for_progress (pocl_cuda_inline_executor *executor, unsigned delay_ns)
{
  struct timespec wake_at;
  if (clock_gettime (progress_clock, &wake_at) != 0)
    POCL_ABORT ("[CUDA] Cannot read the inline progress clock\n");
  wake_at.tv_nsec += delay_ns;
  if (wake_at.tv_nsec >= NANOSECONDS_PER_SECOND)
    {
      wake_at.tv_nsec -= NANOSECONDS_PER_SECOND;
      ++wake_at.tv_sec;
    }
  PTHREAD_CHECK2 (ETIMEDOUT, pthread_cond_timedwait (&executor->wake,
                                                   &executor->lock, &wake_at));
}

/* Queue and event locks are never acquired under the executor lock. */
static inline_work
next_work (pocl_cuda_inline_executor *executor, unsigned delay_ns)
{
  PTHREAD_CHECK (pthread_mutex_lock (&executor->lock));
  while (!executor->work.stop && !executor->work.ready && !executor->work.submitted)
    {
      if (delay_ns != 0)
        {
          wait_for_progress (executor, delay_ns);
          break;
        }
      PTHREAD_CHECK (pthread_cond_wait (&executor->wake, &executor->lock));
    }
  const inline_work work = executor->work;
  executor->work.ready = NULL;
  executor->work.submitted = NULL;
  PTHREAD_CHECK (pthread_mutex_unlock (&executor->lock));
  return work;
}

typedef struct
{
  _cl_command_node *remaining;
  bool retired;
} inline_progress;

static inline_progress
observe_submitted (_cl_command_node *commands)
{
  inline_progress progress = { 0 };
  _cl_command_node *pending = commands;
  while (pending)
    {
      _cl_command_node *node = pending;
      DL_DELETE (pending, node);
      cl_event event = node->sync.event.event;
      /* GPIDL records this event only after synchronous launch work returned. */
      const pocl_cuda_completion_action action
          = pocl_cuda_progress_event (event, GPIDL_CUDA_FUNCTIONAL_MODEL != 0);
      if (action == POCL_CUDA_POLL)
        DL_APPEND (progress.remaining, node);
      else
        {
          if (action == POCL_CUDA_HOLD)
            pocl_cuda_hold_command (node);
          else
            POname (clReleaseEvent) (event);
          progress.retired = true;
        }
    }
  return progress;
}

static void
issue_ready (_cl_command_node *commands)
{
  _cl_command_node *ready = commands;
  while (ready)
    {
      _cl_command_node *node = ready;
      DL_DELETE (ready, node);
      pocl_cuda_submit_node (node, node->sync.event.event->queue, 0);
    }
}

static void *
run_inline_executor (void *thread_data)
{
  pocl_cuda_inline_executor *executor = thread_data;
  _cl_command_node *in_flight = NULL;
  unsigned delay_ns = INITIAL_POLL_NS;
  for (;;)
    {
      const inline_work work = next_work (executor, in_flight ? delay_ns : 0);
      if (work.stop)
        {
          assert (!in_flight && !work.ready && !work.submitted);
          return NULL;
        }
      DL_CONCAT (in_flight, work.submitted);
      const inline_progress progress = observe_submitted (in_flight);
      in_flight = progress.remaining;
      issue_ready (work.ready);
      const bool active = work.ready || work.submitted || progress.retired;
      delay_ns = active ? INITIAL_POLL_NS : min (2 * delay_ns, MAX_POLL_NS);
    }
}

static void
free_executor (pocl_cuda_inline_executor *executor)
{
  PTHREAD_CHECK (pthread_cond_destroy (&executor->wake));
  PTHREAD_CHECK (pthread_mutex_destroy (&executor->lock));
  free (executor);
}

/* Only a successfully initialized attribute object may be destroyed. */
static int
initialize_wake_condition (pocl_cuda_inline_executor *executor)
{
  pthread_condattr_t attributes;
  int status = pthread_condattr_init (&attributes);
  if (status != 0)
    return status;
#if defined(__linux__)
  status = pthread_condattr_setclock (&attributes, progress_clock);
#endif
  if (status == 0)
    status = pthread_cond_init (&executor->wake, &attributes);
  PTHREAD_CHECK (pthread_condattr_destroy (&attributes));
  return status;
}

/* On success both synchronization objects belong to the executor. On error
   the caller still owns only its allocated storage. */
static int
initialize_executor (pocl_cuda_inline_executor *executor)
{
  const int mutex = pthread_mutex_init (&executor->lock, NULL);
  if (mutex != 0)
    {
      POCL_MSG_ERR ("[CUDA] Cannot initialize inline progress mutex: %d\n", mutex);
      return mutex;
    }
  const int condition = initialize_wake_condition (executor);
  if (condition != 0)
    {
      POCL_MSG_ERR ("[CUDA] Cannot initialize inline progress condition: %d\n", condition);
      PTHREAD_CHECK (pthread_mutex_destroy (&executor->lock));
    }
  return condition;
}

static pocl_cuda_inline_attachment
start_executor (void)
{
  pocl_cuda_inline_executor *executor = calloc (1, sizeof (*executor));
  if (executor == NULL)
    return (pocl_cuda_inline_attachment){ CL_OUT_OF_HOST_MEMORY, NULL };
  if (initialize_executor (executor) != 0)
    {
      free (executor);
      return (pocl_cuda_inline_attachment){ CL_OUT_OF_RESOURCES, NULL };
    }
  const int status = pthread_create (&executor->thread, NULL,
                                     run_inline_executor, executor);
  if (status != 0)
    {
      POCL_MSG_ERR ("[CUDA] Cannot create inline progress thread: %d\n", status);
      free_executor (executor);
      return (pocl_cuda_inline_attachment){ CL_OUT_OF_RESOURCES, NULL };
    }
  return (pocl_cuda_inline_attachment){ CL_SUCCESS, executor };
}

pocl_cuda_inline_attachment
pocl_cuda_inline_attach (pocl_cuda_inline_owner *owner)
{
  /* Child devices share this physical root and its initialized object lock. */
  POCL_LOCK_OBJ (owner->device);
  const pocl_cuda_inline_attachment attached = owner->executor
      ? (pocl_cuda_inline_attachment){ CL_SUCCESS, owner->executor }
      : start_executor ();
  if (attached.status == CL_SUCCESS)
    {
      owner->executor = attached.executor;
      ++attached.executor->queue_references;
    }
  POCL_UNLOCK_OBJ (owner->device);
  return attached;
}

static void
stop_executor (pocl_cuda_inline_executor *executor)
{
  PTHREAD_CHECK (pthread_mutex_lock (&executor->lock));
  executor->work.stop = true;
  PTHREAD_CHECK (pthread_cond_signal (&executor->wake));
  PTHREAD_CHECK (pthread_mutex_unlock (&executor->lock));
  PTHREAD_CHECK (pthread_join (executor->thread, NULL));
  free_executor (executor);
}

void
pocl_cuda_inline_detach (pocl_cuda_inline_owner *owner)
{
  POCL_LOCK_OBJ (owner->device);
  pocl_cuda_inline_executor *executor = owner->executor;
  assert (executor && executor->queue_references > 0);
  if (--executor->queue_references == 0)
    {
      /* The queue holds its share until all of its command references retire.
         The reaper handles release on the progress thread itself. */
      assert (!pocl_cuda_inline_on_worker (executor));
      stop_executor (executor);
      owner->executor = NULL;
    }
  POCL_UNLOCK_OBJ (owner->device);
}

bool
pocl_cuda_inline_on_worker (const pocl_cuda_inline_executor *executor)
{
  return executor && pthread_equal (pthread_self (), executor->thread);
}

void
pocl_cuda_inline_publish (pocl_cuda_inline_executor *executor,
                          _cl_command_node *command,
                          pocl_cuda_inline_stage stage)
{
  PTHREAD_CHECK (pthread_mutex_lock (&executor->lock));
  if (stage == POCL_CUDA_INLINE_READY)
    DL_APPEND (executor->work.ready, command);
  else
    DL_APPEND (executor->work.submitted, command);
  PTHREAD_CHECK (pthread_cond_signal (&executor->wake));
  PTHREAD_CHECK (pthread_mutex_unlock (&executor->lock));
}

void
pocl_cuda_inline_wake (pocl_cuda_inline_executor *executor)
{
  PTHREAD_CHECK (pthread_mutex_lock (&executor->lock));
  PTHREAD_CHECK (pthread_cond_signal (&executor->wake));
  PTHREAD_CHECK (pthread_mutex_unlock (&executor->lock));
}
