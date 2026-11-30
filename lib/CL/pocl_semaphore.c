#include "pocl_semaphore.h"
#include "utlist.h"

static pocl_semaphore_link **
queue_head (pocl_semaphore_link *link)
{
  return link->operation->signal ? &link->semaphore->signals
                                 : &link->semaphore->waits;
}

void
pocl_register_semaphore_command (pocl_semaphore_command *operation)
{
  cl_context context = operation->event->context;
  POCL_LOCK (context->semaphore_lock);
  for (cl_uint i = 0; i < operation->count; ++i)
    {
      pocl_semaphore_link *link = &operation->links[i];
      pocl_semaphore_link **head = queue_head (link);
      DL_APPEND (*head, link);
    }
  POCL_UNLOCK (context->semaphore_lock);
}

static int
ready_locked (pocl_semaphore_command *operation)
{
  if (operation->poisoned)
    return 1;
  for (cl_uint i = 0; i < operation->count; ++i)
    {
      pocl_semaphore_link *link = &operation->links[i];
      const cl_semaphore_payload_khr expected = operation->signal ? 0 : 1;
      if (*queue_head (link) != link || link->semaphore->payload != expected)
        return 0;
    }
  return 1;
}

int
pocl_semaphore_command_ready (pocl_semaphore_command *operation)
{
  cl_context context = operation->event->context;
  POCL_LOCK (context->semaphore_lock);
  const int ready = ready_locked (operation);
  POCL_UNLOCK (context->semaphore_lock);
  return ready;
}

void
pocl_release_semaphore_command (pocl_semaphore_command *operation)
{
  if (POCL_ATOMIC_DEC (operation->references) != 0)
    return;
  for (cl_uint i = 0; i < operation->count; ++i)
    POname (clReleaseSemaphoreKHR) (operation->links[i].semaphore);
  POname (clReleaseEvent) (operation->event);
  free (operation);
}

static void
queue_wakeup (pocl_semaphore_command **pending, pocl_semaphore_link *link)
{
  if (link == NULL || link->operation->wake_pending)
    return;
  pocl_semaphore_command *operation = link->operation;
  POCL_ATOMIC_INC (operation->references);
  operation->wake_pending = CL_TRUE;
  operation->wake_next = *pending;
  *pending = operation;
}

/* A failed signal has no payload to publish. Fail the wait paired with this
   pending signal, leaving any already published payload for its earlier wait. */
static pocl_semaphore_link *
paired_wait (pocl_semaphore_link *signal)
{
  cl_semaphore_khr semaphore = signal->semaphore;
  pocl_semaphore_link *wait = semaphore->waits;
  if (wait != NULL && semaphore->payload != 0)
    wait = wait->next;
  for (pocl_semaphore_link *prior = semaphore->signals; prior != signal;
       prior = prior->next)
    {
      if (wait == NULL)
        return NULL;
      wait = wait->next;
    }
  return wait;
}

static void
finish_link (pocl_semaphore_link *link, int success,
             pocl_semaphore_command **pending)
{
  cl_semaphore_khr semaphore = link->semaphore;
  if (success)
    semaphore->payload = link->operation->signal ? 1 : 0;
  else if (link->operation->signal)
    {
      pocl_semaphore_link *wait = paired_wait (link);
      if (wait != NULL)
        {
          wait->operation->poisoned = CL_TRUE;
          queue_wakeup (pending, wait);
        }
    }

  pocl_semaphore_link **head = queue_head (link);
  DL_DELETE (*head, link);
  queue_wakeup (pending, semaphore->signals);
  queue_wakeup (pending, semaphore->waits);
}

static void
publish_wakeups (pocl_semaphore_command *pending, void (*notify) (cl_event))
{
  while (pending != NULL)
    {
      pocl_semaphore_command *next = pending->wake_next;
      cl_event event = pending->event;
      POCL_LOCK (event->context->semaphore_lock);
      pending->wake_pending = CL_FALSE;
      POCL_UNLOCK (event->context->semaphore_lock);
      notify (event);
      pocl_release_semaphore_command (pending);
      pending = next;
    }
}

int
pocl_finish_semaphore_command (pocl_semaphore_command *operation, int success,
                               void (*notify) (cl_event))
{
  cl_context context = operation->event->context;
  pocl_semaphore_command *pending = NULL;
  POCL_LOCK (context->semaphore_lock);
  success = success && !operation->poisoned;
  assert (!success || ready_locked (operation));
  for (cl_uint i = 0; i < operation->count; ++i)
    finish_link (&operation->links[i], success, &pending);
  POCL_UNLOCK (context->semaphore_lock);
  /* Never enter an event or queue with the semaphore state lock held. */
  publish_wakeups (pending, notify);
  return success;
}
