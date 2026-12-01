#include "pocl_semaphore.h"
#include "pocl_mem_management.h"
#include "utlist.h"
#include <errno.h>

cl_int
pocl_reserve_semaphore_edges (pocl_semaphore_command *operation,
                              size_t dependencies)
{
  if (dependencies > SIZE_MAX / 2)
    return CL_OUT_OF_HOST_MEMORY;
  /* Each dependency needs a node for the wait list and one for notification. */
  for (size_t i = 0; i < 2 * dependencies; ++i)
    {
      event_node *node = pocl_mem_manager_new_event_node ();
      if (node == NULL)
        {
          pocl_release_semaphore_edges (operation);
          return CL_OUT_OF_HOST_MEMORY;
        }
      LL_PREPEND (operation->reserved_edges, node);
    }
  return CL_SUCCESS;
}

event_node *
pocl_take_semaphore_edge (pocl_semaphore_command *operation)
{
  event_node *node = operation->reserved_edges;
  assert (node != NULL);
  LL_DELETE (operation->reserved_edges, node);
  return node;
}

void
pocl_release_semaphore_edges (pocl_semaphore_command *operation)
{
  event_node *node, *next;
  LL_FOREACH_SAFE (operation->reserved_edges, node, next)
    pocl_mem_manager_free_event_node (node);
  operation->reserved_edges = NULL;
}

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

static pocl_semaphore_link *
eligible_wait (pocl_semaphore_link *wait)
{
  while (wait != NULL && wait->operation->poisoned)
    wait = wait->next;
  return wait;
}

cl_semaphore_payload_khr
pocl_semaphore_payload (cl_semaphore_khr semaphore)
{
  return semaphore->opaque_fd == NULL ? semaphore->payload
      : pocl_semaphore_fd_payload (semaphore->opaque_fd);
}

static int
reserve_external (pocl_semaphore_command *operation)
{
  if (operation->external_reserved)
    return 1;
  const uint32_t expected = operation->signal ? 0 : 1;
  int status = 1;
  cl_uint i = 0;
  for (; i < operation->count; ++i)
    {
      pocl_semaphore_opaque_fd *fd = operation->links[i].semaphore->opaque_fd;
      if (fd)
        status = pocl_semaphore_fd_reserve (fd, expected);
      if (status <= 0)
        break;
    }
  operation->external_reserved = i == operation->count;
  if (!operation->external_reserved)
    while (i > 0)
      {
        pocl_semaphore_opaque_fd *fd = operation->links[--i].semaphore->opaque_fd;
        if (fd)
          pocl_semaphore_fd_unreserve (fd);
      }
  if (status < 0)
    operation->poisoned = CL_TRUE;
  return operation->external_reserved || operation->poisoned;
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
      pocl_semaphore_link *eligible = *queue_head (link);
      if (!operation->signal)
        eligible = eligible_wait (eligible);
      if (eligible != link || pocl_semaphore_payload (link->semaphore) != expected)
        return 0;
    }
  return 1;
}

int
pocl_semaphore_command_ready (pocl_semaphore_command *operation)
{
  cl_context context = operation->event->context;
  POCL_LOCK (context->semaphore_lock);
  const int ready = ready_locked (operation)
                    && (operation->poisoned || reserve_external (operation));
  POCL_UNLOCK (context->semaphore_lock);
  return ready;
}

static void *
monitor_external (void *argument)
{
  pocl_semaphore_command *operation = argument;
  cl_event event = operation->event;
  pocl_semaphore_opaque_fd *fd = NULL;
  for (cl_uint i = 0; fd == NULL && i < operation->count; ++i)
    fd = operation->links[i].semaphore->opaque_fd;

  while (1)
    {
      const int status = pocl_semaphore_fd_wait_change (fd, pocl_semaphore_fd_payload (fd));
      POCL_LOCK_OBJ (event);
      const int finished = event->status != CL_QUEUED || event->command == NULL;
      if (!finished)
        {
          if (status != 0 && status != ETIMEDOUT)
            event->failed_dependency = 1;
          event->queue->device->ops->notify (event->queue->device, event, NULL);
        }
      POCL_UNLOCK_OBJ (event);
      if (finished)
        break;
    }
  pocl_release_semaphore_command (operation);
  return NULL;
}

int
pocl_semaphore_monitor_external (pocl_semaphore_command *operation)
{
  if (operation->external_monitor)
    return 0;
  cl_uint i = 0;
  while (i < operation->count && !operation->links[i].semaphore->opaque_fd)
    ++i;
  if (i == operation->count)
    return 0;

  pthread_attr_t attr;
  int status = pthread_attr_init (&attr);
  if (status != 0)
    return status;
  status = pthread_attr_setdetachstate (&attr, PTHREAD_CREATE_DETACHED);
  if (status == 0)
    {
      pthread_t thread;
      POCL_ATOMIC_INC (operation->references);
      status = pthread_create (&thread, &attr, monitor_external, operation);
      if (status != 0)
        pocl_release_semaphore_command (operation);
      else
        operation->external_monitor = CL_TRUE;
    }
  pthread_attr_destroy (&attr);
  return status;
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
  pocl_semaphore_link *wait = eligible_wait (semaphore->waits);
  if (wait != NULL && pocl_semaphore_payload (semaphore) != 0)
    wait = eligible_wait (wait->next);
  for (pocl_semaphore_link *prior = semaphore->signals; prior != signal;
       prior = prior->next)
    {
      if (wait == NULL)
        return NULL;
      wait = eligible_wait (wait->next);
    }
  return wait;
}

static void
poison_wait (pocl_semaphore_link *wait, pocl_semaphore_command **pending)
{
  if (wait == NULL || wait->operation->poisoned)
    return;
  pocl_semaphore_command *operation = wait->operation;
  operation->poisoned = CL_TRUE;
  queue_wakeup (pending, wait);
  for (cl_uint i = 0; i < operation->count; ++i)
    queue_wakeup (pending, eligible_wait (operation->links[i].semaphore->waits));
}

static void
finish_link (pocl_semaphore_link *link, int success,
             pocl_semaphore_command **pending)
{
  cl_semaphore_khr semaphore = link->semaphore;
  const uint32_t expected = link->operation->signal ? 0 : 1;
  if (semaphore->opaque_fd && link->operation->external_reserved)
    {
      if (success)
        {
          const int committed = pocl_semaphore_fd_transition (
              semaphore->opaque_fd, expected, 1 - expected);
          assert (committed);
          (void)committed;
        }
      pocl_semaphore_fd_unreserve (semaphore->opaque_fd);
    }
  else if (success && !semaphore->opaque_fd)
    semaphore->payload = 1 - expected;
  if (!success && link->operation->signal)
    poison_wait (link->failed_wait, pending);

  pocl_semaphore_link **head = queue_head (link);
  DL_DELETE (*head, link);
  queue_wakeup (pending, semaphore->signals);
  queue_wakeup (pending, eligible_wait (semaphore->waits));
}

void
pocl_publish_semaphore_wakeups (pocl_semaphore_command *pending)
{
  while (pending != NULL)
    {
      pocl_semaphore_command *next = pending->wake_next;
      cl_event event = pending->event;
      POCL_LOCK (event->context->semaphore_lock);
      pending->wake_pending = CL_FALSE;
      POCL_UNLOCK (event->context->semaphore_lock);
      POCL_LOCK_OBJ (event);
      if (event->command != NULL && event->status == CL_QUEUED)
        event->queue->device->ops->notify (event->queue->device, event, NULL);
      POCL_UNLOCK_OBJ (event);
      pocl_release_semaphore_command (pending);
      pending = next;
    }
}

pocl_semaphore_command *
pocl_finish_semaphore_command (pocl_semaphore_command *operation, cl_int status)
{
  cl_context context = operation->event->context;
  pocl_semaphore_command *pending = NULL;
  POCL_LOCK (context->semaphore_lock);
  if (operation->poisoned)
    status = CL_FAILED;
  const int success = status == CL_COMPLETE;
  assert (!success || ready_locked (operation));
  /* Pair all links against the previous state before poisoning any member. */
  if (!success && operation->signal)
    for (cl_uint i = 0; i < operation->count; ++i)
      operation->links[i].failed_wait = paired_wait (&operation->links[i]);
  for (cl_uint i = 0; i < operation->count; ++i)
    finish_link (&operation->links[i], success, &pending);
  /* The caller holds the event lock. Publish the terminal status before
     exposing the payload to a waiter on another queue. */
  operation->event->status = status;
  POCL_UNLOCK (context->semaphore_lock);
  return pending;
}
