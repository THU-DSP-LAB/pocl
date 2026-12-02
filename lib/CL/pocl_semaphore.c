#include "pocl_semaphore.h"
#include "pocl_mem_management.h"
#include "utlist.h"
#include <errno.h>
#ifdef __linux__
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <unistd.h>
#endif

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
    operation->reservation_blocker = &operation->links[i];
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
  operation->reservation_blocker = NULL;
  const int ready = ready_locked (operation)
                    && (operation->poisoned || reserve_external (operation));
  POCL_UNLOCK (context->semaphore_lock);
  return ready;
}

#ifdef __linux__
static pthread_mutex_t watch_lock = PTHREAD_MUTEX_INITIALIZER;
static int watch_fd = -1;
static int watch_stop = -1;
static pthread_t watch_thread;
static int watch_running;
static pocl_semaphore_link *watch_links;

static int
watch_id_in_use (int id)
{
  for (pocl_semaphore_link *link = watch_links; link; link = link->watch_next)
    if (link->watch_id == id)
      return 1;
  return 0;
}

static void
remove_watches_locked (pocl_semaphore_command *operation)
{
  pocl_semaphore_link **link = &watch_links;
  while (*link)
    {
      pocl_semaphore_link *current = *link;
      if (current->operation != operation)
        {
          link = &current->watch_next;
          continue;
        }
      *link = current->watch_next;
      if (!watch_id_in_use (current->watch_id))
        inotify_rm_watch (watch_fd, current->watch_id);
    }
}

static pocl_semaphore_command *
watch_next_command (int id, uint64_t generation)
{
  pocl_semaphore_command *operation = NULL;
  PTHREAD_CHECK (pthread_mutex_lock (&watch_lock));
  for (pocl_semaphore_link *link = watch_links; link; link = link->watch_next)
    {
      if ((id >= 0 && link->watch_id != id)
          || link->operation->watch_generation == generation)
        continue;
      operation = link->operation;
      operation->watch_generation = generation;
      POCL_ATOMIC_INC (operation->references);
      break;
    }
  PTHREAD_CHECK (pthread_mutex_unlock (&watch_lock));
  return operation;
}

static void
notify_watch_commands (int id, uint64_t generation)
{
  pocl_semaphore_command *operation;
  while ((operation = watch_next_command (id, generation)) != NULL)
    {
      cl_event event = operation->event;
      POCL_LOCK_OBJ (event);
      const pocl_semaphore_link *blocker = operation->reservation_blocker;
      if (event->command != NULL && event->status == CL_QUEUED
          && (id < 0 || blocker == NULL || blocker->watch_id == id))
        event->queue->device->ops->notify (event->queue->device, event, NULL);
      POCL_UNLOCK_OBJ (event);
      pocl_release_semaphore_command (operation);
    }
}

typedef union
{
  struct inotify_event alignment;
  char bytes[4096];
} watch_messages;

static uint64_t
handle_watch_messages (const watch_messages *messages, size_t length,
                       uint64_t generation)
{
  for (size_t pos = 0; pos < length;)
    {
      const struct inotify_event *message
          = (const struct inotify_event *)(messages->bytes + pos);
      if (message->mask & (IN_MODIFY | IN_CLOSE_WRITE | IN_Q_OVERFLOW))
        notify_watch_commands (message->wd, ++generation);
      pos += sizeof (*message) + message->len;
    }
  return generation;
}

static void *
monitor_external (void *unused)
{
  (void)unused;
  struct pollfd descriptors[] = {
    { .fd = watch_stop, .events = POLLIN },
    { .fd = watch_fd, .events = POLLIN },
  };
  watch_messages messages;
  uint64_t generation = 0;
  for (;;)
    {
      const int status = poll (descriptors, 2, -1);
      if (status < 0 && errno == EINTR)
        continue;
      if (status < 0)
        {
          perror ("pocl semaphore watcher poll");
          abort ();
        }
      if (descriptors[0].revents)
        return NULL;
      const ssize_t length = read (watch_fd, messages.bytes, sizeof (messages.bytes));
      if (length < 0 && errno == EINTR)
        continue;
      if (length <= 0)
        {
          perror ("pocl semaphore watcher read");
          abort ();
        }
      generation = handle_watch_messages (&messages, (size_t)length, generation);
    }
}

static int
register_watches_locked (pocl_semaphore_command *operation)
{
  for (cl_uint i = 0; i < operation->count; ++i)
    {
      pocl_semaphore_link *link = &operation->links[i];
      const pocl_semaphore_opaque_fd *fd = link->semaphore->opaque_fd;
      if (fd == NULL)
        continue;
      link->watch_id = pocl_semaphore_fd_watch (watch_fd, fd);
      if (link->watch_id < 0)
        return errno;
      link->watch_next = watch_links;
      watch_links = link;
    }
  return 0;
}

static int
start_watcher_locked (void)
{
  watch_stop = eventfd (0, EFD_CLOEXEC);
  if (watch_stop < 0)
    return errno;
  const int status = pthread_create (&watch_thread, NULL, monitor_external, NULL);
  if (status == 0)
    watch_running = 1;
  else
    {
      close (watch_stop);
      watch_stop = -1;
    }
  return status;
}

static void __attribute__ ((destructor))
stop_watcher (void)
{
  if (!watch_running)
    return;
  int status;
  do
    status = eventfd_write (watch_stop, 1);
  while (status != 0 && errno == EINTR);
  if (status != 0)
    {
      perror ("pocl semaphore watcher shutdown");
      abort ();
    }
  PTHREAD_CHECK (pthread_join (watch_thread, NULL));
  close (watch_stop);
  close (watch_fd);
}

static void
unmonitor_external (pocl_semaphore_command *operation)
{
  if (!operation->external_monitor)
    return;
  PTHREAD_CHECK (pthread_mutex_lock (&watch_lock));
  remove_watches_locked (operation);
  operation->external_monitor = CL_FALSE;
  PTHREAD_CHECK (pthread_mutex_unlock (&watch_lock));
  pocl_release_semaphore_command (operation);
}
#endif

int
pocl_semaphore_monitor_external (pocl_semaphore_command *operation)
{
#ifdef __linux__
  if (operation->external_monitor)
    return 0;
  cl_uint i = 0;
  while (i < operation->count && !operation->links[i].semaphore->opaque_fd)
    ++i;
  if (i == operation->count)
    return 0;

  PTHREAD_CHECK (pthread_mutex_lock (&watch_lock));
  if (watch_fd < 0)
    watch_fd = inotify_init1 (IN_CLOEXEC);
  int status = watch_fd < 0 ? errno : register_watches_locked (operation);
  if (status == 0 && !watch_running)
    status = start_watcher_locked ();
  if (status == 0)
    {
      POCL_ATOMIC_INC (operation->references);
      operation->external_monitor = CL_TRUE;
    }
  else
    {
      remove_watches_locked (operation);
      if (!watch_running && watch_fd >= 0)
        {
          close (watch_fd);
          watch_fd = -1;
        }
    }
  PTHREAD_CHECK (pthread_mutex_unlock (&watch_lock));
  return status;
#else
  (void)operation;
  return 0;
#endif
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
#ifdef __linux__
  unmonitor_external (operation);
#endif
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
