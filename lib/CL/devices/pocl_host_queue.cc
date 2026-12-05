/* Queue-owned host execution and completion waiting. */

#include "pocl_host_queue.h"

#include "common.h"
#include "pocl_util.h"

#include <condition_variable>
#ifdef HOST_CPU_ENABLE_STACK_SIZE_CHECK
#include <future>
#endif
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>

namespace
{
bool
event_pending (cl_event event)
{
  POCL_LOCK_OBJ (event);
  const bool pending = event->status > CL_COMPLETE;
  POCL_UNLOCK_OBJ (event);
  return pending;
}

bool
queue_pending (cl_command_queue queue)
{
  POCL_LOCK_OBJ (queue);
  const bool pending = queue->command_count != 0;
  POCL_UNLOCK_OBJ (queue);
  return pending;
}
}

struct pocl_host_queue
{
  explicit pocl_host_queue (pocl_host_queue_prepare prepare)
      : prepare_command (prepare)
  {
  }

  const pocl_host_queue_prepare prepare_command;
  std::mutex lock;
  std::condition_variable work_available;
  std::condition_variable completion;
  std::thread worker;
  _cl_command_node *first = nullptr;
  _cl_command_node *last = nullptr;
  uint64_t generation = 0;
  bool stopped = false;
  bool destroy_on_exit = false;
  void *printf_storage = nullptr;

  ~pocl_host_queue ()
  {
    pocl_aligned_free (printf_storage);
  }

  void
  start ()
  {
    worker = std::thread ([this] { run (); });
  }

  void
  stop ()
  {
    const bool own_worker = std::this_thread::get_id () == worker.get_id ();
    {
      std::lock_guard<std::mutex> guard (lock);
      assert (first == nullptr);
      stopped = true;
      destroy_on_exit = own_worker;
    }
    work_available.notify_one ();

    if (own_worker)
      worker.detach ();
    else
      {
        worker.join ();
        delete this;
      }
  }

  void
  publish (_cl_command_node *claimed)
  {
    {
      std::lock_guard<std::mutex> guard (lock);
      assert (!stopped);
      if (last == nullptr)
        first = claimed;
      else
        last->next = claimed;
      last = claimed;
      last->next = nullptr;
    }
    work_available.notify_one ();
  }

  void
  completed ()
  {
    {
      std::lock_guard<std::mutex> guard (lock);
      ++generation;
    }
    completion.notify_all ();
  }

  template <class Pending>
  void
  wait (Pending pending)
  {
    std::unique_lock<std::mutex> guard (lock);
    for (;;)
      {
        const uint64_t observed = generation;
        /* Publishers already hold the event lock. Never take a public object
           lock while holding the private queue lock. */
        guard.unlock ();
        const bool unfinished = pending ();
        guard.lock ();
        if (!unfinished)
          return;
        completion.wait (guard, [this, observed] { return generation != observed; });
      }
  }

  _cl_command_node *
  pop ()
  {
    std::unique_lock<std::mutex> guard (lock);
    work_available.wait (guard, [this] { return stopped || first != nullptr; });
    if (stopped)
      return nullptr;

    _cl_command_node *const node = first;
    first = node->next;
    if (first == nullptr)
      last = nullptr;
    return node;
  }

  void *
  ensure_printf_storage (size_t capacity)
  {
    if (printf_storage == nullptr)
      printf_storage = pocl_aligned_malloc (MAX_EXTENDED_ALIGNMENT, capacity);
    return printf_storage;
  }

  void
  run ()
  {
    while (_cl_command_node *const claimed = pop ())
      {
        if (claimed->state == POCL_COMMAND_FAILED)
          {
            POCL_UPDATE_EVENT_FAILED (CL_FAILED, claimed->sync.event.event);
            continue;
          }

        const pocl_host_prepared_command prepared = prepare_command (claimed);
        if (prepared.status != CL_SUCCESS)
          {
            POCL_UPDATE_EVENT_FAILED (prepared.status, claimed->sync.event.event);
            continue;
          }

        if (prepared.execution != nullptr)
          claimed->command.run.device_data = prepared.execution;
        pocl_exec_command (claimed);
      }

    /* The last event can release the public queue on this thread. Its driver
       can be unloaded when that releases the context. The remaining worker
       instructions and the queue-owned storage both belong to the core. */
    if (destroy_on_exit)
      delete this;
  }
};

pocl_host_queue_start
pocl_host_queue_create (pocl_host_queue_prepare prepare)
{
  try
    {
      auto owner = std::make_unique<pocl_host_queue> (prepare);
      owner->start ();
      return { CL_SUCCESS, owner.release () };
    }
  catch (const std::bad_alloc &)
    {
      return { CL_OUT_OF_HOST_MEMORY, nullptr };
    }
  catch (const std::system_error &failure)
    {
      POCL_MSG_ERR ("Unable to start Basic queue worker: %s\n", failure.what ());
      return { CL_OUT_OF_RESOURCES, nullptr };
    }
}

void
pocl_host_queue_release (pocl_host_queue *owner)
{
  owner->stop ();
}

void
pocl_host_queue_publish (pocl_host_queue *owner, _cl_command_node *claimed)
{
  owner->publish (claimed);
}

void
pocl_host_queue_wait_event (cl_event event)
{
  auto *const owner = static_cast<pocl_host_queue *> (event->queue->data);
  owner->wait ([event] { return event_pending (event); });
}

void
pocl_host_queue_join (cl_command_queue queue)
{
  auto *const owner = static_cast<pocl_host_queue *> (queue->data);
  owner->wait ([queue] { return queue_pending (queue); });
}

void
pocl_host_queue_completed (pocl_host_queue *owner)
{
  owner->completed ();
}

void *
pocl_host_queue_printf_storage (pocl_host_queue *owner, size_t capacity)
{
  return owner->ensure_printf_storage (capacity);
}

#ifdef HOST_CPU_ENABLE_STACK_SIZE_CHECK
pocl_host_stack_size
pocl_host_worker_stack_size ()
{
  constexpr size_t conservative_stack_size = 512 * 1024;
  try
    {
      auto query = std::async (std::launch::async, [] {
        return static_cast<size_t> (POCL_GET_THREAD_STACK_SIZE ());
      });
      const size_t size = query.get ();
      return { CL_SUCCESS, size == 0 || size == static_cast<size_t> (-1)
                               ? conservative_stack_size : size };
    }
  catch (const std::bad_alloc &)
    {
      return { CL_OUT_OF_HOST_MEMORY, 0 };
    }
  catch (const std::system_error &failure)
    {
      POCL_MSG_ERR ("Unable to query Basic worker stack: %s\n", failure.what ());
      return { CL_OUT_OF_RESOURCES, 0 };
    }
}
#endif
