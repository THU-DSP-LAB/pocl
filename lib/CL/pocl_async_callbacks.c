/* OpenCL runtime library: pocl_util utility functions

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
#include "pocl_util.h"
#include "utlist.h"
#include "utlist_addon.h"

typedef enum
{
  POCL_CB_TYPE_EVENT,
  POCL_CB_TYPE_CONTEXT,
  POCL_CB_TYPE_MEM
} pocl_cb_type_t;

typedef struct _pocl_async_callback_item pocl_async_callback_item;
struct _pocl_async_callback_item
{
  union
  {
    struct
    {
      int status;
      cl_event event;
      event_callback_item *cb;
    } event_cb;
    struct
    {
      context_destructor_callback_t *cb;
      cl_context ctx;
    } context_cb;
    struct
    {
      mem_destructor_callback_t *cb;
      cl_mem mem;
    } mem_cb;
  } data;
  pocl_cb_type_t type;
  pocl_async_callback_item *next;
};

static pocl_async_callback_item *async_callback_list = NULL;
POCL_ALIGNAS(HOST_CPU_CACHELINE_SIZE) static pocl_cond_t async_cb_wake_cond;
POCL_ALIGNAS(HOST_CPU_CACHELINE_SIZE) static pocl_cond_t async_cb_idle_cond;
POCL_ALIGNAS(HOST_CPU_CACHELINE_SIZE) static pocl_lock_t async_cb_lock;
static int exit_pocl_async_callback_thread = CL_FALSE;
static int async_callback_active = CL_FALSE;
static pocl_thread_t async_callback_thread_id = 0;

static void
pocl_async_cb_push (pocl_async_callback_item *it)
{
  POCL_LOCK (async_cb_lock);
  LL_APPEND (async_callback_list, it);
  POCL_SIGNAL_COND (async_cb_wake_cond);
  POCL_UNLOCK (async_cb_lock);
}

void
pocl_event_cb_push (cl_event event, int status)
{
  pocl_async_callback_item *it = malloc (sizeof (pocl_async_callback_item));
  it->data.event_cb.event = event;
  it->data.event_cb.status = status;
  it->data.event_cb.cb = NULL;

  event_callback_item *tmp = NULL, *cb = NULL;
  LL_FOREACH_SAFE (event->callback_list, cb, tmp)
    {
      if ((cb->trigger_status == status)
          || (cb->trigger_status == CL_COMPLETE && status < CL_COMPLETE))
        {
          assert (event->callback_list);
          LL_DELETE (event->callback_list, cb);
          LL_APPEND (it->data.event_cb.cb, cb);
        }
    }

  it->type = POCL_CB_TYPE_EVENT;
  it->next = NULL;

  if (it->data.event_cb.cb)
    {
      POCL_RETAIN_OBJECT_UNLOCKED (event);
      pocl_async_cb_push (it);
    }
  else
    {
      free (it);
    }
}

void
pocl_context_cb_push (cl_context ctx)
{
  POCL_RETAIN_OBJECT_UNLOCKED (ctx);
  pocl_async_callback_item *it = malloc (sizeof (pocl_async_callback_item));
  it->data.context_cb.cb = ctx->destructor_callbacks;
  ctx->destructor_callbacks = NULL;
  it->data.context_cb.ctx = ctx;
  it->type = POCL_CB_TYPE_CONTEXT;
  it->next = NULL;
  pocl_async_cb_push (it);
}

void
pocl_mem_cb_push (cl_mem mem)
{
  POCL_RETAIN_OBJECT_UNLOCKED (mem);
  pocl_async_callback_item *it = malloc (sizeof (pocl_async_callback_item));
  it->data.mem_cb.cb = mem->destructor_callbacks;
  mem->destructor_callbacks = NULL;
  it->data.mem_cb.mem = mem;
  it->type = POCL_CB_TYPE_MEM;
  it->next = NULL;
  pocl_async_cb_push (it);
}

int
pocl_async_callback_wait ()
{
  if (!async_callback_thread_id)
    return CL_TRUE;
  if (POCL_THREAD_EQUAL (POCL_THREAD_SELF (), async_callback_thread_id))
    {
      POCL_MSG_WARN ("Cannot wait for asynchronous callbacks from the "
                     "callback thread itself\n");
      return CL_FALSE;
    }

  POCL_LOCK (async_cb_lock);
  while (async_callback_list != NULL || async_callback_active)
    POCL_WAIT_COND (async_cb_idle_cond, async_cb_lock);
  POCL_UNLOCK (async_cb_lock);
  return CL_TRUE;
}

void
pocl_async_callback_finish ()
{
  if (!async_callback_thread_id)
    return;
  if (!pocl_async_callback_wait ())
    POCL_ABORT ("Cannot finish asynchronous callbacks from their worker "
                "thread\n");
  POCL_LOCK (async_cb_lock);
  exit_pocl_async_callback_thread = CL_TRUE;
  POCL_SIGNAL_COND (async_cb_wake_cond);
  POCL_UNLOCK (async_cb_lock);
  POCL_JOIN_THREAD (async_callback_thread_id);
  async_callback_thread_id = 0;
  POCL_DESTROY_COND (async_cb_idle_cond);
  POCL_DESTROY_COND (async_cb_wake_cond);
  POCL_DESTROY_LOCK (async_cb_lock);
}

static void
process_event_cb (pocl_async_callback_item *it)
{
  cl_event event = it->data.event_cb.event;
  event_callback_item *cb = it->data.event_cb.cb;
  event_callback_item *next_cb = NULL;

  while (cb)
    {
      next_cb = cb->next;
      assert ((cb->trigger_status == it->data.event_cb.status)
              || (cb->trigger_status == CL_COMPLETE
                  && it->data.event_cb.status < CL_COMPLETE));
      cb->callback_function (event, cb->trigger_status, cb->user_data);
      free (cb);
      cb = next_cb;
    }
  POname (clReleaseEvent) (event);
}

static void
process_mem_cb (pocl_async_callback_item *it)
{
  cl_mem mem = it->data.mem_cb.mem;
  mem_destructor_callback_t *cb = it->data.mem_cb.cb;
  mem_destructor_callback_t *next_cb = NULL;

  /* A CL_MEM_USE_HOST_PTR callback may release the user allocation.  Device
     registrations must therefore be gone before the callback is invoked. */
  pocl_release_mem_device_resources (mem);

  while (cb)
    {
      next_cb = cb->next;
      cb->pfn_notify (mem, cb->user_data);
      free (cb);
      cb = next_cb;
    }
  POname (clReleaseMemObject) (mem);
}

static void
process_context_cb (pocl_async_callback_item *it)
{
  cl_context ctx = it->data.context_cb.ctx;
  context_destructor_callback_t *cb = it->data.context_cb.cb;
  context_destructor_callback_t *next_cb = NULL;
  while (cb)
    {
      next_cb = cb->next;
      cb->pfn_notify (ctx, cb->user_data);
      free (cb);
      cb = next_cb;
    }
  POname (clReleaseContext) (ctx);
}

static void *
pocl_async_callback_thread (void *data)
{
  POCL_LOCK (async_cb_lock);
  while (exit_pocl_async_callback_thread == CL_FALSE)
    {
      /* Event callback handling calls functions in the same order
         they were added if the status matches the specified one. */
      pocl_async_callback_item *it = NULL;
      if (async_callback_list != NULL)
        {
          it = async_callback_list;
          LL_DELETE (async_callback_list, it);
          async_callback_active = CL_TRUE;
        }
      else
        {
          POCL_WAIT_COND (async_cb_wake_cond, async_cb_lock);
        }

      if (it)
        {
          POCL_UNLOCK (async_cb_lock);
          switch (it->type)
            {
            case POCL_CB_TYPE_EVENT:
              process_event_cb (it);
              break;
            case POCL_CB_TYPE_MEM:
              process_mem_cb (it);
              break;
            case POCL_CB_TYPE_CONTEXT:
              process_context_cb (it);
              break;
            }
          free (it);
          POCL_LOCK (async_cb_lock);
          async_callback_active = CL_FALSE;
          if (async_callback_list == NULL)
            POCL_BROADCAST_COND (async_cb_idle_cond);
        }
    }

  POCL_UNLOCK (async_cb_lock);
  return NULL;
}

void
pocl_async_callback_init ()
{
  POCL_INIT_LOCK (async_cb_lock);
  POCL_INIT_COND (async_cb_wake_cond);
  POCL_INIT_COND (async_cb_idle_cond);
  exit_pocl_async_callback_thread = CL_FALSE;
  async_callback_active = CL_FALSE;
  async_callback_thread_id = 0;
  async_callback_list = NULL;
  POCL_CREATE_THREAD (async_callback_thread_id, pocl_async_callback_thread,
                      NULL);
}
