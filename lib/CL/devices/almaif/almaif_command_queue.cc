/* almaif_command_queue.cc - generic/example driver for hardware accelerators with memory
   mapped control.

   Copyright (c) 2019-2020 Pekka Jääskeläinen / Tampere University
                 2022 Topi Leppänen / Tampere University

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

#include "almaif.h"
#include "AlmaifShared.hh"
#include "common.h"
#include "pocl_util.h"
#include "utlist.h"

#include <unistd.h>

extern bool runningJoinRequested;
static pocl_lock_t runningLock = POCL_LOCK_INITIALIZER;
static _cl_command_node *runningList;

/* A consumer on the same physical AQL queue can rely on the kernel packet's
   barrier bit only after its producer's packet has been published. */
struct KernelDispatch
{
  cl_int status;
  bool issued;
};

static KernelDispatch
issue_kernel (AlmaifData *device, _cl_command_node *node)
{
  cl_event event = node->sync.event.event;
  pocl_update_event_running (event);
  if (!pocl_almaif_has_work_groups (*node))
    return { CL_SUCCESS, false };

  const cl_int status = submit_kernel_packet (device, node);
  if (status != CL_SUCCESS)
    return { status, false };
  auto *data = static_cast<almaif_event_data_t *> (event->data);
  POCL_ATOMIC_STORE (data->aql_issued, data->chunk != nullptr);

  POCL_LOCK (runningLock);
  DL_PREPEND (runningList, node);
  POCL_UNLOCK (runningLock);
  return { CL_SUCCESS, true };
}

/* No device owns these commands. The scheduler publishes their terminal
   status only after dropping its queue lock and any notifying event locks. */
static void
retire_unissued_kernel (cl_event event, cl_int status)
{
  if (status == CL_SUCCESS)
    POCL_UPDATE_EVENT_COMPLETE_MSG (event, "AlmaIF zero-work NDRange");
  else
    POCL_UPDATE_EVENT_FAILED_MSG (status, event,
                                  "AlmaIF could not prepare a kernel packet");
}

static void
execute_ready_command (AlmaifData &device, _cl_command_node *node)
{
  if (node->type == CL_COMMAND_NDRANGE_KERNEL)
    {
      const KernelDispatch result = issue_kernel (&device, node);
      if (!result.issued)
        {
          POCL_UNLOCK (device.CommandListLock);
          retire_unissued_kernel (node->sync.event.event, result.status);
          POCL_LOCK (device.CommandListLock);
        }
      return;
    }

  assert (pocl_command_is_ready (node->sync.event.event));
  POCL_UNLOCK (device.CommandListLock);
  pocl_exec_command (node);
  POCL_LOCK (device.CommandListLock);
}

static void
scheduleCommands (AlmaifData &device)
{
  while (_cl_command_node *node = device.ReadyList)
    {
      assert (node->sync.event.event->status == CL_SUBMITTED);
      CDL_DELETE (device.ReadyList, node);
      execute_ready_command (device, node);
    }
}

void
pocl_almaif_submit (_cl_command_node *node, cl_command_queue)
{
  node->state = POCL_COMMAND_READY;
  auto *device = static_cast<AlmaifData *> (node->device->data);
  cl_event event = node->sync.event.event;
  if (event->data == nullptr)
    {
      auto *created = static_cast<almaif_event_data_t *> (calloc (1, sizeof (almaif_event_data_t)));
      assert (created && "event data allocation failed");
      POCL_INIT_COND (created->event_cond);
      event->data = created;
    }

  if (event->failed_dependency)
    {
      POCL_UNLOCK_OBJ (event);
      POCL_UPDATE_EVENT_FAILED_MSG (CL_FAILED, event, "AlmaIF dependency failed");
      return;
    }

  if (node->type == CL_COMMAND_NDRANGE_KERNEL
      && pocl_almaif_kernel_dependencies_ready (event))
    {
      pocl_update_event_submitted (event);
      POCL_UNLOCK_OBJ (event);
      const KernelDispatch result = issue_kernel (device, node);
      if (!result.issued)
        retire_unissued_kernel (event, result.status);
      return;
    }

  POCL_LOCK (device->CommandListLock);
  pocl_command_push (node, &device->ReadyList, &device->CommandList);
  POCL_UNLOCK_OBJ (event);
  scheduleCommands (*device);
  POCL_UNLOCK (device->CommandListLock);
}

void pocl_almaif_join(cl_device_id device, cl_command_queue cq) {

  struct AlmaifData *D = (AlmaifData *)device->data;
  POCL_LOCK(D->CommandListLock);
  while (D->CommandList || D->ReadyList) {
    scheduleCommands(*D);
    POCL_UNLOCK(D->CommandListLock);
    usleep(ALMAIF_DRIVER_SLEEP);
    POCL_LOCK(D->CommandListLock);
  }

  POCL_UNLOCK(D->CommandListLock);

  POCL_LOCK_OBJ(cq);
  pthread_cond_t *cq_cond = (pthread_cond_t *)cq->data;
  assert(cq_cond);
  while (1) {
    if (cq->command_count == 0) {
      POCL_UNLOCK_OBJ(cq);
      return;
    } else {
      POCL_WAIT_COND(*cq_cond, cq->pocl_lock);
    }
  }
  return;
}

static bool
command_ready_for_almaif (cl_event event)
{
  if (event->command_type == CL_COMMAND_NDRANGE_KERNEL)
    return pocl_almaif_kernel_dependencies_ready (event);
  return pocl_command_is_ready (event);
}

void
pocl_almaif_notify (cl_device_id device, cl_event event, cl_event finished)
{
  _cl_command_node *node = event->command;
  if (event->status != CL_QUEUED || node->state != POCL_COMMAND_READY)
    return;

  if (finished->status < CL_COMPLETE || event->failed_dependency)
    {
      /* Retirement takes the queue lock before the event lock. */
      pocl_unlock_events_inorder (event, finished);
      POCL_UPDATE_EVENT_FAILED_MSG (CL_FAILED, event, "AlmaIF dependency failed");
      pocl_lock_events_inorder (finished, event);
      return;
    }

  if (!command_ready_for_almaif (event))
    return;

  auto &state = *static_cast<AlmaifData *> (device->data);
  pocl_update_event_submitted (event);
  POCL_LOCK (state.CommandListLock);
  CDL_DELETE (state.CommandList, node);
  CDL_PREPEND (state.ReadyList, node);
  /* The ready list now owns execution. Its processing can retire a
     host-only command, which must not inherit either event lock. */
  pocl_unlock_events_inorder (event, finished);
  scheduleCommands (state);
  POCL_UNLOCK (state.CommandListLock);
  pocl_lock_events_inorder (finished, event);
}

void pocl_almaif_wait_event(cl_device_id device POCL_UNUSED, cl_event event) {
  almaif_event_data_t *ed = (almaif_event_data_t *)event->data;

  POCL_LOCK_OBJ(event);
  while (event->status > CL_COMPLETE) {
    POCL_WAIT_COND(ed->event_cond, event->pocl_lock);
  }
  POCL_UNLOCK_OBJ(event);
}

void pocl_almaif_notify_cmdq_finished(cl_command_queue cq) {
  /* must be called with CQ already locked.
   * this must be a broadcast since there could be multiple
   * user threads waiting on the same command queue
   * in pthread_scheduler_wait_cq(). */
  pthread_cond_t *cq_cond = (pthread_cond_t *)cq->data;
  PTHREAD_CHECK(pthread_cond_broadcast(cq_cond));
}

void pocl_almaif_notify_event_finished(cl_event event) {
  almaif_event_data_t *ed = (almaif_event_data_t *)event->data;
  POCL_BROADCAST_COND(ed->event_cond);

  /* this is a hack required b/c pocld does not release events,
   * the "pocl_almaif_free_event_data" is not called, and because
   * almaif allocates memory from device globalmem for signals,
   * the device eventually runs out of memory. */
  if (event->command_type == CL_COMMAND_NDRANGE_KERNEL && ed->chunk != NULL) {
    pocl_free_chunk((chunk_info_t *)ed->chunk);
    ed->chunk = NULL;
  }
}

int pocl_almaif_init_queue(cl_device_id device POCL_UNUSED,
                           cl_command_queue queue) {
  queue->data = malloc(sizeof(pthread_cond_t));
  pthread_cond_t *cond = (pthread_cond_t *)queue->data;
  POCL_INIT_COND(*cond);
  return CL_SUCCESS;
}

int pocl_almaif_free_queue(cl_device_id device POCL_UNUSED,
                           cl_command_queue queue) {
  pthread_cond_t *cond = (pthread_cond_t *)queue->data;
  POCL_DESTROY_COND(*cond);
  POCL_MEM_FREE(queue->data);
  return CL_SUCCESS;
}

void pocl_almaif_free_event_data(cl_event event) {
  almaif_event_data_t *ed = (almaif_event_data_t *)event->data;
  if (ed) {
    if (ed->chunk != NULL) {
      pocl_free_chunk((chunk_info_t *)ed->chunk);
    }
    POCL_DESTROY_COND(ed->event_cond);
    POCL_MEM_FREE(event->data);
  }
  event->data = NULL;
}

void *runningThreadFunc(void *) {
  int counter = 0;
  while (!runningJoinRequested) {
    POCL_LOCK(runningLock);
    if (runningList) {
      _cl_command_node *Node = NULL;
      _cl_command_node *tmp = NULL;
      DL_FOREACH_SAFE(runningList, Node, tmp) {
        AlmaifData *AD = (AlmaifData *)Node->device->data;
        if (isEventDone(AD, Node->sync.event.event)) {
          DL_DELETE(runningList, Node);
          cl_event E = Node->sync.event.event;
#ifdef ALMAIF_DUMP_MEMORY
          POCL_MSG_PRINT_ALMAIF("FINAL MEMORY DUMP\n");
          AD->Dev->printMemoryDump();
#endif
          POCL_UNLOCK(runningLock);
          POCL_UPDATE_EVENT_COMPLETE_MSG(E, "Almaif, asynchronous NDRange    ");
          POCL_LOCK(runningLock);
        }

#ifdef ALMAIF_DUMP_MEMORY
        if ((counter % 3) == 0) {
          if (Node->device->device_side_printf) {
            chunk_info_t *PrintfBufferChunk = (chunk_info_t *)AD->PrintfBuffer;
            assert(PrintfBufferChunk);
            chunk_info_t *PrintfPositionChunk =
                (chunk_info_t *)AD->PrintfPosition;
            assert(PrintfPositionChunk);
            unsigned position =
                AD->Dev->DataMemory->Read32(PrintfPositionChunk->start_address -
                                            AD->Dev->DataMemory->PhysAddress());
            POCL_MSG_PRINT_ALMAIF(
                "Device wrote %u bytes to stdout. Printing them now:\n",
                position);
            if (position > 0) {
              char *tmp_printf_buf = (char *)malloc(position);
              AD->Dev->DataMemory->CopyFromMMAP(
                  tmp_printf_buf, PrintfBufferChunk->start_address, position);
              write(STDOUT_FILENO, tmp_printf_buf, position);
              free(tmp_printf_buf);
            }
          }
        } else {
          uint32_t pc = AD->Dev->ControlMemory->Read32(ALMAIF_STATUS_REG_PC);
          uint64_t cc =
              AD->Dev->ControlMemory->Read64(ALMAIF_STATUS_REG_CC_LOW);
          uint64_t sc =
              AD->Dev->ControlMemory->Read64(ALMAIF_STATUS_REG_SC_LOW);
          POCL_MSG_PRINT_ALMAIF(
              "PC:%" PRId32 " CC:%" PRId64 " SC:%" PRId64 "\n", pc, cc, sc);

          POCL_MSG_PRINT_ALMAIF("RUNNING MEMORY DUMP\n");
          AD->Dev->printMemoryDump();
        }
#endif
        counter++;
      }
    }
    POCL_UNLOCK(runningLock);
    usleep(ALMAIF_DRIVER_SLEEP);
  }
  return NULL;
}
