/* OpenCL runtime library: clFinish()

   Copyright (c) 2011 Erik Schnetter

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#include "pocl_cl.h"
#include "pocl-queue-finish.h"
#include "pocl_shared.h"
#include "pocl_util.h"

static void
pocl_finish_signal_task_graph (cl_command_queue command_queue)
{
#ifdef POCL_DEBUG_MESSAGES
  if (pocl_get_bool_option ("POCL_DUMP_TASK_GRAPHS", 0) == 1)
    {
      pocl_dump_dot_task_graph (command_queue->context, "pocl-task-graph.dot");
      pocl_dump_dot_task_graph_signal ();
    }
#endif
}

cl_int
pocl_finish_autonomous_queue (cl_command_queue queue)
{
  struct pocl_queue_finish_frontier frontier = { 0 };
#if defined(ENABLE_LLVM_PLATFORM_SUPPORT) && !defined(BUILDING_POCLD)
  const pocl_cond_creation created = pocl_try_create_condition ();
  frontier.wakeup = created.condition;
  const int initialized = created.error;
#else
  const int initialized = pthread_cond_init (&frontier.wakeup, NULL);
#endif
  if (initialized != 0)
    return initialized == ENOMEM ? CL_OUT_OF_HOST_MEMORY : CL_OUT_OF_RESOURCES;

  POCL_LOCK_OBJ (queue);
  POCL_RETAIN_OBJECT_UNLOCKED (queue);
  frontier.complete = queue->events == NULL;
  DL_APPEND (queue->finish_frontiers, &frontier);
  POCL_MSG_PRINT_EVENTS (
      "clFinish captured CQ %" PRIu64 " frontier with %lu unfinished commands\n",
      queue->id, queue->command_count);
  POCL_UNLOCK_OBJ (queue);

  pocl_finish_signal_task_graph (queue);
  const cl_int status = POname (clFlush) (queue);
  POCL_LOCK_OBJ (queue);
  while (status == CL_SUCCESS && !frontier.complete)
    POCL_WAIT_COND (frontier.wakeup, queue->pocl_lock);
  DL_DELETE (queue->finish_frontiers, &frontier);
  POCL_UNLOCK_OBJ (queue);
  POCL_DESTROY_COND (frontier.wakeup);
  PoCLReleaseCommandQueue (queue);
  return status;
}

static cl_int
pocl_finish_with_legacy_join (cl_command_queue queue)
{
  pocl_finish_signal_task_graph (queue);
  const cl_int status = POname (clFlush) (queue);
  if (status != CL_SUCCESS)
    return status;

  POCL_LOCK_OBJ (queue);
  ++queue->notification_waiting_threads;
  POCL_RETAIN_OBJECT_UNLOCKED (queue);
  POCL_UNLOCK_OBJ (queue);

  queue->device->ops->join (queue->device, queue);

  POCL_LOCK_OBJ (queue);
  --queue->notification_waiting_threads;
  POCL_UNLOCK_OBJ (queue);
  PoCLReleaseCommandQueue (queue);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_int CL_API_CALL
POname (clFinish) (cl_command_queue queue) CL_API_SUFFIX__VERSION_1_0
{
  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (queue)), CL_INVALID_COMMAND_QUEUE);
  const struct pocl_device_ops *ops = queue->device->ops;
  if (ops->finish)
    return ops->finish (queue);
  return pocl_finish_with_legacy_join (queue);
}
POsym (clFinish)
