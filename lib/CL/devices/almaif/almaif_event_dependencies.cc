/* almaif_event_dependencies.cc - device-side dependency eligibility.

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

static bool
is_live_aql_predecessor (cl_event source, cl_device_id device)
{
  if (source->queue == nullptr || source->queue->device != device
      || source->command_type != CL_COMMAND_NDRANGE_KERNEL)
    return false;

  /* Notifications already hold the target event lock. Never wait for a
     second predecessor's lock while traversing the target's dependencies. */
  if (!POCL_TRY_LOCK (source->pocl_lock))
    return false;

  const auto *signal = static_cast<const almaif_event_data_t *> (source->data);
  const bool issued = source->status == CL_RUNNING
    && !source->completion_in_progress && signal != nullptr
    && POCL_ATOMIC_LOAD (signal->aql_issued)
    && signal->chunk != nullptr && signal->chunk->start_address != 0;
  POCL_UNLOCK_OBJ (source);
  return issued;
}

bool
pocl_almaif_kernel_dependencies_ready (cl_event event)
{
  const cl_device_id device = event->queue->device;

  /* A JIT program can replace the currently loaded device image between
     dispatches. It must see the real host dependency completion. */
  if (!event->wait_list)
    return true;
  if (device->compiler_available || !pocl_almaif_has_work_groups (*event->command))
    return false;

  for (const event_node *edge = event->wait_list; edge; edge = edge->next)
    if (!is_live_aql_predecessor (edge->event, device))
      return false;

  POCL_MSG_PRINT_ALMAIF ("Event %" PRIu64 " uses its issued predecessor's AQL queue ordering\n", event->id);
  return true;
}
