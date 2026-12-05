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

#include <cstring>

bool only_custom_device_events_left(cl_event event) {
  event_node *dep_event = event->wait_list;

  // When the next kernel uses a different jit-compiled program
  // we cannot insert and-barrier, since the host must be able to switch
  // the program in between the kernels.
  // TODO: fix this check to work if the program is the same, or if the program
  // contains both this kernel and dependent kernels.
  // Current solution only adds and-barriers in case the device supports just
  // built-in kernels.
  if (event->queue->device->compiler_available && dep_event) {
    return false;
  }
  while (dep_event) {
    POCL_MSG_PRINT_ALMAIF("Looking at event id=%" PRIu64 "\n",
                         dep_event->event->id);
    cl_event predecessor = dep_event->event;
    cl_command_queue predecessor_queue = predecessor->queue;
    const char *dev_name = event->queue->device->short_name;
    /* The wait edge keeps the predecessor event live even when common
       retirement has detached its command payload. */
    if (predecessor_queue == nullptr
        || predecessor->command_type != CL_COMMAND_NDRANGE_KERNEL
        || std::strcmp(predecessor_queue->device->short_name, dev_name)) {
      POCL_MSG_PRINT_ALMAIF(
          "Found a dependent non-almaif event, have to wait on this cmd\n");
      return false;
    }
    dep_event = dep_event->next;
  }
  POCL_MSG_PRINT_ALMAIF("No non-custom events left, let this cmd through\n");
  return true;
}
