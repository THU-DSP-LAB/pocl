/* almaif_profiling.cc - generic/example driver for hardware accelerators with memory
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

#include <cstring>

static cl_ulong
read_almaif_timestamp (const AlmaifData &data, size_t metadata,
                       size_t field_offset)
{
  const size_t offset = metadata - data.Dev->DataMemory->PhysAddress () + field_offset;
  const uint32_t words[] = {
    data.Dev->DataMemory->Read32 (offset),
    data.Dev->DataMemory->Read32 (offset + sizeof (uint32_t))
  };
  cl_ulong timestamp;
  std::memcpy (&timestamp, words, sizeof timestamp);
  return timestamp;
}

static cl_ulong
almaif_host_timestamp (const AlmaIFDevice &device, cl_ulong ticks)
{
  if (!device.HasHardwareClock || device.HwClockFrequency == 0)
    return ticks;
  const double nanoseconds = 1000000000.0 / device.HwClockFrequency;
  return device.HwClockStart + static_cast<cl_ulong> (ticks * nanoseconds);
}

static void
print_device_output (const AlmaifData &data)
{
  chunk_info_t *PrintfBufferChunk = (chunk_info_t *)data.PrintfBuffer;
  assert(PrintfBufferChunk);
  chunk_info_t *PrintfPositionChunk = (chunk_info_t *)data.PrintfPosition;
  assert(PrintfPositionChunk);
  unsigned position =
      data.Dev->DataMemory->Read32(PrintfPositionChunk->start_address -
                                 data.Dev->DataMemory->PhysAddress());
  POCL_MSG_PRINT_ALMAIF(
      "Device wrote %u bytes to stdout. Printing them now:\n", position);
  if (position > 0) {
    char *tmp_printf_buf = (char *)malloc(position);
    data.Dev->DataMemory->CopyFromMMAP(
        tmp_printf_buf, PrintfBufferChunk->start_address, position);
    data.Dev->DataMemory->Write32(PrintfPositionChunk->start_address -
                                    data.Dev->DataMemory->PhysAddress(),
                                0);
    pocl_write_printf_buffer(tmp_printf_buf, position);
    free(tmp_printf_buf);
  }
}

static bool
has_almaif_timing (const struct _cl_event &event, const almaif_event_data_t *state)
{
  return (event.queue->properties & CL_QUEUE_PROFILING_ENABLE)
    && event.command_type == CL_COMMAND_NDRANGE_KERNEL
    && event.status <= CL_COMPLETE && state && state->chunk;
}

void
pocl_almaif_update_event (cl_device_id device, cl_event event)
{
  const auto *state = static_cast<const almaif_event_data_t *> (event->data);
  if (!has_almaif_timing (*event, state))
    return;

  const auto &data = *static_cast<const AlmaifData *> (device->data);
  const size_t metadata = state->chunk->start_address;
  const cl_ulong start = read_almaif_timestamp (data, metadata, offsetof (CommandMetadata, start_timestamp));
  const cl_ulong end = read_almaif_timestamp (data, metadata, offsetof (CommandMetadata, finish_timestamp));
  if (start != 0)
    event->time_start = almaif_host_timestamp (*data.Dev, start);
  if (end != 0)
    event->time_end = almaif_host_timestamp (*data.Dev, end);
  if (device->device_side_printf)
    print_device_output (data);
}
