/* almaif_dispatch.cc - generic/example driver for hardware accelerators with memory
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
#include "AlmaIFDevice.hh"
#include "AlmaifCompile.hh"
#include "AlmaifShared.hh"
#include "pocl_timing.h"
#include "pocl_util.h"

#ifdef HAVE_DBDEVICE
#include "AlmaifDB/DBDevice.hh"
#endif

#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <unistd.h>

void scheduleNDRange(AlmaifData *data, _cl_command_node *cmd, size_t arg_size,
                     void *arguments) {
  _cl_command_run *run = &cmd->command.run;
  cl_kernel k = run->kernel;
  cl_program p = k->program;
  cl_event e = cmd->sync.event.event;
  almaif_event_data_t *event_data = (almaif_event_data_t *)e->data;
  int32_t kernelID = -1;
  bool SanitizeKernelName = false;

  for (auto supportedKernel : data->SupportedKernels) {
    if (strcmp(supportedKernel->name, k->name) == 0) {
      kernelID = (int32_t)supportedKernel->builtin_kernel_id;
      /* builtin kernels that come from tce_kernels.cl need compiling */
      if (p->num_builtin_kernels > 0 && p->source) {
        POCL_MSG_PRINT_ALMAIF(
            "almaif: builtin kernel with source, needs compiling\n");
        kernelID = -1;
        SanitizeKernelName = true;
      }
      break;
    }
  }
#ifdef HAVE_DBDEVICE
  if (data->Dev->isDBDevice()) {
    ((DBDevice *)(data->Dev))
        ->programBIKernelBitstream((cl_dbk_id_exp)kernelID);
    ((DBDevice *)(data->Dev))
        ->programBIKernelFirmware((cl_dbk_id_exp)kernelID);
  }
#endif

  if (kernelID == -1) {
    if (data->compilationData == NULL) {
      POCL_ABORT("almaif: scheduled an NDRange with unsupported kernel\n");
    } else {
      POCL_MSG_PRINT_ALMAIF("almaif: compiling kernel\n");
      char *SavedName = nullptr;
      if (SanitizeKernelName)
        pocl_sanitize_builtin_kernel_name(k, &SavedName);

      pocl_almaif_compile_kernel(cmd, k, cmd->device, 1);

      if (SanitizeKernelName)
        pocl_restore_builtin_kernel_name(k, SavedName);
    }
  }

  // Additional space for a signal
  size_t extraAlloc = sizeof(struct CommandMetadata);
  chunk_info_t *chunk = pocl_alloc_buffer_from_region(data->Dev->AllocRegions,
                                                      arg_size + extraAlloc);
  assert(chunk && "Failed to allocate signal/argument buffer");

  POCL_MSG_PRINT_ALMAIF("almaif: allocated 0x%zx bytes for signal/arguments "
                       "from 0x%zx\n",
                       arg_size + extraAlloc, chunk->start_address);
  assert(event_data);
  assert(event_data->chunk == NULL);
  event_data->chunk = chunk;

  size_t commandMetaAddress = chunk->start_address;
  size_t signalAddress =
      commandMetaAddress + offsetof(CommandMetadata, completion_signal);
  size_t argsAddress = chunk->start_address + sizeof(struct CommandMetadata);
  POCL_MSG_PRINT_ALMAIF("Signal address=0x%zx\n", signalAddress);
  // clear the timestamps and initial signal value
  for (unsigned offset = 0; offset < sizeof(CommandMetadata); offset += 4)
    data->Dev->DataMemory->Write32(
        commandMetaAddress - data->Dev->DataMemory->PhysAddress() + offset, 0);
  if (cmd->device->device_side_printf) {
    data->Dev->DataMemory->Write32(
        commandMetaAddress - data->Dev->DataMemory->PhysAddress() +
            offsetof(CommandMetadata, reserved0),
        ((chunk_info_t *)data->PrintfBuffer)->start_address);
    data->Dev->DataMemory->Write32(commandMetaAddress -
                                       data->Dev->DataMemory->PhysAddress() +
                                       offsetof(CommandMetadata, reserved1),
                                   cmd->device->printf_buffer_size);

    data->Dev->DataMemory->Write32(
        commandMetaAddress - data->Dev->DataMemory->PhysAddress() +
            offsetof(CommandMetadata, reserved1) + 4,
        ((chunk_info_t *)data->PrintfPosition)->start_address);
  }

  // Set arguments
  data->Dev->DataMemory->CopyToMMAP(argsAddress, arguments, arg_size);

  struct AQLDispatchPacket packet = {};

  packet.header = AQL_PACKET_INVALID;
  packet.dimensions = run->pc.work_dim; // number of dimensions

  packet.workgroup_size_x = run->pc.local_size[0];
  packet.workgroup_size_y = run->pc.local_size[1];
  packet.workgroup_size_z = run->pc.local_size[2];

  pocl_context32 pc;

  if (kernelID != -1) {
    packet.grid_size_x = run->pc.local_size[0] * run->pc.num_groups[0];
    packet.grid_size_y = run->pc.local_size[1] * run->pc.num_groups[1];
    packet.grid_size_z = run->pc.local_size[2] * run->pc.num_groups[2];
    packet.kernel_object = kernelID;
  } else {

    // Compilation needs pocl_context struct, create it, copy it to device and
    // pass the pointer to it in the 'reserved' slot of AQL kernel dispatch
    // packet.
    pc.work_dim = run->pc.work_dim;
    pc.local_size[0] = run->pc.local_size[0];
    pc.local_size[1] = run->pc.local_size[1];
    pc.local_size[2] = run->pc.local_size[2];
    pc.num_groups[0] = run->pc.num_groups[0];
    pc.num_groups[1] = run->pc.num_groups[1];
    pc.num_groups[2] = run->pc.num_groups[2];
    pc.global_offset[0] = run->pc.global_offset[0];
    pc.global_offset[1] = run->pc.global_offset[1];
    pc.global_offset[2] = run->pc.global_offset[2];
    pc.global_var_buffer = 0;

    if (cmd->device->device_side_printf) {
      pc.printf_buffer = ((chunk_info_t *)data->PrintfBuffer)->start_address;
      pc.printf_buffer_capacity = cmd->device->printf_buffer_size;
      assert(pc.printf_buffer_capacity);

      pc.printf_buffer_position =
          ((chunk_info_t *)data->PrintfPosition)->start_address;
      POCL_MSG_PRINT_ALMAIF(
          "Device side printf buffer=%d, position: %d and capacity %d \n",
          pc.printf_buffer, pc.printf_buffer_position,
          pc.printf_buffer_capacity);

      data->Dev->DataMemory->Write32(
          pc.printf_buffer_position - data->Dev->DataMemory->PhysAddress(), 0);
    }

    size_t pc_start_addr = data->compilationData->pocl_context->start_address;
    data->Dev->DataMemory->CopyToMMAP(pc_start_addr, &pc,
                                      sizeof(pocl_context32));

    if (data->Dev->RelativeAddressing) {
      pc_start_addr -= data->Dev->DataMemory->PhysAddress();
    }

    packet.reserved = pc_start_addr;

    almaif_kernel_data_t *kd =
        (almaif_kernel_data_t *)run->kernel->data[cmd->program_device_i];
    packet.kernel_object = kd->kernel_address;

    POCL_MSG_PRINT_ALMAIF("Kernel addresss=0x%" PRIu32 "\n", kd->kernel_address);
  }

  if (data->Dev->RelativeAddressing) {
    packet.kernarg_address = argsAddress - data->Dev->DataMemory->PhysAddress();
    packet.command_meta_address =
        commandMetaAddress - data->Dev->DataMemory->PhysAddress();
  } else {
    packet.kernarg_address = argsAddress;
    packet.command_meta_address = commandMetaAddress;
  }

  POCL_MSG_PRINT_ALMAIF("ArgsAddress=0x%" PRIx64 " CommandMetaAddress=0x%" PRIx64
                       " \n",
                       packet.kernarg_address, packet.command_meta_address);

  POCL_LOCK(data->AQLQueueLock);
  uint32_t queue_length = data->Dev->CQMemory->Size() / AQL_PACKET_LENGTH - 1;

  uint32_t write_iter = data->Dev->CQMemory->Read32(ALMAIF_CQ_WRITE);
  uint32_t read_iter = data->Dev->CQMemory->Read32(ALMAIF_CQ_READ);
  while (write_iter >= read_iter + queue_length) {
    POCL_MSG_PRINT_ALMAIF("write_iter=%u, read_iter=%u length=%u", write_iter,
                          read_iter, queue_length);
    usleep(ALMAIF_DRIVER_SLEEP);
    read_iter = data->Dev->CQMemory->Read32(ALMAIF_CQ_READ);
#ifdef ALMAIF_DUMP_MEMORY
    POCL_MSG_PRINT_ALMAIF("WAITING FOR CQMEMORY TO EMPTY DUMP\n");
    data->Dev->printMemoryDump();
#endif
  }
  uint32_t packet_loc =
      (write_iter % queue_length) * AQL_PACKET_LENGTH + AQL_PACKET_LENGTH;
  data->Dev->CQMemory->CopyToMMAP(
      packet_loc + data->Dev->CQMemory->PhysAddress(), &packet, 64);

#ifdef ALMAIF_DUMP_MEMORY
  POCL_MSG_PRINT_ALMAIF("PRELAUNCH MEMORY DUMP\n");
  data->Dev->printMemoryDump();
#endif

  // finally, set header as not-invalid
  data->Dev->CQMemory->Write16(packet_loc, (1 << AQL_PACKET_KERNEL_DISPATCH) |
                                               AQL_PACKET_BARRIER);

  POCL_MSG_PRINT_ALMAIF(
      "almaif: Handed off a packet for execution, write iter=%u\n", write_iter);
  // Increment queue index
  data->Dev->CQMemory->Write32(ALMAIF_CQ_WRITE, write_iter + 1);

  POCL_UNLOCK(data->AQLQueueLock);

  if (kernelID == -1 && data->compilationData &&
      data->compilationData->produce_standalone_program) {
    data->compilationData->produce_standalone_program(data, cmd, &pc, arg_size,
                                                      arguments);
  }
}

bool isEventDone(AlmaifData *data, cl_event event) {

  almaif_event_data_t *ed = (almaif_event_data_t *)event->data;
  if (ed->chunk->start_address == 0)
    return false;

  size_t commandMetaAddress = ed->chunk->start_address;
  assert(commandMetaAddress);
  size_t signalAddress =
      commandMetaAddress + offsetof(CommandMetadata, completion_signal);
  signalAddress -= data->Dev->DataMemory->PhysAddress();

  uint32_t status = data->Dev->DataMemory->Read32(signalAddress);

  if (status == 1) {
    POCL_MSG_PRINT_ALMAIF("Event %" PRIu64
                         " done, completion signal address=%zx, value=%u\n",
                         event->id, signalAddress, status);
  }

  return (status == 1);
}

#define CHECK_AND_ALIGN_ARGBUFFER(DSIZE)                                       \
  do {                                                                         \
    if (write_pos + (DSIZE) > last_pos)                                        \
      POCL_ABORT("tce: too many kernel arguments!\n");                         \
    int AlignTarget = MAX_EXTENDED_ALIGNMENT;                                  \
    unsigned T = (intptr_t)write_pos % AlignTarget;                            \
    if (T > 0)                                                                 \
      write_pos += (AlignTarget - T);                                          \
  } while (0)

static void
submit_workgroup_argbuffer(AlmaifData *D, _cl_command_node *cmd) {
  struct pocl_argument *al;
  unsigned i;
  cl_kernel kernel = cmd->command.run.kernel;
  pocl_kernel_metadata_t *meta = kernel->meta;
  struct pocl_context *pc = &cmd->command.run.pc;

  if (pc->num_groups[0] == 0 || pc->num_groups[1] == 0 || pc->num_groups[2] == 0)
    return;

  // First pass to figure out total argument size
  size_t arg_size = meta->num_args * MAX_EXTENDED_ALIGNMENT;
  char *arguments =
      (char *)pocl_aligned_malloc(MAX_EXTENDED_ALIGNMENT, arg_size);
  char *write_pos = arguments;
  char *last_pos = arguments + arg_size;
  /* TODO: Refactor this to a helper function (the argbuffer ABI). */
  /* Process the kernel arguments. Convert the opaque buffer
     pointers to real device pointers, allocate dynamic local
     memory buffers, etc. */
  for (i = 0; i < meta->num_args; ++i) {
    al = &(cmd->command.run.arguments[i]);
    if (ARG_IS_LOCAL(meta->arg_info[i]))
      // No kernels with local args at the moment, should not end up here
      POCL_ABORT_UNIMPLEMENTED("almaif: local arguments");
    else if (meta->arg_info[i].type == POCL_ARG_TYPE_POINTER) {
      /* It's legal to pass a NULL pointer to clSetKernelArguments. In
         that case we must pass the same NULL forward to the kernel.
         Otherwise, the user must have created a buffer with per device
         pointers stored in the cl_mem. */
      if (al->value == NULL) {
        *(size_t *)write_pos = 0;
      } else {
        // almaif doesn't support SVM pointers
        assert(al->is_raw_ptr == 0);
        cl_mem m = (*(cl_mem *)(al->value));
        size_t buffer = D->Dev->pointerDeviceOffset(
            &(m->device_ptrs[cmd->device->global_mem_id]));
        buffer += al->offset;
        if (D->Dev->RelativeAddressing) {
          if (D->Dev->DataMemory->isInRange(buffer)) {
            buffer -= D->Dev->DataMemory->PhysAddress();
          } else if (D->Dev->ExternalMemory->isInRange(buffer)) {
            buffer -= D->Dev->ExternalMemory->PhysAddress();
          } else {
            POCL_ABORT("almaif: buffer outside of memory");
          }
        }
        CHECK_AND_ALIGN_ARGBUFFER(4);
        *(size_t *)write_pos = buffer;
      }
      write_pos += D->Dev->PointerSize;
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_IMAGE) {
      POCL_ABORT_UNIMPLEMENTED("almaif: image arguments");
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_SAMPLER) {
      POCL_ABORT_UNIMPLEMENTED("almaif: sampler arguments");
    } else if (meta->arg_info[i].type == POCL_ARG_TYPE_PIPE) {
      cl_mem m = (*(cl_mem *)(al->value));
      int *pipe_id_ptr =
          (int *)(m->device_ptrs[cmd->device->global_mem_id].mem_ptr);
      int pipe_id = *pipe_id_ptr;
      CHECK_AND_ALIGN_ARGBUFFER(4);
      *(int *)write_pos = pipe_id;
      POCL_MSG_PRINT_ALMAIF("Setting pipe argument %d to id: %i\n", i, pipe_id);
      write_pos += 4;
    } else {
      size_t alignment = pocl_size_ceil2(al->size);
      CHECK_AND_ALIGN_ARGBUFFER(alignment);
      memcpy(write_pos, al->value, al->size);
      write_pos += al->size;
    }
  }

  scheduleNDRange(D, cmd, arg_size, arguments);

  POCL_MEM_FREE(cmd->command.run.device_data);
  free(arguments);
}


struct AbsolutePointerArgument
{
  std::uintptr_t address;
  cl_int status;
};

static AbsolutePointerArgument
pack_absolute_pointer (const _cl_command_node &command, cl_uint index)
{
  const pocl_argument &argument = command.command.run.arguments[index];
  const pocl_argument_info &info = command.command.run.kernel->meta->arg_info[index];
  if (ARG_IS_LOCAL (info) || info.type != POCL_ARG_TYPE_POINTER || argument.is_raw_ptr)
    return { 0, CL_INVALID_KERNEL_ARGS };
  if (argument.value == nullptr)
    return { 0, CL_SUCCESS };

  const cl_mem buffer = *static_cast<const cl_mem *> (argument.value);
  if (buffer == nullptr)
    return { 0, CL_SUCCESS };
  auto *device = static_cast<AlmaifData *> (command.device->data);
  pocl_mem_identifier *identity = &buffer->device_ptrs[command.device->global_mem_id];
  if (identity->mem_ptr == nullptr)
    return { 0, CL_MEM_OBJECT_ALLOCATION_FAILURE };
  const size_t address = device->Dev->pointerDeviceOffset (identity);
  if (argument.offset > std::numeric_limits<std::uintptr_t>::max () - address)
    return { 0, CL_INVALID_KERNEL_ARGS };
  return { static_cast<std::uintptr_t> (address + argument.offset), CL_SUCCESS };
}

static cl_int
submit_fixed_builtin (AlmaifData *device, _cl_command_node *command,
                      size_t slot_count)
{
  const auto &target = *device->Dev;
  if (target.RelativeAddressing || target.PointerSize != static_cast<int> (sizeof (std::uintptr_t)))
    return CL_INVALID_DEVICE;
  const auto *meta = command->command.run.kernel->meta;
  if (meta->num_args > slot_count)
    return CL_INVALID_KERNEL_ARGS;

  auto slots = std::unique_ptr<std::uintptr_t[]> (
      new (std::nothrow) std::uintptr_t[slot_count] {});
  if (!slots)
    return CL_OUT_OF_HOST_MEMORY;
  for (cl_uint i = 0; i < meta->num_args; ++i)
    {
      const AbsolutePointerArgument packed = pack_absolute_pointer (*command, i);
      if (packed.status != CL_SUCCESS)
        return packed.status;
      slots[i] = packed.address;
    }

  POCL_MSG_PRINT_ALMAIF ("Packing %u built-in arguments into %zu x %zu-byte absolute pointer slots\n",
                        meta->num_args, slot_count, sizeof (std::uintptr_t));
  scheduleNDRange (device, command, slot_count * sizeof (std::uintptr_t), slots.get ());
  return CL_SUCCESS;
}

cl_int
submit_kernel_packet (AlmaifData *device, _cl_command_node *command)
{
  const cl_program program = command->command.run.kernel->program;
  const size_t slots = device->Dev->fixedBuiltinPointerSlots ();
  if (slots != 0 && program->num_builtin_kernels && program->source == nullptr)
    return submit_fixed_builtin (device, command, slots);

  submit_workgroup_argbuffer (device, command);
  return CL_SUCCESS;
}
