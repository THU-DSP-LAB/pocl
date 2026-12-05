/* almaif.cc - generic/example driver for hardware accelerators with memory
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
#include "AlmaIFRegion.hh"
#include "MMAPDevice.hh"
#include "config.h"

#ifdef HAVE_XRT
#include "XilinxXrtDevice.hh"
#define HAVE_DBDEVICE
#endif

#ifdef HAVE_DBDEVICE
#include "AlmaifDB/AlmaIFBitstreamDatabaseManager.hh"
#include "AlmaifDB/DBDevice.hh"
#endif

#include "EmulationDevice.hh"

#ifdef TCE_AVAILABLE
#include "openasip/TTASimDevice.hh"
#endif

#include "AlmaifCompile.hh"
#include "AlmaifShared.hh"
#include "bufalloc.h"
#include "common.h"
#include "common_driver.h"
#include "devices.h"
#include "openasip/AlmaifCompileOpenasip.hh"
#include "pocl_builtin_kernels.h"
#include "pocl_cl.h"
#include "pocl_timing.h"
#include "pocl_util.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <climits>
#include <iostream>
#include <set>
#include <string>
#include <vector>

extern int pocl_offline_compile;

class SimpleSimulatorFrontend;

//#define ALMAIF_DUMP_MEMORY
pocl_lock_t globalMemIDLock = POCL_LOCK_INITIALIZER;
bool isGlobalMemIDSet = false;
int GlobalMemID;

pocl_lock_t runningDeviceLock = POCL_LOCK_INITIALIZER;
int runningDeviceCount = 0;
pocl_thread_t runningThread;
void *runningThreadFunc(void *);
bool runningJoinRequested = false;

void pocl_almaif_init_device_ops(struct pocl_device_ops *ops) {

  ops->device_name = "almaif";
  ops->init = pocl_almaif_init;
  ops->uninit = pocl_almaif_uninit;
  ops->probe = pocl_almaif_probe;
  ops->build_hash = pocl_almaif_build_hash;
  ops->setup_metadata = pocl_setup_builtin_metadata;

  /* TODO: Bufalloc-based allocation from the onchip memories. */
  ops->alloc_mem_obj = pocl_almaif_alloc_mem_obj;
  ops->free = pocl_almaif_free;
  ops->write = pocl_almaif_write;
  ops->read = pocl_almaif_read;
  ops->copy = pocl_almaif_copy;

  ops->map_mem = pocl_almaif_map_mem;
  ops->unmap_mem = pocl_almaif_unmap_mem;
  ops->get_mapping_ptr = pocl_driver_get_mapping_ptr;
  ops->free_mapping_ptr = pocl_driver_free_mapping_ptr;

  ops->submit = pocl_almaif_submit;
  ops->join = pocl_almaif_join;
  ops->notify = pocl_almaif_notify;
  ops->broadcast = pocl_broadcast;
  ops->run = pocl_almaif_run;
  //  ops->update_event = pocl_almaif_update_event;
  ops->free_event_data = pocl_almaif_free_event_data;
  ops->update_event = pocl_almaif_update_event;

  ops->wait_event = pocl_almaif_wait_event;
  ops->notify_event_finished = pocl_almaif_notify_event_finished;
  ops->notify_cmdq_finished = pocl_almaif_notify_cmdq_finished;
  ops->init_queue = pocl_almaif_init_queue;
  ops->free_queue = pocl_almaif_free_queue;

  ops->build_builtin = pocl_almaif_build_builtin;
  ops->free_program = pocl_driver_free_program;

  ops->copy_rect = pocl_almaif_copy_rect;
  ops->read_rect = pocl_almaif_read_rect;
  ops->write_rect = pocl_almaif_write_rect;

  ops->memfill = pocl_almaif_memfill;
}

// AlmaIF's driver by default has nothing to build for BiKs.
int pocl_almaif_build_builtin(cl_program program POCL_UNUSED,
                              cl_uint device_i POCL_UNUSED) {
  return CL_SUCCESS;
}

void pocl_almaif_write(void *data, const void *__restrict__ src_host_ptr,
                       pocl_mem_identifier *dst_mem_id,
                       cl_mem dst_buf POCL_UNUSED, size_t offset, size_t size) {
  AlmaifData *d = (AlmaifData *)data;

  d->Dev->writeDataToDevice(dst_mem_id, (const char *__restrict)src_host_ptr,
                            size, offset);
}

void pocl_almaif_read(void *data, void *__restrict__ dst_host_ptr,
                      pocl_mem_identifier *src_mem_id,
                      cl_mem src_buf POCL_UNUSED, size_t offset, size_t size) {
  AlmaifData *d = (AlmaifData *)data;

  d->Dev->readDataFromDevice((char *__restrict__)dst_host_ptr, src_mem_id, size,
                             offset);
}

void pocl_almaif_copy(void *data, pocl_mem_identifier *dst_mem_id,
                      cl_mem dst_buf POCL_UNUSED,
                      pocl_mem_identifier *src_mem_id,
                      cl_mem src_buf POCL_UNUSED, size_t dst_offset,
                      size_t src_offset, size_t size) {

  chunk_info_t *src_chunk = (chunk_info_t *)src_mem_id->mem_ptr;
  chunk_info_t *dst_chunk = (chunk_info_t *)dst_mem_id->mem_ptr;
  size_t src = src_chunk->start_address + src_offset;
  size_t dst = dst_chunk->start_address + dst_offset;
  if (src == dst) {
    return;
  }
  AlmaifData *d = (AlmaifData *)data;

  if (d->Dev->DataMemory->isInRange(dst)) {
    POCL_MSG_PRINT_ALMAIF("almaif: Copying %zu bytes from %zx to 0x%zx\n", size,
                         src, dst);
    if (d->Dev->DataMemory->isInRange(src)) {
      d->Dev->DataMemory->CopyInMem(src, dst, size);
    } else {
      char *__restrict__ src_ptr = (char *)src_mem_id->mem_ptr;
      d->Dev->DataMemory->CopyToMMAP(dst, src_ptr + src_offset, size);
    }
  } else if (d->Dev->ExternalMemory && d->Dev->ExternalMemory->isInRange(dst)) {
    POCL_MSG_PRINT_ALMAIF("almaif: Copying %zu bytes to external 0x%zx\n", size,
                         dst);
    d->Dev->ExternalMemory->CopyInMem(src, dst, size);

  } else {
    POCL_ABORT("Attempt to copy data outside the device memories\n");
  }
}

void pocl_almaif_memfill(void *data, pocl_mem_identifier *dst_mem_id,
                      cl_mem dst_buf, size_t size, size_t offset,
                      const void *__restrict__ pattern, size_t pattern_size) {
  void *tmp_memfill_buf = pocl_aligned_malloc(MAX_EXTENDED_ALIGNMENT, size);
  assert(tmp_memfill_buf);
  pocl_fill_aligned_buf_with_pattern(tmp_memfill_buf, 0, size, pattern,
                                     pattern_size);
  pocl_almaif_write(data, tmp_memfill_buf, dst_mem_id, dst_buf, offset, size);

  POCL_MEM_FREE(tmp_memfill_buf);
}

cl_int pocl_almaif_alloc_mem_obj(cl_device_id device, cl_mem mem_obj,
                                 void *host_ptr POCL_UNUSED) {

  AlmaifData *data = (AlmaifData *)device->data;

  cl_int alloc_success = CL_SUCCESS;
  if (mem_obj->type == CL_MEM_OBJECT_PIPE) {
    pocl_mem_identifier *p = &mem_obj->device_ptrs[device->global_mem_id];
    alloc_success = data->Dev->allocatePipe(p, mem_obj->pipe_max_packets);
  } else {
    /* almaif driver doesn't preallocate */
    if ((mem_obj->flags & CL_MEM_ALLOC_HOST_PTR) &&
        (mem_obj->mem_host_ptr == NULL))
      return CL_MEM_OBJECT_ALLOCATION_FAILURE;

    pocl_mem_identifier *p = &mem_obj->device_ptrs[device->global_mem_id];
    alloc_success = data->Dev->allocateBuffer(p, mem_obj->size);
  }

  return alloc_success;
}

void pocl_almaif_free(cl_device_id device, cl_mem mem) {

  pocl_mem_identifier *p = &mem->device_ptrs[device->global_mem_id];
  AlmaifData *data = (AlmaifData *)device->data;

  if (mem->type == CL_MEM_OBJECT_PIPE) {
    data->Dev->freePipe(p);
  } else {
    data->Dev->freeBuffer(p);
  }

  p->mem_ptr = NULL;
  p->version = 0;

}

cl_int pocl_almaif_map_mem(void *data, pocl_mem_identifier *src_mem_id,
                          cl_mem src_buf, mem_mapping_t *map) {

  /* Synch the device global region to the host memory. */
  pocl_almaif_read(data, map->host_ptr, src_mem_id, src_buf, map->offset,
                  map->size);

  return CL_SUCCESS;
}

cl_int pocl_almaif_unmap_mem(void *data, pocl_mem_identifier *dst_mem_id,
                            cl_mem dst_buf, mem_mapping_t *map) {

  if (map->map_flags != CL_MAP_READ) {
  /* Synch the host memory to the device global region. */
  pocl_almaif_write(data, map->host_ptr, dst_mem_id, dst_buf, map->offset,
                  map->size);
  }

  return CL_SUCCESS;
}


cl_int pocl_almaif_init(unsigned j, cl_device_id dev, const char *parameters) {

  SETUP_DEVICE_CL_VERSION(dev, 1, 2);
  dev->type = CL_DEVICE_TYPE_CUSTOM;
  dev->long_name = (char *)"memory mapped custom device";
  dev->short_name = "almaif";
  dev->vendor = "pocl";
  dev->version = "1.2";
  dev->extensions = "";
  dev->profile = "FULL_PROFILE";

  dev->profiling_timer_resolution = 1000;
  dev->profile = "EMBEDDED_PROFILE";
  // TODO not sure about these 2
  dev->max_mem_alloc_size = 100 * 1024 * 1024;
  dev->mem_base_addr_align = 16;
  dev->max_constant_buffer_size = 32768;
  dev->local_mem_size = 16384;
  dev->max_work_item_dimensions = 3;
  // kernel param size. this is a bit arbitrary
  dev->max_parameter_size = 64;
  dev->address_bits = 32;
  dev->on_host_queue_props = CL_QUEUE_PROFILING_ENABLE;

  // This would be more logical as a per builtin kernel value?
  // there is a way to query it: clGetKernelWorkGroupInfo
  /*
   * CL_​KERNEL_​GLOBAL_​WORK_​SIZE
   * query the maximum global size that can be used to execute a kernel
   * (i.e. global_work_size argument to clEnqueueNDRangeKernel) on a custom
   * device
   *
   * CL_​KERNEL_​WORK_​GROUP_​SIZE
   * query the maximum workgroup size that can be used to execute the kernel
   * on a specific device given by device.
   */
  // Either way, the minimum is 3 for a device
  dev->max_work_item_dimensions = 3;
  dev->max_work_group_size = dev->max_work_item_sizes[0] =
      dev->max_work_item_sizes[1] = dev->max_work_item_sizes[2] = 1024;
  dev->max_work_item_sizes[0] = dev->max_work_item_sizes[1] =
      dev->max_work_item_sizes[2] = dev->max_work_group_size = 64;
  dev->preferred_wg_size_multiple = 8;

  AlmaifData *D = new AlmaifData;
  D->Available = CL_TRUE;
  dev->available = &(D->Available);
  dev->data = (void *)D;

  char *scanParams;
  if (parameters) {
    // strtok_r() modifies string, copy it to be nice
    scanParams = strdup(parameters);
  } else {
    POCL_MSG_PRINT_ALMAIF("Parameters were not given. Creating emulation "
                          "device with built-in kernels 0,1,2,4,9.\n");
    scanParams = strdup("0xE,0,1,2,4,9");
  }

  char *savePtr;
  char *paramToken = strtok_r(scanParams, ",", &savePtr);
  D->BaseAddress = strtoull(paramToken, NULL, 0);

  std::string supportedList;
  std::string device_init_file = "";
  if (D->BaseAddress != POCL_ALMAIFDEVICE_EMULATION) {
    paramToken = strtok_r(NULL, ",", &savePtr);
    assert(paramToken);
    device_init_file = paramToken;
    POCL_MSG_PRINT_ALMAIF("Enabling device with device init file name %s\n",
                          device_init_file.c_str());
  }

  bool enable_compilation = false;

  // almaif devices are little endian by default, but the emulation device is
  // host dependant
  dev->endian_little = D->BaseAddress == POCL_ALMAIFDEVICE_EMULATION
                           ? !(WORDS_BIGENDIAN)
                           : CL_TRUE;
  if (D->BaseAddress == POCL_ALMAIFDEVICE_EMULATION) {
    dev->long_name = (char *)"almaif emulation device";
  }

  if (!pocl_offline_compile) {

    // Recognize whether we are emulating or not
    if (D->BaseAddress == POCL_ALMAIFDEVICE_EMULATION) {
      D->Dev = new EmulationDevice();
    } else if (D->BaseAddress == POCL_ALMAIFDEVICE_XRT) {
#ifdef HAVE_XRT
      D->Dev = new XilinxXrtDevice(device_init_file, j);
#else
      POCL_ABORT(
          "Almaif: tried enabling XilinxXrtDevice but it's not available\n");
#endif
    } else if (D->BaseAddress == POCL_ALMAIFDEVICE_TTASIM) {
#ifdef TCE_AVAILABLE
      D->Dev = new TTASimDevice(device_init_file);
      enable_compilation = true;
#else
      POCL_ABORT("almaif: Tried enabling TTASim device, but it's not available. "
                 "Did you set ENABLE_TCE=1?\n");
#endif
    } else if (D->BaseAddress == POCL_ALMAIFDEVICE_BITSTREAMDATABASE) {
#ifdef HAVE_DBDEVICE
      D->Dev = new DBDevice(device_init_file);
#else
      POCL_ABORT("Almaif: tried enabling DBDevice but it's not available\n");
#endif
    } else {
      D->Dev = new MMAPDevice(D->BaseAddress, device_init_file);
    }

    if (!(D->Dev->RelativeAddressing)) {
      POCL_LOCK(globalMemIDLock);
      if (isGlobalMemIDSet) {
        dev->global_mem_id = GlobalMemID;
      } else {
        GlobalMemID = dev->dev_id;
        isGlobalMemIDSet = true;
      }
      POCL_UNLOCK(globalMemIDLock);
    }
    dev->global_mem_size = D->Dev->DataMemory->Size();
    if (D->Dev->ExternalMemory != nullptr &&
        D->Dev->ExternalMemory->Size() > D->Dev->DataMemory->Size())
      dev->global_mem_size = D->Dev->ExternalMemory->Size();

  } else {
    POCL_MSG_PRINT_ALMAIF(
        "Starting offline compilation device initialization\n");
  }

  if (D->Dev->isDBDevice()) {
#ifdef HAVE_DBDEVICE
    std::vector<cl_dbk_id_exp> bik_list =
        ((DBDevice *)(D->Dev))->supportedBuiltinKernels();

    for (const cl_dbk_id_exp &kernelId : bik_list) {

      bool found = false;
      for (size_t i = 0; i < BIKERNELS; ++i) {
        if (pocl_BIDescriptors[i].builtin_kernel_id == kernelId) {
          if (supportedList.size() > 0)
            supportedList += ";";
          supportedList += pocl_BIDescriptors[i].name;
          D->SupportedKernels.insert(&pocl_BIDescriptors[i]);
          found = true;
          break;
        }
      }
      if (kernelId == POCL_CDBI_JIT_COMPILER) {
        enable_compilation = true;
      } else if (!found) {
        POCL_ABORT("almaif: Unknown Kernel ID (%i) coming from database\n",
                   kernelId);
      }
    }
#endif
  } else {
    while ((paramToken = strtok_r(NULL, ",", &savePtr))) {
      auto token = strtoul(paramToken, NULL, 0);
      cl_dbk_id_exp kernelId = static_cast<cl_dbk_id_exp>(token);

      bool found = false;
      for (size_t i = 0; i < BIKERNELS; ++i) {
        if (pocl_BIDescriptors[i].builtin_kernel_id == kernelId) {
          if (supportedList.size() > 0)
            supportedList += ";";
          supportedList += pocl_BIDescriptors[i].name;
          D->SupportedKernels.insert(&pocl_BIDescriptors[i]);
          found = true;
          break;
        }
      }
      if (kernelId == POCL_CDBI_JIT_COMPILER) {
        enable_compilation = true;
      } else if (!found) {
        POCL_ABORT("almaif: Unknown Kernel ID (%lu) given\n", token);
      }
    }
  }

  dev->builtin_kernel_list = strdup(supportedList.c_str());
  dev->num_builtin_kernels = D->SupportedKernels.size();
  pocl_setup_builtin_kernels_with_version(dev);
  POCL_MSG_PRINT_ALMAIF(
      "almaif: accelerator at 0x%zx with %zu builtin kernels (%s)\n",
      D->BaseAddress, D->SupportedKernels.size(), dev->builtin_kernel_list);

  free(scanParams);

  if (D->Dev->pipeCount() > 0) {
    dev->pipe_support = CL_TRUE;
    dev->max_pipe_args = ALMAIF_MAX_PIPE_COUNT;
    dev->max_pipe_active_res = 1;
    dev->max_pipe_packet_size = 512;
  }

  if (enable_compilation) {

    dev->compiler_available = CL_TRUE;
    dev->linker_available = CL_TRUE;
    std::string adf_file = device_init_file + ".adf";
    pocl_almaif_compile_init(j, dev, adf_file);

  } else {
    D->compilationData = NULL;
    dev->compiler_available = CL_FALSE;
    dev->linker_available = CL_FALSE;
  }

  dev->device_side_printf = 1;
  dev->printf_buffer_size = PRINTF_BUFFER_SIZE / 4;
  chunk_info_t *chunk = NULL;
  chunk = pocl_alloc_buffer(D->Dev->AllocRegions, dev->printf_buffer_size);
  if (chunk == NULL) {
    POCL_MSG_WARN("Almaif: Can't allocate %lu bytes for printf buffer\n",
                  dev->printf_buffer_size);
    dev->device_side_printf = 0;
  } else {
    POCL_MSG_PRINT_ALMAIF("Allocated printf buffer of size %lu from %lu\n",
                          dev->printf_buffer_size, chunk->start_address);
    D->PrintfBuffer = chunk;

    D->PrintfPosition = pocl_alloc_buffer(D->Dev->AllocRegions, 4);
    if (D->PrintfPosition == NULL) {
      POCL_ABORT("Almaif: Can't allocate 4 bytes for printf index\n");
    }
  }

  POCL_MSG_PRINT_ALMAIF("almaif: mmap done\n");
  if (pocl_offline_compile) {
    std::cout << "Offline compilation device initialized" << std::endl;
    return CL_SUCCESS;
  }
  for (unsigned i = 0; i < (D->Dev->DataMemory->Size() >> 2); i++) {
    //    D->Dev->DataMemory->Write32(4 * i, 0);
  }
  for (unsigned i = 0; i < (D->Dev->CQMemory->Size() >> 2); i++) {
    //    D->Dev->CQMemory->Write32(4 * i, 0);
  }
  // Initialize AQL queue by setting all headers to invalid
  POCL_MSG_PRINT_ALMAIF("Initializing AQL Packet cqmemory size=%zu\n",
                        D->Dev->CQMemory->Size());
  for (uint32_t i = AQL_PACKET_LENGTH; i < D->Dev->CQMemory->Size();
       i += AQL_PACKET_LENGTH) {
    D->Dev->CQMemory->Write16(i, AQL_PACKET_INVALID);
  }
  D->Dev->CQMemory->Write32(ALMAIF_CQ_WRITE, 0);
  D->Dev->CQMemory->Write32(ALMAIF_CQ_READ, 0);

#ifdef ALMAIF_DUMP_MEMORY
  POCL_MSG_PRINT_ALMAIF("INIT MEMORY DUMP\n");
  D->Dev->printMemoryDump();
#endif

  // Lift accelerator reset
  D->Dev->ControlMemory->Write32(ALMAIF_CONTROL_REG_COMMAND, ALMAIF_CONTINUE_CMD);
  D->Dev->HwClockStart = pocl_gettimemono_ns();

  D->ReadyList = NULL;
  D->CommandList = NULL;
  POCL_INIT_LOCK(D->CommandListLock);
  POCL_INIT_LOCK(D->AQLQueueLock);

  POCL_LOCK(runningDeviceLock);
  if (runningDeviceCount == 0) {
    runningJoinRequested = false;
    POCL_CREATE_THREAD(runningThread, &runningThreadFunc, NULL);
  }
  runningDeviceCount++;
  POCL_UNLOCK(runningDeviceLock);

  if (D->BaseAddress == POCL_ALMAIFDEVICE_EMULATION) {
    POCL_MSG_PRINT_ALMAIF("Custom emulation device %d initialized \n", j);
  } else {
    POCL_MSG_PRINT_ALMAIF("Custom device %d initialized \n", j);
  }
  return CL_SUCCESS;
}

cl_int pocl_almaif_uninit(unsigned j POCL_UNUSED, cl_device_id device) {
  POCL_MSG_PRINT_ALMAIF("almaif: uninit\n");

  POCL_LOCK(runningDeviceLock);
  runningDeviceCount--;
  if (runningDeviceCount == 0) {
    runningJoinRequested = true;
    POCL_JOIN_THREAD(runningThread);
  }
  POCL_UNLOCK(runningDeviceLock);

  AlmaifData *D = (AlmaifData *)device->data;
  if (D->compilationData != NULL) {
    pocl_almaif_compile_uninit(device);
    D->compilationData = NULL;
  }

  delete D->Dev;
  delete D;
  return CL_SUCCESS;
}

unsigned int pocl_almaif_probe(struct pocl_device_ops *ops) {
  int env_count = pocl_device_get_env_count(ops->device_name);

  if (env_count < 0) {
    return 1;
  } else {
    return env_count;
  }
}

char *pocl_almaif_build_hash(cl_device_id /*device*/) {
  char *res = (char *)calloc(1000, sizeof(char));
  snprintf(res, 1000, "almaif-%s", HOST_DEVICE_BUILD_HASH);
  return res;
}

void pocl_almaif_update_event(cl_device_id device, cl_event event) {
  AlmaifData *D = (AlmaifData *)device->data;
  almaif_event_data_t *ed = (almaif_event_data_t *)event->data;
  union {
    struct {
      uint32_t a;
      uint32_t b;
    } u32;
    uint64_t u64;
  } timestamp;

  if ((event->queue->properties & CL_QUEUE_PROFILING_ENABLE) &&
      (event->command_type == CL_COMMAND_NDRANGE_KERNEL)) {

    if (event->status <= CL_COMPLETE) {
      assert(ed);
      size_t commandMetaAddress = ed->chunk->start_address;
      assert(commandMetaAddress);
      commandMetaAddress -= D->Dev->DataMemory->PhysAddress();

      timestamp.u32.a = D->Dev->DataMemory->Read32(
          commandMetaAddress + offsetof(CommandMetadata, start_timestamp));
      timestamp.u32.b = D->Dev->DataMemory->Read32(
          commandMetaAddress + offsetof(CommandMetadata, start_timestamp) +
          sizeof(uint32_t));
      if (timestamp.u64 > 0)
        event->time_start = timestamp.u64;

      timestamp.u32.a = D->Dev->DataMemory->Read32(
          commandMetaAddress + offsetof(CommandMetadata, finish_timestamp));
      timestamp.u32.b = D->Dev->DataMemory->Read32(
          commandMetaAddress + offsetof(CommandMetadata, finish_timestamp) +
          sizeof(uint32_t));
      if (timestamp.u64 > 0)
        event->time_end = timestamp.u64;

      // recalculation of timestamps to host clock
      if (D->Dev->HasHardwareClock && D->Dev->HwClockFrequency > 0) {
        double NsPerClock =
            (double)1000000000.0 / (double)D->Dev->HwClockFrequency;

        double StartNs = (double)event->time_start * NsPerClock;
        event->time_start = D->Dev->HwClockStart + (uint64_t)StartNs;

        double EndNs = (double)event->time_end * NsPerClock;
        event->time_end = D->Dev->HwClockStart + (uint64_t)EndNs;
      }

      if (device->device_side_printf) {
        chunk_info_t *PrintfBufferChunk = (chunk_info_t *)D->PrintfBuffer;
        assert(PrintfBufferChunk);
        chunk_info_t *PrintfPositionChunk = (chunk_info_t *)D->PrintfPosition;
        assert(PrintfPositionChunk);
        unsigned position =
            D->Dev->DataMemory->Read32(PrintfPositionChunk->start_address -
                                       D->Dev->DataMemory->PhysAddress());
        POCL_MSG_PRINT_ALMAIF(
            "Device wrote %u bytes to stdout. Printing them now:\n", position);
        if (position > 0) {
          char *tmp_printf_buf = (char *)malloc(position);
          D->Dev->DataMemory->CopyFromMMAP(
              tmp_printf_buf, PrintfBufferChunk->start_address, position);
          D->Dev->DataMemory->Write32(PrintfPositionChunk->start_address -
                                          D->Dev->DataMemory->PhysAddress(),
                                      0);
          pocl_write_printf_buffer(tmp_printf_buf, position);
          free(tmp_printf_buf);
        }
      }
    }
  }
}

void pocl_almaif_run(void *data POCL_UNUSED,
                     _cl_command_node *cmd POCL_UNUSED) {}

void pocl_almaif_copy_rect(
    void *data, pocl_mem_identifier *dst_mem_id, cl_mem dst_buf POCL_UNUSED,
    pocl_mem_identifier *src_mem_id, cl_mem src_buf POCL_UNUSED,
    const size_t *__restrict__ const dst_origin,
    const size_t *__restrict__ const src_origin,
    const size_t *__restrict__ const region, size_t const dst_row_pitch,
    size_t const dst_slice_pitch, size_t const src_row_pitch,
    size_t const src_slice_pitch) {
  AlmaifData *d = (AlmaifData *)data;

  size_t src_offset = src_origin[0] + src_row_pitch * src_origin[1] +
                      src_slice_pitch * src_origin[2];
  size_t dst_offset = dst_origin[0] + dst_row_pitch * dst_origin[1] +
                      dst_slice_pitch * dst_origin[2];

  size_t j, k, i;

  /* TODO: handle overlaping regions */

  for (k = 0; k < region[2]; ++k)
    for (j = 0; j < region[1]; ++j)
      for (i = 0; i < region[0]; i++) {
        char val;
        d->Dev->readDataFromDevice(&val, src_mem_id, 1,
                                   src_offset + src_row_pitch * j +
                                       src_slice_pitch * k + i);
        d->Dev->writeDataToDevice(dst_mem_id, &val, 1,
                                  dst_offset + dst_row_pitch * j +
                                      dst_slice_pitch * k + i);
      }
}

void pocl_almaif_write_rect(void *data, const void *__restrict__ src_host_ptr,
                            pocl_mem_identifier *dst_mem_id,
                            cl_mem dst_buf POCL_UNUSED,
                            const size_t *__restrict__ const buffer_origin,
                            const size_t *__restrict__ const host_origin,
                            const size_t *__restrict__ const region,
                            size_t const buffer_row_pitch,
                            size_t const buffer_slice_pitch,
                            size_t const host_row_pitch,
                            size_t const host_slice_pitch) {
  AlmaifData *d = (AlmaifData *)data;
  size_t adjusted_dst_offset = buffer_origin[0] +
                               buffer_row_pitch * buffer_origin[1] +
                               buffer_slice_pitch * buffer_origin[2];

  char const *__restrict__ const adjusted_host_ptr =
      (char const *)src_host_ptr + host_origin[0] +
      host_row_pitch * host_origin[1] + host_slice_pitch * host_origin[2];

  size_t j, k;

  /* TODO: handle overlapping regions */

  for (k = 0; k < region[2]; ++k)
    for (j = 0; j < region[1]; ++j) {
      size_t s_offset = host_row_pitch * j + host_slice_pitch * k;

      size_t d_offset = buffer_row_pitch * j + buffer_slice_pitch * k;

      d->Dev->writeDataToDevice(dst_mem_id, adjusted_host_ptr + s_offset,
                                region[0], adjusted_dst_offset + d_offset);
    }
}

void pocl_almaif_read_rect(void *data, void *__restrict__ dst_host_ptr,
                           pocl_mem_identifier *src_mem_id,
                           cl_mem src_buf POCL_UNUSED,
                           const size_t *__restrict__ const buffer_origin,
                           const size_t *__restrict__ const host_origin,
                           const size_t *__restrict__ const region,
                           size_t const buffer_row_pitch,
                           size_t const buffer_slice_pitch,
                           size_t const host_row_pitch,
                           size_t const host_slice_pitch) {
  AlmaifData *d = (AlmaifData *)data;
  size_t adjusted_src_offset = buffer_origin[0] +
                               buffer_row_pitch * buffer_origin[1] +
                               buffer_slice_pitch * buffer_origin[2];

  char *__restrict__ const adjusted_host_ptr =
      (char *)dst_host_ptr + host_origin[0] + host_row_pitch * host_origin[1] +
      host_slice_pitch * host_origin[2];

  size_t j, k;

  /* TODO: handle overlaping regions */

  for (k = 0; k < region[2]; ++k)
    for (j = 0; j < region[1]; ++j) {
      size_t d_offset = host_row_pitch * j + host_slice_pitch * k;
      size_t s_offset = buffer_row_pitch * j + buffer_slice_pitch * k;
      d->Dev->readDataFromDevice(adjusted_host_ptr + d_offset, src_mem_id,
                                 region[0], adjusted_src_offset + s_offset);
    }
}
