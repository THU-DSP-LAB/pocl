/* pocl_context_object.h - platform, context and queue objects.

   Copyright (c) 2011 Universidad Rey Juan Carlos
                 2011-2019 Pekka Jääskeläinen
                 2023-2024 Pekka Jääskeläinen / Intel Finland Oy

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

#ifndef POCL_CONTEXT_OBJECT_H
#define POCL_CONTEXT_OBJECT_H

struct _cl_platform_id {
  POCL_ICD_OBJECT_PLATFORM_ID
};

typedef struct pocl_kernel_pointer_list
{
  size_t count;
  void *pointers[];
} pocl_kernel_pointer_list;

typedef struct _context_destructor_callback context_destructor_callback_t;
struct _context_destructor_callback
{
  void (CL_CALLBACK *pfn_notify) (cl_context, void *);
  void *user_data;
  context_destructor_callback_t *next;
};

struct _cl_context {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  /* queries */
  cl_device_id *devices;
  cl_context_properties *properties;
  cl_bool gl_interop;
  /* implementation */
  unsigned num_devices;
  unsigned num_properties;

  /* the original device list given to clCreateContext,
   * required for */
  cl_device_id *create_devices;
  unsigned num_create_devices;
  /*********************************************************************/
  /* these values depend on which devices are in context;
   * they're calculated by pocl_setup_context() */

  /* The largest of max_mem_alloc_size of all devices in context */
  size_t max_mem_alloc_size;

  /* union of image formats supported by all of the devices in context,
   * per image type and kernel access mode. */
  cl_image_format *image_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_image_format *image_rw_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_image_format *image_read_write_mem_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_uint num_image_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_uint num_image_rw_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_uint num_image_read_write_mem_formats[NUM_OPENCL_IMAGE_TYPES];

  /* The device that should allocate SVM (might be == host)
   * NULL if none of devices in the context is SVM capable */
  cl_device_id svm_allocdev;

  /* The device that should allocate USM memory
   * NULL if none of devices in the context is USM capable */
  cl_device_id usm_allocdev;

  /* for enqueueing migration commands. Two reasons:
   * 1) since migration commands can execute in parallel
   * to other commands, we can increase parallelism
   * 2) in some cases (migration between 2 devices through
   * host memory), we need to put two commands in two queues,
   * and the clEnqueueX only gives us one (on the destination
   * device). */
  cl_command_queue *default_queues;

  /* The minimal required buffer alignment for all devices in the context.
   * E.g. for clCreateSubBuffer:
   * CL_MISALIGNED_SUB_BUFFER_OFFSET is returned in errcode_ret if there are no
   * devices in context associated with buffer for which the origin value
   * is aligned to the CL_DEVICE_MEM_BASE_ADDR_ALIGN value.
   */
  size_t min_buffer_alignment;

  /* List of destructor callbacks */
  context_destructor_callback_t *destructor_callbacks;

  /* List of allocations with raw host-side accessible pointers associated
   * with them (SVM, USM, DEV). */
  pocl_raw_ptr_set *raw_ptrs;

  /* State of binary semaphore operations for this context. */
  pocl_lock_t semaphore_lock;

  /* list of command queues created for the context.
   * required for clMemBlockingFreeINTEL */
  struct _cl_command_queue *command_queues;

  /* The maximum of CL_DEVICE_MEM_BASE_ADDR_ALIGN across the devices in the
   * context. */
  cl_uint mem_base_addr_align;

  /* True if none of devices support cl_ext_buffer_device_address */
  cl_bool no_devices_support_bda;

#ifdef ENABLE_LLVM
  void *llvm_context_data;
#endif

#ifdef BUILD_PROXY
  cl_context proxied_context;
#endif
};

typedef struct _pocl_data_sync_item pocl_data_sync_item;
struct _pocl_data_sync_item {
  cl_event event;
  pocl_data_sync_item *next;
};

#define POCL_MAX_QUEUE_PROPS 6

struct _cl_event;
struct _cl_command_queue {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  int user_refcount;
  /* queries */
  cl_context context;
  cl_device_id device;
  cl_command_queue_properties properties;
  /* implementation */

  /* Migration queues owned by this queue, indexed by context device. */
  cl_command_queue *migration_queues;

  /* An in-order command must join outstanding work after leaving OOO mode. */
  cl_bool join_on_next_enqueue;

  /* Events of the enqueued commands in enqueue order. */
  cl_event events;
  struct _cl_event *barrier;

  /* Number of unfinished command enqueued. */
  unsigned long command_count;

  /* The event of the last command pushed to the queue. */
  pocl_data_sync_item last_event;

  cl_queue_properties queue_properties[POCL_MAX_QUEUE_PROPS];
  unsigned num_queue_properties;

  cl_queue_priority_khr priority;
  cl_queue_throttle_khr throttle;

  /* number of user threads (via clFinish) awaiting
   * cmd-queue-finished notification (via ops->notify_cmdq_finished) */
  unsigned notification_waiting_threads;

  /* device specific data */
  void *data;

  /* list of CQs stored in cl_context */
  struct _cl_command_queue *prev, *next;

  /* Active public finish boundaries, protected by this queue's lock. */
  struct pocl_queue_finish_frontier *finish_frontiers;
};

#endif /* POCL_CONTEXT_OBJECT_H */
