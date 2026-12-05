/* pocl_event_object.h - event and sampler representation.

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

#ifndef POCL_EVENT_OBJECT_H
#define POCL_EVENT_OBJECT_H

typedef struct event_callback_item event_callback_item;
struct event_callback_item
{
  void(CL_CALLBACK *callback_function) (cl_event, cl_int, void *);
  void *user_data;
  cl_int trigger_status;
  struct event_callback_item *next;
};


struct event_node
{
  cl_event event;
  event_node *next;
};

#define MAX_EVENT_DEPS 60

/* Optional metadata for events for improved profile data readability etc. */
typedef struct _pocl_event_md
{
  /* The kernel executed by the NDRange command associated with the event,
     if any. */
  cl_kernel kernel;

  size_t num_deps;
  // event IDs on which this event depends
  uint64_t dep_ids[MAX_EVENT_DEPS];
  // the finish time of those ^^^ event IDs
  cl_ulong dep_ts[MAX_EVENT_DEPS];
} pocl_event_md;


typedef struct _cl_event _cl_event;
struct _cl_event {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  cl_context context;
  cl_command_queue queue;
  /* note: this is not necessarily the same as command->type. User events
   * do not have a *command, and in some cases the actual command is different
   * than the one enqueued by the user (e.g. SVMMemcpy can be translated
   * to other commands) */
  cl_command_type command_type;
  _cl_command_node *command;

  /* list of callback functions */
  event_callback_item *callback_list;

  /* list of devices needing completion notification of this event */
  event_node *notify_list;
  /* events this event is dependent on */
  event_node *wait_list;

  /* OoO doesn't use sync points -> put used buffers here */
  size_t num_used_buffers;
  /* Mem object arguments of the command the event is associated with. */
  /* The code seemed to assume that the mem_objs that are passed as the command
     arguments are the first ones in the list. This has not been the
     ever since the list has been sorted by the mem object id. */
  /* cl_mem mem_objs; */
  /* The buffers that should be migrated when this event/command is launched.
   */
  /* Moved to the _cl_command struct */
  /* pocl_buffer_migration_info *migrated_bufs; */

  /* Profiling data: time stamps of the different phases of execution. */
  struct pocl_replay_profile *replay_profile;
  unsigned char replay_profile_role;

  cl_ulong time_queue;  /* the enqueue time */
  cl_ulong time_submit; /* the time the command was submitted to the device */
  cl_ulong time_start;  /* the time the command actually started executing */
  cl_ulong time_end;    /* the finish time of the command */

  /* Device specific data */
  void *data;

  /* Additional (optional data) used to make profile data more readable etc. */
  pocl_event_md *meta_data;

  /* The execution status of the command this event is monitoring. */
  cl_int status;

  /* Private completion notification for an in-progress blocking enqueue. */
  struct pocl_blocking_command_wait *blocking_wait;

  /* Set to 1 when one of this command's wait-list dependencies has failed
   * (finished with a negative status) and therefore this command must not run
   * but must instead be terminated with the error cascade (OpenCL spec: a
   * command whose wait-list event has a negative status is terminated and the
   * error propagated). It is set in two situations the normal
   * broadcast -> notify failure path cannot cover on its own:
   *   - In pocl_create_event_sync, when the dependency is ALREADY failed at the
   *     moment the sync edge would be wired. No edge is created (the notifier
   *     has already broadcast and will not do so again), so without this flag
   *     the waiter would be left ready with an empty wait_list and run.
   *   - In pocl_broadcast, when a dependency finishes failed but the target is
   *     transiently not in a failable state (e.g. a concurrent broadcast for a
   *     different, completed dependency is mid-flight), so the immediate notify
   *     cannot fail it.
   * The device submit and notify paths check this flag and fail the command via
   * pocl_update_event_failed. The flag (rather than an inline fail at the set
   * sites) is required because both set sites hold locks (the command-queue lock
   * in pocl_create_event_sync, the event lock in pocl_broadcast) under which
   * failing the event inline would deadlock. */
  cl_int failed_dependency;

  /* implicit event = an event for pocl's internal use, not visible to user */
  char implicit_event;

  /* if set, at the completion of event, the mem_host_ptr_refcount should be
   * lowered and memory freed if it's 0 */
  char release_mem_host_ptr_after;

  /* for command buffers, profiling info is only available if
   * profiling is enabled on all queues of the cmdbuffer */
  char profiling_available;

  /* reset command buffer when the event is finished */
  char reset_command_buffer;
  cl_command_buffer_khr command_buffer;

  _cl_event *next;
  _cl_event *prev;

  /* The retiring owner has claimed completion but has yet to publish it. */
  cl_bool completion_in_progress;

  /* Captured from the enqueued command before its payload can retire. */
  cl_ulong graph_implicit_migration;
};

typedef struct _pocl_user_event_data
{
  pocl_cond_t wakeup_cond;
} pocl_user_event_data;

typedef struct _cl_sampler cl_sampler_t;
struct _cl_sampler {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  cl_context context;
  cl_bool             normalized_coords;
  cl_addressing_mode  addressing_mode;
  cl_filter_mode      filter_mode;
  cl_sampler_properties properties[10];
  cl_uint             num_properties;
  void**              device_data;
};

#define POCL_KERNEL_ARGUMENT_BDA_POINTER 2

#define CL_FAILED (-1)

#ifndef __cplusplus

#define min(a,b) (((a) < (b)) ? (a) : (b))
#define max(a,b) (((a) > (b)) ? (a) : (b))

#endif

#endif /* POCL_EVENT_OBJECT_H */
