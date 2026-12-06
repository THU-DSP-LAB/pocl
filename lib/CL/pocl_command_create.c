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
#include "pocl_command_create.h"
#include "pocl_buffer_aliases.h"
#include "pocl_mem_management.h"
#include "pocl_migration_queues.h"
#include "pocl_util.h"
#include "utlist.h"

/** Preallocate the buffers in the migration_infos lists on the destination
 * device.
 *
 * @return 0 If any of the allocations fails (can't run the command). */
int
pocl_preallocate_buffers (cl_device_id dev,
                          pocl_buffer_migration_info *migration_infos)
{
  size_t i;
  int errcode;

  pocl_buffer_migration_info *migr_info = NULL;
  LL_FOREACH (migration_infos, migr_info)
  {
    cl_mem obj = migr_info->buffer;
    POCL_LOCK_OBJ (obj);
    pocl_mem_identifier *p = &obj->device_ptrs[dev->global_mem_id];
    /* Skip already allocated. */
    if (p->mem_ptr != NULL)
      {
        POCL_UNLOCK_OBJ (obj);
        continue;
      }

      assert (dev->ops->alloc_mem_obj);
      errcode = dev->ops->alloc_mem_obj (dev, obj, NULL);
      if (errcode != CL_SUCCESS) {
        POCL_MSG_ERR ("Failed to allocate %zu bytes on device %s\n", obj->size,
                      dev->short_name);
      }

      POCL_UNLOCK_OBJ (obj);
      if (errcode != CL_SUCCESS)
        return CL_FALSE;
    }

  return CL_TRUE;
}

typedef struct
{
  cl_command_type node;
  cl_command_type event;
} pocl_command_types;

static cl_int
pocl_create_typed_command_struct (_cl_command_node **cmd,
                                  cl_command_queue command_queue,
                                  pocl_command_types types,
                            cl_event *event_p,
                            cl_uint num_events,
                            const cl_event *wait_list,
                            pocl_buffer_migration_info *migration_infos)
{
  unsigned i;
  cl_event *event = NULL;
  cl_int errcode = CL_SUCCESS;

  *cmd = pocl_mem_manager_new_command ();
  POCL_RETURN_ERROR_COND ((*cmd == NULL), CL_OUT_OF_HOST_MEMORY);

  (*cmd)->type = types.node;

  event = &((*cmd)->sync.event.event);
  errcode = pocl_create_event (event, command_queue, types.event,
                               migration_infos, command_queue->context);

  if (errcode != CL_SUCCESS)
    goto ERROR;

  /* If host application wants this commands event
     one reference for the host and one for the runtime/driver. */
  if (event_p)
    {
      POCL_MSG_PRINT_EVENTS ("event pointer provided\n");
      *event_p = *event;
      (*event)->implicit_event = 0;
      (*event)->pocl_refcount = 2;
    }
  else
    {
      (*event)->implicit_event = 1;
      (*event)->pocl_refcount = 1;
    }

  (*cmd)->device = command_queue->device;
  (*cmd)->sync.event.event->command = (*cmd);

  /* Form event synchronizations based on the given wait list. */
  for (i = 0; i < num_events; ++i)
    {
      cl_event wle = wait_list[i];
      pocl_create_event_sync (wle, (*event));
    }
  POCL_MSG_PRINT_EVENTS (
      "Created immediate command struct: CMD %p (event %" PRIu64
      " / %p, type: %s)\n",
      *cmd, (*event)->id, *event, pocl_command_to_str (types.event));
  return CL_SUCCESS;

ERROR:
  pocl_mem_manager_free_command (*cmd);
  *cmd = NULL;
  return errcode;
}

cl_int
pocl_create_command_struct (_cl_command_node **cmd,
                            cl_command_queue command_queue,
                            cl_command_type command_type, cl_event *event_p,
                            cl_uint num_events, const cl_event *wait_list,
                            pocl_buffer_migration_info *migration_infos)
{
  return pocl_create_typed_command_struct (
      cmd, command_queue, (pocl_command_types){ command_type, command_type },
      event_p, num_events, wait_list, migration_infos);
}

/**
 * Creates a command node for immediate execution and adds implicit data
 * migrations required by it.
 *
 * @param buffer_usage A linked list of buffer migration data for
 *                     the buffers accessed by the command.
 */
static cl_int
pocl_create_command_full (_cl_command_node **cmd,
                          cl_command_queue command_queue,
                          pocl_command_types types,
                          cl_event *event_p,
                          cl_uint num_events,
                          const cl_event *wait_list,
                          pocl_buffer_migration_info *buffer_usage,
                          cl_mem_migration_flags mig_flags)
{
  cl_device_id dev = pocl_real_dev (command_queue->device);
  int err = CL_SUCCESS;
  size_t i;

  POCL_RETURN_ERROR_ON ((*dev->available == CL_FALSE), CL_INVALID_DEVICE,
                        "device is not available\n");

  if (buffer_usage != NULL)
    {
      /* If the buffer is an image backed by buffer storage,
         replace with actual storage. */
      pocl_buffer_migration_info *migr_info = NULL;
      LL_FOREACH (buffer_usage, migr_info)
        {
          migr_info->buffer = POCL_MEM_BS (migr_info->buffer);
        }

      if (!pocl_preallocate_buffers (dev, buffer_usage))
        return CL_OUT_OF_RESOURCES;
      err = pocl_prepare_migration_queues (command_queue);
      if (err != CL_SUCCESS)
        return err;
    }

  pocl_buffer_migration_info *actual_buffers = buffer_usage;
  pocl_buffer_migration_info *locked_roots
      = pocl_lock_buffer_roots (actual_buffers, &err);
  if (err)
    return err;
  buffer_usage = pocl_buffer_alias_migrations (actual_buffers, &err);
  if (err)
    {
      pocl_unlock_buffer_roots (locked_roots);
      return err;
    }

  /* Keep the caller's original buffer list intact for error cleanup. */
  err = pocl_create_typed_command_struct (cmd, command_queue, types, event_p,
                                          num_events, wait_list, actual_buffers);
  if (err)
    {
      pocl_discard_alias_migrations (buffer_usage);
      pocl_unlock_buffer_roots (locked_roots);
      return err;
    }
  pocl_retain_actual_buffers (actual_buffers, buffer_usage);
  (*cmd)->migr_infos = buffer_usage;

  /* The event (command) that will be set as the destination to all the
     migration commands' dependencies. */
  cl_event final_event = (*cmd)->sync.event.event;

  /* Retain once for every buffer. This is because we set every buffer's
   * "last event" to this, and then a next command enqueue that changes
   * the last event to something else or clReleaseMemObject will release it.
   */
  size_t num_buffers = 0;
  pocl_buffer_migration_info *mi = NULL;
  LL_FOREACH (buffer_usage, mi)
    {
      ++num_buffers;
    }

  if (num_buffers > 0)
    {
      POCL_LOCK_OBJ (final_event);
      final_event->pocl_refcount += num_buffers;
      POCL_MSG_PRINT_REFCOUNTS (
        "Event %zu refcount now %d due to %zu buffer(s) referring to it.\n",
        final_event->id, final_event->pocl_refcount, num_buffers);
      POCL_UNLOCK_OBJ (final_event);
    }

  cl_event *size_events = NULL;
  /* Temporary copy of the buffer list just for keeping track of which buffers
   * were migrated in the size buffer migration phase */
  int *already_migrated = NULL;
  if (num_buffers > 0)
    {
      size_events = alloca (sizeof (cl_event) * num_buffers);
      memset (size_events, 0, sizeof (cl_event) * num_buffers);

      already_migrated = alloca (sizeof (int) * num_buffers);
      memset (already_migrated, 0, sizeof (int) * num_buffers);
    }

  i = 0;
  /* Always migrate content size buffers first, if they exist */
  LL_FOREACH (buffer_usage, mi)
    {
      if (mi->buffer->size_buffer != NULL)
        {
          /* Bump "last event" refcount for content size buffers that weren't
           * explicitly given as dependencies. */
          int explicit = 0;
          pocl_buffer_migration_info *mi_j = NULL;
          int j = 0;
          LL_FOREACH (buffer_usage, mi_j)
            {
              if (mi_j->buffer == mi->buffer->size_buffer)
                {
                  already_migrated[j] = 1;
                  explicit = 1;
                  break;
                }
              ++j;
            }
          if (!explicit)
            {
              POname (clRetainEvent) (final_event);
            }

          pocl_create_migration_commands (
            dev, &size_events[i], final_event, mi->buffer->size_buffer,
            &(mi->buffer->size_buffer)->device_ptrs[dev->global_mem_id],
            mi->read_only, types.node, mig_flags,
            mi->buffer->size_buffer->size, NULL);
        }
      ++i;
    }

  cl_event prev_migr_event = NULL;

  i = 0;
  LL_FOREACH (buffer_usage, mi)
    {
      uint64_t migration_size = mi->buffer->size;

      /* If both a content buffer and its associated size buffer are
       * explicitly listed in buffers, the size buffer was already migrated
       * above. */
      if (already_migrated[i])
        {
          ++i;
          continue;
        }

      if (mi->buffer->size_buffer != NULL)
        {
          /* BLOCK until size buffer has been imported to host mem! No event
           * exists if host import is not needed. */
          if (size_events[i] != NULL)
            {
              cl_device_id d = size_events[i]->queue->device;
              POname (clWaitForEvents) (1, &size_events[i]);
              if (mi->buffer->size_buffer->mem_host_ptr != NULL)
                {
                  migration_size
                    = *(uint64_t *)mi->buffer->size_buffer->mem_host_ptr;
                }
              pocl_release_mem_host_ptr (mi->buffer->size_buffer);
              POname (clReleaseEvent) (size_events[i]);
              size_events[i] = NULL;
            }
        }

      cl_int err;
      /* Capture the last created migration command for chaining. */
      pocl_create_migration_commands (
        dev, NULL, final_event, mi->buffer,
        &mi->buffer->device_ptrs[dev->global_mem_id], mi->read_only,
        types.node, mig_flags, migration_size, &prev_migr_event);

      ++i;
    }
  (*cmd)->migr_infos
      = pocl_merge_actual_buffers (actual_buffers, buffer_usage);
  (*cmd)->locked_buffer_roots = locked_roots;
  if (prev_migr_event != NULL)
    POname (clReleaseEvent) (prev_migr_event);
  return err;
}

cl_int
pocl_create_command_migrate (_cl_command_node **cmd,
                             cl_command_queue command_queue,
                             cl_mem_migration_flags flags,
                             cl_event *event_p,
                             cl_uint num_events,
                             const cl_event *wait_list,
                             pocl_buffer_migration_info *migration_infos)

{
  return pocl_create_command_full (
    cmd, command_queue,
    (pocl_command_types){ CL_COMMAND_MIGRATE_MEM_OBJECTS,
                          CL_COMMAND_MIGRATE_MEM_OBJECTS },
    event_p, num_events,
    wait_list, migration_infos, flags);
}

/**
 * Create a command node which as multiple buffers associated with it.
 *
 * The buffers can be due to the command taking them as arguments or
 * due to the need to implicitly migrate them for another reason.
 */
cl_int
pocl_create_command (_cl_command_node **cmd,
                     cl_command_queue command_queue,
                     cl_command_type command_type,
                     cl_event *event_p,
                     cl_uint num_events,
                     const cl_event *wait_list,
                     pocl_buffer_migration_info *migration_infos)
{
  return pocl_create_command_full (
      cmd, command_queue, (pocl_command_types){ command_type, command_type },
      event_p, num_events, wait_list, migration_infos, 0);
}

cl_int
pocl_create_map_buffer_command (_cl_command_node **cmd,
                                cl_command_queue command_queue,
                                cl_command_type event_type, cl_event *event_p,
                                cl_uint num_events, const cl_event *wait_list,
                                pocl_buffer_migration_info *migration_infos)
{
  return pocl_create_command_full (
      cmd, command_queue, (pocl_command_types){ CL_COMMAND_MAP_BUFFER, event_type },
      event_p, num_events, wait_list, migration_infos, 0);
}


pocl_buffer_command_result
pocl_create_buffer_command (pocl_buffer_command_request request, cl_event *event)
{
  pocl_buffer_migration_info *usage = NULL;
  cl_int status = pocl_append_buffer_usage (
      &usage, request.buffer, request.read_only);
  if (status != CL_SUCCESS)
    return (pocl_buffer_command_result){ .status = status };

  _cl_command_node *node = NULL;
  const pocl_command_types types = { request.node_type, request.event_type };
  status = pocl_create_command_full (&node, request.queue, types, event,
                                      request.wait_count, request.wait_list,
                                      usage, 0);
  if (status != CL_SUCCESS)
    pocl_discard_alias_migrations (usage);
  return (pocl_buffer_command_result){ .status = status, .node = node };
}
