/* pocl_command_buffer_object.h - command buffer representation.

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

#ifndef POCL_COMMAND_BUFFER_OBJECT_H
#define POCL_COMMAND_BUFFER_OBJECT_H

typedef struct
{
  cl_sync_point_khr token;
  cl_uint index;
} pocl_cmdbuf_sync_point;

struct _cl_command_buffer_khr
{
  POCL_ICD_OBJECT
  POCL_OBJECT;
  pocl_lock_t mutex;

  /** Queues that this command buffer was created for */
  cl_command_queue *queues;
  cl_uint num_queues;

  /** Helper flag indicating whether the queues of this command buffer belong
   * to different devices */
  cl_int is_multi_device;

  /** List of flags that this command buffer was created with */
  cl_uint num_properties;
  cl_command_buffer_properties_khr *properties;

  /** recording / ready / pending (executing) / invalid */
  cl_command_buffer_state_khr state;
  /** Number of currently in-flight instances of this command buffer */
  cl_uint pending;

  /** Number of currently allocated sync points in this command buffer.
   * Used for generating the next sync point id and for validating sync point
   * wait lists when recording commands. */
  cl_uint num_syncpoints;
  pocl_cmdbuf_sync_point *sync_points;
  size_t num_public_sync_points;
  size_t sync_point_capacity;

  _cl_command_node *cmds;
  cl_bool is_mutable;
  cl_bool assert_no_more_wgs;
  /* device-specific data */
  void **data;

  /** List of mem objects that have to be migrated before the buffer can be
   * safely run. Does not account for migrations that need to happen between
   * commands in the same buffer. */
  pocl_buffer_migration_info *migr_infos;

};

#endif /* POCL_COMMAND_BUFFER_OBJECT_H */
