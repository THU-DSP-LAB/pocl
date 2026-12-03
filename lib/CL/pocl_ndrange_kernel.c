/* pocl_ndrange_kernel.c: helpers for NDRange Kernel commands

   Copyright (c) 2022-2024 Jan Solanti / Tampere University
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

#include "pocl_cl.h"
#include "pocl_buffer_aliases.h"
#include "pocl_image_util.h"
#include "pocl_cmdbuf.h"
#include "pocl_local_size.h"
#include "pocl_mem_management.h"
#include "pocl_shared.h"
#include "pocl_util.h"

#include <assert.h>

static size_t
pocl_ceil_div_size (size_t value, size_t divisor)
{
  return value / divisor + (value % divisor != 0);
}

static void
pocl_store_global_size (_cl_command_run *run, cl_uint work_dim,
                        const size_t *global_work_size)
{
  if (global_work_size == NULL)
    {
      memset (run->global_size, 0, sizeof (run->global_size));
      return;
    }

  run->global_size[0] = global_work_size[0];
  run->global_size[1] = work_dim > 1 ? global_work_size[1] : 1;
  run->global_size[2] = work_dim > 2 ? global_work_size[2] : 1;
}

typedef struct
{
  size_t group;
  size_t item[3];
} pocl_work_group_limits;

static cl_int
pocl_validate_local_size (const pocl_work_group_limits *limits,
                          const size_t local[3], const size_t *uniform_global)
{
  size_t remaining = limits->group;
  for (unsigned i = 0; i < 3; ++i)
    {
      if (local[i] == 0)
        return CL_INVALID_WORK_GROUP_SIZE;
      if (local[i] > limits->item[i])
        return CL_INVALID_WORK_ITEM_SIZE;
      if (local[i] > remaining)
        return CL_INVALID_WORK_GROUP_SIZE;
      if (uniform_global != NULL && uniform_global[i] % local[i] != 0)
        return CL_INVALID_WORK_GROUP_SIZE;
      remaining /= local[i];
    }
  return CL_SUCCESS;
}

static void
pocl_choose_local_size (cl_device_id dev, cl_kernel kernel, unsigned device_i,
                        size_t group_limit, const size_t global[3],
                        size_t local[3])
{
  if (dev->ops->compute_local_size)
    dev->ops->compute_local_size (dev, kernel, device_i, group_limit,
                                  global[0], global[1], global[2],
                                  &local[0], &local[1], &local[2]);
  else
    pocl_default_local_size_optimizer (
        dev, kernel, device_i, group_limit, global[0], global[1], global[2],
        &local[0], &local[1], &local[2]);
}

static size_t
pocl_wg_gcd (size_t a, size_t b)
{
  while (b)
    {
      const size_t remainder = a % b;
      a = b;
      b = remainder;
    }
  return a;
}

static cl_bool
pocl_full_subgroups (size_t size, const size_t global[3],
                     const size_t local[3])
{
  for (unsigned i = 0; i < 3; ++i)
    size /= pocl_wg_gcd (size, pocl_wg_gcd (global[i], local[i]));
  return size == 1;
}

static void
pocl_choose_full_subgroup (size_t size, const size_t global[3],
                            const pocl_work_group_limits *limits,
                            size_t local[3])
{
  for (unsigned i = 0; i < 3; ++i)
    {
      local[i] = pocl_wg_gcd (size, global[i]);
      while (local[i] > limits->item[i])
        local[i] /= 2;
      size /= local[i];
    }
}

cl_int
pocl_kernel_calc_wg_size (cl_device_id dev, cl_kernel kernel,
                         unsigned device_i,
                         cl_uint work_dim, const size_t *global_work_offset,
                         const size_t *global_work_size,
                         const size_t *local_work_size, size_t *global_offset,
                         size_t *local_size, size_t *num_groups)
{
  assert (kernel->meta);
  assert (dev->max_work_item_dimensions <= 3);
  if (work_dim < 1 || work_dim > dev->max_work_item_dimensions)
    return CL_INVALID_WORK_DIMENSION;

  size_t global[3] = { 1, 1, 1 };
  size_t local[3] = { 1, 1, 1 };
  size_t offset[3] = { 0, 0, 0 };
  cl_bool empty = CL_FALSE;
  pocl_work_group_limits limits = { dev->max_work_group_size, { 1, 1, 1 } };
  if (kernel->meta->max_workgroup_size
      && kernel->meta->max_workgroup_size[device_i])
    limits.group = kernel->meta->max_workgroup_size[device_i];

  for (cl_uint i = 0; i < work_dim; ++i)
    {
      global[i] = global_work_size == NULL ? 0 : global_work_size[i];
      offset[i] = global_work_offset == NULL ? 0 : global_work_offset[i];
      if (global[i] > SIZE_MAX - offset[i])
        return CL_INVALID_GLOBAL_OFFSET;
      empty |= global[i] == 0;
      limits.item[i] = dev->max_work_item_sizes[i];
    }

  const pocl_kernel_device_layout *layout
      = pocl_kernel_layout (kernel->meta, device_i);
  const size_t *required = layout->reqd_wg_size;
  cl_bool has_required = required[0] && required[1] && required[2];
  if (local_work_size != NULL)
    memcpy (local, local_work_size, work_dim * sizeof (local[0]));
  else if (has_required)
    memcpy (local, required, sizeof (local));
  else if (!empty)
    pocl_choose_local_size (dev, kernel, device_i, limits.group, global, local);
  const size_t subgroup = layout->reqd_sub_group_size;
  if (subgroup && !empty && !local_work_size && !has_required
      && !pocl_full_subgroups (subgroup, global, local))
    pocl_choose_full_subgroup (subgroup, global, &limits, local);
  if (has_required && memcmp (local, required, sizeof (local)) != 0)
    return CL_INVALID_WORK_GROUP_SIZE;

  cl_bool uniform = !dev->non_uniform_work_group_support
                    || kernel->program->device_state[device_i].requires_uniform_work_groups;
  cl_int status = pocl_validate_local_size (&limits, local,
                                           uniform && !empty ? global : NULL);
  if (status != CL_SUCCESS)
    return status;
  if (subgroup && !empty && !pocl_full_subgroups (subgroup, global, local))
    return CL_INVALID_WORK_GROUP_SIZE;
  if (dev->ops->verify_ndrange_sizes)
    {
      status = dev->ops->verify_ndrange_sizes (offset, global, local);
      if (status != CL_SUCCESS)
        return status;
    }

  memcpy (local_size, local, sizeof (local));
  memcpy (global_offset, offset, sizeof (offset));
  for (unsigned i = 0; i < 3; ++i)
    num_groups[i] = empty ? 0 : pocl_ceil_div_size (global[i], local[i]);

  if (!empty)
    POCL_MSG_PRINT_INFO (
      "Preparing kernel %s with local size %zu x %zu x %zu group "
      "sizes %zu x %zu x %zu...\n",
      kernel->name, local[0], local[1], local[2],
      num_groups[0], num_groups[1], num_groups[2]);
  return CL_SUCCESS;
}

typedef struct
{
  cl_context context;
  cl_device_id device;
} pointer_resolution;

typedef struct
{
  pocl_buffer_migration_info *migrations;
  cl_mem_list_item_t *backings;
} kernel_memory_use;

static cl_mem
retain_raw_backing (pointer_resolution resolution, const void *address)
{
  cl_context context = resolution.context;
  POCL_LOCK_OBJ (context);
  cl_mem backing = pocl_raw_ptr_set_retain_buffer (
      context->raw_ptrs, resolution.device, address);
  POCL_UNLOCK_OBJ (context);
  return backing;
}

static cl_mem
find_raw_ptr (const pocl_argument *argument, cl_context context, cl_device_id dev)
{
  void *value = *(void **)argument->value;
  cl_mem backing = NULL;
  if (argument->is_raw_ptr != POCL_KERNEL_ARGUMENT_BDA_POINTER)
    backing = retain_raw_backing ((pointer_resolution){ context, NULL }, value);
  if (backing == NULL)
    backing = retain_raw_backing ((pointer_resolution){ context, dev }, value);
  return backing;
}

static cl_int
keep_raw_backing (kernel_memory_use *use, cl_mem backing)
{
  if (backing == NULL)
    return CL_SUCCESS;
  cl_mem_list_item_t *item = malloc (sizeof (*item));
  if (item == NULL)
    {
      POname (clReleaseMemObject) (backing);
      return CL_OUT_OF_HOST_MEMORY;
    }
  item->mem = backing;
  LL_PREPEND (use->backings, item);
  return CL_SUCCESS;
}

static void
release_raw_backings (cl_mem_list_item_t *backings)
{
  cl_mem_list_item_t *item, *next;
  LL_FOREACH_SAFE (backings, item, next)
    {
      POname (clReleaseMemObject) (item->mem);
      free (item);
    }
}

static cl_int
add_pointer_snapshot (kernel_memory_use *use,
                      const pocl_kernel_pointer_list *snapshot,
                      pointer_resolution resolution)
{
  if (snapshot == NULL)
    return CL_SUCCESS;
  for (size_t i = 0; i < snapshot->count; ++i)
    {
      cl_mem backing = retain_raw_backing (resolution, snapshot->pointers[i]);
      if (backing == NULL)
        {
          if (resolution.device == NULL
              && resolution.context->svm_allocdev->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM)
            continue;
          POCL_RETURN_ERROR (CL_INVALID_VALUE, "Indirect pointer %p has no live allocation", snapshot->pointers[i]);
        }
      cl_int status = keep_raw_backing (use, backing);
      if (status != CL_SUCCESS)
        return status;
      status = pocl_append_buffer_usage (&use->migrations, backing, 0);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

/**
 * Collect the kernel's buffer usage for implicit migration.
 */
static cl_int
pocl_kernel_collect_mem_objs (
  cl_device_id realdev,
  cl_context context,
  cl_kernel kernel,
  struct pocl_argument *src_arguments,
  kernel_memory_use *use, cl_bool allow_unset)
{
  cl_mem *bufs = NULL;
  cl_mem buf = NULL;
  if (kernel->meta->num_args)
    bufs = (cl_mem *)alloca (kernel->meta->num_args * sizeof (cl_mem));

  /* check argument correctness */
  for (unsigned i = 0; i < kernel->meta->num_args; ++i)
    {
      struct pocl_argument_info *a = &kernel->meta->arg_info[i];
      struct pocl_argument *al = &(src_arguments[i]);
      bufs[i] = NULL;

      if (!al->is_set)
        {
          POCL_RETURN_ERROR_ON (!allow_unset, CL_INVALID_KERNEL_ARGS,
                                "The %i-th kernel argument is not set!\n", i);
          continue;
        }

      if (a->type == POCL_ARG_TYPE_IMAGE || a->type == POCL_ARG_TYPE_PIPE
          || (!ARGP_IS_LOCAL (a) && a->type == POCL_ARG_TYPE_POINTER
              && al->value != NULL))
        {
          if (al->is_raw_ptr)
            {
              bufs[i] = buf = find_raw_ptr (al, context, realdev);
              cl_int status = keep_raw_backing (use, buf);
              if (status != CL_SUCCESS)
                return status;
            }
          else
            bufs[i] = buf = *(cl_mem *)(al->value);

          if (a->type == POCL_ARG_TYPE_IMAGE)
            {
              POCL_RETURN_ON_UNSUPPORTED_IMAGE (buf, realdev);
              if (a->access_qualifier == CL_KERNEL_ARG_ACCESS_READ_WRITE)
                {
                  cl_int status = pocl_check_kernel_image_read_write (realdev, buf);
                  if (status != CL_SUCCESS)
                    return status;
                }
            }

          if (buf)
            {
              POCL_RETURN_ERROR_COND (a->type == POCL_ARG_TYPE_PIPE
                                        && !realdev->pipe_support,
                                      CL_INVALID_OPERATION);
              if (buf->origin > 0)
                POCL_RETURN_ERROR_ON (
                  (!buf->has_device_address
                   && buf->origin % realdev->mem_base_addr_align != 0),
                  CL_MISALIGNED_SUB_BUFFER_OFFSET,
                  "SubBuffer is not properly aligned for this device");

              POCL_RETURN_ERROR_ON (
                (buf->size > realdev->max_mem_alloc_size), CL_OUT_OF_RESOURCES,
                "ARG %u: buffer is larger (%" PRIuS ") than "
                "device's MAX_MEM_ALLOC_SIZE (%" PRIuS ").\n",
                i, buf->size, realdev->max_mem_alloc_size);
            }
        }
    }

  /* create migr infos */
  for (unsigned i = 0; i < kernel->meta->num_args; ++i)
    {
      struct pocl_argument *al = &(src_arguments[i]);

      if (bufs[i])
        {
          buf = bufs[i];

          char read_only = 0;
          if (al->is_readonly || (buf->flags & CL_MEM_READ_ONLY))
            {
              if (al->is_readonly == 0)
                POCL_MSG_PRINT_INFO ("readonly buffer used as kernel arg, "
                                     "but arg type is not const\n");
              read_only = 1;
            }
          cl_int status = pocl_append_buffer_usage (&use->migrations, buf, read_only);
          if (status != CL_SUCCESS)
            return status;
        }
    }

  /* If the kernel has a general indirect access set, we append the
     currently-alive raw buffers to the indirect_raw_buffers set and ensure
     their data gets synchronized to the device. */
  if (kernel->can_access_all_raw_buffers_indirectly)
    {
      pocl_raw_ptr *ptr = pocl_raw_ptr_set_begin (kernel->context->raw_ptrs);
      DL_FOREACH (ptr, ptr)
        {
          if (ptr->shadow_cl_mem != NULL)
            {
              cl_int status = pocl_append_buffer_usage (
                  &use->migrations, ptr->shadow_cl_mem, 0);
              if (status != CL_SUCCESS)
                return status;
            }
        }
    }
  else
    {
      /* Otherwise, we only migrate buffers related to USM/SVM pointers
         explicitly set with clSetKernelExecInfo(). */
      struct _pocl_ptr_list_node *n;
      DL_FOREACH (kernel->indirect_raw_ptrs, n)
      {
        pocl_raw_ptr *svm_ptr
          = pocl_find_raw_ptr_with_vm_ptr (context, n->ptr);

        if (svm_ptr == NULL)
          svm_ptr = pocl_find_raw_ptr_with_dev_ptr (context, realdev, n->ptr);

        if (svm_ptr == NULL)
          {
            POCL_MSG_PRINT_MEMORY ("Couldn't find the shadow cl_mem for an "
                                   "clSetKernelExecInfo-set SVM ptr, "
                                   "assuming system SVM.\n");
            continue;
          }

        if (svm_ptr->shadow_cl_mem != NULL)
          {
            cl_int status = pocl_append_buffer_usage (
                &use->migrations, svm_ptr->shadow_cl_mem, 0);
            if (status != CL_SUCCESS)
              return status;
          }
      }
    }
  cl_int status = add_pointer_snapshot (use, kernel->svm_exec_info,
                                        (pointer_resolution){ context, NULL });
  if (status != CL_SUCCESS)
    return status;
  return add_pointer_snapshot (use, kernel->bda_exec_info,
                               (pointer_resolution){ context, realdev });
}

void
pocl_kernel_opaque_argument_refs (const _cl_command_run *run, cl_bool retain)
{
  const pocl_kernel_metadata_t *meta = run->kernel->meta;
  for (unsigned i = 0; i < meta->num_args; ++i)
    {
      const void *value = run->arguments[i].value;
      if (!value)
        continue;
      if (meta->arg_info[i].type == POCL_ARG_TYPE_SAMPLER)
        {
          cl_sampler sampler = *(const cl_sampler *)value;
          if (retain)
            POname (clRetainSampler) (sampler);
          else
            POname (clReleaseSampler) (sampler);
        }
      else if (meta->arg_info[i].type == POCL_ARG_TYPE_IMAGE)
        {
          cl_mem image = *(const cl_mem *)value;
          if (!pocl_image_has_buffer (image))
            continue;
          if (retain)
            POname (clRetainMemObject) (image);
          else
            POname (clReleaseMemObject) (image);
        }
    }
}

cl_int
pocl_kernel_copy_args (cl_kernel kernel,
                       struct pocl_argument *src_arguments,
                       _cl_command_run *command)
{
  /* Copy the currently set kernel arguments because the same kernel
     object can be reused for new launches with different arguments. */
  command->arguments = calloc (kernel->meta->num_args,
                               sizeof (*command->arguments));

  if (command->arguments == NULL && kernel->meta->num_args > 0)
    return CL_OUT_OF_HOST_MEMORY;

  for (unsigned i = 0; i < kernel->meta->num_args; ++i)
    {
      struct pocl_argument *arg = &command->arguments[i];
      memcpy (arg, &src_arguments[i], sizeof (pocl_argument));

      if (!arg->is_set)
        arg->value = NULL;
      if (arg->value != NULL)
        {
          size_t arg_alloc_size = arg->size;
          assert (arg_alloc_size > 0);
          /* FIXME: this is a kludge to determine an acceptable alignment,
           * we should probably extract the argument alignment from the
           * LLVM bytecode during kernel header generation. */
          size_t arg_alignment = pocl_size_ceil2 (arg_alloc_size);
          if (arg_alignment >= MAX_EXTENDED_ALIGNMENT)
            arg_alignment = MAX_EXTENDED_ALIGNMENT;
          if (arg_alloc_size < arg_alignment)
            arg_alloc_size = arg_alignment;

          arg->value = pocl_aligned_malloc (arg_alignment, arg_alloc_size);
          if (arg->value == NULL)
            return CL_OUT_OF_HOST_MEMORY;
          memcpy (arg->value, src_arguments[i].value, arg->size);
        }
    }

  return CL_SUCCESS;
}

static int
process_command_ndrange_properties (
  int *assert_no_additional_wgs,
  cl_mutable_dispatch_fields_khr *updatable_fields,
  const cl_command_properties_khr *properties)
{
  if (properties == NULL)
    return CL_SUCCESS;

  cl_uint num_properties = 0;
  const cl_command_properties_khr *key = NULL;
  for (key = properties; *key != 0; key += 2)
    num_properties += 1;
  POCL_RETURN_ERROR_ON ((num_properties == 0), CL_INVALID_VALUE,
                        "Properties != NULL, but zero properties in array\n");
  unsigned i = 0;
  for (key = properties; *key != 0; key += 2, ++i)
    {
      switch (*key)
        {
        case CL_MUTABLE_DISPATCH_ASSERTS_KHR:
          /* An assertion by the user that the number of work-groups of
           * this ND-range kernel will not be updated beyond the number
           * defined when the ND-range kernel was recorded */
          POCL_RETURN_ERROR_ON (
            key[1] != CL_MUTABLE_DISPATCH_ASSERT_NO_ADDITIONAL_WORK_GROUPS_KHR,
            CL_INVALID_VALUE,
            "unknown value for key "
            "CL_MUTABLE_DISPATCH_ASSERTS_KHR\n");
          *assert_no_additional_wgs = CL_TRUE;
          continue;
        case CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR:
          {
            cl_mutable_dispatch_fields_khr val
              = (cl_mutable_dispatch_fields_khr)key[1];
            cl_mutable_dispatch_fields_khr unknown
              = val
                & ~(CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR
                    | CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR
                    | CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR
                    | CL_MUTABLE_DISPATCH_ARGUMENTS_KHR
                    | CL_MUTABLE_DISPATCH_EXEC_INFO_KHR);
            POCL_RETURN_ERROR_ON (
              unknown != 0, CL_INVALID_VALUE,
              "unknown flags in property "
              "CL_MUTABLE_DISPATCH_UPDATABLE_FIELDS_KHR\n");
            *updatable_fields = val;
            continue;
          }
        default:
          POCL_RETURN_ERROR (CL_INVALID_VALUE, "Unknown property value in "
                                               "cl_command_properties_khr\n");
        }
    }

  return CL_SUCCESS;
}

cl_int
pocl_record_ndrange_kernel (cl_command_buffer_khr command_buffer,
                            cl_command_queue command_queue,
                            const cl_command_properties_khr *properties,
                            cl_kernel kernel,
                            struct pocl_argument *src_arguments,
                            cl_uint work_dim,
                            const size_t *global_work_offset,
                            const size_t *global_work_size,
                            const size_t *local_work_size,
                            cl_uint num_items_in_wait_list,
                            const cl_sync_point_khr *sync_point_wait_list,
                            cl_sync_point_khr *sync_point_p,
                            _cl_command_node **cmd_ptr)
{
  int assert_no_add_wgs = CL_FALSE;
  cl_mutable_dispatch_fields_khr updatable_fields = 0;

  int errcode = process_command_ndrange_properties (
    &assert_no_add_wgs, &updatable_fields, properties);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  errcode = pocl_ndrange_kernel_common (
    command_buffer, command_queue, updatable_fields, kernel, src_arguments,
    work_dim, global_work_offset, global_work_size, local_work_size,
    num_items_in_wait_list, NULL, NULL, sync_point_wait_list, sync_point_p,
    cmd_ptr);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  assert(cmd_ptr);
  _cl_command_node *cmd = *cmd_ptr;

  errcode = pocl_cmdbuf_record_command (command_buffer, cmd, sync_point_p);
  if (errcode != CL_SUCCESS)
    {
      pocl_ndrange_node_cleanup (cmd);
      goto ERROR;
    }

  return CL_SUCCESS;

ERROR:
  pocl_mem_manager_free_command (*cmd_ptr);
  *cmd_ptr = NULL;
  return errcode;
}

cl_int
pocl_ndrange_kernel_common (cl_command_buffer_khr command_buffer,
                            cl_command_queue command_queue,
                            cl_mutable_dispatch_fields_khr updatable_fields,
                            cl_kernel kernel,
                            struct pocl_argument *src_arguments,
                            cl_uint work_dim,
                            const size_t *global_work_offset,
                            const size_t *global_work_size,
                            const size_t *local_work_size,
                            cl_uint num_items_in_wait_list,
                            const cl_event *event_wait_list,
                            cl_event *event_p,
                            const cl_sync_point_khr *sync_point_wait_list,
                            cl_sync_point_khr *sync_point_p,
                            _cl_command_node **cmd_ptr)
{
  size_t offset[3] = { 0, 0, 0 };
  size_t num_groups[3] = { 0, 0, 0 };
  size_t local[3] = { 0, 0, 0 };

  int errcode = 0;

  /* A linked list of memobjects implicit migration data. */
  kernel_memory_use memory_use = { 0 };

  assert (command_buffer == NULL
          || (event_wait_list == NULL && event_p == NULL));
  assert (command_buffer != NULL
          || (sync_point_wait_list == NULL && sync_point_p == NULL));

  if (command_queue != NULL && command_buffer == NULL)
    {
      POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (command_queue)),
                              CL_INVALID_COMMAND_QUEUE);
    }

  POCL_RETURN_ERROR_COND ((!IS_CL_OBJECT_VALID (kernel)), CL_INVALID_KERNEL);

  POCL_RETURN_ERROR_ON (
      (command_queue->context != kernel->context), CL_INVALID_CONTEXT,
      "kernel and command_queue are not from the same context\n");

  cl_uint program_dev_i
      = pocl_program_device_index (kernel->program, command_queue->device);
  cl_device_id realdev = pocl_real_dev (command_queue->device);
  POCL_RETURN_ERROR_COND (
      !pocl_program_device_executable (kernel->program, program_dev_i),
      CL_INVALID_PROGRAM_EXECUTABLE);
  if (command_buffer != NULL && realdev->cmdbuf_khr_1_0
      && realdev->ops->validate_recorded_kernel != NULL)
    {
      errcode = realdev->ops->validate_recorded_kernel (kernel, program_dev_i);
      if (errcode != CL_SUCCESS)
        return errcode;
    }

  cl_mutable_dispatch_fields_khr dev_mut_supp
    = realdev->cmdbuf_mutable_dispatch_capabilities;

  if (updatable_fields)
    POCL_RETURN_ERROR_ON (
      ((dev_mut_supp & updatable_fields) != updatable_fields),
      CL_INVALID_VALUE,
      "The device (%zu) does not support requested updatable fields (%zu)\n",
      (size_t)updatable_fields, (size_t)dev_mut_supp);

  errcode = pocl_kernel_calc_wg_size (
      realdev, kernel, program_dev_i, work_dim,
      global_work_offset, global_work_size,
      local_work_size, offset, local, num_groups);
  POCL_RETURN_ERROR_ON (errcode != CL_SUCCESS, errcode,
                        "Error calculating wg size\n");

  cl_bool allow_unset = realdev->cmdbuf_khr_1_0 && command_buffer != NULL
                       && command_buffer->is_mutable
                       && (updatable_fields & CL_MUTABLE_DISPATCH_ARGUMENTS_KHR);
  errcode = pocl_kernel_collect_mem_objs (
      realdev, command_queue->context, kernel, src_arguments, &memory_use,
      allow_unset);
  if (errcode != CL_SUCCESS)
    {
      release_raw_backings (memory_use.backings);
      pocl_discard_alias_migrations (memory_use.migrations);
      return errcode;
    }

  if (command_buffer == NULL)
    {
      errcode = pocl_create_command (
        cmd_ptr, command_queue, CL_COMMAND_NDRANGE_KERNEL, event_p,
        num_items_in_wait_list, event_wait_list, memory_use.migrations);
    }
  else
    {
      errcode = pocl_cmdbuf_create_command (
        cmd_ptr, command_buffer, command_queue, CL_COMMAND_NDRANGE_KERNEL,
        num_items_in_wait_list, sync_point_wait_list, memory_use.migrations);
    }

  release_raw_backings (memory_use.backings);
  if (errcode != CL_SUCCESS)
    {
      pocl_discard_alias_migrations (memory_use.migrations);
      return errcode;
    }

  _cl_command_node *c = *cmd_ptr;
  c->program_device_i = program_dev_i;
  c->next = NULL;

  c->command.run.kernel = kernel;
  c->command.run.hash = kernel->meta->build_hash[program_dev_i];
  c->command.run.pc.local_size[0] = local[0];
  c->command.run.pc.local_size[1] = local[1];
  c->command.run.pc.local_size[2] = local[2];
  c->command.run.pc.work_dim = work_dim;
  c->command.run.pc.num_groups[0] = num_groups[0];
  c->command.run.pc.num_groups[1] = num_groups[1];
  c->command.run.pc.num_groups[2] = num_groups[2];
  c->command.run.pc.global_offset[0] = offset[0];
  c->command.run.pc.global_offset[1] = offset[1];
  c->command.run.pc.global_offset[2] = offset[2];
  pocl_store_global_size (&c->command.run, work_dim, global_work_size);

  errcode = POname (clRetainKernel) (kernel);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  errcode = pocl_kernel_copy_args (kernel, src_arguments, &c->command.run);
  if (errcode != CL_SUCCESS)
    goto ERROR;

  pocl_kernel_opaque_argument_refs (&c->command.run, CL_TRUE);
  c->command.run.owns_opaque_argument_refs = CL_TRUE;
  return CL_SUCCESS;

ERROR:
  pocl_ndrange_node_cleanup (*cmd_ptr);
  pocl_mem_manager_free_command (*cmd_ptr);
  *cmd_ptr = NULL;
  return errcode;
}
