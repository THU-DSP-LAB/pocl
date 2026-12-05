/* basic_kernel.c - a minimalistic single core pocl device driver layer implementation

   Copyright (c) 2011-2013 Universidad Rey Juan Carlos and
                 2011-2021 Pekka Jääskeläinen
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

#include "basic.h"
#include "common.h"
#include "common_driver.h"
#include "common_utils.h"
#include "pocl_host_queue.h"
#include "pocl_util.h"
#include "pocl_workgroup_func.h"

static cl_int
initialize_program_storage (const _cl_command_node *node)
{
  cl_program program = node->command.run.kernel->program;
  const cl_uint dev_i = node->program_device_i;
  POCL_LOCK_OBJ (program);
  const bool needs_storage = program->gvar_storage[dev_i] == NULL;
  const cl_int status = pocl_driver_build_gvar_init_kernel (
      program, dev_i, node->device, pocl_cpu_gvar_init_callback);
  if (status != CL_SUCCESS && needs_storage)
    {
      pocl_aligned_free (program->gvar_storage[dev_i]);
      program->gvar_storage[dev_i] = NULL;
    }
  POCL_UNLOCK_OBJ (program);
  return status;
}

cl_int
pocl_basic_prepare_command (_cl_command_node *command)
{
  if (command->type != CL_COMMAND_NDRANGE_KERNEL
      || command->command.run.kernel->program->builtin_kernel_attributes)
    return CL_SUCCESS;

  _cl_command_run *const run = &command->command.run;
  run->pc.printf_buffer = pocl_host_queue_printf_storage (
      command->sync.event.event->queue->data, command->device->printf_buffer_size);
  if (run->pc.printf_buffer == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  const cl_int program_status = initialize_program_storage (command);
  if (program_status != CL_SUCCESS)
    return program_status;

  run->device_data
      = pocl_check_kernel_dlhandle_cache (command, CL_TRUE, CL_TRUE);
  return run->device_data ? CL_SUCCESS : CL_FAILED;
}

static void *
pointer_slot (void *value)
{
  void **slot = malloc (sizeof (*slot));
  *slot = value;
  return slot;
}

static void *
buffer_argument (const struct pocl_argument *arg, cl_device_id device)
{
  if (arg->value == NULL)
    return pointer_slot (NULL);
  if (arg->is_raw_ptr)
    return pointer_slot (*(void **)arg->value);
  cl_mem memory = *(cl_mem *)arg->value;
  return pointer_slot (memory->device_ptrs[device->global_mem_id].mem_ptr);
}

static void *
image_argument (struct pocl_argument *arg, cl_device_id device)
{
  dev_image_t image = { NULL };
  pocl_fill_dev_image_t (&image, arg, device);
  void *storage
      = pocl_aligned_malloc (MAX_EXTENDED_ALIGNMENT, sizeof (image));
  memcpy (storage, &image, sizeof (image));
  return pointer_slot (storage);
}

static void *
local_argument (size_t size)
{
  return pointer_slot (size == 0
                           ? NULL
                           : pocl_aligned_malloc (MAX_EXTENDED_ALIGNMENT, size));
}

static void *
kernel_argument (const _cl_command_node *cmd, unsigned i)
{
  struct pocl_argument *arg = &cmd->command.run.arguments[i];
  const pocl_argument_info *info = &cmd->command.run.kernel->meta->arg_info[i];
  if (ARG_IS_LOCAL (*info))
    return local_argument (arg->size);
  if (info->type == POCL_ARG_TYPE_POINTER)
    return buffer_argument (arg, cmd->device);
  if (info->type == POCL_ARG_TYPE_IMAGE)
    return image_argument (arg, cmd->device);
  if (info->type == POCL_ARG_TYPE_SAMPLER)
    {
      dev_sampler_t sampler;
      pocl_fill_dev_sampler_t (&sampler, arg);
      return pointer_slot ((void *)sampler);
    }
  return arg->value;
}

static void **
pack_arguments (const _cl_command_node *cmd)
{
  const pocl_kernel_metadata_t *meta = cmd->command.run.kernel->meta;
  const pocl_kernel_device_layout *layout
      = pocl_kernel_layout (meta, cmd->program_device_i);
  void **arguments = malloc (sizeof (*arguments)
                              * (meta->num_args + layout->num_locals));
  for (unsigned i = 0; i < meta->num_args; ++i)
    arguments[i] = kernel_argument (cmd, i);
  for (unsigned i = 0; i < layout->num_locals; ++i)
    arguments[meta->num_args + i] = local_argument (layout->local_sizes[i]);
  return arguments;
}

static void
free_argument (pocl_argument_info info, void *argument)
{
  if (ARG_IS_LOCAL (info) || info.type == POCL_ARG_TYPE_IMAGE)
    {
      pocl_aligned_free (*(void **)argument);
      free (argument);
    }
  else if (info.type == POCL_ARG_TYPE_POINTER
           || info.type == POCL_ARG_TYPE_SAMPLER)
    free (argument);
}

static void
free_arguments (const _cl_command_node *cmd, void **arguments)
{
  const pocl_kernel_metadata_t *meta = cmd->command.run.kernel->meta;
  const pocl_kernel_device_layout *layout
      = pocl_kernel_layout (meta, cmd->program_device_i);
  for (unsigned i = 0; i < meta->num_args; ++i)
    free_argument (meta->arg_info[i], arguments[i]);
  for (unsigned i = 0; i < layout->num_locals; ++i)
    {
      void *slot = arguments[meta->num_args + i];
      pocl_aligned_free (*(void **)slot);
      free (slot);
    }
  free (arguments);
}

static void
run_work_groups (const _cl_command_node *cmd, void **arguments)
{
  cl_program program = cmd->command.run.kernel->program;
  struct pocl_context launch = cmd->command.run.pc;
  uint32_t position = 0;
  launch.printf_buffer_position = &position;
  launch.printf_buffer_capacity = cmd->device->printf_buffer_size;
  launch.global_var_buffer = program->gvar_storage[cmd->program_device_i];

  unsigned rm, ftz;
  pocl_cpu_save_rm_and_ftz (&rm, &ftz);
  pocl_cpu_setup_rm_and_ftz (
      cmd->device, program->device_state[cmd->program_device_i].flush_denorms);

  pocl_workgroup_func work_group = (pocl_workgroup_func)cmd->command.run.wg;
  for (size_t z = 0; z < launch.num_groups[2]; ++z)
    for (size_t y = 0; y < launch.num_groups[1]; ++y)
      for (size_t x = 0; x < launch.num_groups[0]; ++x)
        work_group ((uint8_t *)arguments, (uint8_t *)&launch, x, y, z);

  pocl_cpu_restore_rm_and_ftz (rm, ftz);

#ifndef ENABLE_PRINTF_IMMEDIATE_FLUSH
  pocl_write_printf_buffer ((char *)launch.printf_buffer, position);
#endif
}

void
pocl_basic_run (void *data, _cl_command_node *cmd)
{
  cl_kernel kernel = cmd->command.run.kernel;
  cl_program program = kernel->program;

  if (program->builtin_kernel_attributes)
    {
      assert (kernel->meta->builtin_kernel_id != 0);
      pocl_cpu_execute_dbk (program, kernel, kernel->meta, cmd->program_device_i,
                            cmd->command.run.arguments);
      return;
    }

  /* Basic never requests device-side local allocation. */
  assert (!cmd->device->device_alloca_locals);
  const struct pocl_context *launch = &cmd->command.run.pc;
  if (launch->num_groups[0] != 0 && launch->num_groups[1] != 0
      && launch->num_groups[2] != 0)
    {
      void **arguments = pack_arguments (cmd);
      run_work_groups (cmd, arguments);
      free_arguments (cmd, arguments);
    }

  pocl_release_dlhandle_cache (cmd->command.run.device_data);
}

void
pocl_basic_run_native (void *data, _cl_command_node *cmd)
{
  const _cl_command_native *native = &cmd->command.native;
  for (cl_uint i = 0; i < native->num_bindings; ++i)
    {
      const pocl_native_buffer_binding *binding = &native->bindings[i];
      /* Sub-buffer device pointers already include the backing offset. */
      void *address
          = binding->buffer->device_ptrs[cmd->device->global_mem_id].mem_ptr;
      memcpy ((char *)native->args + binding->arg_offset, &address,
              sizeof (address));
    }

  native->user_func (native->args);
}

int
pocl_basic_compile_kernel (_cl_command_node *cmd,
                           cl_kernel kernel,
                           cl_device_id device,
                           int specialize)
{
  char *saved_name = NULL;
  if (cmd == NULL || cmd->type != CL_COMMAND_NDRANGE_KERNEL)
    return CL_INVALID_OPERATION;
  pocl_sanitize_builtin_kernel_name (kernel, &saved_name);
  void *handle = pocl_check_kernel_dlhandle_cache (cmd, CL_FALSE, specialize);
  pocl_restore_builtin_kernel_name (kernel, saved_name);
  return handle == NULL ? CL_COMPILE_PROGRAM_FAILURE : CL_SUCCESS;
}

int
pocl_basic_free_program (cl_device_id device, cl_program program,
                          unsigned dev_i)
{
  pocl_driver_free_program (device, program, dev_i);
  program->global_var_total_size[dev_i] = 0;
  pocl_aligned_free (program->gvar_storage[dev_i]);
  return 0;
}
