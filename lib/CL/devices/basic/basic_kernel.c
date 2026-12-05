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
#include "pocl_builtin_kernels.h"
#include "pocl_host_queue.h"
#include "pocl_util.h"
#include "pocl_workgroup_func.h"

typedef struct
{
  void *entry;
  void *handle;
  void *printf_buffer;
  void *slots[];
} basic_kernel_execution;

typedef struct
{
  cl_int status;
  void *value;
  cl_bool indirect;
} basic_kernel_argument;

static basic_kernel_argument
storage_argument (size_t size)
{
  if (size == 0)
    return (basic_kernel_argument){ CL_SUCCESS, NULL, CL_TRUE };
  void *storage = pocl_aligned_malloc (MAX_EXTENDED_ALIGNMENT, size);
  return (basic_kernel_argument){ storage ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY,
                                  storage, CL_TRUE };
}

static void *
buffer_argument (const struct pocl_argument *arg, cl_device_id device)
{
  if (arg->value == NULL)
    return NULL;
  if (arg->is_raw_ptr)
    return *(void **)arg->value;
  cl_mem memory = *(cl_mem *)arg->value;
  return memory->device_ptrs[device->global_mem_id].mem_ptr;
}

static basic_kernel_argument
image_argument (struct pocl_argument *arg, cl_device_id device)
{
  const basic_kernel_argument result = storage_argument (sizeof (dev_image_t));
  if (result.status != CL_SUCCESS)
    return result;

  dev_image_t image = { NULL };
  pocl_fill_dev_image_t (&image, arg, device);
  memcpy (result.value, &image, sizeof (image));
  return result;
}

static basic_kernel_argument
kernel_argument (const _cl_command_node *cmd, unsigned i)
{
  struct pocl_argument *arg = &cmd->command.run.arguments[i];
  const pocl_argument_info info = cmd->command.run.kernel->meta->arg_info[i];
  if (ARG_IS_LOCAL (info))
    return storage_argument (arg->size);
  if (info.type == POCL_ARG_TYPE_POINTER)
    return (basic_kernel_argument){ CL_SUCCESS, buffer_argument (arg, cmd->device),
                                    CL_TRUE };
  if (info.type == POCL_ARG_TYPE_IMAGE)
    return image_argument (arg, cmd->device);
  if (info.type == POCL_ARG_TYPE_SAMPLER)
    {
      dev_sampler_t sampler;
      pocl_fill_dev_sampler_t (&sampler, arg);
      return (basic_kernel_argument){ CL_SUCCESS, (void *)sampler, CL_TRUE };
    }
  return (basic_kernel_argument){ CL_SUCCESS, arg->value, CL_FALSE };
}

static size_t
argument_count (const _cl_command_node *cmd)
{
  const pocl_kernel_metadata_t *meta = cmd->command.run.kernel->meta;
  const pocl_kernel_device_layout *layout
      = pocl_kernel_layout (meta, cmd->program_device_i);
  return (size_t)meta->num_args + layout->num_locals;
}

static basic_kernel_argument
pack_argument (const _cl_command_node *cmd, size_t i)
{
  const pocl_kernel_metadata_t *meta = cmd->command.run.kernel->meta;
  if (i < meta->num_args)
    return kernel_argument (cmd, i);

  const pocl_kernel_device_layout *layout
      = pocl_kernel_layout (meta, cmd->program_device_i);
  return storage_argument (layout->local_sizes[i - meta->num_args]);
}

static cl_bool
owns_argument_storage (const pocl_kernel_metadata_t *meta, size_t i)
{
  if (i >= meta->num_args)
    return CL_TRUE;
  const pocl_argument_info info = meta->arg_info[i];
  return ARG_IS_LOCAL (info) || info.type == POCL_ARG_TYPE_IMAGE;
}

static void
release_execution (const _cl_command_node *cmd,
                   basic_kernel_execution *execution, size_t count)
{
  void **values = execution->slots + argument_count (cmd);
  const pocl_kernel_metadata_t *meta = cmd->command.run.kernel->meta;
  while (count != 0)
    {
      --count;
      if (owns_argument_storage (meta, count))
        pocl_aligned_free (values[count]);
    }

  if (execution->handle != NULL)
    pocl_release_dlhandle_cache (execution->handle);
  free (execution);
}

static pocl_host_prepared_command
pack_arguments (const _cl_command_node *cmd)
{
  const size_t count = argument_count (cmd);
  if (count > (SIZE_MAX - sizeof (basic_kernel_execution)) / (2 * sizeof (void *)))
    return (pocl_host_prepared_command){ CL_OUT_OF_HOST_MEMORY, NULL };

  basic_kernel_execution *execution
      = calloc (1, sizeof (*execution) + 2 * count * sizeof (void *));
  if (execution == NULL)
    return (pocl_host_prepared_command){ CL_OUT_OF_HOST_MEMORY, NULL };

  void **values = execution->slots + count;
  for (size_t i = 0; i < count; ++i)
    {
      const basic_kernel_argument arg = pack_argument (cmd, i);
      if (arg.status != CL_SUCCESS)
        {
          release_execution (cmd, execution, i);
          return (pocl_host_prepared_command){ arg.status, NULL };
        }
      values[i] = arg.value;
      execution->slots[i] = arg.indirect ? &values[i] : arg.value;
    }
  return (pocl_host_prepared_command){ CL_SUCCESS, execution };
}

typedef struct
{
  void *entry;
  void *handle;
} basic_workgroup;

static basic_workgroup
resolve_work_group (const _cl_command_node *command)
{
  /* The cache API fills a launch-local workgroup slot. Keep the canonical
     queued node unchanged until its queue accepts the complete preparation. */
  _cl_command_node lookup = *command;
  void *handle = pocl_check_kernel_dlhandle_cache (&lookup, CL_TRUE, CL_TRUE);
  return (basic_workgroup){ lookup.command.run.wg, handle };
}

static cl_bool
has_work_groups (const _cl_command_node *command)
{
  const struct pocl_context *launch = &command->command.run.pc;
  return launch->num_groups[0] && launch->num_groups[1] && launch->num_groups[2];
}

static cl_int
prepare_program_storage (const _cl_command_node *command)
{
  return pocl_driver_build_gvar_init_kernel (
      command->command.run.kernel->program, command->program_device_i,
      command->device, pocl_cpu_gvar_init_callback);
}

pocl_host_prepared_command
pocl_basic_prepare_command (const _cl_command_node *command)
{
  if (command->type != CL_COMMAND_NDRANGE_KERNEL
      || command->command.run.kernel->program->builtin_kernel_attributes
      || !has_work_groups (command))
    return (pocl_host_prepared_command){ CL_SUCCESS, NULL };

  const cl_int program_status = prepare_program_storage (command);
  if (program_status != CL_SUCCESS)
    return (pocl_host_prepared_command){ program_status, NULL };

  void *printf_buffer = pocl_host_queue_printf_storage (
      command->sync.event.event->queue->data, command->device->printf_buffer_size);
  if (printf_buffer == NULL)
    return (pocl_host_prepared_command){ CL_OUT_OF_HOST_MEMORY, NULL };

  const pocl_host_prepared_command args = pack_arguments (command);
  if (args.status != CL_SUCCESS)
    return args;

  basic_kernel_execution *execution = args.execution;
  const basic_workgroup resolved = resolve_work_group (command);
  if (resolved.handle == NULL)
    {
      release_execution (command, execution, argument_count (command));
      return (pocl_host_prepared_command){ CL_FAILED, NULL };
    }

  execution->entry = resolved.entry;
  execution->handle = resolved.handle;
  execution->printf_buffer = printf_buffer;
  return args;
}

static void
run_work_groups (const _cl_command_node *cmd,
                 const basic_kernel_execution *execution)
{
  cl_program program = cmd->command.run.kernel->program;
  struct pocl_context launch = cmd->command.run.pc;
  uint32_t position = 0;
  launch.printf_buffer = execution->printf_buffer;
  launch.printf_buffer_position = &position;
  launch.printf_buffer_capacity = cmd->device->printf_buffer_size;
  launch.global_var_buffer = program->gvar_storage[cmd->program_device_i];

  unsigned rm, ftz;
  pocl_cpu_save_rm_and_ftz (&rm, &ftz);
  pocl_cpu_setup_rm_and_ftz (
      cmd->device, program->device_state[cmd->program_device_i].flush_denorms);

  pocl_workgroup_func work_group = (pocl_workgroup_func)execution->entry;
  for (size_t z = 0; z < launch.num_groups[2]; ++z)
    for (size_t y = 0; y < launch.num_groups[1]; ++y)
      for (size_t x = 0; x < launch.num_groups[0]; ++x)
        work_group ((uint8_t *)execution->slots, (uint8_t *)&launch, x, y, z);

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

  /* Basic workgroups always use host-allocated local memory. */
  assert (!cmd->device->device_alloca_locals);
  if (!has_work_groups (cmd))
    return;

  basic_kernel_execution *execution = cmd->command.run.device_data;
  run_work_groups (cmd, execution);
  release_execution (cmd, execution, argument_count (cmd));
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
