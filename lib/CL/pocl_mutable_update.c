/* SPDX-License-Identifier: MIT */
#include "pocl_mutable_dispatch.h"

typedef struct
{
  _cl_command_node *target;
  _cl_command_node *prepared;
  pocl_dispatch_geometry geometry;
} staged_dispatch;

static cl_int
check_config (const cl_mutable_dispatch_config_khr *config,
              const pocl_mutable_dispatch *dispatch)
{
  if ((config->num_args == 0) != (config->arg_list == NULL)
      || (config->num_svm_args == 0) != (config->arg_svm_list == NULL)
      || (config->num_exec_infos == 0) != (config->exec_info_list == NULL))
    return CL_INVALID_VALUE;
  if (config->work_dim != 0
      && config->work_dim != dispatch->geometry.dimensions)
    return CL_INVALID_OPERATION;

  cl_mutable_dispatch_fields_khr fields = 0;
  if (config->global_work_offset != NULL)
    fields |= CL_MUTABLE_DISPATCH_GLOBAL_OFFSET_KHR;
  if (config->global_work_size != NULL)
    fields |= CL_MUTABLE_DISPATCH_GLOBAL_SIZE_KHR;
  if (config->local_work_size != NULL)
    fields |= CL_MUTABLE_DISPATCH_LOCAL_SIZE_KHR;
  if (config->num_args > 0 || config->num_svm_args > 0)
    fields |= CL_MUTABLE_DISPATCH_ARGUMENTS_KHR;
  if (config->num_exec_infos > 0)
    fields |= CL_MUTABLE_DISPATCH_EXEC_INFO_KHR;
  return (fields & ~dispatch->fields) ? CL_INVALID_OPERATION : CL_SUCCESS;
}

static cl_int
set_dispatch_arguments (cl_kernel kernel,
                        const cl_mutable_dispatch_config_khr *config)
{
  for (cl_uint i = 0; i < config->num_args; ++i)
    {
      const cl_mutable_dispatch_arg_khr *arg = &config->arg_list[i];
      cl_int status = POname (clSetKernelArg) (
          kernel, arg->arg_index, arg->arg_size, arg->arg_value);
      if (status != CL_SUCCESS)
        return status;
    }
  for (cl_uint i = 0; i < config->num_svm_args; ++i)
    {
      const cl_mutable_dispatch_arg_khr *arg = &config->arg_svm_list[i];
      cl_int status = POname (clSetKernelArgSVMPointer) (
          kernel, arg->arg_index, arg->arg_value);
      if (status != CL_SUCCESS)
        return status;
    }
  for (cl_uint i = 0; i < config->num_exec_infos; ++i)
    {
      const cl_mutable_dispatch_exec_info_khr *info = &config->exec_info_list[i];
      cl_int status = POname (clSetKernelExecInfo) (
          kernel, info->param_name, info->param_value_size, info->param_value);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

static void
set_dispatch_geometry (pocl_dispatch_geometry *shape,
                       const cl_mutable_dispatch_config_khr *config)
{
  const size_t bytes = shape->dimensions * sizeof (size_t);
  if (config->global_work_offset != NULL)
    memcpy (shape->offset, config->global_work_offset, bytes);
  if (config->global_work_size != NULL)
    memcpy (shape->global, config->global_work_size, bytes);
  if (config->local_work_size != NULL)
    {
      memcpy (shape->local, config->local_work_size, bytes);
      shape->explicit_local = CL_TRUE;
    }
}

static cl_bool
is_uniform (const _cl_command_run *run)
{
  for (cl_uint i = 0; i < run->pc.work_dim; ++i)
    if (run->global_size[i] % run->pc.local_size[i] != 0)
      return CL_FALSE;
  return CL_TRUE;
}

static long double
group_count (const size_t groups[3])
{
  return (long double)groups[0] * groups[1] * groups[2];
}

static cl_int
check_updated_geometry (const staged_dispatch *staged,
                        const _cl_command_node *source)
{
  const _cl_command_run *run = &staged->prepared->command.run;
  const pocl_mutable_dispatch *dispatch = staged->target->mutable_dispatch;
  if (is_uniform (run) != is_uniform (&source->command.run))
    return CL_INVALID_OPERATION;
  if (dispatch->assert_no_more_groups
      && group_count (run->pc.num_groups)
             > group_count (dispatch->original_groups))
    return CL_INVALID_OPERATION;
  return CL_SUCCESS;
}

static cl_int
stage_dispatch (staged_dispatch *staged, const _cl_command_node *source,
                const cl_mutable_dispatch_config_khr *config)
{
  const pocl_mutable_dispatch *dispatch = staged->target->mutable_dispatch;
  cl_int status = check_config (config, dispatch);
  if (status != CL_SUCCESS)
    return status;

  cl_kernel kernel = POname (clCloneKernel) (source->command.run.kernel, &status);
  if (kernel == NULL)
    return status;
  status = set_dispatch_arguments (kernel, config);
  if (status == CL_SUCCESS)
    {
      set_dispatch_geometry (&staged->geometry, config);
      pocl_dispatch_geometry launch = staged->geometry;
      /* An implicit local size stays implementation-selected when the
       * global size changes. The query continues to describe the input. */
      if (!launch.explicit_local && config->global_work_size == NULL)
        {
          memcpy (launch.local, source->command.run.pc.local_size,
                  sizeof (launch.local));
          launch.explicit_local = CL_TRUE;
        }
      const pocl_dispatch_prepare prep = {
        staged->target->cmd_buffer, kernel, dispatch->fields,
        &launch, 0, NULL
      };
      status = pocl_prepare_mutable_dispatch (&prep, &staged->prepared);
      if (status == CL_SUCCESS)
        status = check_updated_geometry (staged, source);
    }
  POname (clReleaseKernel) (kernel);
  return status;
}

static _cl_command_node *
find_mutable_target (cl_command_buffer_khr buffer, cl_mutable_command_khr handle)
{
  for (_cl_command_node *node = buffer->cmds; node; node = node->next)
    if (node == handle && node->mutable_dispatch != NULL
        && node->mutable_dispatch->has_handle)
      return node;
  return NULL;
}

static cl_int
prepare_update (staged_dispatch *rows, cl_uint index,
                const cl_mutable_dispatch_config_khr *config)
{
  staged_dispatch *staged = &rows[index];
  for (cl_uint i = index; i > 0; --i)
    {
      const staged_dispatch *prior = &rows[i - 1];
      if (prior->target == staged->target)
        {
          staged->geometry = prior->geometry;
          return stage_dispatch (staged, prior->prepared, config);
        }
    }
  staged->geometry = staged->target->mutable_dispatch->geometry;
  return stage_dispatch (staged, staged->target, config);
}

/* Keep the recorded node and its synchronization edges stable. Prepared nodes
 * take ownership of the retired argument snapshots and backing references. */
static void
publish_dispatch (staged_dispatch *staged)
{
  _cl_command_node *target = staged->target;
  _cl_command_node *prepared = staged->prepared;
  _cl_command_run prior = target->command.run;
  pocl_buffer_migration_info *prior_migrations = target->migr_infos;
  target->command.run = prepared->command.run;
  target->migr_infos = prepared->migr_infos;
  target->mutable_dispatch->geometry = staged->geometry;
  prepared->command.run = prior;
  prepared->migr_infos = prior_migrations;
}

static cl_int
stage_batch (cl_command_buffer_khr buffer, const pocl_dispatch_batch *batch,
             staged_dispatch *rows)
{
  for (cl_uint i = 0; i < batch->count; ++i)
    {
      if (batch->types[i] != CL_STRUCTURE_TYPE_MUTABLE_DISPATCH_CONFIG_KHR
          || batch->configs[i] == NULL)
        return CL_INVALID_VALUE;
      const cl_mutable_dispatch_config_khr *config = batch->configs[i];
      rows[i].target = find_mutable_target (buffer, config->command);
      if (rows[i].target == NULL)
        return CL_INVALID_MUTABLE_COMMAND_KHR;
      cl_int status = prepare_update (rows, i, config);
      if (status != CL_SUCCESS)
        return status;
    }
  return CL_SUCCESS;
}

cl_int
pocl_update_dispatch_batch (cl_command_buffer_khr buffer,
                            const pocl_dispatch_batch *batch)
{
  if (!buffer->is_mutable)
    return CL_INVALID_OPERATION;
  if ((batch->count == 0) != (batch->types == NULL)
      || (batch->count == 0) != (batch->configs == NULL))
    return CL_INVALID_VALUE;
  staged_dispatch *rows = NULL;
  if (batch->count > 0)
    {
      rows = calloc (batch->count, sizeof (*rows));
      if (rows == NULL)
        return CL_OUT_OF_HOST_MEMORY;
    }

  POCL_LOCK (buffer->mutex);
  cl_int status = CL_INVALID_OPERATION;
  if (buffer->state != CL_COMMAND_BUFFER_STATE_RECORDING_KHR)
    status = stage_batch (buffer, batch, rows);
  if (status == CL_SUCCESS)
    {
      for (cl_uint i = 0; i < batch->count; ++i)
        publish_dispatch (&rows[i]);
      if (buffer->state == CL_COMMAND_BUFFER_STATE_FINALIZED_KHR
          && !pocl_has_unset_dispatch_arguments (buffer))
        buffer->state = CL_COMMAND_BUFFER_STATE_EXECUTABLE_KHR;
    }
  POCL_UNLOCK (buffer->mutex);

  for (cl_uint i = 0; i < batch->count; ++i)
    pocl_discard_recorded_dispatch (rows[i].prepared);
  free (rows);
  return status;
}
