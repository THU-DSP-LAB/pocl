static bool
pocl_cuda_issue_copy (_cl_command_node *node, CUstream stream)
{
  const cl_device_id dev = node->device;
  const _cl_command_t *cmd = &node->command;
  switch (node->type)
    {
    case CL_COMMAND_READ_BUFFER:
      pocl_cuda_submit_read (
        stream, cmd->read.dst_host_ptr,
        &cmd->read.src->device_ptrs[dev->global_mem_id],
        node->command.read.offset, node->command.read.size);
      return true;
    case CL_COMMAND_WRITE_BUFFER:
      pocl_cuda_submit_write (
        stream, cmd->write.src_host_ptr,
        &cmd->write.dst->device_ptrs[dev->global_mem_id],
        node->command.write.offset, node->command.write.size);
      return true;
    case CL_COMMAND_COPY_BUFFER:
      {
        pocl_cuda_submit_copy (
          stream, &cmd->copy.src->device_ptrs[dev->global_mem_id],
          cmd->copy.src_offset,
          &cmd->copy.dst->device_ptrs[dev->global_mem_id],
          cmd->copy.dst_offset, cmd->copy.size);
        return true;
      }
    case CL_COMMAND_READ_BUFFER_RECT:
      pocl_cuda_submit_read_rect (
        stream, cmd->read_rect.dst_host_ptr,
        cmd->read_rect.src->device_ptrs[dev->global_mem_id].mem_ptr,
        cmd->read_rect.buffer_origin, cmd->read_rect.host_origin,
        cmd->read_rect.region, cmd->read_rect.buffer_row_pitch,
        cmd->read_rect.buffer_slice_pitch, cmd->read_rect.host_row_pitch,
        cmd->read_rect.host_slice_pitch);
      return true;
    case CL_COMMAND_WRITE_BUFFER_RECT:
      pocl_cuda_submit_write_rect (
        stream, cmd->write_rect.src_host_ptr,
        cmd->write_rect.dst->device_ptrs[dev->global_mem_id].mem_ptr,
        cmd->write_rect.buffer_origin, cmd->write_rect.host_origin,
        cmd->write_rect.region, cmd->write_rect.buffer_row_pitch,
        cmd->write_rect.buffer_slice_pitch, cmd->write_rect.host_row_pitch,
        cmd->write_rect.host_slice_pitch);
      return true;
    case CL_COMMAND_COPY_BUFFER_RECT:
      {
        pocl_cuda_submit_copy_rect (
          stream, dev,
          cmd->copy_rect.src->device_ptrs[dev->global_mem_id].mem_ptr,
          cmd->copy_rect.dst->device_ptrs[dev->global_mem_id].mem_ptr,
          cmd->copy_rect.src_origin, cmd->copy_rect.dst_origin,
          cmd->copy_rect.region, cmd->copy_rect.src_row_pitch,
          cmd->copy_rect.src_slice_pitch, cmd->copy_rect.dst_row_pitch,
          cmd->copy_rect.dst_slice_pitch);
        return true;
      }
    default:
      return false;
    }
}

static cl_int
pocl_cuda_issue_unmap (_cl_command_node *node,
                       const pocl_cuda_image_command *image)
{
  _cl_command_t *cmd = &node->command;
  if (POCL_ATOMIC_LOAD (cmd->unmap.mapping->command_failed))
    return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  if (cmd->unmap.buffer->is_image)
    return pocl_cuda_submit_image (image, node->type, cmd);
  const cl_device_id dev = node->device;
  pocl_cuda_submit_unmap_mem (
    image->stream, &cmd->unmap.buffer->device_ptrs[dev->global_mem_id],
    cmd->unmap.mapping->offset, cmd->unmap.mapping->size,
    cmd->unmap.mapping->host_ptr, cmd->unmap.mapping->map_flags);
  return CL_SUCCESS;
}

static bool
pocl_cuda_issue_buffer (_cl_command_node *node, CUstream stream)
{
  const cl_device_id dev = node->device;
  const _cl_command_t *cmd = &node->command;
  switch (node->type)
    {
    case CL_COMMAND_MAP_BUFFER:
      pocl_cuda_submit_map_mem (
        stream, &cmd->map.buffer->device_ptrs[dev->global_mem_id],
        cmd->map.mapping->offset, cmd->map.mapping->size,
        cmd->map.mapping->host_ptr);
      return true;
    case CL_COMMAND_FILL_BUFFER:
      pocl_cuda_submit_memfill (
        stream, cmd->memfill.dst->device_ptrs[dev->global_mem_id].mem_ptr,
        cmd->memfill.size, cmd->memfill.offset, cmd->memfill.pattern,
        cmd->memfill.pattern_size);
      return true;
    default:
      return false;
    }
}

static void
pocl_cuda_issue_migration (_cl_command_node *node, cl_command_queue cq,
                           CUstream stream)
{
  const cl_device_id dev = node->device;
  const _cl_command_t *cmd = &node->command;
  switch (cmd->migrate.type)
    {
    case ENQUEUE_MIGRATE_TYPE_D2H:
      {
        cl_mem mem = node->migr_infos->buffer;
        pocl_cuda_submit_read (
          stream, mem->mem_host_ptr,
          &mem->device_ptrs[dev->global_mem_id], 0, mem->size);
        break;
      }
    case ENQUEUE_MIGRATE_TYPE_H2D:
      {
        cl_mem mem = node->migr_infos->buffer;
        pocl_cuda_submit_write (
          stream, mem->mem_host_ptr,
          &mem->device_ptrs[dev->global_mem_id], 0, mem->size);
        break;
      }
    case ENQUEUE_MIGRATE_TYPE_D2D:
      {
        cl_mem mem = node->migr_infos->buffer;
        pocl_cuda_submit_copy_p2p (
          stream, cmd->migrate.src_device,
          mem->device_ptrs[cmd->migrate.src_device->global_mem_id].mem_ptr,
          0, cq->device, mem->device_ptrs[dev->global_mem_id].mem_ptr, 0,
          mem->size);
        break;
      }
    case ENQUEUE_MIGRATE_TYPE_NOP:
      {
        break;
      }
    }
}

static bool
pocl_cuda_issue_svm (_cl_command_node *node, CUstream stream)
{
  const _cl_command_t *cmd = &node->command;
  switch (node->type)
    {
    case CL_COMMAND_SVM_MAP:
    case CL_COMMAND_SVM_UNMAP:
      /* empty */
      return true;
    case CL_COMMAND_SVM_MIGRATE_MEM:
      /* CUDA managed allocations migrate on demand. Recording this command's
         stream event preserves the OpenCL queue and event dependencies. */
      return true;

    case CL_COMMAND_SVM_MEMCPY:
      pocl_cuda_svm_copy_async (stream, cmd->svm_memcpy.dst,
                                cmd->svm_memcpy.src, cmd->svm_memcpy.size);
      return true;
    case CL_COMMAND_SVM_MEMFILL:
      pocl_cuda_submit_memfill (stream, cmd->svm_fill.svm_ptr,
                                cmd->svm_fill.size, 0, cmd->svm_fill.pattern,
                                cmd->svm_fill.pattern_size);
      return true;
    case CL_COMMAND_SVM_FREE:
      if (cmd->svm_free.pfn_free_func)
        {
          cmd->svm_free.pfn_free_func (
              cmd->svm_free.queue, cmd->svm_free.num_svm_pointers,
              cmd->svm_free.svm_pointers, cmd->svm_free.data);
        }
      else
        {
          for (unsigned int i = 0; i < cmd->svm_free.num_svm_pointers; i++)
            {
	      void *ptr = cmd->svm_free.svm_pointers[i];
	      /* This updates bookkeeping associated with the 'ptr'
		 done by the PoCL core. */
	      POname (clSVMFree) (node->sync.event.event->context, ptr);
	    }
        }
      return true;
    default:
      return false;
    }
}

static bool
pocl_cuda_is_image_command (cl_command_type type)
{
  switch (type)
    {
    case CL_COMMAND_READ_IMAGE:
    case CL_COMMAND_WRITE_IMAGE:
    case CL_COMMAND_COPY_IMAGE:
    case CL_COMMAND_COPY_BUFFER_TO_IMAGE:
    case CL_COMMAND_COPY_IMAGE_TO_BUFFER:
    case CL_COMMAND_FILL_IMAGE:
    case CL_COMMAND_MAP_IMAGE:
      return true;
    default:
      return false;
    }
}

static bool
pocl_cuda_is_sync_command (cl_command_type type)
{
  return type == CL_COMMAND_MARKER || type == CL_COMMAND_BARRIER
         || type == CL_COMMAND_COMMAND_BUFFER_KHR || pocl_is_semaphore_command (type);
}

static cl_int
pocl_cuda_issue_command (_cl_command_node *node, cl_command_queue cq,
                         CUstream stream)
{
  cl_event event = node->sync.event.event;
  if (node->type == CL_COMMAND_NDRANGE_KERNEL)
    {
      const pocl_cuda_launch_inputs input = { stream, node, node->device, event };
      return pocl_cuda_launch (&input);
    }
  if (node->type == CL_COMMAND_MIGRATE_MEM_OBJECTS)
    {
      pocl_cuda_issue_migration (node, cq, stream);
      return CL_SUCCESS;
    }
  if (pocl_cuda_issue_copy (node, stream) || pocl_cuda_issue_svm (node, stream)
      || pocl_cuda_issue_buffer (node, stream))
    return CL_SUCCESS;

  const pocl_cuda_image_command image = { stream, node->device, event->data };
  if (node->type == CL_COMMAND_UNMAP_MEM_OBJECT)
    return pocl_cuda_issue_unmap (node, &image);
  if (pocl_cuda_is_image_command (node->type))
    return pocl_cuda_submit_image (&image, node->type, &node->command);

  if (pocl_cuda_is_sync_command (node->type))
    return CL_SUCCESS;

  POCL_ABORT_UNIMPLEMENTED (pocl_command_to_str (node->type));
  return CL_INVALID_OPERATION;
}

/* Handles may already exist when a command buffer prepared this event. */
static cl_int
pocl_cuda_create_event_handles (const cl_event event)
{
  pocl_cuda_event_data_t *data = event->data;
  if (event->profiling_available && data->start == NULL)
    {
      CUevent start;
      const CUresult result = cuEventCreate (&start, CU_EVENT_DEFAULT);
      if (CUDA_CHECK_ERROR (result, "cuEventCreate start"))
        return CL_OUT_OF_RESOURCES;
      data->start = start;
    }
  if (data->end == NULL)
    {
      CUevent end;
      const unsigned flags = event->profiling_available
                                 ? CU_EVENT_DEFAULT : CU_EVENT_DISABLE_TIMING;
      const CUresult result = cuEventCreate (&end, flags);
      if (CUDA_CHECK_ERROR (result, "cuEventCreate end"))
        return CL_OUT_OF_RESOURCES;
      data->end = end;
    }
  return CL_SUCCESS;
}

typedef struct
{
  cl_int status;
  pocl_cuda_submission proof;
} pocl_cuda_submit_result;

static cl_int
pocl_cuda_begin_submission (const cl_event event, const pocl_cuda_queue_data_t *queue)
{
  const CUresult context = cuCtxSetCurrent (queue->context);
  if (CUDA_CHECK_ERROR (context, "cuCtxSetCurrent for submission"))
    return CL_OUT_OF_RESOURCES;
  const cl_int status = pocl_cuda_create_event_handles (event);
  if (status != CL_SUCCESS || !event->profiling_available)
    return status;
  const pocl_cuda_event_data_t *data = event->data;
  const CUresult start = cuEventRecord (data->start, queue->stream);
  return CUDA_CHECK_ERROR (start, "record CUDA start event") ? CL_OUT_OF_RESOURCES
                                                           : CL_SUCCESS;
}

static bool
pocl_cuda_has_host_action (const _cl_command_node *node)
{
  return node->type == CL_COMMAND_SVM_FREE && node->command.svm_free.pfn_free_func != NULL;
}

static pocl_cuda_submit_result
pocl_cuda_issue_on_stream (_cl_command_node *node, cl_command_queue cq)
{
  const pocl_cuda_queue_data_t *queue = cq->data;
  cl_event event = node->sync.event.event;
  const cl_int start = pocl_cuda_begin_submission (event, queue);
  if (start != CL_SUCCESS)
    return (pocl_cuda_submit_result){ start, POCL_CUDA_NOT_ISSUED };

  const cl_int status = pocl_cuda_issue_command (node, cq, queue->stream);
  /* A user free callback can call OpenCL against a different CUDA context. */
  if (pocl_cuda_has_host_action (node))
    {
      const CUresult context = cuCtxSetCurrent (queue->context);
      if (CUDA_CHECK_ERROR (context, "restore CUDA context after SVM free callback"))
        return (pocl_cuda_submit_result){ CL_OUT_OF_RESOURCES, POCL_CUDA_COMPLETION_UNPROVED };
    }
  const pocl_cuda_event_data_t *data = event->data;
  const CUresult end = cuEventRecord (data->end, queue->stream);
  if (!CUDA_CHECK_ERROR (end, "record CUDA end event"))
    return (pocl_cuda_submit_result){ status, POCL_CUDA_END_RECORDED };

  const CUresult drain = cuStreamSynchronize (queue->stream);
  const bool unproved
      = CUDA_CHECK_ERROR (drain, "drain CUDA stream after end-record failure");
  return (pocl_cuda_submit_result){
    status == CL_SUCCESS ? CL_OUT_OF_RESOURCES : status,
    unproved ? POCL_CUDA_COMPLETION_UNPROVED : POCL_CUDA_STREAM_DRAINED
  };
}

static void
pocl_cuda_publish_submission (_cl_command_node *node, pocl_cuda_submit_result result)
{
  cl_event event = node->sync.event.event;
  const pocl_cuda_queue_data_t *queue = event->queue->data;
  POCL_LOCK_OBJ (event);
  pocl_cuda_event_data_t *data = event->data;
  data->submission = result.proof;
  data->submit_status = result.status;
  POCL_UNLOCK_OBJ (event);

  if (queue->executor)
    pocl_cuda_inline_publish (queue->executor, node, POCL_CUDA_INLINE_SUBMITTED);
}

static void *
pocl_cuda_run_host_action (void *command)
{
  _cl_command_node *node = command;
  cl_command_queue queue = node->sync.event.event->queue;
  /* The progress worker transfers its event reference here and takes it back
     with the submitted node after the application function returns. */
  const pocl_cuda_submit_result result = pocl_cuda_issue_on_stream (node, queue);
  pocl_cuda_publish_submission (node, result);
  return NULL;
}

static cl_int
pocl_cuda_start_host_action (_cl_command_node *node)
{
  pthread_attr_t thread_attr;
  int status = pthread_attr_init (&thread_attr);
  if (status == 0)
    {
      status = pthread_attr_setdetachstate (&thread_attr, PTHREAD_CREATE_DETACHED);
      pthread_t thread;
      if (status == 0)
        status = pthread_create (&thread, &thread_attr, pocl_cuda_run_host_action, node);
      PTHREAD_CHECK (pthread_attr_destroy (&thread_attr));
    }
  if (status == 0)
    return CL_SUCCESS;
  POCL_MSG_ERR ("[CUDA] Cannot start SVM free callback: %d\n", status);
  return CL_OUT_OF_RESOURCES;
}

void
pocl_cuda_submit_node (_cl_command_node *node, cl_command_queue cq, int locked)
{
  cl_event event = node->sync.event.event;
  const pocl_cuda_queue_data_t *queue = cq->data;
  if (!locked)
    POCL_LOCK_OBJ (event);
  /* Scheduling transfers the command only when every prior status is known. */
  assert (event->wait_list == NULL);
  const bool failed = event->failed_dependency;
  pocl_update_event_submitted (event);
  POCL_UNLOCK_OBJ (event);

  if (failed)
    {
      const pocl_cuda_submit_result result = { CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST,
                                              POCL_CUDA_NOT_ISSUED };
      pocl_cuda_publish_submission (node, result);
      return;
    }
  if (!locked && queue->executor && pocl_cuda_has_host_action (node))
    {
      const cl_int status = pocl_cuda_start_host_action (node);
      if (status != CL_SUCCESS)
        pocl_cuda_publish_submission (node, (pocl_cuda_submit_result){ status, POCL_CUDA_NOT_ISSUED });
      return;
    }
  pocl_cuda_publish_submission (node, pocl_cuda_issue_on_stream (node, cq));
}
