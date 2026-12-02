/* Called with the event lock held. The worker releases the queue lock
 * before entering the event or CUDA driver. */
static void
pocl_cuda_schedule_ready (cl_event event)
{
  pocl_cuda_event_data_t *data = event->data;
  if (!data || !data->use_threads || !data->submit_requested || data->scheduled
      || event->wait_list || event->command == NULL)
    return;
  if (pocl_is_semaphore_command (event->command_type)
      && !event->failed_dependency
      && !pocl_semaphore_command_ready (event->command->command.semaphore))
    {
      pocl_semaphore_command *operation = event->command->command.semaphore;
      const int status = pocl_semaphore_monitor_external (operation);
      if (status != 0)
        {
          POCL_MSG_ERR ("Unable to watch external semaphore: %s\n",
                        strerror (status));
          event->failed_dependency = 1;
        }
      else if (!pocl_semaphore_command_ready (operation))
        return;
    }
  data->scheduled = 1;
  pocl_cuda_queue_data_t *queue_data = event->queue->data;
  PTHREAD_CHECK (pthread_mutex_lock (&queue_data->lock));
  DL_APPEND (queue_data->pending_queue, event->command);
  PTHREAD_CHECK (pthread_cond_signal (&queue_data->pending_cond));
  PTHREAD_CHECK (pthread_mutex_unlock (&queue_data->lock));
}

static cl_int
pocl_cuda_allocate_event_data (cl_event event)
{
  if (event->data != NULL)
    return CL_SUCCESS;

  pocl_cuda_event_data_t *data = calloc (1, sizeof (*data));
  if (data == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  pocl_cuda_queue_data_t *queue_data = event->queue->data;
  data->use_threads = queue_data->use_threads;
  if (pthread_cond_init (&data->event_cond, NULL) != 0)
    {
      free (data);
      return CL_OUT_OF_RESOURCES;
    }
  POCL_ATOMIC_STORE (event->data, data);
  return CL_SUCCESS;
}

static cl_int
pocl_cuda_prepare_event (cl_event event)
{
  cl_int status = pocl_cuda_allocate_event_data (event);
  if (status != CL_SUCCESS)
    return status;
  pocl_cuda_event_data_t *data = event->data;
  const pocl_cuda_queue_data_t *queue_data = event->queue->data;
  CUresult result = cuCtxSetCurrent (queue_data->context);
  if (CUDA_CHECK_ERROR (result, "cuCtxSetCurrent"))
    return CL_OUT_OF_RESOURCES;
  if (event->profiling_available)
    {
      result = cuEventCreate (&data->start, CU_EVENT_DEFAULT);
      if (CUDA_CHECK_ERROR (result, "cuEventCreate"))
        return CL_OUT_OF_RESOURCES;
    }
  const unsigned flags = event->profiling_available
                             ? CU_EVENT_DEFAULT
                             : CU_EVENT_DISABLE_TIMING;
  result = cuEventCreate (&data->end, flags);
  return CUDA_CHECK_ERROR (result, "cuEventCreate") ? CL_OUT_OF_RESOURCES
                                                    : CL_SUCCESS;
}

void
pocl_cuda_submit (_cl_command_node *node, cl_command_queue queue)
{
  cl_event event = node->sync.event.event;
  cl_int status = pocl_cuda_allocate_event_data (event);
  if (status != CL_SUCCESS)
    {
      POCL_UNLOCK_OBJ (event);
      POCL_UPDATE_EVENT_FAILED_MSG (status, event, "CUDA event allocation failed");
      return;
    }
  pocl_cuda_event_data_t *data = event->data;
  data->submit_requested = 1;
  if (data->use_threads)
    {
      pocl_cuda_schedule_ready (event);
      POCL_UNLOCK_OBJ (event);
    }
  else
    {
      cuCtxSetCurrent (((pocl_cuda_device_data_t *)queue->device->data)->context);
      pocl_cuda_submit_node (node, queue, 1);
    }
}

void
pocl_cuda_notify (cl_device_id device, cl_event event, cl_event finished)
{
  (void)device;
  (void)finished;
  pocl_cuda_schedule_ready (event);
}

void
pocl_cuda_flush (cl_device_id device, cl_command_queue cq)
{
  /* TODO: Something here? */
}

/* Inline queues can have more than one caller waiting on an event. */
static bool
pocl_cuda_claim_finalization (cl_event event, pocl_cuda_event_data_t *data)
{
  POCL_LOCK_OBJ (event);
  while ((data->finalizing || !POCL_ATOMIC_LOAD (data->events_ready))
         && event->status > CL_COMPLETE)
    PTHREAD_CHECK (pthread_cond_wait (&data->event_cond, &event->pocl_lock));
  const bool claimed = event->status > CL_COMPLETE;
  if (claimed)
    data->finalizing = true;
  POCL_UNLOCK_OBJ (event);
  return claimed;
}

void
pocl_cuda_finalize_command (cl_device_id device, cl_event event)
{
  CUresult result;
  pocl_cuda_event_data_t *event_data = (pocl_cuda_event_data_t *)event->data;

  if (!pocl_cuda_claim_finalization (event, event_data))
    return;

  /* Wait for command to finish */
  cuCtxSetCurrent (((pocl_cuda_device_data_t *)device->data)->context);
  result = cuEventSynchronize (event_data->end);
  CUDA_CHECK_ABORT (result, "cuEventSynchronize");

  /* Handle failed events */

  /* Read the failed-dependency flag before pocl_update_event_running, which
   * transitions the event to CL_RUNNING and so would mask a status that
   * pocl_cuda_notify set to a negative value. A failed dependency means the
   * command was not issued (see pocl_cuda_submit_node) and must be terminated. */
  const bool success = event->status >= CL_COMPLETE && !event->failed_dependency;

  cl_int submit_status = event_data->submit_status;
  pocl_cuda_retire_image_transfer (event_data);
  pocl_cuda_release_image_descriptors (event);

  pocl_update_event_running (event);
  if (submit_status != CL_SUCCESS)
    POCL_UPDATE_EVENT_FAILED_MSG (submit_status, event, "CUDA submit failed");
  else if (!success)
    POCL_UPDATE_EVENT_FAILED_MSG (CL_FAILED, event, "CUDA event failed");
  else
    POCL_UPDATE_EVENT_COMPLETE_MSG (event, "CUDA event");
}

void
pocl_cuda_update_event (cl_device_id device, cl_event event)
{
  if ((event->status == CL_COMPLETE)
      && event->profiling_available)
    {
      /* Update timing info with CUDA event timers if profiling enabled */
      /* CUDA doesn't provide a way to get event timestamps directly,
       * only the elapsed time between two events. We use the elapsed
       * time from the epoch event enqueued on device creation to get
       * the actual timestamps.
       * More specifically, we measure the time between the epoch event
       * and the start event. This results in the start time. Then we
       * take the elapsed time between the start and end event to
       * compute the end time. Measuring the end time relative to the
       * epoch event may result in unprecise measurements due to the
       * usage of float by CUDA. */

      float diff;
      CUresult result, result2;
      pocl_cuda_event_data_t *event_data
          = (pocl_cuda_event_data_t *)event->data;
      cl_ulong epoch = ((pocl_cuda_device_data_t *)device->data)->epoch;

      result = cuEventElapsedTime (
          &diff, ((pocl_cuda_device_data_t *)device->data)->epoch_event,
          event_data->start);
      CUDA_CHECK_ERROR (result, "cuEventElapsedTime");
      event->time_start
          = epoch + (cl_ulong)(diff * CUDA_NANOSECONDS_PER_MILLISECOND);
      if (event->time_start < event->time_submit)
        event->time_start = event->time_submit;

      result2 = cuEventElapsedTime (&diff, event_data->start, event_data->end);
      CUDA_CHECK_ERROR (result2, "cuEventElapsedTime");
      event->time_end = event->time_start
                        + (cl_ulong)(diff * CUDA_NANOSECONDS_PER_MILLISECOND);

      if (result != CUDA_SUCCESS || result2 != CUDA_SUCCESS)
        {
          event->time_start = 0;
          event->time_end = 0;
        }
    }
}

void
pocl_cuda_wait_event_recurse (cl_device_id device, cl_event event)
{
  while (event->wait_list)
    pocl_cuda_wait_event_recurse (device, event->wait_list->event);

  if (event->status > CL_COMPLETE)
    pocl_cuda_finalize_command (device, event);
}

void
pocl_cuda_notify_event_finished (cl_event event)
{
  pocl_cuda_event_data_t *e_d = (pocl_cuda_event_data_t *)event->data;

  if (e_d != NULL)
    PTHREAD_CHECK (pthread_cond_broadcast (&e_d->event_cond));
}

static pocl_cuda_event_data_t *
pocl_cuda_wait_event_data (cl_event event)
{
  /* The queue publishes last_event before its submit callback. */
  for (;;)
    {
      POCL_LOCK_OBJ (event);
      pocl_cuda_event_data_t *data = POCL_ATOMIC_LOAD (event->data);
      const bool complete = event->status <= CL_COMPLETE;
      POCL_UNLOCK_OBJ (event);
      if (data || complete)
        return data;
      sched_yield ();
    }
}

void
pocl_cuda_wait_event (cl_device_id device, cl_event event)
{
  pocl_cuda_event_data_t *e_d = pocl_cuda_wait_event_data (event);
  if (!e_d)
    return;
  if (e_d->use_threads)
    {
      /* Wait until background thread marks command as complete */
      POCL_LOCK_OBJ (event);
      while (event->status > CL_COMPLETE)
        {
          PTHREAD_CHECK (
              pthread_cond_wait (&e_d->event_cond, &event->pocl_lock));
        }
      POCL_UNLOCK_OBJ (event);
    }
  else
    {
      /* Recursively finalize commands in this thread */
      pocl_cuda_wait_event_recurse (device, event);
    }
}

void
pocl_cuda_free_event_data (cl_event event)
{
  if (event->data)
    {
      pocl_cuda_event_data_t *event_data
          = (pocl_cuda_event_data_t *)event->data;
      PTHREAD_CHECK (pthread_cond_destroy (&event_data->event_cond));
      if (event_data->start != NULL || event_data->end != NULL)
        {
          const pocl_cuda_device_data_t *device = event->queue->device->data;
          CUDA_CHECK_ABORT (cuCtxSetCurrent (device->context), "cuCtxSetCurrent");
          if (event_data->start != NULL)
            CUDA_CHECK_ABORT (cuEventDestroy (event_data->start), "cuEventDestroy start");
          if (event_data->end != NULL)
            CUDA_CHECK_ABORT (cuEventDestroy (event_data->end), "cuEventDestroy end");
        }
      if (event_data->image_transfer)
        {
          PTHREAD_CHECK (pthread_mutex_destroy (&event_data->image_transfer->lock));
          free (event_data->image_transfer);
        }
      free (event->data);
    }
}

char* pocl_cuda_init_build(void *data)
{
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
    const pocl_cuda_device_data_t *device_data = data;
    /* The shared compiler adds device features only in CL3.0 and later.
       DOT also needs these macros to expose its overloads under CL1.2. */
    if (device_data->kernel_clock)
      return strdup ("-mllvm --nvptx-short-ptr -D" CUDA_DOT_VECTOR_FEATURE
                     "=1 -D" CUDA_DOT_PACKED_FEATURE "=1 -D"
                     CUDA_CLOCK_DEVICE_FEATURE "=1 -D"
                     CUDA_CLOCK_GROUP_FEATURE "=1 -D"
                     CUDA_CLOCK_SUBGROUP_FEATURE "=1");
    if (device_data->integer_dot_product)
      return strdup ("-mllvm --nvptx-short-ptr -D" CUDA_DOT_VECTOR_FEATURE
                     "=1 -D" CUDA_DOT_PACKED_FEATURE "=1");
#endif
    return strdup("-mllvm --nvptx-short-ptr");
}

/****** SVM callbacks *****/
