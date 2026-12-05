typedef enum
{
  POCL_CUDA_SEMAPHORE_READY,
  POCL_CUDA_SEMAPHORE_DEFERRED,
  POCL_CUDA_SEMAPHORE_FAILED,
} pocl_cuda_semaphore_admission;

/* The caller holds the event lock to keep its semaphore operation alive.
   Readiness can change during monitor registration and must be observed again. */
static pocl_cuda_semaphore_admission
pocl_cuda_admit_semaphore (const cl_event event)
{
  if (!pocl_is_semaphore_command (event->command_type) || event->failed_dependency)
    return POCL_CUDA_SEMAPHORE_READY;
  pocl_semaphore_command *operation = event->command->command.semaphore;
  if (pocl_semaphore_command_ready (operation))
    return POCL_CUDA_SEMAPHORE_READY;
  const int status = pocl_semaphore_monitor_external (operation);
  if (status != 0)
    {
      POCL_MSG_ERR ("Unable to watch external semaphore: %s\n", strerror (status));
      return POCL_CUDA_SEMAPHORE_FAILED;
    }
  return pocl_semaphore_command_ready (operation) ? POCL_CUDA_SEMAPHORE_READY
                                                   : POCL_CUDA_SEMAPHORE_DEFERRED;
}

/* Called with the event lock held. The worker releases the queue lock
 * before entering the event or CUDA driver. */
static void
pocl_cuda_schedule_ready (cl_event event)
{
  pocl_cuda_event_data_t *data = event->data;
  if (!data || !data->submit_requested || data->scheduled
      || event->wait_list || event->command == NULL)
    return;
  const pocl_cuda_semaphore_admission semaphore = pocl_cuda_admit_semaphore (event);
  if (semaphore == POCL_CUDA_SEMAPHORE_DEFERRED)
    return;
  if (semaphore == POCL_CUDA_SEMAPHORE_FAILED)
    event->failed_dependency = 1;
  data->scheduled = 1;
  pocl_cuda_queue_data_t *queue_data = event->queue->data;
  if (queue_data->executor)
    {
      POCL_RETAIN_OBJECT_UNLOCKED (event);
      pocl_cuda_inline_publish (queue_data->executor, event->command,
                                POCL_CUDA_INLINE_READY);
      return;
    }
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
  const pocl_cuda_queue_data_t *queue = event->queue->data;
  const CUresult result = cuCtxSetCurrent (queue->context);
  if (CUDA_CHECK_ERROR (result, "cuCtxSetCurrent"))
    return CL_OUT_OF_RESOURCES;
  return pocl_cuda_create_event_handles (event);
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
  const pocl_cuda_queue_data_t *queue_data = queue->data;
  if (queue_data->executor && event->wait_list == NULL
      && !pocl_is_semaphore_command (event->command_type))
    {
      data->scheduled = 1;
      POCL_RETAIN_OBJECT_UNLOCKED (event);
      pocl_cuda_submit_node (node, queue, 1);
      return;
    }
  pocl_cuda_schedule_ready (event);
  POCL_UNLOCK_OBJ (event);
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
  (void)device;
  const pocl_cuda_queue_data_t *queue = cq->data;
  if (queue && queue->executor)
    pocl_cuda_inline_wake (queue->executor);
}

static void
pocl_cuda_complete_command (cl_event event, pocl_cuda_submission proof)
{
  assert (proof != POCL_CUDA_COMPLETION_UNPROVED);
  pocl_cuda_event_data_t *data = event->data;
  POCL_LOCK_OBJ (event);
  const cl_int status = data->submit_status;
  POCL_UNLOCK_OBJ (event);
  if (proof != POCL_CUDA_NOT_ISSUED)
    {
      pocl_cuda_retire_image_transfer (data, status == CL_SUCCESS);
      pocl_cuda_release_image_descriptors (event);
    }
  else
    assert (status != CL_SUCCESS && !data->image_transfer && !data->has_image_descriptors);

  pocl_update_event_running (event);
  if (status != CL_SUCCESS)
    POCL_UPDATE_EVENT_FAILED_MSG (status, event, "CUDA command failed");
  else
    POCL_UPDATE_EVENT_COMPLETE_MSG (event, "CUDA command");
}

static pocl_cuda_observation
pocl_cuda_observe_recorded_end (const pocl_cuda_event_data_t *data, bool wait)
{
  assert (data->end != NULL);
#if GPIDL_CUDA_FUNCTIONAL_MODEL
  assert (wait);
  (void)wait;
  const CUresult result = cuEventSynchronize (data->end);
  const char *operation = "cuEventSynchronize";
#else
  const CUresult result = wait ? cuEventSynchronize (data->end) : cuEventQuery (data->end);
  const char *operation = wait ? "cuEventSynchronize" : "cuEventQuery";
  if (!wait && result == CUDA_ERROR_NOT_READY)
    return POCL_CUDA_NOT_READY;
#endif
  return CUDA_CHECK_ERROR (result, operation) ? POCL_CUDA_NOT_OBSERVED
                                              : POCL_CUDA_OBSERVED_COMPLETE;
}

static pocl_cuda_observation
pocl_cuda_observe_completion (cl_event event, pocl_cuda_submission proof,
                              bool wait)
{
  if (proof == POCL_CUDA_NOT_ISSUED || proof == POCL_CUDA_COMPLETION_UNPROVED)
    return POCL_CUDA_NOT_OBSERVED;
  const pocl_cuda_queue_data_t *queue = event->queue->data;
  const CUresult context = cuCtxSetCurrent (queue->context);
  if (CUDA_CHECK_ERROR (context, "cuCtxSetCurrent for completion"))
    return POCL_CUDA_NOT_OBSERVED;
  if (proof == POCL_CUDA_STREAM_DRAINED)
    return POCL_CUDA_OBSERVED_COMPLETE;
  return pocl_cuda_observe_recorded_end (event->data, wait);
}

pocl_cuda_completion_action
pocl_cuda_progress_event (cl_event event, bool wait)
{
  POCL_LOCK_OBJ (event);
  const pocl_cuda_event_data_t *data = event->data;
  const pocl_cuda_submission proof = data->submission;
  POCL_UNLOCK_OBJ (event);
  const pocl_cuda_observation observation = pocl_cuda_observe_completion (event, proof, wait);
  const pocl_cuda_completion_action action = pocl_cuda_completion_next (proof, observation);
  if (action == POCL_CUDA_RETIRE)
    pocl_cuda_complete_command (event, proof);
  if (action == POCL_CUDA_HOLD)
    POCL_MSG_ERR ("[CUDA] Command remains pending because completion is unproved\n");
  return action;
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
  (void)device;
  pocl_cuda_event_data_t *e_d = pocl_cuda_wait_event_data (event);
  if (!e_d)
    return;
  POCL_LOCK_OBJ (event);
  while (event->status > CL_COMPLETE)
    PTHREAD_CHECK (pthread_cond_wait (&e_d->event_cond, &event->pocl_lock));
  POCL_UNLOCK_OBJ (event);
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
