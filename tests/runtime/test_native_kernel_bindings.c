/* Exercises native callback arguments and their command-owned lifetimes. */
#include "poclu.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_STATUS(call)                                                    \
  do                                                                          \
    {                                                                         \
      if (check_cl_error ((call), __LINE__, __func__))                        \
        exit (EXIT_FAILURE);                                                  \
    }                                                                         \
  while (0)

enum
{
  PARENT_VALUE = 17,
  VIEW_VALUE = 53,
  SEED_VALUE = 91,
  RESULT_BYTES = 4,
};

typedef struct
{
  pthread_mutex_t lock;
  pthread_cond_t changed;
  atomic_uint calls;
  int resume;
} callback_progress;

typedef struct
{
  const unsigned char *parent;
  unsigned char *result;
  const unsigned char *duplicate;
  const unsigned char *view;
  unsigned char seed;
  callback_progress *progress;
} callback_args;

typedef struct
{
  cl_context context;
  cl_command_queue queue;
  size_t alignment;
} test_state;

static void CL_CALLBACK
native_callback (void *data)
{
  const callback_args *args = data;
  callback_progress *progress = args->progress;
  TEST_ASSERT (pthread_mutex_lock (&progress->lock) == 0);
  atomic_fetch_add (&progress->calls, 1);
  TEST_ASSERT (pthread_cond_signal (&progress->changed) == 0);
  while (!progress->resume)
    TEST_ASSERT (pthread_cond_wait (&progress->changed, &progress->lock) == 0);
  TEST_ASSERT (pthread_mutex_unlock (&progress->lock) == 0);

  args->result[0] = args->parent[0];
  args->result[1] = args->view[0];
  args->result[2] = args->duplicate[0];
  args->result[3] = args->seed;
  TEST_ASSERT (args->parent == args->duplicate);
}

static void *
complete_gate (void *data)
{
  CHECK_STATUS (clSetUserEventStatus ((cl_event)data, CL_COMPLETE));
  return NULL;
}

static void
wait_for_callback (callback_progress *progress)
{
  TEST_ASSERT (pthread_mutex_lock (&progress->lock) == 0);
  while (atomic_load (&progress->calls) == 0)
    TEST_ASSERT (pthread_cond_wait (&progress->changed, &progress->lock) == 0);
  TEST_ASSERT (pthread_mutex_unlock (&progress->lock) == 0);
}

static void
resume_callback (callback_progress *progress)
{
  TEST_ASSERT (pthread_mutex_lock (&progress->lock) == 0);
  progress->resume = 1;
  TEST_ASSERT (pthread_cond_signal (&progress->changed) == 0);
  TEST_ASSERT (pthread_mutex_unlock (&progress->lock) == 0);
}

static void CL_CALLBACK
signal_destroyed (cl_mem buffer, void *user_data)
{
  (void)buffer;
  cl_event destroyed = user_data;
  CHECK_STATUS (clSetUserEventStatus (destroyed, CL_COMPLETE));
  CHECK_STATUS (clReleaseEvent (destroyed));
}

static cl_event
create_user_event (cl_context context)
{
  cl_int status;
  cl_event event = clCreateUserEvent (context, &status);
  CHECK_STATUS (status);
  return event;
}

static cl_event
watch_destruction (cl_context context, cl_mem buffer)
{
  cl_event destroyed = create_user_event (context);
  CHECK_STATUS (clRetainEvent (destroyed));
  CHECK_STATUS (
      clSetMemObjectDestructorCallback (buffer, signal_destroyed, destroyed));
  return destroyed;
}

static void
overwrite_input (void *input, size_t size)
{
  volatile unsigned char *bytes = input;
  for (size_t i = 0; i < size; ++i)
    bytes[i] = 0;
}

static cl_int
event_status (cl_event event)
{
  cl_int status;
  CHECK_STATUS (clGetEventInfo (event, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                sizeof (status), &status, NULL));
  return status;
}

static cl_mem
create_parent (const test_state *test)
{
  const size_t bytes = test->alignment + 1;
  unsigned char *data = calloc (bytes, 1);
  TEST_ASSERT (data != NULL);
  data[0] = PARENT_VALUE;
  data[test->alignment] = VIEW_VALUE;
  cl_int status;
  cl_mem buffer
      = clCreateBuffer (test->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                        bytes, data, &status);
  free (data);
  CHECK_STATUS (status);
  return buffer;
}

static cl_event
enqueue_callback (cl_command_queue queue, const callback_args *initial,
                  cl_event gate)
{
  callback_args args = *initial;
  cl_mem buffers[] = { (cl_mem)args.view, (cl_mem)args.parent,
                       (cl_mem)args.duplicate, (cl_mem)args.result };
  const void *locations[]
      = { &args.view, &args.parent, &args.duplicate, &args.result };

  cl_event native;
  CHECK_STATUS (clEnqueueNativeKernel (queue, native_callback, &args,
                                       sizeof (args),
                                       sizeof (buffers) / sizeof (buffers[0]),
                                       buffers, locations, 1, &gate, &native));
  overwrite_input (&args, sizeof (args));
  overwrite_input (buffers, sizeof (buffers));
  overwrite_input (locations, sizeof (locations));
  return native;
}

static void CL_CALLBACK
no_arguments_callback (void *args)
{
  TEST_ASSERT (args == NULL);
}

static void
check_invalid_slots (cl_command_queue queue, cl_mem buffer)
{
  unsigned char storage[3 * sizeof (void *)] = { 0 };
  void *arg = storage + sizeof (void *);
  const void *locations[] = { storage, storage + sizeof (void *) + 1,
                              storage + 2 * sizeof (void *) };
  for (unsigned i = 0; i < sizeof (locations) / sizeof (locations[0]); ++i)
    {
      const void *location = locations[i];
      cl_int status = clEnqueueNativeKernel (queue, no_arguments_callback, arg,
                                             sizeof (void *), 1, &buffer,
                                             &location, 0, NULL, NULL);
      TEST_ASSERT (status == CL_INVALID_VALUE);
    }
}

static void
check_result (cl_command_queue queue, cl_mem buffer, cl_int gate_status)
{
  const unsigned char expected[RESULT_BYTES]
      = { PARENT_VALUE, VIEW_VALUE, PARENT_VALUE, SEED_VALUE };
  const unsigned char zeros[sizeof (expected)] = { 0 };
  unsigned char actual[sizeof (expected)];
  CHECK_STATUS (clEnqueueReadBuffer (queue, buffer, CL_TRUE, 0,
                                     sizeof (actual), actual, 0, NULL, NULL));
  TEST_ASSERT (memcmp (actual, gate_status == CL_COMPLETE ? expected : zeros,
                       sizeof (actual))
               == 0);
}

static void
check_bindings (const test_state *test, cl_int gate_status)
{
  cl_int status;
  cl_mem parent = create_parent (test);
  const cl_buffer_region region = { test->alignment, 1 };
  cl_mem view = clCreateSubBuffer (parent, 0, CL_BUFFER_CREATE_TYPE_REGION,
                                   &region, &status);
  CHECK_STATUS (status);
  unsigned char empty[RESULT_BYTES] = { 0 };
  cl_mem result = clCreateBuffer (test->context, CL_MEM_COPY_HOST_PTR,
                                  sizeof (empty), empty, &status);
  CHECK_STATUS (status);
  const int should_execute = gate_status == CL_COMPLETE;
  callback_progress progress = { .lock = PTHREAD_MUTEX_INITIALIZER,
                                 .changed = PTHREAD_COND_INITIALIZER,
                                 .calls = 0,
                                 .resume = !should_execute };
  const callback_args args = { .parent = (const unsigned char *)parent,
                               .result = (unsigned char *)result,
                               .duplicate = (const unsigned char *)parent,
                               .view = (const unsigned char *)view,
                               .seed = SEED_VALUE,
                               .progress = &progress };

  cl_event gate = create_user_event (test->context);
  cl_event view_destroyed = watch_destruction (test->context, view);
  cl_event parent_destroyed = watch_destruction (test->context, parent);
  cl_event native = enqueue_callback (test->queue, &args, gate);
  cl_command_type type;
  CHECK_STATUS (clGetEventInfo (native, CL_EVENT_COMMAND_TYPE, sizeof (type),
                                &type, NULL));
  TEST_ASSERT (type == CL_COMMAND_NATIVE_KERNEL);
  CHECK_STATUS (clFlush (test->queue));
  TEST_ASSERT (atomic_load (&progress.calls) == 0);

  pthread_t notifier;
  if (should_execute)
    {
      /* basic may run the command in the thread completing the user event. */
      TEST_ASSERT (pthread_create (&notifier, NULL, complete_gate, gate) == 0);
      wait_for_callback (&progress);
      TEST_ASSERT (event_status (native) == CL_RUNNING);
    }
  else
    CHECK_STATUS (clSetUserEventStatus (gate, gate_status));

  CHECK_STATUS (clReleaseMemObject (view));
  CHECK_STATUS (clReleaseMemObject (parent));
  if (should_execute)
    {
      TEST_ASSERT (event_status (view_destroyed) > CL_COMPLETE);
      TEST_ASSERT (event_status (parent_destroyed) > CL_COMPLETE);
      resume_callback (&progress);
      TEST_ASSERT (pthread_join (notifier, NULL) == 0);
    }

  const cl_int wait_status = clWaitForEvents (1, &native);
  if (should_execute)
    {
      CHECK_STATUS (wait_status);
      TEST_ASSERT (event_status (native) == CL_COMPLETE);
      TEST_ASSERT (atomic_load (&progress.calls) == 1);
    }
  else
    {
      TEST_ASSERT (wait_status
                   == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
      TEST_ASSERT (event_status (native) < CL_COMPLETE);
      TEST_ASSERT (atomic_load (&progress.calls) == 0);
    }
  const cl_event destroyed[] = { view_destroyed, parent_destroyed };
  CHECK_STATUS (
      clWaitForEvents (sizeof (destroyed) / sizeof (destroyed[0]), destroyed));
  check_result (test->queue, result, gate_status);
  CHECK_STATUS (clReleaseEvent (view_destroyed));
  CHECK_STATUS (clReleaseEvent (parent_destroyed));
  CHECK_STATUS (clReleaseEvent (native));
  CHECK_STATUS (clReleaseEvent (gate));
  CHECK_STATUS (clReleaseMemObject (result));
  TEST_ASSERT (pthread_cond_destroy (&progress.changed) == 0);
  TEST_ASSERT (pthread_mutex_destroy (&progress.lock) == 0);
}

int
main (void)
{
  test_state test = { 0 };
  cl_device_id device;
  CHECK_STATUS (poclu_get_any_device (&test.context, &device, &test.queue));
  cl_device_exec_capabilities capabilities;
  CHECK_STATUS (clGetDeviceInfo (device, CL_DEVICE_EXECUTION_CAPABILITIES,
                                 sizeof (capabilities), &capabilities, NULL));
  TEST_ASSERT (capabilities & CL_EXEC_NATIVE_KERNEL);

  cl_uint alignment_bits;
  CHECK_STATUS (clGetDeviceInfo (device, CL_DEVICE_MEM_BASE_ADDR_ALIGN,
                                 sizeof (alignment_bits), &alignment_bits,
                                 NULL));
  const int byte_aligned = alignment_bits % CHAR_BIT == 0;
  TEST_ASSERT (alignment_bits >= CHAR_BIT && byte_aligned);
  test.alignment = alignment_bits / CHAR_BIT;

  cl_mem parent = create_parent (&test);
  check_invalid_slots (test.queue, parent);
  CHECK_STATUS (clReleaseMemObject (parent));
  check_bindings (&test, CL_COMPLETE);
  check_bindings (&test, CL_OUT_OF_RESOURCES);
  CHECK_STATUS (clEnqueueNativeKernel (test.queue, no_arguments_callback, NULL,
                                       0, 0, NULL, NULL, 0, NULL, NULL));
  CHECK_STATUS (clFinish (test.queue));
  CHECK_STATUS (clReleaseCommandQueue (test.queue));
  CHECK_STATUS (clReleaseContext (test.context));
  return EXIT_SUCCESS;
}
