/* Exercise blocking buffer operations with command-specific waits. */
#include "poclu.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK_CL(call)                                                        \
  do                                                                          \
    {                                                                         \
      if (check_cl_error ((call), __LINE__, __func__))                        \
        exit (EXIT_FAILURE);                                                  \
    }                                                                         \
  while (0)

enum
{
  BUFFER_BYTES = 32,
  ROW_BYTES = 8,
  MAP_OFFSET = 5,
  MAP_BYTES = 7,
  PARKED_VALUE = 0x83,
  GUARD_VALUE = 0xe1,
  MAP_GATE_COUNT = 2,
};

static const size_t buffer_origin[] = { 2, 1, 0 };
static const size_t host_origin[] = { 1, 1, 0 };
static const size_t rectangle[] = { 3, 2, 1 };

typedef enum
{
  READ,
  WRITE,
  READ_RECT,
  WRITE_RECT,
  MAP,
  OPERATION_COUNT,
} operation;

enum
{
  TEST_BUFFER_COUNT = 1 + 3 * OPERATION_COUNT + MAP_GATE_COUNT + 1,
};

typedef struct
{
  cl_context context;
  cl_command_queue queue;
  cl_event pending;
  cl_mem buffers[TEST_BUFFER_COUNT];
  size_t buffer_count;
  int unordered;
} test_env;

typedef struct
{
  cl_command_queue queue;
  cl_mem buffer;
  cl_event dependency;
  unsigned char *bytes;
  operation type;
} transfer;

typedef struct
{
  transfer op;
  cl_event gates[MAP_GATE_COUNT];
  cl_int status;
  cl_event event;
  void *mapping;
  atomic_int finished;
} map_call;

typedef struct
{
  cl_event event;
  atomic_int start;
} gate_update;

static const cl_command_type command_types[] = {
  CL_COMMAND_READ_BUFFER,      CL_COMMAND_WRITE_BUFFER,
  CL_COMMAND_READ_BUFFER_RECT, CL_COMMAND_WRITE_BUFFER_RECT,
  CL_COMMAND_MAP_BUFFER,
};

static cl_int
submit_transfer (const transfer *op, cl_event *event, void **mapping)
{
  cl_uint count = op->dependency != NULL;
  const cl_event *deps = count ? &op->dependency : NULL;
  cl_int status;
  switch (op->type)
    {
    case READ:
      return clEnqueueReadBuffer (op->queue, op->buffer, CL_TRUE, 0,
                                  BUFFER_BYTES, op->bytes, count, deps, event);
    case WRITE:
      return clEnqueueWriteBuffer (op->queue, op->buffer, CL_TRUE, 0,
                                   BUFFER_BYTES, op->bytes, count, deps,
                                   event);
    case READ_RECT:
      return clEnqueueReadBufferRect (op->queue, op->buffer, CL_TRUE,
                                      buffer_origin, host_origin, rectangle,
                                      ROW_BYTES, 0, ROW_BYTES, 0, op->bytes,
                                      count, deps, event);
    case WRITE_RECT:
      return clEnqueueWriteBufferRect (op->queue, op->buffer, CL_TRUE,
                                       buffer_origin, host_origin, rectangle,
                                       ROW_BYTES, 0, ROW_BYTES, 0, op->bytes,
                                       count, deps, event);
    case MAP:
      *mapping = clEnqueueMapBuffer (op->queue, op->buffer, CL_TRUE,
                                     CL_MAP_READ, MAP_OFFSET, MAP_BYTES, count,
                                     deps, event, &status);
      return status;
    default:
      return CL_INVALID_OPERATION;
    }
}

static cl_int
execution_status (cl_event event)
{
  cl_int status;
  CHECK_CL (clGetEventInfo (event, CL_EVENT_COMMAND_EXECUTION_STATUS,
                            sizeof (status), &status, NULL));
  return status;
}

static void
check_event (cl_event event, operation type)
{
  cl_command_type command;
  TEST_ASSERT (execution_status (event) == CL_COMPLETE);
  CHECK_CL (clGetEventInfo (event, CL_EVENT_COMMAND_TYPE, sizeof (command),
                            &command, NULL));
  TEST_ASSERT (command == command_types[type]);
}

static cl_mem
make_buffer (test_env *env, void *data)
{
  cl_int status;
  const cl_mem buffer = clCreateBuffer (env->context, CL_MEM_COPY_HOST_PTR,
                                        BUFFER_BYTES, data, &status);
  CHECK_CL (status);
  TEST_ASSERT (env->buffer_count < TEST_BUFFER_COUNT);
  env->buffers[env->buffer_count++] = buffer;
  return buffer;
}

static void
copy_rectangle (unsigned char *dst, const unsigned char *src, int to_buffer)
{
  const size_t *from = to_buffer ? host_origin : buffer_origin;
  const size_t *to = to_buffer ? buffer_origin : host_origin;
  for (size_t row = 0; row < rectangle[1]; ++row)
    memcpy (dst + to[0] + (to[1] + row) * ROW_BYTES,
            src + from[0] + (from[1] + row) * ROW_BYTES, rectangle[0]);
}

static void
check_write (const transfer *op, const unsigned char *initial)
{
  unsigned char expected[BUFFER_BYTES];
  unsigned char readback[BUFFER_BYTES];
  if (op->type == WRITE)
    memcpy (expected, op->bytes, sizeof (expected));
  else
    {
      memcpy (expected, initial, sizeof (expected));
      copy_rectangle (expected, op->bytes, 1);
    }
  memset (op->bytes, GUARD_VALUE, BUFFER_BYTES);
  CHECK_CL (clEnqueueReadBuffer (op->queue, op->buffer, CL_TRUE, 0,
                                 sizeof (readback), readback, 0, NULL, NULL));
  TEST_ASSERT (memcmp (readback, expected, sizeof (expected)) == 0);
}

static void
check_map (const transfer *op, const unsigned char *initial, void *mapping)
{
  TEST_ASSERT (mapping != NULL);
  TEST_ASSERT (memcmp (mapping, initial + MAP_OFFSET, MAP_BYTES) == 0);
  cl_event done;
  CHECK_CL (clEnqueueUnmapMemObject (op->queue, op->buffer, mapping, 0, NULL,
                                     &done));
  CHECK_CL (clWaitForEvents (1, &done));
  CHECK_CL (clReleaseEvent (done));
}

static cl_uint
map_count (cl_mem buffer)
{
  cl_uint count;
  CHECK_CL (clGetMemObjectInfo (buffer, CL_MEM_MAP_COUNT, sizeof (count),
                                &count, NULL));
  return count;
}

static void
check_transfer (test_env *env, operation type, int want_event)
{
  unsigned char initial[BUFFER_BYTES];
  unsigned char host[BUFFER_BYTES];
  for (size_t i = 0; i < sizeof (initial); ++i)
    initial[i] = (unsigned char)(i * 7 + 5);
  if (type == WRITE || type == WRITE_RECT)
    for (size_t i = 0; i < sizeof (host); ++i)
      host[i] = (unsigned char)(i * 3 + 61);
  else
    memset (host, GUARD_VALUE, sizeof (host));

  const cl_mem buffer = make_buffer (env, initial);
  const transfer op = { env->queue, buffer, NULL, host, type };
  void *mapping = NULL;
  cl_event done = NULL;
  CHECK_CL (submit_transfer (&op, want_event ? &done : NULL, &mapping));
  if (want_event)
    {
      check_event (done, type);
      CHECK_CL (clReleaseEvent (done));
    }

  if (type == MAP)
    check_map (&op, initial, mapping);
  else if (type == WRITE || type == WRITE_RECT)
    check_write (&op, initial);
  else if (type == READ)
    TEST_ASSERT (memcmp (host, initial, sizeof (host)) == 0);
  else
    {
      unsigned char expected[BUFFER_BYTES];
      memset (expected, GUARD_VALUE, sizeof (expected));
      copy_rectangle (expected, initial, 0);
      TEST_ASSERT (memcmp (host, expected, sizeof (host)) == 0);
    }
  if (env->pending)
    TEST_ASSERT (execution_status (env->pending) > CL_COMPLETE);
}

static void
check_failed_transfer (test_env *env, operation type, cl_event failed)
{
  unsigned char initial[BUFFER_BYTES] = { 0 };
  unsigned char host[BUFFER_BYTES] = { 0 };
  const cl_mem buffer = make_buffer (env, initial);
  const transfer op = { env->queue, buffer, failed, host, type };
  cl_event done = NULL;
  void *mapping = NULL;
  const cl_int status = submit_transfer (&op, &done, &mapping);
  TEST_ASSERT (status == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
  TEST_ASSERT (done == NULL);
  if (type == MAP)
    {
      TEST_ASSERT (mapping == NULL);
      TEST_ASSERT (map_count (buffer) == 0);
      cl_int map_status;
      mapping = clEnqueueMapBuffer (env->queue, buffer, CL_TRUE, CL_MAP_READ,
                                    MAP_OFFSET, MAP_BYTES, 0, NULL, NULL,
                                    &map_status);
      CHECK_CL (map_status);
      check_map (&op, initial, mapping);
    }
}

static cl_event
new_gate (cl_context context)
{
  cl_int status;
  cl_event gate = clCreateUserEvent (context, &status);
  CHECK_CL (status);
  return gate;
}

static void *
complete_gate (void *data)
{
  const gate_update *update = data;
  while (!atomic_load (&update->start))
    sched_yield ();
  CHECK_CL (clSetUserEventStatus (update->event, CL_COMPLETE));
  return NULL;
}

static void *
wait_on_map (void *data)
{
  map_call *call = data;
  call->mapping = clEnqueueMapBuffer (
    call->op.queue, call->op.buffer, CL_TRUE, CL_MAP_READ, MAP_OFFSET,
    MAP_BYTES, MAP_GATE_COUNT, call->gates, &call->event, &call->status);
  atomic_store (&call->finished, 1);
  return NULL;
}

static void
check_waiting_map (test_env *env, cl_int gate_status)
{
  unsigned char expected[BUFFER_BYTES] = { 0 };
  const cl_mem buffer = make_buffer (env, expected);
  map_call call = {
    .op = { env->queue, buffer, NULL, NULL, MAP },
    .gates = { new_gate (env->context), new_gate (env->context) },
  };
  pthread_t waiter;
  TEST_ASSERT (pthread_create (&waiter, NULL, wait_on_map, &call) == 0);
  while (map_count (buffer) == 0)
    {
      TEST_ASSERT (atomic_load (&call.finished) == 0);
      sched_yield ();
    }
  TEST_ASSERT (atomic_load (&call.finished) == 0);
  if (gate_status == CL_COMPLETE)
    {
      CHECK_CL (clSetUserEventStatus (call.gates[0], CL_COMPLETE));
      TEST_ASSERT (atomic_load (&call.finished) == 0);
      CHECK_CL (clSetUserEventStatus (call.gates[1], CL_COMPLETE));
    }
  else
    {
      gate_update update = { .event = call.gates[1] };
      pthread_t notifier;
      TEST_ASSERT (pthread_create (&notifier, NULL, complete_gate, &update)
                   == 0);
      atomic_store (&update.start, 1);
      CHECK_CL (clSetUserEventStatus (call.gates[0], gate_status));
      TEST_ASSERT (pthread_join (notifier, NULL) == 0);
    }
  TEST_ASSERT (pthread_join (waiter, NULL) == 0);
  if (gate_status == CL_COMPLETE)
    {
      CHECK_CL (call.status);
      check_event (call.event, MAP);
      check_map (&call.op, expected, call.mapping);
      CHECK_CL (clReleaseEvent (call.event));
    }
  else
    {
      TEST_ASSERT (call.status
                   == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
      TEST_ASSERT (call.event == NULL && call.mapping == NULL);
      TEST_ASSERT (map_count (buffer) == 0);
    }
  for (size_t i = 0; i < MAP_GATE_COUNT; ++i)
    CHECK_CL (clReleaseEvent (call.gates[i]));
}

static void
check_admission_failure (test_env *env)
{
  unsigned char expected[BUFFER_BYTES] = { 0 };
  const cl_mem buffer = make_buffer (env, expected);
  const cl_event gates[] = { new_gate (env->context), new_gate (env->context) };
  CHECK_CL (clSetUserEventStatus (gates[0], CL_OUT_OF_RESOURCES));
  gate_update update = { .event = gates[1] };
  pthread_t notifier;
  TEST_ASSERT (pthread_create (&notifier, NULL, complete_gate, &update) == 0);

  const unsigned char unwanted = PARKED_VALUE;
  cl_event fill;
  atomic_store (&update.start, 1);
  CHECK_CL (clEnqueueFillBuffer (env->queue, buffer, &unwanted,
                                 sizeof (unwanted), 0, BUFFER_BYTES,
                                 sizeof (gates) / sizeof (gates[0]), gates,
                                 &fill));
  TEST_ASSERT (pthread_join (notifier, NULL) == 0);
  TEST_ASSERT (clWaitForEvents (1, &fill)
               == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
  TEST_ASSERT (execution_status (fill) < CL_COMPLETE);
  CHECK_CL (clReleaseEvent (fill));
  CHECK_CL (clReleaseEvent (gates[0]));
  CHECK_CL (clReleaseEvent (gates[1]));

  unsigned char observed[BUFFER_BYTES];
  CHECK_CL (clEnqueueReadBuffer (env->queue, buffer, CL_TRUE, 0,
                                 sizeof (observed), observed, 0, NULL, NULL));
  TEST_ASSERT (memcmp (observed, expected, sizeof (expected)) == 0);
}

static test_env
setup (int unordered)
{
  test_env env = { .unordered = unordered };
  cl_device_id device;
  CHECK_CL (poclu_get_any_device (&env.context, &device, &env.queue));
  if (unordered)
    {
      CHECK_CL (clReleaseCommandQueue (env.queue));
      const cl_queue_properties props[] = {
        CL_QUEUE_PROPERTIES,
        CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE,
        0,
      };
      cl_int status;
      env.queue = clCreateCommandQueueWithProperties (env.context, device,
                                                      props, &status);
      CHECK_CL (status);
    }
  return env;
}

static void
check_blocking_transfers (test_env env)
{
  cl_event gate = NULL;
  cl_mem other = NULL;
  unsigned char zeros[BUFFER_BYTES] = { 0 };
  if (env.unordered)
    {
      gate = new_gate (env.context);
      other = make_buffer (&env, zeros);
      const unsigned char parked = PARKED_VALUE;
      CHECK_CL (clEnqueueFillBuffer (env.queue, other, &parked,
                                     sizeof (parked), 0, BUFFER_BYTES, 1,
                                     &gate, &env.pending));
      CHECK_CL (clFlush (env.queue));
    }

  for (operation i = READ; i < OPERATION_COUNT; ++i)
    {
      check_transfer (&env, i, 0);
      check_transfer (&env, i, 1);
    }

  cl_event failed = new_gate (env.context);
  CHECK_CL (clSetUserEventStatus (failed, CL_OUT_OF_RESOURCES));
  for (operation i = READ; i < OPERATION_COUNT; ++i)
    check_failed_transfer (&env, i, failed);
  CHECK_CL (clReleaseEvent (failed));

  check_waiting_map (&env, CL_COMPLETE);
  check_waiting_map (&env, CL_OUT_OF_RESOURCES);
  check_admission_failure (&env);

  if (gate != NULL)
    {
      CHECK_CL (clSetUserEventStatus (gate, CL_COMPLETE));
      unsigned char observed[BUFFER_BYTES];
      CHECK_CL (clEnqueueReadBuffer (env.queue, other, CL_TRUE, 0,
                                     sizeof (observed), observed, 1,
                                     &env.pending, NULL));
      for (size_t i = 0; i < sizeof (observed); ++i)
        TEST_ASSERT (observed[i] == PARKED_VALUE);
      CHECK_CL (clReleaseEvent (env.pending));
      CHECK_CL (clReleaseEvent (gate));
    }
  CHECK_CL (clFinish (env.queue));
  for (size_t i = 0; i < env.buffer_count; ++i)
    CHECK_CL (clReleaseMemObject (env.buffers[i]));
  CHECK_CL (clReleaseCommandQueue (env.queue));
  CHECK_CL (clReleaseContext (env.context));
  printf ("verified %s blocking buffer events and readback\n",
          env.unordered ? "out-of-order" : "in-order");
}

int
main (int argc, char **argv)
{
  TEST_ASSERT (argc == 2);
  const int unordered = strcmp (argv[1], "out-of-order") == 0;
  TEST_ASSERT (unordered || strcmp (argv[1], "in-order") == 0);
  check_blocking_transfers (setup (unordered));
  return EXIT_SUCCESS;
}
