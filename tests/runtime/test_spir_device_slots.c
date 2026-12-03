#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VALUE_A = 11, VALUE_B = 29, NATIVE_VALUE = 71, SENTINEL = -1 };

typedef struct
{
  cl_context context;
  cl_device_id devices[2];
  cl_command_queue queues[2];
} fixture;

typedef struct
{
  unsigned char *bytes;
  size_t size;
} binary;

static const char *const spir_options = "-x spir -spir-std=1.2";

#define REQUIRE(condition)                                                     \
  do                                                                           \
    {                                                                          \
      if (!(condition))                                                        \
        {                                                                      \
          fprintf (stderr, "line %d: %s\n", __LINE__, #condition);              \
          exit (EXIT_FAILURE);                                                 \
        }                                                                      \
    }                                                                          \
  while (0)
#define CHECK(call)                                                            \
  do                                                                           \
    {                                                                          \
      cl_int status = (call);                                                  \
      if (status != CL_SUCCESS)                                                \
        {                                                                      \
          fprintf (stderr, "line %d: %s returned %d\n", __LINE__, #call, status);\
          exit (EXIT_FAILURE);                                                 \
        }                                                                      \
    }                                                                          \
  while (0)

static fixture
new_fixture (cl_bool partition)
{
  fixture result;
  cl_platform_id platform;
  cl_int err;
  CHECK (clGetPlatformIDs (1, &platform, NULL));
  cl_uint count = 0;
  if (partition)
    {
      cl_device_id parent;
      CHECK (clGetDeviceIDs (platform, CL_DEVICE_TYPE_GPU, 1, &parent, NULL));
      const cl_device_partition_property properties[] = {
        CL_DEVICE_PARTITION_BY_COUNTS, 1, 1,
        CL_DEVICE_PARTITION_BY_COUNTS_LIST_END, 0
      };
      CHECK (clCreateSubDevices (parent, properties, 2, result.devices, &count));
    }
  else
    CHECK (clGetDeviceIDs (platform, CL_DEVICE_TYPE_GPU, 2, result.devices, &count));
  REQUIRE (count == 2 && result.devices[0] != result.devices[1]);
  result.context = clCreateContext (NULL, 2, result.devices, NULL, NULL, &err);
  CHECK (err);
  for (unsigned i = 0; i < 2; ++i)
    {
      result.queues[i]
          = clCreateCommandQueue (result.context, result.devices[i], 0, &err);
      CHECK (err);
    }
  return result;
}

static void
release_fixture (const fixture *test)
{
  for (unsigned i = 0; i < 2; ++i)
    CHECK (clReleaseCommandQueue (test->queues[i]));
  CHECK (clReleaseContext (test->context));
  for (unsigned i = 0; i < 2; ++i)
    CHECK (clReleaseDevice (test->devices[i]));
}

static binary
read_bitcode (const char *path)
{
  FILE *file = fopen (path, "rb");
  REQUIRE (file);
  REQUIRE (fseek (file, 0, SEEK_END) == 0);
  long size = ftell (file);
  REQUIRE (size > 0);
  rewind (file);
  binary result = { malloc ((size_t)size), (size_t)size };
  REQUIRE (result.bytes);
  REQUIRE (fread (result.bytes, 1, result.size, file) == result.size);
  REQUIRE (fclose (file) == 0);
  return result;
}

static cl_program
binary_program (const fixture *test, binary a, binary b)
{
  const unsigned char *inputs[] = { a.bytes, b.bytes };
  const size_t sizes[] = { a.size, b.size };
  cl_int err, statuses[] = { SENTINEL, SENTINEL };
  cl_program program = clCreateProgramWithBinary (
      test->context, 2, test->devices, sizes, inputs, statuses, &err);
  CHECK (err);
  CHECK (statuses[0]);
  CHECK (statuses[1]);
  cl_device_id associated[2];
  CHECK (clGetProgramInfo (program, CL_PROGRAM_DEVICES, sizeof (associated),
                           associated, NULL));
  REQUIRE (associated[0] == test->devices[0] && associated[1] == test->devices[1]);
  return program;
}

typedef struct
{
  cl_build_status status;
  cl_program_binary_type type;
} build_state;

static void
expect_state (cl_program program, cl_device_id device, build_state expected)
{
  build_state actual;
  CHECK (clGetProgramBuildInfo (program, device, CL_PROGRAM_BUILD_STATUS,
                                sizeof (actual.status), &actual.status, NULL));
  CHECK (clGetProgramBuildInfo (program, device, CL_PROGRAM_BINARY_TYPE,
                                sizeof (actual.type), &actual.type, NULL));
  if (actual.status != expected.status || actual.type != expected.type)
    {
      fprintf (stderr, "status/type %d/%u expected %d/%u\n", actual.status,
               actual.type, expected.status, expected.type);
      exit (EXIT_FAILURE);
    }
}

static int
read_value (const fixture *test, cl_program program, unsigned slot,
            cl_int enqueue_status)
{
  cl_int err;
  int value = SENTINEL;
  cl_mem output = clCreateBuffer (test->context, CL_MEM_READ_WRITE
                                  | CL_MEM_COPY_HOST_PTR, sizeof (value),
                                  &value, &err);
  CHECK (err);
  cl_kernel kernel = clCreateKernel (program, "write_value", &err);
  CHECK (err);
  CHECK (clSetKernelArg (kernel, 0, sizeof (output), &output));
  size_t required[3] = { 0 };
  if (enqueue_status == CL_SUCCESS)
    CHECK (clGetKernelWorkGroupInfo (
        kernel, test->devices[slot], CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
        sizeof (required), required, NULL));
  size_t group = required[0] ? required[0] : 1;
  cl_command_queue queue = test->queues[slot];
  err = clEnqueueNDRangeKernel (queue, kernel, 1, NULL, &group, &group, 0,
                                NULL, NULL);
  if (err != enqueue_status)
    {
      fprintf (stderr, "slot %u enqueue returned %d, expected %d\n",
               slot, err, enqueue_status);
      exit (EXIT_FAILURE);
    }

  CHECK (clEnqueueReadBuffer (queue, output, CL_TRUE, 0, sizeof (value),
                              &value, 0, NULL, NULL));
  CHECK (clReleaseKernel (kernel));
  CHECK (clReleaseMemObject (output));
  printf ("slot %u readback %d (enqueue %d)\n", slot, value, err);
  return value;
}

static void
expect_work_group (cl_program program, cl_device_id device, unsigned slot)
{
  cl_int err;
  cl_kernel kernel = clCreateKernel (program, "write_value", &err);
  CHECK (err);
  cl_ulong local_bytes = 0;
  size_t required[3] = { 0 };
  size_t limit = 0, multiple = 0;
  CHECK (clGetKernelWorkGroupInfo (kernel, device, CL_KERNEL_LOCAL_MEM_SIZE,
                                   sizeof (local_bytes), &local_bytes, NULL));
  CHECK (clGetKernelWorkGroupInfo (kernel, device,
                                   CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
                                   sizeof (required), required, NULL));
  CHECK (clGetKernelWorkGroupInfo (kernel, device, CL_KERNEL_WORK_GROUP_SIZE,
                                   sizeof (limit), &limit, NULL));
  CHECK (clGetKernelWorkGroupInfo (
      kernel, device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
      sizeof (multiple), &multiple, NULL));
  cl_ulong expected = (slot ? VALUE_B : VALUE_A) * sizeof (cl_int);
  printf ("slot %u local bytes %llu (expected %llu), group %zu/%zu/%zu, "
          "limit %zu, multiple %zu\n",
          slot, (unsigned long long)local_bytes, (unsigned long long)expected,
          required[0], required[1], required[2], limit, multiple);
  REQUIRE (local_bytes == expected);
  REQUIRE (required[0] == slot + 1 && required[1] == 1 && required[2] == 1);
  REQUIRE (limit >= required[0] && multiple > 0);
  CHECK (clReleaseKernel (kernel));
}

static void
expect_both_slots (const fixture *test, cl_program program)
{
  for (unsigned i = 0; i < 2; ++i)
    {
      expect_work_group (program, test->devices[i], i);
      REQUIRE (read_value (test, program, i, CL_SUCCESS)
               == (i ? VALUE_B : VALUE_A));
    }
}

static void
expect_build_options (cl_program program, cl_device_id device, int has_options)
{
  char options[128];
  CHECK (clGetProgramBuildInfo (program, device, CL_PROGRAM_BUILD_OPTIONS,
                                sizeof (options), options, NULL));
  REQUIRE ((options[0] != '\0') == has_options);
}

static void
test_subset_build (const fixture *test, binary a, binary b)
{
  puts ("subset executable, failed build, retry and retained executable");
  const cl_device_id *devices = test->devices;
  const build_state initial = { CL_BUILD_NONE, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const build_state failed = { CL_BUILD_ERROR, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const build_state executable = { CL_BUILD_SUCCESS, CL_PROGRAM_BINARY_TYPE_EXECUTABLE };
  cl_program program = binary_program (test, a, b);
  expect_state (program, devices[0], initial);
  expect_state (program, devices[1], initial);
  CHECK (clBuildProgram (program, 1, devices + 1, spir_options, NULL, NULL));
  expect_state (program, devices[0], initial);
  expect_state (program, devices[1], executable);
  expect_build_options (program, devices[0], 0);
  expect_build_options (program, devices[1], 1);
  expect_work_group (program, devices[1], 1);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  REQUIRE (read_value (test, program, 0, CL_INVALID_PROGRAM_EXECUTABLE) == SENTINEL);
  REQUIRE (clBuildProgram (program, 1, devices, "-invalid-build-option",
                           NULL, NULL) == CL_INVALID_BUILD_OPTIONS);
  expect_state (program, devices[0], failed);
  expect_state (program, devices[1], executable);
  char log[256];
  CHECK (clGetProgramBuildInfo (program, devices[0], CL_PROGRAM_BUILD_LOG,
                                sizeof (log), log, NULL));
  REQUIRE (log[0] != '\0');
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clBuildProgram (program, 1, devices, spir_options, NULL, NULL));
  expect_state (program, devices[0], executable);
  expect_state (program, devices[1], executable);
  expect_both_slots (test, program);
  CHECK (clReleaseProgram (program));
}

static void
test_joint_builds (const fixture *test, binary a, binary b)
{
  for (unsigned first = 0; first < 2; ++first)
    {
      const cl_device_id order[] = { test->devices[first],
                                     test->devices[1 - first] };
      printf ("joint executable in order %u, %u\n", first, 1 - first);
      cl_program program = binary_program (test, a, b);
      CHECK (clBuildProgram (program, 2, order, spir_options, NULL, NULL));
      expect_both_slots (test, program);
      CHECK (clReleaseProgram (program));
    }
}

static void
test_executable_rebuild (void)
{
  /* Source programs share a compiled slot among subdevices of one root. */
  fixture test = new_fixture (CL_FALSE);
  const char *source =
      "__attribute__((reqd_work_group_size(GROUP_SIZE, 1, 1))) "
      "kernel void write_value(global int *out) { "
      "volatile local int scratch[LOCAL_SIZE]; "
      "if (get_local_id(0) == 0) { "
      "uint index = (uint)out[0] % LOCAL_SIZE; "
      "scratch[index] = LOCAL_SIZE; out[0] = scratch[index]; } }";
  cl_int err;
  cl_program program
      = clCreateProgramWithSource (test.context, 1, &source, NULL, &err);
  CHECK (err);
  CHECK (clBuildProgram (program, 2, test.devices,
                         "-DLOCAL_SIZE=11 -DGROUP_SIZE=1", NULL, NULL));
  expect_work_group (program, test.devices[0], 0);
  expect_work_group (program, test.devices[1], 0);
  CHECK (clBuildProgram (program, 1, test.devices + 1,
                         "-DLOCAL_SIZE=29 -DGROUP_SIZE=2", NULL, NULL));
  puts ("replaced metadata of one existing executable and retained the other");
  expect_both_slots (&test, program);
  CHECK (clReleaseProgram (program));
  release_fixture (&test);
}

static void
test_signature_mismatch (const fixture *test, binary mismatch, binary b)
{
  const build_state failed = { CL_BUILD_ERROR, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  cl_program program = binary_program (test, mismatch, b);
  REQUIRE (clBuildProgram (program, 2, test->devices, spir_options, NULL, NULL)
           == CL_BUILD_PROGRAM_FAILURE);
  expect_state (program, test->devices[0], failed);
  expect_state (program, test->devices[1], failed);
  cl_int err;
  REQUIRE (!clCreateKernel (program, "write_value", &err));
  REQUIRE (err == CL_INVALID_PROGRAM_EXECUTABLE);
  CHECK (clReleaseProgram (program));

  program = binary_program (test, mismatch, b);
  CHECK (clBuildProgram (program, 1, test->devices + 1, spir_options, NULL, NULL));
  REQUIRE (clBuildProgram (program, 1, test->devices, spir_options, NULL, NULL)
           == CL_BUILD_PROGRAM_FAILURE);
  expect_state (program, test->devices[0], failed);
  char log[256];
  CHECK (clGetProgramBuildInfo (program, test->devices[0], CL_PROGRAM_BUILD_LOG,
                                sizeof (log), log, NULL));
  REQUIRE (strstr (log, "Kernel signature mismatch"));
  expect_work_group (program, test->devices[1], 1);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (program));
}

static void
test_partial_build_failure (const fixture *test, binary bad, binary b)
{
  puts ("device-specific failure followed by a successful device build");
  const build_state failed = { CL_BUILD_ERROR, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const build_state executable = { CL_BUILD_SUCCESS, CL_PROGRAM_BINARY_TYPE_EXECUTABLE };
  cl_program program = binary_program (test, bad, b);
  REQUIRE (clBuildProgram (program, 2, test->devices, spir_options, NULL, NULL)
           == CL_BUILD_PROGRAM_FAILURE);
  expect_state (program, test->devices[0], failed);
  expect_state (program, test->devices[1], executable);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  char log[256];
  CHECK (clGetProgramBuildInfo (program, test->devices[1], CL_PROGRAM_BUILD_LOG,
                                sizeof (log), log, NULL));
  REQUIRE (!strstr (log, "Incompatible legacy SPIR builtin"));
  CHECK (clReleaseProgram (program));
}

static cl_program
link_slots (cl_program input, const fixture *test, unsigned count)
{
  cl_int err;
  cl_device_id reverse[] = { test->devices[1], test->devices[0] };
  cl_program linked = clLinkProgram (test->context, count, reverse, NULL, 1,
                                     &input, NULL, NULL, &err);
  CHECK (err);
  return linked;
}

static void
test_subset_compile (const fixture *test, binary a, binary b)
{
  puts ("subset compile, failed compile, retry, reordered link and rebuild");
  const cl_device_id *devices = test->devices;
  const build_state initial = { CL_BUILD_NONE, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const build_state failed = { CL_BUILD_ERROR, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const build_state compiled = { CL_BUILD_SUCCESS, CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT };
  cl_program input = binary_program (test, a, b);
  REQUIRE (clCompileProgram (input, 1, devices + 1, "-invalid-build-option",
                             0, NULL, NULL, NULL, NULL)
           == CL_INVALID_COMPILER_OPTIONS);
  expect_state (input, devices[0], initial);
  expect_state (input, devices[1], failed);
  CHECK (clCompileProgram (input, 1, devices + 1, spir_options,
                           0, NULL, NULL, NULL, NULL));
  expect_state (input, devices[0], initial);
  expect_state (input, devices[1], compiled);
  size_t sizes[2];
  CHECK (clGetProgramInfo (input, CL_PROGRAM_BINARY_SIZES, sizeof (sizes), sizes, NULL));
  REQUIRE (sizes[0] == a.size && sizes[1] > 0);
  unsigned char *destinations[] = { NULL, malloc (sizes[1]) };
  REQUIRE (destinations[1]);
  CHECK (clGetProgramInfo (input, CL_PROGRAM_BINARIES, sizeof (destinations),
                           destinations, NULL));
  free (destinations[1]);
  cl_program linked = link_slots (input, test, 1);
  cl_int err;
  cl_kernel kernel = clCreateKernel (linked, "write_value", &err);
  CHECK (err);
  size_t explicit_size = 0, implicit_size = 0;
  CHECK (clGetKernelWorkGroupInfo (kernel, devices[1], CL_KERNEL_WORK_GROUP_SIZE,
                                   sizeof (explicit_size), &explicit_size, NULL));
  CHECK (clGetKernelWorkGroupInfo (kernel, NULL, CL_KERNEL_WORK_GROUP_SIZE,
                                   sizeof (implicit_size), &implicit_size, NULL));
  REQUIRE (explicit_size != 0 && explicit_size == implicit_size);
  REQUIRE (clGetKernelWorkGroupInfo (kernel, devices[0], CL_KERNEL_WORK_GROUP_SIZE,
                                     0, NULL, NULL) == CL_INVALID_DEVICE);
  CHECK (clReleaseKernel (kernel));
  REQUIRE (read_value (test, linked, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (linked));

  CHECK (clCompileProgram (input, 1, devices, spir_options,
                           0, NULL, NULL, NULL, NULL));
  expect_state (input, devices[0], compiled);
  expect_state (input, devices[1], compiled);
  linked = link_slots (input, test, 2);
  REQUIRE (read_value (test, linked, 0, CL_SUCCESS) == VALUE_A);
  REQUIRE (read_value (test, linked, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (linked));

  cl_device_id reverse[] = { devices[1], devices[0] };
  CHECK (clCompileProgram (input, 2, reverse, spir_options, 0, NULL, NULL,
                           NULL, NULL));
  linked = link_slots (input, test, 2);
  REQUIRE (read_value (test, linked, 0, CL_SUCCESS) == VALUE_A);
  REQUIRE (read_value (test, linked, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (linked));
  CHECK (clReleaseProgram (input));
}

static binary
make_native (const fixture *test)
{
  char source[128];
  snprintf (source, sizeof (source),
            "kernel void write_value(global int *out) { out[0] = %d; }",
            NATIVE_VALUE);
  const char *sources[] = { source };
  cl_int err;
  cl_program program
      = clCreateProgramWithSource (test->context, 1, sources, NULL, &err);
  CHECK (err);
  CHECK (clBuildProgram (program, 1, test->devices, NULL, NULL, NULL));
  size_t sizes[2];
  CHECK (clGetProgramInfo (program, CL_PROGRAM_BINARY_SIZES, sizeof (sizes),
                           sizes, NULL));
  REQUIRE (sizes[0] > 0);
  binary result = { malloc (sizes[0]), sizes[0] };
  REQUIRE (result.bytes);
  unsigned char *outputs[] = { result.bytes, NULL };
  CHECK (clGetProgramInfo (program, CL_PROGRAM_BINARIES, sizeof (outputs),
                           outputs, NULL));
  CHECK (clReleaseProgram (program));
  return result;
}

static void
test_mixed (const fixture *test, binary native, binary spir)
{
  puts ("mixed native and SPIR input");
  cl_program program = binary_program (test, native, spir);
  const build_state native_input = { CL_BUILD_NONE, CL_PROGRAM_BINARY_TYPE_EXECUTABLE };
  const build_state spir_input = { CL_BUILD_NONE, CL_PROGRAM_BINARY_TYPE_INTERMEDIATE };
  const cl_device_id reverse[] = { test->devices[1], test->devices[0] };
  expect_state (program, test->devices[0], native_input);
  expect_state (program, test->devices[1], spir_input);
  CHECK (clBuildProgram (program, 1, reverse, spir_options, NULL, NULL));
  expect_state (program, test->devices[0], native_input);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clBuildProgram (program, 1, test->devices, NULL, NULL, NULL));
  REQUIRE (read_value (test, program, 0, CL_SUCCESS) == NATIVE_VALUE);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (program));
  program = binary_program (test, native, spir);
  CHECK (clBuildProgram (program, 2, reverse, spir_options, NULL, NULL));
  REQUIRE (read_value (test, program, 0, CL_SUCCESS) == NATIVE_VALUE);
  REQUIRE (read_value (test, program, 1, CL_SUCCESS) == VALUE_B);
  CHECK (clReleaseProgram (program));
}

static void
reject_binary (const fixture *test, const unsigned char *input, size_t size)
{
  cl_int status = SENTINEL, err = SENTINEL;
  cl_program program = clCreateProgramWithBinary (
      test->context, 1, test->devices, &size, &input, &status, &err);
  REQUIRE (!program && err == CL_INVALID_BINARY && status == CL_INVALID_BINARY);
}

int
main (int argc, char **argv)
{
  REQUIRE (argc == 5);
  fixture test = new_fixture (CL_TRUE);
  binary a = read_bitcode (argv[1]);
  binary b = read_bitcode (argv[2]);
  binary mismatch = read_bitcode (argv[3]);
  binary bad = read_bitcode (argv[4]);
  test_subset_build (&test, a, b);
  test_joint_builds (&test, a, b);
  test_executable_rebuild ();
  test_signature_mismatch (&test, mismatch, b);
  test_partial_build_failure (&test, bad, b);
  test_subset_compile (&test, a, b);
  binary native = make_native (&test);
  test_mixed (&test, native, b);
  reject_binary (&test, native.bytes, native.size - 1);
  puts ("rejected a truncated native payload");
  free (native.bytes);
  free (a.bytes);
  free (b.bytes);
  free (bad.bytes);
  free (mismatch.bytes);
  release_fixture (&test);
  puts ("PASS stable CL program device slots and build state");
  return EXIT_SUCCESS;
}
