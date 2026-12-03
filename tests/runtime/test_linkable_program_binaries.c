#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include "pocl_test_container.h"
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition)                                                    \
  do                                                                          \
    {                                                                         \
      if (!(condition))                                                       \
        {                                                                     \
          fprintf (stderr, "line %d: %s\n", __LINE__, #condition);            \
          exit (EXIT_FAILURE);                                                \
        }                                                                     \
    }                                                                         \
  while (0)

typedef struct
{
  cl_context context;
  cl_device_id device;
} fixture;

typedef struct
{
  unsigned char *bytes;
  size_t size;
} container;

static void
expect_missing_payload (fixture test, container binary)
{
  /* A structurally valid header-only container retains its binary type.
     A cached program.bc from the original build cannot satisfy it. */
  memset (binary.bytes + POCL_TEST_ROOT_COUNT, 0, sizeof (uint32_t));
  REQUIRE (!container_uint (binary.bytes + POCL_TEST_KERNEL_COUNT, 4));
  size_t size = POCL_TEST_HEADER_SIZE;
  const unsigned char *input = binary.bytes;
  cl_int status, err;
  cl_program program = clCreateProgramWithBinary (
      test.context, 1, &test.device, &size, &input, &status, &err);
  REQUIRE (!program && err == CL_INVALID_BINARY
           && status == CL_INVALID_BINARY);
}

static void
corrupt_link_payload (container binary)
{
  const size_t record = POCL_TEST_HEADER_SIZE + sizeof (uint64_t);
  static const char path[] = "/program.bc";
  const size_t path_size = sizeof (path) - 1;
  const size_t file_size_offset = record + sizeof (uint32_t) + path_size;
  const size_t content = file_size_offset + sizeof (uint32_t);
  REQUIRE (binary.size > content);
  REQUIRE (container_uint (binary.bytes + POCL_TEST_ROOT_COUNT, 4) == 1);
  REQUIRE (container_uint (binary.bytes + record, 4) == path_size);
  REQUIRE (
      !memcmp (binary.bytes + record + sizeof (uint32_t), path, path_size));
  REQUIRE (container_uint (binary.bytes + file_size_offset, 4)
           == binary.size - content);
  memset (binary.bytes + content, 0, binary.size - content);
}

static cl_program
load_container (fixture test, container binary,
                cl_program_binary_type expected)
{
  const unsigned char *input = binary.bytes;
  cl_int status, err;
  cl_program program = clCreateProgramWithBinary (
      test.context, 1, &test.device, &binary.size, &input, &status, &err);
  REQUIRE (program && status == CL_SUCCESS && err == CL_SUCCESS);
  cl_program_binary_type type;
  REQUIRE (clGetProgramBuildInfo (program, test.device, CL_PROGRAM_BINARY_TYPE,
                                  sizeof (type), &type, NULL)
           == CL_SUCCESS);
  REQUIRE (type == expected);
  return program;
}

static void
expect_link_result (fixture test, cl_program input, cl_int expected)
{
  cl_int err;
  cl_program linked = clLinkProgram (test.context, 1, &test.device, NULL, 1,
                                     &input, NULL, NULL, &err);
  REQUIRE (linked && err == expected);
  if (expected == CL_LINK_PROGRAM_FAILURE)
    {
      char log[512];
      REQUIRE (clGetProgramBuildInfo (linked, test.device,
                                      CL_PROGRAM_BUILD_LOG, sizeof (log), log,
                                      NULL)
               == CL_SUCCESS);
      REQUIRE (strstr (log, "could not load LLVM IR from program.bc"));
      puts (log);
    }
  REQUIRE (clReleaseProgram (linked) == CL_SUCCESS);
  /* Releasing the input after a failed link also exercises lock cleanup. */
  REQUIRE (clReleaseProgram (input) == CL_SUCCESS);
}

static void
test_binary (fixture test, cl_program producer, cl_program_binary_type type)
{
  container binary = { NULL, 0 };
  binary.bytes = serialize_program (producer, &binary.size);
  REQUIRE (binary.bytes);
  expect_link_result (test, load_container (test, binary, type), CL_SUCCESS);
  corrupt_link_payload (binary);
  expect_link_result (test, load_container (test, binary, type),
                      CL_LINK_PROGRAM_FAILURE);
  expect_missing_payload (test, binary);
  printf ("PASS missing and corrupt link payload for binary type %u\n", type);
  free (binary.bytes);
}

int
main (void)
{
  cl_platform_id platform;
  fixture test;
  cl_int err;
  REQUIRE (clGetPlatformIDs (1, &platform, NULL) == CL_SUCCESS);
  REQUIRE (clGetDeviceIDs (platform, CL_DEVICE_TYPE_ALL, 1, &test.device, NULL)
           == CL_SUCCESS);
  test.context = clCreateContext (NULL, 1, &test.device, NULL, NULL, &err);
  REQUIRE (test.context && err == CL_SUCCESS);
  const char *source = "kernel void store(global int *out) { out[0] = 42; }";
  cl_program object
      = clCreateProgramWithSource (test.context, 1, &source, NULL, &err);
  REQUIRE (object && err == CL_SUCCESS);
  REQUIRE (clCompileProgram (object, 1, &test.device, NULL, 0, NULL, NULL,
                             NULL, NULL)
           == CL_SUCCESS);
  cl_program library
      = clLinkProgram (test.context, 1, &test.device, "-create-library", 1,
                       &object, NULL, NULL, &err);
  REQUIRE (library && err == CL_SUCCESS);
  test_binary (test, object, CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT);
  test_binary (test, library, CL_PROGRAM_BINARY_TYPE_LIBRARY);
  REQUIRE (clReleaseProgram (library) == CL_SUCCESS);
  REQUIRE (clReleaseProgram (object) == CL_SUCCESS);
  REQUIRE (clReleaseContext (test.context) == CL_SUCCESS);
  return EXIT_SUCCESS;
}
