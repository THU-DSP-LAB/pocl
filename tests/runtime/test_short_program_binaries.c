#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef TEST_POCL_CONTAINER
#include "pocl_test_container.h"
#endif

static int
reject (cl_context context, cl_device_id device, size_t size,
        const unsigned char *bytes)
{
  unsigned char *exact = malloc (size);
  if (!exact)
    return 0;
  memcpy (exact, bytes, size);
  const unsigned char *input = exact;
  cl_int err = CL_SUCCESS, status = CL_SUCCESS;
  cl_program program = clCreateProgramWithBinary (
      context, 1, &device, &size, &input, &status, &err);
  free (exact);
  if (program)
    clReleaseProgram (program);
  if (!program && err == CL_INVALID_BINARY && status == CL_INVALID_BINARY)
    return 1;
  fprintf (stderr, "size %zu: result %d, binary status %d\n", size, err, status);
  return 0;
}

static int
test_short_inputs (cl_context context, cl_device_id device)
{
  enum { SHORT_SIZE_LIMIT = 16 };
  static const unsigned char inputs[][SHORT_SIZE_LIMIT] = {
    "poclbin",
    { 'B', 'C', 0xc0, 0xde },
    { 0xde, 0xc0, 0x17, 0x0b },
    "unknown binary"
  };
  for (size_t i = 0; i < sizeof (inputs) / sizeof (*inputs); ++i)
    for (size_t size = 1; size < SHORT_SIZE_LIMIT; ++size)
      if (!reject (context, device, size, inputs[i]))
        return 0;
  return 1;
}

#ifdef TEST_POCL_CONTAINER
static int
test_container_prefixes (cl_context context, cl_device_id device)
{
  const char *source = "kernel void store(global int *out) { out[0] = 42; }";
  cl_int err;
  cl_program original
      = clCreateProgramWithSource (context, 1, &source, NULL, &err);
  if (!original || err != CL_SUCCESS)
    return 0;
  size_t size = 0;
  unsigned char *bytes = NULL;
  if (clBuildProgram (original, 1, &device, NULL, NULL, NULL) == CL_SUCCESS)
    bytes = serialize_program (original, &size);
  clReleaseProgram (original);
  if (!bytes)
    return 0;

  const unsigned char *input = bytes;
  cl_int status;
  cl_program full = clCreateProgramWithBinary (
      context, 1, &device, &size, &input, &status, &err);
  if (full)
    clReleaseProgram (full);
  int pass = full && err == CL_SUCCESS && status == CL_SUCCESS
             && container_uint (bytes + POCL_TEST_ROOT_COUNT, 4) > 0
             && container_uint (bytes + POCL_TEST_KERNEL_COUNT, 4) == 1;
  /* Every byte boundary covers the header, all root files and the kernel
     record, including the final byte. The unchanged container is accepted. */
  for (size_t length = 1; pass && length < size; ++length)
    pass = reject (context, device, length, bytes);
  if (pass)
    printf ("Rejected all %zu proper prefixes of a valid PoCL container\n",
            size - 1);
  free (bytes);
  return pass;
}
#endif

int
main (void)
{
  cl_platform_id platform;
  cl_device_id device;
  if (clGetPlatformIDs (1, &platform, NULL) != CL_SUCCESS
      || clGetDeviceIDs (platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL)
             != CL_SUCCESS)
    return EXIT_FAILURE;
  cl_int err;
  cl_context context = clCreateContext (NULL, 1, &device, NULL, NULL, &err);
  if (!context || err != CL_SUCCESS)
    return EXIT_FAILURE;

  if (!test_short_inputs (context, device))
    return EXIT_FAILURE;
#ifdef TEST_POCL_CONTAINER
  if (!test_container_prefixes (context, device))
    return EXIT_FAILURE;
#endif

  size_t size = 1;
  cl_program program = clCreateProgramWithBinary (
      context, 1, &device, &size, NULL, NULL, &err);
  if (program || err != CL_INVALID_VALUE)
    return EXIT_FAILURE;

  puts ("PASS truncated and unknown program binary inputs");
  return clReleaseContext (context) == CL_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
