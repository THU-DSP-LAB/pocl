#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
  printf ("size %zu: result %d, binary status %d\n", size, err, status);
  return !program && err == CL_INVALID_BINARY && status == CL_INVALID_BINARY;
}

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

  enum { LONGEST_TRUNCATION = 84 };
  static const unsigned char inputs[][LONGEST_TRUNCATION] = {
    "poclbin",
    { 'B', 'C', 0xc0, 0xde },
    { 0xde, 0xc0, 0x17, 0x0b },
    "random test bytes"
  };
  static const size_t sizes[] = { 1, 3, 4, 7, 8, 15 };
  for (size_t i = 0; i < sizeof (inputs) / sizeof (*inputs); ++i)
    for (size_t j = 0; j < sizeof (sizes) / sizeof (*sizes); ++j)
      if (!reject (context, device, sizes[j], inputs[i]))
        return EXIT_FAILURE;

  for (size_t size = 16; size < LONGEST_TRUNCATION; ++size)
    if (!reject (context, device, size, inputs[0]))
      return EXIT_FAILURE;

  size_t size = 1;
  err = CL_SUCCESS;
  cl_program program = clCreateProgramWithBinary (
      context, 1, &device, &size, NULL, NULL, &err);
  if (program || err != CL_INVALID_VALUE)
    return EXIT_FAILURE;

  puts ("PASS truncated and unknown program binary inputs");
  return clReleaseContext (context) == CL_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
