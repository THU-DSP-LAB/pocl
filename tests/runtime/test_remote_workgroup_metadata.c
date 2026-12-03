/* SPDX-License-Identifier: MIT */

#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(call)                                                            \
  do                                                                           \
    {                                                                          \
      cl_int status = (call);                                                  \
      if (status != CL_SUCCESS)                                                \
        {                                                                      \
          fprintf (stderr, "%s returned %d at line %d\n", #call, status,       \
                   __LINE__);                                                  \
          exit (EXIT_FAILURE);                                                 \
        }                                                                      \
    }                                                                          \
  while (0)

enum { DEVICES = 2, MAX_WORK_GROUP = 4 };

typedef struct
{
  cl_uint count;
  const cl_device_id *devices;
} build_devices;

typedef struct
{
  cl_device_id device;
  cl_uint local_elements;
  size_t group_size;
} test_device;

static const char *source
    = "__attribute__((reqd_work_group_size(WG, 1, 1))) "
      "__kernel void slot(__global uint *output) {"
      "  __local uint scratch[ELEMENTS];"
      "  uint lid = get_local_id(0);"
      "  for (uint i = lid; i < ELEMENTS; i += WG) scratch[i] = i;"
      "  barrier(CLK_LOCAL_MEM_FENCE);"
      "  output[lid] = scratch[get_global_id(0) % ELEMENTS] + ELEMENTS;"
      "}";

static void
verify_metadata (cl_kernel kernel, const test_device *expected)
{
  cl_ulong local;
  size_t group[3];
  CHECK (clGetKernelWorkGroupInfo (kernel, expected->device,
                                  CL_KERNEL_LOCAL_MEM_SIZE, sizeof (local),
                                  &local, NULL));
  CHECK (clGetKernelWorkGroupInfo (kernel, expected->device,
                                  CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
                                  sizeof (group), group, NULL));
  printf ("local=%llu group=%zu,%zu,%zu\n", (unsigned long long)local,
          group[0], group[1], group[2]);
  if (local != expected->local_elements * sizeof (cl_uint)
      || group[0] != expected->group_size || group[1] != 1 || group[2] != 1)
    exit (EXIT_FAILURE);
}

static void
verify_launch (cl_context context, cl_kernel kernel, const test_device *test)
{
  cl_int err;
  const size_t group = test->group_size;
  cl_uint data[MAX_WORK_GROUP] = { 0 };
  cl_command_queue queue
      = clCreateCommandQueue (context, test->device, 0, &err);
  CHECK (err);
  cl_mem output = clCreateBuffer (context, CL_MEM_WRITE_ONLY,
                                  sizeof (cl_uint) * group, NULL, &err);
  CHECK (err);
  CHECK (clSetKernelArg (kernel, 0, sizeof (output), &output));
  CHECK (clEnqueueNDRangeKernel (queue, kernel, 1, NULL, &group, &group, 0, NULL,
                                 NULL));
  CHECK (clEnqueueReadBuffer (queue, output, CL_TRUE, 0, sizeof (cl_uint) * group,
                              data, 0, NULL, NULL));
  for (size_t i = 0; i < group; ++i)
    if (data[i] != i + test->local_elements)
      exit (EXIT_FAILURE);
  CHECK (clReleaseMemObject (output));
  CHECK (clReleaseCommandQueue (queue));
}

static void
build (cl_program program, build_devices target, const test_device *options)
{
  char flags[80];
  snprintf (flags, sizeof (flags), "-DELEMENTS=%u -DWG=%zu",
            options->local_elements, options->group_size);
  cl_int err = clBuildProgram (program, target.count, target.devices, flags, NULL, NULL);
  if (err != CL_SUCCESS)
    for (cl_uint i = 0; i < target.count; ++i)
      {
        char log[4096] = { 0 };
        clGetProgramBuildInfo (program, target.devices[i], CL_PROGRAM_BUILD_LOG,
                               sizeof (log), log, NULL);
        fprintf (stderr, "%s\n", log);
      }
  CHECK (err);
}

static void
test_build (cl_context context, const cl_device_id *devices, int incremental)
{
  enum { SMALL_LOCAL = 11, LARGE_LOCAL = 29 };
  const size_t small_group = 2;
  const test_device a = { devices[0], SMALL_LOCAL, small_group };
  const test_device b = { devices[1], incremental ? LARGE_LOCAL : SMALL_LOCAL,
                          incremental ? MAX_WORK_GROUP : small_group };
  cl_int err;
  cl_program program = clCreateProgramWithSource (context, 1, &source, NULL, &err);
  CHECK (err);
  const cl_device_id reversed[] = { devices[1], devices[0] };
  if (incremental)
    {
      build (program, (build_devices){ 1, reversed }, &b);
      cl_kernel first = clCreateKernel (program, "slot", &err);
      CHECK (err);
      verify_metadata (first, &b);
      CHECK (clReleaseKernel (first));
      build (program, (build_devices){ 1, devices }, &a);
    }
  else
    build (program, (build_devices){ DEVICES, reversed }, &a);
  cl_kernel kernel = clCreateKernel (program, "slot", &err);
  CHECK (err);
  verify_metadata (kernel, &a);
  verify_metadata (kernel, &b);
  verify_launch (context, kernel, &a);
  verify_launch (context, kernel, &b);
  CHECK (clReleaseKernel (kernel));
  CHECK (clReleaseProgram (program));
}

int main (void)
{
  cl_platform_id platform;
  cl_device_id devices[DEVICES];
  cl_uint count = 0;
  CHECK (clGetPlatformIDs (1, &platform, NULL));
  CHECK (clGetDeviceIDs (platform, CL_DEVICE_TYPE_ALL, DEVICES, devices, &count));
  if (count != DEVICES || devices[0] == devices[1])
    return EXIT_FAILURE;
  cl_int err;
  cl_context context = clCreateContext (NULL, DEVICES, devices, NULL, NULL, &err);
  CHECK (err);
  test_build (context, devices, 0);
  test_build (context, devices, 1);
  CHECK (clReleaseContext (context));
  puts ("Remote builds queried and executed on both device slots");
  return EXIT_SUCCESS;
}
