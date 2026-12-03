/* SPDX-License-Identifier: MIT */

#define CL_TARGET_OPENCL_VERSION 300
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

#define CHECK(call)                                                           \
  do                                                                          \
    {                                                                         \
      cl_int status = (call);                                                 \
      if (status != CL_SUCCESS)                                               \
        {                                                                     \
          fprintf (stderr, "line %d: %s returned %d\n", __LINE__, #call,      \
                   status);                                                   \
          exit (EXIT_FAILURE);                                                \
        }                                                                     \
    }                                                                         \
  while (0)

enum
{
  LLVM = 0,
  REMOTE,
  DEVICES
};

typedef struct
{
  cl_context context;
  cl_device_id devices[DEVICES];
} fixture;

typedef struct
{
  void *data;
  size_t size;
} binary;

static binary
read_spirv (const char *path)
{
  FILE *file = fopen (path, "rb");
  REQUIRE (file != NULL && fseek (file, 0, SEEK_END) == 0);
  long size = ftell (file);
  REQUIRE (size > 0 && fseek (file, 0, SEEK_SET) == 0);
  binary il = { malloc ((size_t)size), (size_t)size };
  REQUIRE (il.data && fread (il.data, 1, il.size, file) == il.size);
  REQUIRE (fclose (file) == 0);
  return il;
}

static void
build_spirv (cl_program program, cl_uint count, const cl_device_id *devices)
{
  cl_int err = clBuildProgram (program, count, devices, "-cl-kernel-arg-info",
                               NULL, NULL);
  if (err != CL_SUCCESS)
    for (cl_uint i = 0; i < count; ++i)
      {
        char log[4096] = { 0 };
        clGetProgramBuildInfo (program, devices[i], CL_PROGRAM_BUILD_LOG,
                               sizeof (log), log, NULL);
        fprintf (stderr, "%s\n", log);
      }
  CHECK (err);
}

static void
verify_spirv_metadata (cl_program program, cl_bool known_type)
{
  cl_int err;
  cl_kernel kernel = clCreateKernel (program, "mixed", &err);
  CHECK (err);
  const cl_uint value_arg = 1;
  const cl_uint input_arg = 2;
  char type[32];
  err = clGetKernelArgInfo (kernel, value_arg, CL_KERNEL_ARG_TYPE_NAME,
                            sizeof (type), type, NULL);
  if (known_type)
    {
      CHECK (err);
      REQUIRE (strcmp (type, "int") == 0);
    }
  else
    REQUIRE (err == CL_KERNEL_ARG_INFO_NOT_AVAILABLE);

  cl_kernel_arg_type_qualifier qualifiers;
  CHECK (clGetKernelArgInfo (kernel, input_arg, CL_KERNEL_ARG_TYPE_QUALIFIER,
                             sizeof (qualifiers), &qualifiers, NULL));
  const cl_kernel_arg_type_qualifier expected
      = CL_KERNEL_ARG_TYPE_RESTRICT | CL_KERNEL_ARG_TYPE_VOLATILE;
  REQUIRE ((qualifiers & expected) == expected);
  CHECK (clReleaseKernel (kernel));
}

static void
test_spirv_builds (const fixture *test, const binary *il, cl_uint first)
{
  const cl_device_id order[]
      = { test->devices[first], test->devices[1 - first] };
  cl_int err;
  cl_program program
      = clCreateProgramWithIL (test->context, il->data, il->size, &err);
  CHECK (err);
  build_spirv (program, DEVICES, order);
  verify_spirv_metadata (program, CL_TRUE);
  CHECK (clReleaseProgram (program));
  printf ("joint %s first passed\n", first == LLVM ? "LLVM" : "Remote");

  program = clCreateProgramWithIL (test->context, il->data, il->size, &err);
  CHECK (err);
  build_spirv (program, 1, &order[0]);
  verify_spirv_metadata (program, first == LLVM);
  build_spirv (program, 1, &order[1]);
  verify_spirv_metadata (program, CL_TRUE);
  CHECK (clReleaseProgram (program));
  printf ("incremental %s first passed\n", first == LLVM ? "LLVM" : "Remote");
}

static void
verify_retained_source_argument (cl_program program)
{
  cl_int err;
  cl_kernel kernel = clCreateKernel (program, "mixed", &err);
  CHECK (err);
  char value[32];
  CHECK (clGetKernelArgInfo (kernel, 0, CL_KERNEL_ARG_TYPE_NAME,
                             sizeof (value), value, NULL));
  REQUIRE (strcmp (value, "int") == 0);
  CHECK (clGetKernelArgInfo (kernel, 0, CL_KERNEL_ARG_NAME, sizeof (value),
                             value, NULL));
  REQUIRE (strcmp (value, "value") == 0);
  CHECK (clReleaseKernel (kernel));
}

static void
test_mismatch (const fixture *test, cl_uint first)
{
  const char *source = "__kernel void mixed(ARG_TYPE value) {}";
  cl_int err;
  cl_program program
      = clCreateProgramWithSource (test->context, 1, &source, NULL, &err);
  CHECK (err);
  const cl_device_id a = test->devices[first];
  const cl_device_id b = test->devices[1 - first];
  CHECK (clBuildProgram (program, 1, &a, "-cl-kernel-arg-info -DARG_TYPE=int",
                         NULL, NULL));
  err = clBuildProgram (program, 1, &b, "-cl-kernel-arg-info -DARG_TYPE=uint",
                        NULL, NULL);
  REQUIRE (err == CL_BUILD_PROGRAM_FAILURE);
  char log[4096];
  CHECK (clGetProgramBuildInfo (program, b, CL_PROGRAM_BUILD_LOG, sizeof (log),
                                log, NULL));
  REQUIRE (strstr (log, "Kernel signature mismatch across devices: mixed"));
  cl_build_status retained;
  CHECK (clGetProgramBuildInfo (program, a, CL_PROGRAM_BUILD_STATUS,
                                sizeof (retained), &retained, NULL));
  REQUIRE (retained == CL_BUILD_SUCCESS);
  verify_retained_source_argument (program);
  CHECK (clReleaseProgram (program));
  printf ("known type mismatch %s first rejected\n",
          first == LLVM ? "LLVM" : "Remote");
}

int
main (int argc, char **argv)
{
  REQUIRE (argc == 2);
  binary il = read_spirv (argv[1]);
  fixture test;
  cl_platform_id platform;
  cl_uint count;
  CHECK (clGetPlatformIDs (1, &platform, NULL));
  CHECK (clGetDeviceIDs (platform, CL_DEVICE_TYPE_ALL, DEVICES, test.devices,
                         &count));
  REQUIRE (count == DEVICES);
  cl_int err;
  test.context
      = clCreateContext (NULL, DEVICES, test.devices, NULL, NULL, &err);
  CHECK (err);
  test_spirv_builds (&test, &il, LLVM);
  test_spirv_builds (&test, &il, REMOTE);
  test_mismatch (&test, LLVM);
  test_mismatch (&test, REMOTE);
  CHECK (clReleaseContext (test.context));
  free (il.data);
  return EXIT_SUCCESS;
}
