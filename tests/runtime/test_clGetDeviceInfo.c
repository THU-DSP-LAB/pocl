#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "poclu.h"

#define MAX_PLATFORMS 32
#define MAX_DEVICES   32

static int
check_fp16_query_consistency (cl_device_id device)
{
  char extensions[4096];
  cl_ulong half_config = ~(cl_ulong)0;
  cl_int err = clGetDeviceInfo (device, CL_DEVICE_EXTENSIONS,
                                sizeof (extensions), extensions, NULL);
  CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo(CL_DEVICE_EXTENSIONS)");
  err = clGetDeviceInfo (device, CL_DEVICE_HALF_FP_CONFIG,
                         sizeof (half_config), &half_config, NULL);
  CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo(CL_DEVICE_HALF_FP_CONFIG)");
  if (strstr (extensions, "cl_khr_fp16") == NULL)
    TEST_ASSERT (half_config == 0);
  return CL_SUCCESS;
}

#if CL_VERSION_3_0
static int
check_device_enqueue_query (cl_device_id device)
{
  const cl_device_device_enqueue_capabilities known_capabilities
      = CL_DEVICE_QUEUE_SUPPORTED | CL_DEVICE_QUEUE_REPLACEABLE_DEFAULT;
  cl_device_device_enqueue_capabilities capabilities
      = ~(cl_device_device_enqueue_capabilities)0;
  size_t size = 0;
  cl_int err = clGetDeviceInfo (device, CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES,
                               0, NULL, &size);
  CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo(CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES)");
  TEST_ASSERT (size == sizeof (capabilities));

  size = 0;
  err = clGetDeviceInfo (device, CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES,
                         sizeof (capabilities), &capabilities, &size);
  CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo(CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES)");
  TEST_ASSERT (size == sizeof (capabilities));
  TEST_ASSERT ((capabilities & ~known_capabilities) == 0);

  err = clGetDeviceInfo (device, CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES,
                         sizeof (capabilities) - 1, &capabilities, NULL);
  TEST_ASSERT (err == CL_INVALID_VALUE);
  return CL_SUCCESS;
}
#endif

int
main(void)
{
  cl_int err;
  cl_platform_id platforms[MAX_PLATFORMS];
  cl_uint nplatforms;
  cl_device_id devices[MAX_DEVICES];
  cl_uint ndevices;
  cl_uint i, j;

  err = clGetPlatformIDs(MAX_PLATFORMS, platforms, &nplatforms);	
  CHECK_OPENCL_ERROR_IN("clGetPlatformIDs");
  if (!nplatforms)
    return EXIT_FAILURE;

  for (i = 0; i < nplatforms; i++)
  {
    err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, MAX_DEVICES,
                         devices, &ndevices);
    CHECK_OPENCL_ERROR_IN("clGetDeviceIDs");

    for (j = 0; j < ndevices; j++)
    {
      cl_long global_memsize, max_mem_alloc_size, min_max_mem_alloc_size;

      TEST_ASSERT (check_fp16_query_consistency (devices[j]) == CL_SUCCESS);

      err = clGetDeviceInfo(devices[j], CL_DEVICE_GLOBAL_MEM_SIZE,
                            sizeof(global_memsize), &global_memsize, NULL);
      CHECK_OPENCL_ERROR_IN("clGetDeviceInfo");

      err = clGetDeviceInfo(devices[j], CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                            sizeof(max_mem_alloc_size), &max_mem_alloc_size,
                            NULL);
      CHECK_OPENCL_ERROR_IN("clGetDeviceInfo");

      TEST_ASSERT(global_memsize > 0);

#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX(a, b) (((a) > (b)) ? (a) : (b))

      min_max_mem_alloc_size = MAX (
          MIN (1024 * 1024 * 1024, global_memsize / 4), 32 * 1024 * 1024);

      TEST_ASSERT(max_mem_alloc_size >= min_max_mem_alloc_size);

#if CL_VERSION_3_0
      char device_version[1000];
      err = clGetDeviceInfo (devices[j], CL_DEVICE_VERSION, 1000,
                             device_version, NULL);
      CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo");
      if (strncmp (device_version, "OpenCL 3.0", 9) == 0)
        {
          TEST_ASSERT (check_device_enqueue_query (devices[j]) == CL_SUCCESS);

          /* OpenCL 3.0 queries */
          cl_device_atomic_capabilities atomic_memory_capability;
          err = clGetDeviceInfo (devices[j],
                                 CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES,
                                 sizeof (cl_device_atomic_capabilities),
                                 &atomic_memory_capability, NULL);
          CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo");

          cl_device_atomic_capabilities mask
              = (CL_DEVICE_ATOMIC_ORDER_RELAXED
                 | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP);
          /* atleast minimum mandated capability is reported */
          TEST_ASSERT ((mask & atomic_memory_capability) == mask);

          cl_device_atomic_capabilities atomic_fence_capability;
          err = clGetDeviceInfo (devices[j],
                                 CL_DEVICE_ATOMIC_FENCE_CAPABILITIES,
                                 sizeof (cl_device_atomic_capabilities),
                                 &atomic_fence_capability, NULL);
          CHECK_OPENCL_ERROR_IN ("clGetDeviceInfo");

          mask = (CL_DEVICE_ATOMIC_ORDER_RELAXED
                  | CL_DEVICE_ATOMIC_ORDER_ACQ_REL
                  | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP);
          /* atleast minimum mandated capability is reported */
          TEST_ASSERT ((mask & atomic_fence_capability) == mask);
        }
#endif

      CHECK_CL_ERROR (clUnloadPlatformCompiler (platforms[i]));
    }
  }


  printf ("OK\n");
  return EXIT_SUCCESS;
}
