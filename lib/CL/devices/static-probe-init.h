#ifndef POCL_STATIC_PROBE_INIT_H
#define POCL_STATIC_PROBE_INIT_H

#include "pocl_cl.h"

enum
{
  POCL_STATIC_PROBE_OWNERSHIP_UNREPORTED = 0,
  POCL_STATIC_PROBE_BACKEND_RELEASED = 1,
  POCL_STATIC_PROBE_BACKEND_HELD = 2,
};

typedef struct
{
  cl_int status;
  cl_uint ownership;
} pocl_static_probe_init_result;

typedef pocl_static_probe_init_result (*pocl_static_probe_init_v1_cb) (
    unsigned index, cl_device_id device, const char *parameters);

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
#ifdef ENABLE_LOADABLE_DRIVERS
POCL_EXPORT
#endif
pocl_static_probe_init_result pocl_init_static_probe_v1 (
    unsigned index, cl_device_id device, const char *parameters);
#endif

#endif
