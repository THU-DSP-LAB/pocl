#include "static-probe-init.h"

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
#ifdef ENABLE_LOADABLE_DRIVERS
#include <dlfcn.h>

typedef struct
{
  pocl_static_probe_init_v1_cb call;
  cl_int status;
} pocl_static_probe_callback;

static pocl_static_probe_callback
pocl_resolve_static_probe_init (unsigned backend)
{
  void *handle = pocl_device_handles[backend];
  if (handle == NULL)
    return (pocl_static_probe_callback){ NULL, CL_SUCCESS };

  void *candidate = dlsym (handle, "pocl_init_static_probe_v1");
  if (candidate == NULL)
    return (pocl_static_probe_callback){ NULL, CL_SUCCESS };

  Dl_info extension, registered;
  if (!dladdr (candidate, &extension)
      || !dladdr ((const void *)pocl_device_ops[backend].init, &registered)
      || extension.dli_fbase != registered.dli_fbase)
    {
      POCL_MSG_ERR ("Static device initializer belongs to a different backend image\n");
      return (pocl_static_probe_callback){ NULL, CL_INVALID_DEVICE };
    }
  return (pocl_static_probe_callback){ (pocl_static_probe_init_v1_cb)candidate,
                                       CL_SUCCESS };
}
#endif

static pocl_static_probe_init_result
pocl_validate_static_probe_result (pocl_static_probe_init_result result)
{
  if (result.ownership == POCL_STATIC_PROBE_OWNERSHIP_UNREPORTED)
    return result;
  if (result.status != CL_SUCCESS
      && (result.ownership == POCL_STATIC_PROBE_BACKEND_RELEASED
          || result.ownership == POCL_STATIC_PROBE_BACKEND_HELD))
    return result;

  POCL_MSG_ERR ("Invalid static device initializer ownership result\n");
  const cl_int status = result.status != CL_SUCCESS ? result.status
                                                   : CL_INVALID_DEVICE;
  return (pocl_static_probe_init_result){ status, POCL_STATIC_PROBE_BACKEND_HELD };
}
#endif

typedef struct
{
  unsigned backend;
  unsigned index;
  const char *parameters;
} pocl_static_probe_invocation;

static pocl_static_probe_init_result
pocl_run_static_probe_init (cl_device_id device, pocl_static_probe_invocation request)
{
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
#ifdef ENABLE_LOADABLE_DRIVERS
  const pocl_static_probe_callback entry
      = pocl_resolve_static_probe_init (request.backend);
  if (entry.status != CL_SUCCESS)
    return (pocl_static_probe_init_result){ entry.status,
                                           POCL_STATIC_PROBE_BACKEND_RELEASED };
  if (entry.call != NULL)
    return pocl_validate_static_probe_result (
        entry.call (request.index, device, request.parameters));
#else
  if (device->ops->init == pocl_cuda_init)
    return pocl_validate_static_probe_result (
        pocl_init_static_probe_v1 (request.index, device, request.parameters));
#endif
#endif
  return (pocl_static_probe_init_result){
    device->ops->init (request.index, device, request.parameters),
    POCL_STATIC_PROBE_OWNERSHIP_UNREPORTED
  };
}
