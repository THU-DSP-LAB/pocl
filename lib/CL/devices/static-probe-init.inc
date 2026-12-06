#include "static-probe-init.h"
#include "pocl_build_identity.h"

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
#ifdef ENABLE_LOADABLE_DRIVERS
#include <dlfcn.h>

typedef struct
{
  void *symbol;
  cl_int status;
} pocl_backend_entry;

static pocl_backend_entry
pocl_resolve_backend_entry (unsigned backend, const char *name)
{
  void *handle = pocl_device_handles[backend];
  if (handle == NULL)
    return (pocl_backend_entry){ NULL, CL_SUCCESS };

  void *candidate = dlsym (handle, name);
  if (candidate == NULL)
    return (pocl_backend_entry){ NULL, CL_SUCCESS };

  Dl_info extension, registered;
  if (!dladdr (candidate, &extension)
      || !dladdr ((const void *)pocl_device_ops[backend].init, &registered)
      || extension.dli_fbase != registered.dli_fbase)
    {
      POCL_MSG_ERR ("Backend entry %s belongs to a different image\n", name);
      return (pocl_backend_entry){ NULL, CL_INVALID_DEVICE };
    }
  return (pocl_backend_entry){ candidate, CL_SUCCESS };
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
  const pocl_backend_entry entry
      = pocl_resolve_backend_entry (request.backend, "pocl_init_static_probe_v1");
  if (entry.status != CL_SUCCESS)
    return (pocl_static_probe_init_result){ entry.status,
                                           POCL_STATIC_PROBE_BACKEND_RELEASED };
  const pocl_static_probe_init_v1_cb call = (pocl_static_probe_init_v1_cb)entry.symbol;
  if (call != NULL)
    return pocl_validate_static_probe_result (
        call (request.index, device, request.parameters));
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

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA) \
    && defined(ENABLE_LOADABLE_DRIVERS)
static unsigned
pocl_cuda_backend_index (const struct _cl_device_id *device)
{
  for (unsigned i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    if (device->ops == &pocl_device_ops[i] && strcmp (pocl_device_types[i], "cuda") == 0)
      return i;
  return POCL_NUM_DEVICE_TYPES;
}
#endif

cl_bool
pocl_matches_legacy_binary_identity (const struct _cl_device_id *device,
                                    uint64_t identity)
{
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
#ifdef ENABLE_LOADABLE_DRIVERS
  const unsigned backend = pocl_cuda_backend_index (device);
  if (backend == POCL_NUM_DEVICE_TYPES)
    return CL_FALSE;
  const pocl_backend_entry v2 = pocl_resolve_backend_entry (
      backend, "pocl_cuda_legacy_binary_matches_v2");
  if (v2.status != CL_SUCCESS)
    return CL_FALSE;
  if (v2.symbol != NULL)
    return ((pocl_cuda_legacy_binary_matches_v2_cb)v2.symbol) (device, identity);
  const pocl_backend_entry v1 = pocl_resolve_backend_entry (
      backend, "pocl_cuda_legacy_binary_identity_v1");
  if (v1.status == CL_SUCCESS && v1.symbol != NULL)
    {
      const pocl_legacy_binary_identity old
          = ((pocl_cuda_legacy_binary_identity_v1_cb)v1.symbol) (device);
      return old.available && identity == old.identity;
    }
#else
  if (device->ops->init == pocl_cuda_init)
    return pocl_cuda_legacy_binary_matches_v2 (device, identity);
#endif
#else
  (void)device;
  (void)identity;
#endif
  return CL_FALSE;
}
