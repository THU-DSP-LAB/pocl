#ifndef POCL_BUILD_IDENTITY_H
#define POCL_BUILD_IDENTITY_H

#include "pocl_cl.h"

/* Appended to the complete older device build identity. A consumer using
   this compiler profile can also execute packages for that same base. */
#define POCL_REGISTERED_SVM_ATOMICS_V1_SUFFIX "+requires=registered-svm-atomics-v1"

typedef struct
{
  cl_bool available;
  uint64_t identity;
} pocl_legacy_binary_identity;

static inline uint64_t
pocl_hash_build_identity (const char *identity)
{
  uint64_t result = UINT64_C (0xcbf29ce484222325);
  for (const char *position = identity; *position; ++position)
    {
      result *= UINT64_C (0x100000001b3);
      result ^= *position;
    }
  return result;
}

#ifdef __GNUC__
#pragma GCC visibility push(hidden)
#endif
cl_bool pocl_matches_legacy_binary_identity (
    const struct _cl_device_id *device, uint64_t identity);
#ifdef __GNUC__
#pragma GCC visibility pop
#endif

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__) && defined(BUILD_CUDA)
typedef pocl_legacy_binary_identity (*pocl_cuda_legacy_binary_identity_v1_cb) (
    const struct _cl_device_id *device);
typedef cl_bool (*pocl_cuda_legacy_binary_matches_v2_cb) (
    const struct _cl_device_id *device, uint64_t identity);

#ifdef ENABLE_LOADABLE_DRIVERS
POCL_EXPORT
#endif
cl_bool pocl_cuda_legacy_binary_matches_v2 (
    const struct _cl_device_id *device, uint64_t identity);

#ifdef ENABLE_LOADABLE_DRIVERS
POCL_EXPORT
#endif
pocl_legacy_binary_identity pocl_cuda_legacy_binary_identity_v1 (
    const struct _cl_device_id *device);
#endif

#endif
