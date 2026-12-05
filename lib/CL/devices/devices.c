/* Definition of available OpenCL devices.

   Copyright (c) 2011 Universidad Rey Juan Carlos and
                 2012-2018 Pekka Jääskeläinen
                 2024 Pekka Jääskeläinen / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#define _GNU_SOURCE

#include <string.h>

#ifdef __linux__
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <ucontext.h>
#endif

#ifndef _WIN32
#  include <unistd.h>
#else
#  include "vccompat.hpp"
#endif

#include "devices.h"
#include "pocl_builtin_kernels.h"
#include "pocl_cache.h"
#include "pocl_debug.h"
#include "pocl_dynlib.h"
#include "pocl_export.h"
#include "pocl_runtime_config.h"
#include "pocl_tracing.h"
#include "pocl_util.h"
#include "pocl_version.h"

#include "utlist.h"
#include "utlist_addon.h"

#ifdef ENABLE_RDMA
#include "pocl_rdma.h"
#endif

#ifdef ENABLE_LLVM
#include "pocl_llvm.h"
#endif

#ifdef BUILD_BASIC
#include "basic/basic.h"
#endif
#ifdef BUILD_PTHREAD
#include "pthread/pocl-pthread.h"
#endif
#ifdef BUILD_TBB
#include "tbb/tbb.h"
#endif

#ifdef TCE_AVAILABLE
#include "tce/ttasim/ttasim.h"
#endif

#ifdef BUILD_HSA
#include "hsa/pocl-hsa.h"
#endif

#ifdef BUILD_CUDA
#include "cuda/pocl-cuda.h"
#endif

#if defined(BUILD_ALMAIF)
#include "almaif/almaif.h"
#endif

#ifdef BUILD_PROXY
#include "proxy/pocl_proxy.hpp"
#endif

#ifdef BUILD_VULKAN
#include "vulkan/pocl-vulkan.h"
#endif

#ifdef BUILD_LEVEL0
#include "level0/pocl-level0.h"
#endif

#define MAX_ENV_NAME_LEN 1024

#ifdef BUILD_REMOTE_CLIENT
#include "remote/remote.h"
#endif

#define MAX_DEV_NAME_LEN 64

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* the enabled devices */
/*
  IMPORTANT: utlist_addon.h macros are used to atomically access
  pocl_devices' next pointers. pocl_devices should only be accessed
  through these macros. LL_DELETE shouldn't be used as a devices' address
  must remain valid. LL_PREPEND shouldn't be used as well as it modifies the
  head.
*/
/* Head for the pocl_devices linked list*/
struct _cl_device_id *pocl_devices = NULL;
uint64_t pocl_num_devices = 0;

#ifdef ENABLE_LOADABLE_DRIVERS
#define INIT_DEV(ARG) NULL
#else
#define INIT_DEV(ARG) pocl_##ARG##_init_device_ops
#endif

static cl_bool
device_has_extension (cl_device_id device, const char *name)
{
  if (device->available == NULL || !*device->available)
    return CL_FALSE;
  for (cl_uint i = 0; i < device->num_extensions_with_version; ++i)
    if (strcmp (device->extensions_with_version[i].name, name) == 0)
      return CL_TRUE;
  return CL_FALSE;
}

cl_bool
pocl_platform_has_device_extension (cl_platform_id platform, const char *name)
{
  if (pocl_init_devices (platform) != CL_SUCCESS)
    return CL_FALSE;
  cl_device_id device;
  LL_FOREACH_ATOMIC (pocl_devices, device)
    if (device_has_extension (device, name))
      return CL_TRUE;
  return CL_FALSE;
}

cl_bool
pocl_platform_all_devices_have_extension (cl_platform_id platform, const char *name)
{
  if (pocl_init_devices (platform) != CL_SUCCESS)
    return CL_FALSE;
  cl_bool found_device = CL_FALSE;
  cl_device_id device;
  LL_FOREACH_ATOMIC (pocl_devices, device)
    {
      if (!device_has_extension (device, name))
        return CL_FALSE;
      found_device = CL_TRUE;
    }
  return found_device;
}

const char *
pocl_get_device_name (unsigned index)
{

  if (index < POCL_ATOMIC_LOAD (pocl_num_devices))
    {
      cl_device_id device;
      unsigned i = 0;
      LL_FOREACH_ATOMIC (pocl_devices, device)
      {
        if (i == index)
          return device->long_name;
        i++;
        }
    }
  return NULL;
}

/* Init function prototype */
typedef void (*init_device_ops)(struct pocl_device_ops*);

/* All init function for device operations available to pocl */
static init_device_ops pocl_devices_init_ops[] = {
#ifdef BUILD_BASIC
  INIT_DEV (basic),
#endif
#ifdef BUILD_PTHREAD
  INIT_DEV (pthread),
#endif
#ifdef TCE_AVAILABLE
  INIT_DEV (ttasim),
#endif
#ifdef BUILD_TBB
  INIT_DEV (tbb),
#endif
#ifdef BUILD_HSA
  INIT_DEV (hsa),
#endif
#ifdef BUILD_CUDA
  INIT_DEV (cuda),
#endif
#ifdef BUILD_ALMAIF
  INIT_DEV (almaif),
#endif
#ifdef BUILD_PROXY
  INIT_DEV (proxy),
#endif
#ifdef BUILD_VULKAN
  INIT_DEV (vulkan),
#endif
#ifdef BUILD_LEVEL0
  INIT_DEV (level0),
#endif
#ifdef BUILD_REMOTE_CLIENT
  INIT_DEV (remote),
#endif
};

#define POCL_NUM_DEVICE_TYPES (sizeof(pocl_devices_init_ops) / sizeof((pocl_devices_init_ops)[0]))

char pocl_device_types[POCL_NUM_DEVICE_TYPES][33] = {
#ifdef BUILD_BASIC
  "basic",
#endif
#ifdef BUILD_PTHREAD
  "pthread",
#endif
#ifdef BUILD_TBB
  "tbb",
#endif
#ifdef TCE_AVAILABLE
  "ttasim",
#endif
#ifdef BUILD_HSA
  "hsa",
#endif
#ifdef BUILD_CUDA
  "cuda",
#endif
#ifdef BUILD_ALMAIF
  "almaif",
#endif
#ifdef BUILD_PROXY
  "proxy",
#endif
#ifdef BUILD_VULKAN
  "vulkan",
#endif
#ifdef BUILD_LEVEL0
  "level0",
#endif
#ifdef BUILD_REMOTE_CLIENT
  "remote",
#endif
};

static struct pocl_device_ops pocl_device_ops[POCL_NUM_DEVICE_TYPES];

extern pocl_lock_t pocl_context_handling_lock;

POCL_EXPORT int pocl_offline_compile = 0;

/* first setup */
static unsigned first_init_done = 0;
static unsigned init_in_progress = 0;
static uint64_t device_count[POCL_NUM_DEVICE_TYPES];
/* Indexes each device added to the platform by setting the device id. First
 * used and modified during init, to index devices present since launch. May
 * also used and modified when devices are dynamically added. */
static uint64_t dev_index;

/* after calling drivers uninit, we may have to re-init the devices. */
static unsigned devices_active = 0;

extern pocl_lock_t pocl_init_lock;

static cl_int
register_async_callback_exit_handler (void)
{
  if (atexit (pocl_async_callback_finish) == 0)
    return CL_SUCCESS;

  POCL_MSG_ERR ("Failed to register asynchronous callback exit handler\n");
  return CL_OUT_OF_RESOURCES;
}

#ifdef ENABLE_LOADABLE_DRIVERS

static void *pocl_device_handles[POCL_NUM_DEVICE_TYPES];

static void
get_pocl_device_lib_path (char *result, char *device_name, int absolute_path)
{
  const char *soname = NULL;
  if (absolute_path
      && (soname = pocl_dynlib_pathname ((void *)get_pocl_device_lib_path)))
    {
      strcpy (result, soname);
      char *last_slash = strrchr (result, POCL_PATH_SEPARATOR[0]);
      *(++last_slash) = '\0';
      if (strlen (result) > 0)
        {
#ifdef ENABLE_POCL_BUILDING
          if (pocl_get_bool_option ("POCL_BUILDING", 0))
            {
              strcat (result, "devices");
              strcat (result, POCL_PATH_SEPARATOR);
              if (strncmp(device_name, "ttasim", 6) == 0)
                {
                  strcat (result, "tce");
                }
              else
                {
                  strcat (result, device_name);
                }
            }
          else
#endif
            {
              strcat (result, POCL_INSTALL_FROM_LIB_TO_PRIVATE_LIBDIR);
            }
          strcat (result, POCL_PATH_SEPARATOR);
#ifdef _WIN32
          strcat (result, "pocl-devices-");
#else
          strcat (result, "libpocl-devices-");
#endif
          strcat (result, device_name);
#if defined(_WIN32)
          strcat (result, ".dll");
#elif defined(__APPLE__)
          strcat (result, ".dylib");
#else
          strcat (result, ".so");
#endif
        }
    }
  else
    {
      strcat (result, POCL_INSTALL_FROM_LIB_TO_PRIVATE_LIBDIR);
      strcat (result, POCL_PATH_SEPARATOR);
#ifdef _WIN32
      strcat (result, "pocl-devices-");
#else
      strcat (result, "libpocl-devices-");
#endif
      strcat (result, device_name);
#if defined(_WIN32)
      strcat (result, ".dll");
#elif defined(__APPLE__)
      strcat (result, ".dylib");
#else
      strcat (result, ".so");
#endif
    }
}
#endif

/**
 * Get the number of specified devices from environment
 */
int pocl_device_get_env_count(const char *dev_type)
{
  const char *dev_env = getenv(POCL_DEVICES_ENV);
  char *ptr, *saveptr = NULL, *tofree, *token;
  unsigned int dev_count = 0;
  if (dev_env == NULL)
    {
      return -1;
    }
  ptr = tofree = strdup(dev_env);
  while ((token = strtok_r (ptr, " ", &saveptr)) != NULL)
    {
      if(strcmp(token, dev_type) == 0)
        dev_count++;
      ptr = NULL;
    }
  POCL_MEM_FREE(tofree);

  return dev_count;
}

unsigned int
pocl_get_devices (cl_device_type device_type, cl_device_id *devices,
                  unsigned int num_devices)
{
  unsigned int dev_added = 0;
  cl_device_id device;

  LL_FOREACH_ATOMIC (pocl_devices, device)
  {
    if (!pocl_offline_compile && (*device->available == CL_FALSE))
      continue;

    if (device_type == CL_DEVICE_TYPE_DEFAULT)
      {
        /* according to spec, DEFAULT query must not return
         * a custom device UNLESS it's the only device */
        if (device->type == CL_DEVICE_TYPE_CUSTOM && device->next)
          continue;

        devices[dev_added] = device;
        ++dev_added;
        break;
      }

    if (device->type & device_type)
      {
        if (dev_added < num_devices)
          {
            devices[dev_added] = device;
            ++dev_added;
          }
        else
          {
            break;
          }
      }
    }
  return dev_added;
}

unsigned int
pocl_get_device_type_count(cl_device_type device_type)
{
  unsigned int count = 0;
  cl_device_id device;

  if (device_type == CL_DEVICE_TYPE_DEFAULT)
    {
      return pocl_devices ? 1 : 0;
    }

  LL_FOREACH_ATOMIC (pocl_devices, device)
  {
    if (!pocl_offline_compile && (*device->available == CL_FALSE))
      continue;

    if (device->type & device_type)
      {
        ++count;
      }
    }

  return count;
}

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
cl_bool
pocl_probed_single_static_root (void)
{
  if (POCL_ATOMIC_LOAD (pocl_num_devices) != 1)
    return CL_FALSE;
  for (unsigned i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    if (pocl_device_ops[i].init_discovery != NULL)
      return CL_FALSE;
  return CL_TRUE;
}
#endif

#include "device-initialization.inc"

#ifdef BUILD_ICD
void
pocl_set_devices_dispatch_data (void *disp_data)
{
  cl_device_id device;

  LL_FOREACH_ATOMIC (pocl_devices, device) { device->disp_data = disp_data; }
}
#endif
