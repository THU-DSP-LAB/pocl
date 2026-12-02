/* OpenCL runtime library: compile_and_link_program()

   Copyright (c) 2011-2013 Universidad Rey Juan Carlos,
                 2011-2023 Pekka Jääskeläinen

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#include <assert.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stddef.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifndef _WIN32
#  include <unistd.h>
#else
#  include "vccompat.hpp"
#endif

#include "pocl_cl.h"
#ifdef ENABLE_LLVM
#include "pocl_llvm.h"
#endif
#include "pocl_util.h"
#include "pocl_file_util.h"
#include "pocl_cache.h"
#include "config.h"
#include "pocl_runtime_config.h"
#include "pocl_binary.h"
#include "pocl_shared.h"

#define REQUIRES_CR_SQRT_DIV_ERR                                              \
  "-cl-fp32-correctly-rounded-divide-sqrt build option "                      \
  "was specified, but CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT "                   \
  "is not set for device"

/* supported compiler parameters which should pass to the frontend directly
   by using -Xclang */
static const char cl_parameters[] =
  "-cl-single-precision-constant "
  "-cl-fp32-correctly-rounded-divide-sqrt "
  "-cl-opt-disable "
  "-cl-mad-enable "
  "-cl-unsafe-math-optimizations "
  "-cl-finite-math-only "
  "-cl-fast-relaxed-math "
  "-cl-std=CL1.2 "
  "-cl-std=CL1.1 "
  "-cl-std=CL2.0 "
  "-cl-std=CL2.1 "
  "-cl-std=CL2.2 "
  "-cl-std=CL3.0 "
  "-cl-std=CL3.1 "
  "-cl-std=CLC++ "
  "-cl-kernel-arg-info "
  "-cl-strict-aliasing "
  "-cl-denorms-are-zero "
  "-cl-no-signed-zeros "
  "-w "
  "-g "
  "-Werror ";

/*
static const char cl_library_link_options[] =
  "-create-library "
  "-enable-link-options ";
*/

static const char cl_program_link_options[] =
  "-cl-denorms-are-zero "
  "-cl-no-signed-zeros "
  "-cl-unsafe-math-optimizations "
  "-cl-finite-math-only "
  "-cl-fast-relaxed-math ";

/* TODO: In case of a PoCL-R, we should pass on unhandled
   target-specific/extension-specific options to the
   native driver's clBuildProgram() call. Might be difficult
   to filter the kept ones as the set of target devices can
   be diverse. */
static const char cl_parameters_not_yet_supported_by_clang[]
    = "-cl-uniform-work-group-size "
      "-cl-no-subgroup-ifp "
      "-cl-intel-no-prera-scheduling";

#define MEM_ASSERT(x, err_jmp) do{ if (x){errcode = CL_OUT_OF_HOST_MEMORY;goto err_jmp;}} while(0)

// append token, growing modded_options, if necessary, by max(strlen(token)+1, 256)
#define APPEND_TOKEN()                                                        \
  do                                                                          \
    {                                                                         \
      needed = strlen (token) + 1;                                            \
      assert (size > (i + needed));                                           \
      i += needed;                                                            \
      strcat (modded_options, token);                                         \
      strcat (modded_options, " ");                                           \
    }                                                                         \
  while (0)

#define APPEND_TO_OPTION_BUILD_LOG(...)                                       \
  do                                                                          \
    {                                                                         \
      POCL_MSG_ERR (__VA_ARGS__);                                             \
      size_t l = strlen (program->main_build_log);                            \
      if (l < 640)                                                            \
        snprintf (program->main_build_log + l, (640 - l), __VA_ARGS__);       \
    }                                                                         \
  while (0)

static void
append_to_build_log (cl_program program, unsigned device_i, const char *format,
                     ...)
{
  char temp[4096];
  va_list args;
  va_start (args, format);
  int written = vsnprintf (temp, 4096, format, args);
  va_end (args);
  size_t l = 0;
  if (written > 0)
    {
      if ((size_t)written >= sizeof (temp))
        written = sizeof (temp) - 1;
      if (program->build_log[device_i])
        l = strlen (program->build_log[device_i]);
      size_t newl = l + (size_t)written;
      char *newp = (char *)realloc (program->build_log[device_i], newl + 1);
      if (!newp)
        return;
      memcpy (newp + l, temp, (size_t)written);
      newp[newl] = 0;
      program->build_log[device_i] = newp;
    }
}

#define APPEND_TO_BUILD_LOG_GOTO(err, ...)                                    \
  do                                                                          \
    {                                                                         \
      append_to_build_log (program, device_i, __VA_ARGS__);                   \
      if (err == CL_COMPILE_PROGRAM_FAILURE)                                  \
        POCL_MSG_ERR2 ("CL_COMPILE_PROGRAM_FAILURE", __VA_ARGS__);            \
      if (err == CL_BUILD_PROGRAM_FAILURE)                                    \
        POCL_MSG_ERR2 ("CL_BUILD_PROGRAM_FAILURE", __VA_ARGS__);              \
      else                                                                    \
        POCL_MSG_ERR2 (#err, __VA_ARGS__);                                    \
      errcode = err;                                                          \
      goto ERROR;                                                             \
    }                                                                         \
  while (0)

/* options must be non-NULL.
 * modded_options[size] + link_options are preallocated outputs
 */
static cl_int
process_options (const char *options, char *modded_options, char *link_options,
                 cl_program program, int compiling, int linking,
                 int *create_library, unsigned *flush_denorms,
                 int *requires_correctly_rounded_sqrt_div, int *spir_build,
                 cl_version *cl_c_version, int *cxx_for_opencl, size_t size)
{
  cl_int error;
  char *token = NULL;
  char *saveptr = NULL;

  *create_library = 0;
  *flush_denorms = 0;
  *cl_c_version = 0;
  *cxx_for_opencl = 0;
  *requires_correctly_rounded_sqrt_div = 0;
  *spir_build = 0;
  int enable_link_options = 0;
  link_options[0] = 0;
  modded_options[0] = 0;
  int ret_error = (linking ? (compiling ? CL_INVALID_BUILD_OPTIONS
                                        : CL_INVALID_LINKER_OPTIONS)
                           : CL_INVALID_COMPILER_OPTIONS);

  assert (options);
  assert (modded_options);
  assert (compiling || linking);

  char replace_me = 0;

  size_t i = 1; /* terminating char */
  size_t needed = 0;
  char *temp_options = (char *) malloc (strlen (options) + 1);
  if (!temp_options)
    return CL_OUT_OF_HOST_MEMORY;
  strcpy (temp_options, options);

  if (pocl_escape_quoted_whitespace (temp_options, &replace_me) == -1)
  {
    error = CL_INVALID_BUILD_OPTIONS;
    goto ERROR;
  }

  token = strtok_r (temp_options, " ", &saveptr);
  while (token != NULL)
    {
      /* check if parameter is supported compiler parameter */
      if (strncmp (token, "-cl", 3) == 0 || strncmp (token, "-w", 2) == 0
          || strncmp (token, "-Werror", 7) == 0)
        {
          if (strstr (cl_program_link_options, token))
            {
              /* when linking, only a subset of -cl* options are valid,
               * and only with -enable-link-options */
              if (linking && (!compiling))
                {
                  if (!enable_link_options)
                    {
                      APPEND_TO_OPTION_BUILD_LOG (
                          "Not compiling but link options were not enabled, "
                          "therefore %s is an invalid option\n",
                          token);
                      error = ret_error;
                      goto ERROR;
                    }
                  strcat (link_options, token);
                }
              if (strstr (token, "-cl-denorms-are-zero"))
                {
                  *flush_denorms = 1;
                }
              if (strstr (token, "-cl-fp32-correctly-rounded-divide-sqrt"))
                {
                  *requires_correctly_rounded_sqrt_div = 1;
                }
            }

          if (strstr (cl_parameters, token))
            {
              /* the LLVM API call pushes the parameters directly to the
                 frontend without using -Xclang */

            // LLVM 11 has removed "-cl-denorms-are-zero" option
            // https://reviews.llvm.org/D69878
            if (strncmp(token, "-cl-denorms-are-zero", 20) == 0) {
                token = "-fdenormal-fp-math=positive-zero";
            }

            if (strcmp (token, "-cl-std=CLC++") == 0)
              {
                *cxx_for_opencl = 1;
                *cl_c_version = 0;
              }
            else if (strncmp (token, "-cl-std=CL", 10) == 0)
            {
                unsigned major = token[10] - '0';
                unsigned minor = token[12] - '0';
                *cl_c_version = CL_MAKE_VERSION (major, minor, 0);
                *cxx_for_opencl = 0;
            }
            }
          else if (strstr (cl_parameters_not_yet_supported_by_clang, token))
            {
              if (strcmp (token, "-cl-uniform-work-group-size") == 0)
                program->requires_uniform_work_group_size = CL_TRUE;
              APPEND_TO_OPTION_BUILD_LOG (
                  "This build option is not yet supported by clang: %s\n",
                  token);
              token = strtok_r (NULL, " ", &saveptr);
              continue;
            }
          else
            {
              APPEND_TO_OPTION_BUILD_LOG ("Invalid build option: %s\n", token);
              error = ret_error;
              goto ERROR;
            }
        }
      else if (strncmp (token, "-g", 2) == 0)
        {
          APPEND_TOKEN ();
        }
      else if (strncmp (token, "-D", 2) == 0 || strncmp (token, "-I", 2) == 0)
        {
          APPEND_TOKEN();
          /* if there is a space in between, then next token is part
             of the option */
          if (strlen (token) == 2)
            token = strtok_r (NULL, " ", &saveptr);
          else
            {
              token = strtok_r (NULL, " ", &saveptr);
              continue;
            }
        }
      else if (strncmp (token, "-x", 2) == 0 && strlen (token) == 2)
        {
          /* only "-x spir" is valid for the "-x" option */
          token = strtok_r (NULL, " ", &saveptr);
          if (!token || strcmp (token, "spir") != 0)
            {
              APPEND_TO_OPTION_BUILD_LOG (
                  "Invalid parameter to -x build option\n");
              error = ret_error;
              goto ERROR;
            }
          /* "-x spir" is not valid if we are building from source */
          else if (program->source)
            {
              APPEND_TO_OPTION_BUILD_LOG (
                  "\"-x spir\" is not valid when building from source\n");
              error = ret_error;
              goto ERROR;
            }
          else
            *spir_build = 1;
          token = strtok_r (NULL, " ", &saveptr);
          continue;
        }
      else if (strcmp (token, "-spir-std=1.2") == 0)
        {
          /* "-spir-std=" flags are not valid when building from source */
          if (program->source)
            {
              APPEND_TO_OPTION_BUILD_LOG ("\"-spir-std=\" flag is not valid "
                                          "when building from source\n");
              error = ret_error;
              goto ERROR;
            }
          else
            *spir_build = 1;
          token = strtok_r (NULL, " ", &saveptr);
          continue;
        }
      else if (strncmp (token, "-create-library", 15) == 0)
        {
          if (!linking)
            {
              APPEND_TO_OPTION_BUILD_LOG (
                  "\"-create-library\" flag is only valid when linking\n");
              error = ret_error;
              goto ERROR;
            }
          *create_library = 1;
          token = strtok_r (NULL, " ", &saveptr);
          continue;
        }
      else if (strncmp (token, "-enable-link-options", 20) == 0)
        {
          if (!linking)
            {
              APPEND_TO_OPTION_BUILD_LOG ("\"-enable-link-options\" flag is "
                                          "only valid when linking\n");
              error = ret_error;
              goto ERROR;
            }
          if (!(*create_library))
            {
              APPEND_TO_OPTION_BUILD_LOG ("\"-enable-link-options\" flag is "
                                          "only valid when -create-library "
                                          "option was given\n");
              error = ret_error;
              goto ERROR;
            }
          enable_link_options = 1;
          token = strtok_r (NULL, " ", &saveptr);
          continue;
        }
      else
        {
          APPEND_TO_OPTION_BUILD_LOG ("Invalid build option: %s\n", token);
          error = ret_error;
          goto ERROR;
        }
      APPEND_TOKEN ();
      token = strtok_r (NULL, " ", &saveptr);
    }

  error = CL_SUCCESS;

  /* remove trailing whitespace */
  i = strlen (modded_options);
  if ((i > 0) && (modded_options[i - 1] == ' '))
    modded_options[i - 1] = 0;

  /* put back replaced whitespaces if needed */
  if (replace_me != 0)
  {
    for (size_t x = 0; x < i; x++)
    {
      if (modded_options[x] == replace_me) modded_options[x] = ' ';
    }
  }

ERROR:
  POCL_MEM_FREE (temp_options);
  return error;
}

/* Unique hash for a device + program build + kernel name combination.
   NOTE: this does NOT take into account the local WG sizes or other
   specialization properties. */
static void
pocl_calculate_kernel_hash (cl_program program, unsigned kernel_i,
                            unsigned device_i)
{
  SHA1_CTX hash_ctx;
  pocl_SHA1_Init (&hash_ctx);

  char *n = program->kernel_meta[kernel_i].name;
  assert (n != NULL && program->build_hash[device_i] != NULL);
  pocl_SHA1_Update (&hash_ctx, (uint8_t *)program->build_hash[device_i],
                    sizeof (SHA1_digest_t));
  pocl_SHA1_Update (&hash_ctx, (uint8_t *)n, strlen (n));

  uint8_t digest[SHA1_DIGEST_SIZE];
  pocl_SHA1_Final (&hash_ctx, digest);

  memcpy (program->kernel_meta[kernel_i].build_hash[device_i], digest,
          sizeof (pocl_kernel_hash_t));
}

static void
free_meta (cl_program program)
{
  size_t i;

  if (program->kernel_meta)
    {
      for (i = 0; i < program->num_kernels; i++)
        {
          pocl_kernel_metadata_t *meta = &program->kernel_meta[i];
          if (meta->builtin_kernel_id)
            continue;
          pocl_free_kernel_metadata (program, i);
        }
      POCL_MEM_FREE (program->kernel_meta);
    }
}

static void
clear_kernel_metadata (cl_program program)
{
  free_meta (program);
  program->num_kernels = 0;
}

static void
reset_device_build (cl_program program, cl_uint i)
{
  cl_device_id device = program->devices[i];
  pocl_program_device_state *state = &program->device_state[i];
  if (device->ops->free_program
      && (state->status != CL_BUILD_NONE || program->data[i]
          || program->llvm_irs[i]))
    device->ops->free_program (device, program, i);
  POCL_MEM_FREE (program->build_log[i]);
  POCL_MEM_FREE (state->options);
  POCL_MEM_FREE (state->effective_options);
  state->status = CL_BUILD_IN_PROGRESS;
  state->output_type = CL_PROGRAM_BINARY_TYPE_NONE;

  if (!state->input_is_pocl)
    {
      pocl_cache_cleanup_program_device (program, i);
      memset (program->build_hash[i], 0, sizeof (SHA1_digest_t));
      POCL_MEM_FREE (program->binaries[i]);
      program->binary_sizes[i] = 0;
      POCL_MEM_FREE (program->pocl_binaries[i]);
      program->pocl_binary_sizes[i] = 0;
      program->global_var_total_size[i] = 0;
    }
}

static int
setup_kernel_metadata (cl_program program)
{
  size_t i, j;
  cl_uint device_i;
  assert (program->kernel_meta == NULL);
  assert (program->num_kernels == 0);
  int setup_successful = 0;

  /* Get the kernel metadata, either from pocl binaries or device drivers */
  for (device_i = 0; device_i < program->num_devices; device_i++)
    {
      if (!pocl_program_device_executable (program, device_i))
        continue;
      cl_device_id device = program->devices[device_i];
      if (program->pocl_binaries[device_i])
        {
          program->num_kernels
              = pocl_binary_get_kernel_count (program, device_i);
          if (program->num_kernels)
            {
              program->kernel_meta = (pocl_kernel_metadata_t *)calloc (
                  program->num_kernels, sizeof (pocl_kernel_metadata_t));
              if (!program->kernel_meta)
                return CL_OUT_OF_HOST_MEMORY;
              cl_int err = pocl_binary_get_kernels_metadata (program, device_i);
              if (err != CL_SUCCESS)
                return err;
            }
          setup_successful = 1;
          break;
        }
      else
        {
          if (device->ops->setup_metadata
              && device->ops->setup_metadata (device, program, device_i))
            {
              setup_successful = 1;
              break;
            }
        }
    }

  POCL_RETURN_ERROR_ON (
      (setup_successful == 0), CL_INVALID_BINARY,
      "Could not find kernel metadata in the built program\n");

  const char *options = program->device_state[device_i].effective_options;
  program->metadata_arg_info_visible
      = !options || strstr (options, "-cl-kernel-arg-info") != NULL;

  /* DBKs are named by the application. Overwrite the kernel names
     initialized by the metadata setup code with the requested ones.  */
  if (program->builtin_kernel_attributes)
    {
      for (size_t i = 0; i < program->num_kernels; ++i)
        {
          if (program->kernel_meta[i].name)
            free (program->kernel_meta[i].name);
          program->kernel_meta[i].name
              = strdup (program->builtin_kernel_names[i]);
        }
    }

  /* calculate argument storage size */
  for (i = 0; i < program->num_kernels; ++i)
    {
      pocl_kernel_metadata_t *kmeta = &program->kernel_meta[i];
      kmeta->total_argument_storage_size = 0;
      if (kmeta->num_args > 0)
        {
          size_t total = 0;
          for (j = 0; j < kmeta->num_args; ++j)
            {
              /* if one of the arguments have size 0,
                 the driver couldn't figure it out. In that case,
                 leave total_argument_storage_size == zero, and use
                 the old way of setting arguments. */
              if (kmeta->arg_info[j].type_size == 0)
                break;
              unsigned type_size = kmeta->arg_info[j].type_size;
              size_t alignment = pocl_size_ceil2 (type_size);
              if (total & (alignment - 1))
                total = (total | (alignment - 1)) + 1;
              total += kmeta->arg_info[j].type_size;
            }
          if (j >= kmeta->num_args)
            kmeta->total_argument_storage_size = total;
        }
    }

  return CL_SUCCESS;
}

static cl_int
setup_device_kernel_hashes (cl_program program, cl_uint slot)
{
  for (size_t i = 0; i < program->num_kernels; ++i)
    {
      if (!program->kernel_meta[i].build_hash)
        {
          program->kernel_meta[i].build_hash
              = calloc (program->num_devices, sizeof (pocl_kernel_hash_t));
          if (!program->kernel_meta[i].build_hash)
            return CL_OUT_OF_HOST_MEMORY;
        }
      pocl_calculate_kernel_hash (program, i, slot);
    }
  return CL_SUCCESS;
}

static int
check_device_supports (cl_device_id device, cl_version cl_c_version)
{
  if (device->num_opencl_c_with_version > 0)
    {
      for (size_t i = 0; i < device->num_opencl_c_with_version; ++i)
        {
          if (device->opencl_c_with_version[i].version == cl_c_version)
            return 0;
        }
      return -1;
    }
  else
    {
      return cl_c_version > device->opencl_c_version_as_cl;
    }
}

typedef struct
{
  int compile;
  int link;
  int build_error_code;
  int create_library;
  int spir_build;
  int cxx_for_opencl;
  int requires_cr_sqrt_div;
  cl_version cl_c_version;
  cl_uint num_headers;
  const cl_program *headers;
  const char **header_names;
  cl_uint num_programs;
  const cl_program *programs;
  unsigned flush_denorms;
} program_build;

typedef struct
{
  cl_uint count;
  cl_uint *slots;
} build_targets;

static cl_int
select_build_targets (cl_program program, cl_uint count,
                      const cl_device_id *devices, build_targets *targets)
{
  const cl_bool explicit_devices = count != 0;
  if (!count)
    {
      count = program->num_devices;
      devices = program->devices;
    }
  targets->slots = calloc (program->num_devices, sizeof (*targets->slots));
  if (!targets->slots)
    return CL_OUT_OF_HOST_MEMORY;

  for (cl_uint i = 0; i < count; ++i)
    {
      if (!IS_CL_OBJECT_VALID (devices[i])
          || (explicit_devices
              && !pocl_program_has_associated_device (program, devices[i])))
        return CL_INVALID_DEVICE;
      cl_uint slot = pocl_program_device_index (program, devices[i]);
      if (slot == CL_UINT_MAX)
        return CL_INVALID_DEVICE;
      if (!*program->devices[slot]->available)
        return CL_DEVICE_NOT_AVAILABLE;
      cl_uint j = 0;
      while (j < targets->count && targets->slots[j] != slot)
        ++j;
      if (j == targets->count)
        targets->slots[targets->count++] = slot;
    }
  return CL_SUCCESS;
}

static cl_bool
can_compile_program (cl_program program, const build_targets *targets)
{
  if (program->source || program->program_il)
    return CL_TRUE;
  for (cl_uint i = 0; i < targets->count; ++i)
    if (program->device_state[targets->slots[i]].input_type
        != CL_PROGRAM_BINARY_TYPE_INTERMEDIATE)
      return CL_FALSE;
  return CL_TRUE;
}

static cl_int
set_build_options (cl_program program, const char *options,
                   program_build *config)
{
  const char *extra = pocl_get_string_option ("POCL_EXTRA_BUILD_FLAGS", NULL);
  char *combined = NULL;
  if (extra)
    {
      const char *base = options ? options : "";
      size_t length = strlen (base) + strlen (extra) + 2;
      combined = malloc (length);
      if (!combined)
        return CL_OUT_OF_HOST_MEMORY;
      snprintf (combined, length, "%s %s", base, extra);
      options = combined;
    }

  cl_int err = CL_SUCCESS;
  POCL_MEM_FREE (program->compiler_options);
  if (options)
    {
      char link_options[512];
      size_t capacity = strlen (options) + 512;
      program->compiler_options = calloc (capacity, 1);
      if (!program->compiler_options)
        err = CL_OUT_OF_HOST_MEMORY;
      else
        err = process_options (
            options, program->compiler_options, link_options, program,
            config->compile, config->link, &config->create_library,
            &config->flush_denorms, &config->requires_cr_sqrt_div,
            &config->spir_build, &config->cl_c_version, &config->cxx_for_opencl,
            capacity);
    }
  free (combined);
  config->spir_build |= program->program_il != NULL;
  return err;
}

static cl_int
build_program_device (cl_program program, cl_uint device_i,
                      const program_build *config)
{
  cl_device_id device = program->devices[device_i];
  int errcode;

  if (config->cxx_for_opencl
      && !strstr (device->extensions, "cl_ext_cxx_for_opencl"))
    APPEND_TO_BUILD_LOG_GOTO (config->build_error_code,
                              "Device does not support C++ for OpenCL.\n");

  if (!pocl_get_bool_option ("POCL_IGNORE_CL_STD", 0) && config->cl_c_version
      && check_device_supports (device, config->cl_c_version))
    {
      APPEND_TO_BUILD_LOG_GOTO (
          config->build_error_code,
          "Build option -cl-std specified OpenCL C version %u.%u,"
          "but device %s doesn't support that OpenCL C version.\n",
          CL_VERSION_MAJOR (config->cl_c_version), CL_VERSION_MINOR (config->cl_c_version),
          device->short_name);
    }

  if (config->requires_cr_sqrt_div
      && !(device->single_fp_config & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT))
    APPEND_TO_BUILD_LOG_GOTO (config->build_error_code,
                              REQUIRES_CR_SQRT_DIV_ERR " %s\n",
                              device->short_name);


  return CL_SUCCESS;

ERROR:
  return errcode;
}

static cl_int
invoke_device_build (cl_program program, cl_uint device_i,
                     const program_build *config)
{
  cl_device_id device = program->devices[device_i];
  int errcode, error;

  /* clCreateProgramWithDefinedBuiltinKernels */
  if (program->builtin_kernel_attributes)
    {
      if (device->ops->build_defined_builtin == NULL)
        APPEND_TO_BUILD_LOG_GOTO (
          config->build_error_code,
          "%s device's driver does not support building "
          "programs with defined builtin kernels (DBKs)\n",
          device->long_name);

      error = device->ops->build_defined_builtin (program, device_i);
      if (error != CL_SUCCESS)
        APPEND_TO_BUILD_LOG_GOTO (CL_BUILD_PROGRAM_FAILURE,
                                  "Device %s failed to build the "
                                  "program with DBKs\n",
                                  device->long_name);
    }
  /* clCreateProgramWithBuiltinKernels */
  else if (program->builtin_kernel_names)
    {
      if (device->ops->build_builtin == NULL)
        APPEND_TO_BUILD_LOG_GOTO (
          config->build_error_code,
          "%s device's driver does not "
          "support building programs with builtin kernels\n",
          device->long_name);

      error = device->ops->build_builtin (program, device_i);
      if (error != CL_SUCCESS)
        APPEND_TO_BUILD_LOG_GOTO (CL_BUILD_PROGRAM_FAILURE,
                                  "Device %s failed to build the "
                                  "program with builtin kernels\n",
                                  device->long_name);
    }
  /* only link the program/library */
  else if (!config->compile && config->link)
    {
      assert (config->num_programs > 0);
      for (cl_uint input = 0; input < config->num_programs; ++input)
        POCL_MSG_PRINT_LLVM ("Program %" PRId64 " links input %" PRId64
                             "\n", program->id, config->programs[input]->id);

      if (device->ops->link_program == NULL)
        APPEND_TO_BUILD_LOG_GOTO (CL_LINK_PROGRAM_FAILURE,
                                  "%s device's driver does "
                                  "not support linking programs\n",
                                  device->long_name);

      error = device->ops->link_program (program, device_i,
                                         config->num_programs,
                                         config->programs, config->create_library);
      if (error != CL_SUCCESS)
        APPEND_TO_BUILD_LOG_GOTO (CL_LINK_PROGRAM_FAILURE,
                                  "Device %s failed to link the program\n",
                                  device->long_name);
    }
  /* compile and/or link from source */
  else if (program->source)
    {
      if (device->ops->build_source == NULL)
        APPEND_TO_BUILD_LOG_GOTO (
            config->build_error_code,
            "%s device's driver does not "
            "support building programs from source\n",
            device->long_name);

      error = device->ops->build_source (
          program, device_i, config->num_headers, config->headers,
          config->header_names, (config->link && !config->create_library));

      if (error != CL_SUCCESS)
        {
          if (program->build_log[device_i])
            POCL_MSG_ERR ("Build log for device %s:\n%s\n",
                          device->long_name, program->build_log[device_i]);
          APPEND_TO_BUILD_LOG_GOTO (config->build_error_code,
                                    "Device %s failed to build"
                                    " the program\n",
                                    device->long_name);
        }
    }
  /* compile and/or link from binary */
  else
    {
      if (device->ops->build_binary == NULL)
        APPEND_TO_BUILD_LOG_GOTO (config->build_error_code,
                                  "%s device's driver does not support "
                                  "building programs from binaries\n",
                                  device->long_name);

      if ((program->binary_sizes[device_i] == 0)
          && (program->pocl_binary_sizes[device_i] == 0)
          && (program->program_il_size == 0))
        APPEND_TO_BUILD_LOG_GOTO (CL_INVALID_BINARY,
                                  "No poclbinaries nor binaries "
                                  "for device %s - can't build "
                                  "the program\n",
                                  device->short_name);

      error = device->ops->build_binary (
          program, device_i, (config->link && !config->create_library),
          config->spir_build);

      if (error != CL_SUCCESS)
        {
          if (program->build_log[device_i])
            POCL_MSG_ERR ("Build log for device %s:\n%s\n",
                          device->long_name, program->build_log[device_i]);
          APPEND_TO_BUILD_LOG_GOTO (config->build_error_code,
                                    "Device %s failed to build"
                                    " the program\n",
                                    device->long_name);
        }
    }


  if (!program->builtin_kernel_names)
    pocl_cache_update_program_last_access (program, device_i);
  return CL_SUCCESS;

ERROR:
  return errcode;
}

static cl_int
prepare_device_build (cl_program program, cl_uint device_i,
                      const program_build *config)
{
  pocl_program_device_state *state = &program->device_state[device_i];
  if (program->compiler_options)
    {
      state->effective_options = strdup (program->compiler_options);
      if (!state->effective_options)
        return CL_OUT_OF_HOST_MEMORY;
    }
  state->flush_denorms = state->input_is_pocl
                           ? state->input_flush_denorms : config->flush_denorms;
  if (!state->input_is_pocl)
    {
      state->requires_uniform_work_groups
          = program->requires_uniform_work_group_size
            || (program->source && !config->cxx_for_opencl
                && config->cl_c_version < CL_MAKE_VERSION (2, 0, 0));
      for (cl_uint i = 0; i < config->num_programs; ++i)
        {
          cl_program input = config->programs[i];
          cl_uint slot = pocl_program_device_index (input,
                                                    program->devices[device_i]);
          state->requires_uniform_work_groups
              |= input->device_state[slot].requires_uniform_work_groups;
        }
    }

  if (state->input_is_pocl)
    state->output_type = state->input_type;
  else if (config->create_library)
    state->output_type = CL_PROGRAM_BINARY_TYPE_LIBRARY;
  else if (!config->link)
    state->output_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
  else if (!program->num_builtin_kernels)
    state->output_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;

  if (state->input_binary)
    {
      program->binaries[device_i] = malloc (state->input_size);
      if (!program->binaries[device_i])
        return CL_OUT_OF_HOST_MEMORY;
      memcpy (program->binaries[device_i], state->input_binary,
              state->input_size);
      program->binary_sizes[device_i] = state->input_size;
    }

  return CL_SUCCESS;
}

static void
fail_device_build (pocl_program_device_state *state)
{
  state->status = CL_BUILD_ERROR;
  state->output_type = CL_PROGRAM_BINARY_TYPE_NONE;
}

static cl_int
finalize_build (cl_program program, const build_targets *targets)
{
  cl_int metadata_status = CL_SUCCESS;
  if (!program->kernel_meta && pocl_program_has_executable (program))
    metadata_status = setup_kernel_metadata (program);
  cl_int result = metadata_status;
  for (cl_uint i = 0; i < targets->count; ++i)
    {
      cl_uint slot = targets->slots[i];
      if (!pocl_program_device_executable (program, slot))
        continue;

      cl_int err = metadata_status;
      if (err == CL_SUCCESS)
        err = setup_device_kernel_hashes (program, slot);
      cl_device_id device = program->devices[slot];
      if (err == CL_SUCCESS && device->ops->post_build_program)
        err = device->ops->post_build_program (program, slot);
      if (err != CL_SUCCESS)
        {
          fail_device_build (&program->device_state[slot]);
          if (result == CL_SUCCESS)
            result = err;
        }
    }
  if (result != CL_SUCCESS && !pocl_program_has_executable (program))
    clear_kernel_metadata (program);
  return result;
}

static cl_int
build_selected_devices (cl_program program, const build_targets *targets,
                        program_build *config, const char *options)
{
  if (!config->link && !can_compile_program (program, targets))
    return CL_INVALID_OPERATION;

  for (cl_uint i = 0; i < targets->count; ++i)
    reset_device_build (program, targets->slots[i]);
  if (!pocl_program_has_executable (program))
    clear_kernel_metadata (program);

  program->main_build_log[0] = 0;
  program->requires_uniform_work_group_size = CL_FALSE;
  cl_int err = CL_SUCCESS;
  for (cl_uint i = 0; options && i < targets->count; ++i)
    {
      cl_uint slot = targets->slots[i];
      program->device_state[slot].options = strdup (options);
      if (!program->device_state[slot].options)
        {
          err = CL_OUT_OF_HOST_MEMORY;
          break;
        }
    }
  if (err == CL_SUCCESS)
    err = set_build_options (program, options, config);
  cl_int result = err;
  /* Grouped backends can consume the binary payload of every ready slot
     on their first invocation. */
  for (cl_uint i = 0; i < targets->count; ++i)
    {
      cl_uint slot = targets->slots[i];
      cl_int slot_status
          = err == CL_SUCCESS ? prepare_device_build (program, slot, config)
                              : err;
      if (slot_status == CL_SUCCESS)
        slot_status = build_program_device (program, slot, config);
      if (slot_status != CL_SUCCESS)
        {
          fail_device_build (&program->device_state[slot]);
          if (result == CL_SUCCESS)
            result = slot_status;
        }
    }
  for (cl_uint i = 0; i < targets->count; ++i)
    {
      cl_uint slot = targets->slots[i];
      pocl_program_device_state *state = &program->device_state[slot];
      if (state->status == CL_BUILD_IN_PROGRESS)
        {
          cl_int slot_status = invoke_device_build (program, slot, config);
          if (slot_status == CL_SUCCESS)
            state->status = CL_BUILD_SUCCESS;
          else
            {
              fail_device_build (state);
              if (result == CL_SUCCESS)
                result = slot_status;
            }
        }
      if (program->main_build_log[0])
        append_to_build_log (program, slot, "%s", program->main_build_log);
    }
  if (err == CL_SUCCESS)
    {
      err = finalize_build (program, targets);
      if (result == CL_SUCCESS)
        result = !config->compile && err == CL_BUILD_PROGRAM_FAILURE
                     ? CL_LINK_PROGRAM_FAILURE : err;
    }
  return result;
}

cl_int
compile_and_link_program (int compile_program, int link_program,
                          cl_program program, cl_uint num_devices,
                          const cl_device_id *device_list, const char *options,
                          cl_uint num_input_headers,
                          const cl_program *input_headers,
                          const char **header_include_names,
                          cl_uint num_input_programs,
                          const cl_program *input_programs,
                          void (CL_CALLBACK *pfn_notify) (cl_program, void *),
                          void *user_data)
{
  int errcode;
  build_targets targets = { 0 };
  program_build config = {
    .compile = compile_program,
    .link = link_program,
    .build_error_code = link_program ? CL_BUILD_PROGRAM_FAILURE
                                     : CL_COMPILE_PROGRAM_FAILURE,
    .num_headers = num_input_headers,
    .headers = input_headers,
    .header_names = header_include_names,
    .num_programs = num_input_programs,
    .programs = input_programs,
  };

  POCL_GOTO_LABEL_COND (NOTIFY, !IS_CL_OBJECT_VALID (program),
                        CL_INVALID_PROGRAM);
  POCL_GOTO_LABEL_COND (NOTIFY, (num_devices == 0) != (device_list == NULL),
                        CL_INVALID_VALUE);
  POCL_GOTO_LABEL_COND (NOTIFY, !pfn_notify && user_data, CL_INVALID_VALUE);

  POCL_LOCK_OBJ (program);
  if (program->kernels)
    errcode = CL_INVALID_OPERATION;
  else
    {
      errcode = select_build_targets (program, num_devices, device_list,
                                      &targets);
      if (errcode == CL_SUCCESS)
        {
          TP_BUILD_PROGRAM (program->context->id, program->id);
          errcode = build_selected_devices (program, &targets, &config,
                                            options);
          TP_BUILD_PROGRAM (program->context->id, program->id);
        }
    }
  free (targets.slots);
  POCL_UNLOCK_OBJ (program);

NOTIFY:
  if (pfn_notify)
    pfn_notify (program, user_data);
  return errcode;
}
