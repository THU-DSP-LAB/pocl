/* OpenCL runtime library: pocl binary

   Copyright (c) 2016 pocl developers

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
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
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#include <stdint.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "pocl_cl.h"
#include "pocl_binary.h"
#include "pocl_cache.h"
#include "pocl_file_util.h"
#include "pocl_llvm.h"

#include "pocl_binary_wire.h"
#include "pocl_build_identity.h"

static unsigned char*
read_header (pocl_binary *b, const unsigned char *buffer, size_t length)
{
  if (!buffer || length < POCLCC_HEADER_SIZE
      || memcmp (buffer, POCLCC_STRING_ID, POCLCC_STRING_ID_LENGTH) != 0)
    return NULL;
  memset(b, 0, sizeof(pocl_binary));
  memcpy(b->pocl_id, buffer, POCLCC_STRING_ID_LENGTH);
  buffer += POCLCC_STRING_ID_LENGTH;
  BUFFER_READ(b->device_id, uint64_t);
  BUFFER_READ(b->version, uint32_t);
  BUFFER_READ(b->num_kernels, uint32_t);
  BUFFER_READ (b->flags, uint64_t);
  BUFFER_READ(b->root_entries, uint32_t);
  memcpy(b->program_build_hash, buffer, sizeof(SHA1_digest_t));
  buffer += sizeof(SHA1_digest_t);
  if (b->flags & POCL_BINARY_HAS_PROG_SCOPE_VARS)
    {
      if (length - POCLCC_HEADER_SIZE < sizeof (uint64_t))
        return NULL;
      BUFFER_READ (b->program_scope_var_bytes, uint64_t);
    }
  return (unsigned char*)buffer;
}

#define FNV_OFFSET UINT64_C(0xcbf29ce484222325)
#define FNV_PRIME UINT64_C(0x100000001b3)

typedef struct
{
  uint64_t canonical;
  uint64_t compatible_base;
} pocl_binary_device_identity;

static uint64_t
hash_device_identity (const char *text, size_t length)
{
  uint64_t result = FNV_OFFSET;
  for (size_t i = 0; i < length; ++i)
    {
      result *= FNV_PRIME;
      result ^= text[i];
    }
  return result;
}

static size_t
compatible_identity_length (const char *identity, size_t length)
{
  const char suffix[] = POCL_REGISTERED_SVM_ATOMICS_V1_SUFFIX;
  const size_t size = sizeof (suffix) - 1;
  if (length > size && memcmp (identity + length - size, suffix, size) == 0)
    return length - size;
  return length;
}

static pocl_binary_device_identity
pocl_binary_device_ids (cl_device_id device)
{
  char *identity = device->ops->build_hash (device);
  const size_t length = strlen (identity);
  const uint64_t canonical = hash_device_identity (identity, length);
  const size_t base_length = compatible_identity_length (identity, length);
  const uint64_t compatible_base = base_length == length
      ? canonical : hash_device_identity (identity, base_length);
  free (identity);
  return (pocl_binary_device_identity){ canonical, compatible_base };
}

uint64_t
pocl_binary_get_device_id (cl_device_id device)
{
  return pocl_binary_device_ids (device).canonical;
}

int
pocl_binary_check_binary (cl_device_id device, const unsigned char *binary,
                          size_t length)
{
  pocl_binary b;
  if (!read_header (&b, binary, length))
    return 0;
  if (b.version < FIRST_SUPPORTED_POCLCC_VERSION || b.version > POCLCC_VERSION)
    {
      POCL_MSG_WARN ("PoCLBinary version %u is outside supported range %u–%u\n",
                   b.version, FIRST_SUPPORTED_POCLCC_VERSION, POCLCC_VERSION);
      return 0;
    }
  const pocl_binary_device_identity identity = pocl_binary_device_ids (device);
  if (b.device_id != identity.canonical && b.device_id != identity.compatible_base)
    {
      POCL_MSG_WARN ("PoCLBinary device id mismatch, DEVICE: %" PRIX64 ", BINARY: %" PRIX64 "\n",
                     identity.canonical, b.device_id);
      return 0;
    }
  return 1;
}

/*****************************************************************************/

/* Serialized hashes are cache paths. Ordinary cache keys have an
 * encoded digest with one separator. Uncached keys are single components. */
static int
valid_build_hash (const unsigned char *hash)
{
  size_t size = strnlen ((const char *)hash, sizeof (SHA1_digest_t));
  if (!size || size >= sizeof (SHA1_digest_t))
    return 0;

  for (size_t i = 0; i < size; ++i)
    {
      unsigned char c = hash[i];
      if (size == sizeof (SHA1_digest_t) - 1)
        {
          if (i == 2 ? c != '/' : c < 'A' || c > 'P')
            return 0;
        }
      else if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')
                 || (c >= '0' && c <= '9') || c == '_' || c == '-'))
        return 0;
    }
  return 1;
}

cl_int
pocl_binary_set_program_buildhash (cl_program program, unsigned device_i)
{
  pocl_binary b;
  if (!read_header (&b, program->pocl_binaries[device_i],
                    program->pocl_binary_sizes[device_i])
      || !valid_build_hash (b.program_build_hash))
    return CL_INVALID_BINARY;
  memcpy (program->build_hash[device_i], b.program_build_hash,
          sizeof (SHA1_digest_t));
  return CL_SUCCESS;
}

cl_uint
pocl_binary_get_kernel_count (cl_program program, unsigned device_i)
{
  pocl_binary b;
  if (!read_header (&b, program->pocl_binaries[device_i],
                    program->pocl_binary_sizes[device_i]))
    return 0;
  return b.num_kernels;
}
/***********************************************************/


const char pocl_binary_program_bc_entry[] = "/program.bc";

const char *pocl_binary_default_entries[POCL_BINARY_STANDARD_ENTRY_COUNT]
    = { pocl_binary_program_bc_entry, "/" POCL_GVAR_INIT_KERNEL_NAME };

static cl_bool
valid_binary_type (cl_program_binary_type type)
{
  return type == CL_PROGRAM_BINARY_TYPE_NONE
         || type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT
         || type == CL_PROGRAM_BINARY_TYPE_LIBRARY
         || type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
}

cl_int
pocl_binary_deserialize(cl_program program, unsigned device_i)
{
  unsigned i;

  cl_device_id dev = program->devices[device_i];
  unsigned char *buffer = program->pocl_binaries[device_i];
  size_t sizeof_buffer = program->pocl_binary_sizes[device_i];
  const unsigned char *binary = buffer;

  pocl_binary b;
  buffer = read_header (&b, buffer, sizeof_buffer);
  if (!buffer)
    return CL_INVALID_BINARY;
  pocl_program_device_state *state = &program->device_state[device_i];
  state->input_flush_denorms = (b.flags & POCL_BINARY_FLAG_FLUSH_DENORMS) != 0;
  state->requires_uniform_work_groups
      = (b.flags & POCL_BINARY_REQUIRES_UNIFORM_WORK_GROUPS) != 0;
  state->input_type = (b.flags >> 32);
  program->global_var_total_size[device_i] = b.program_scope_var_bytes;

  if (dev->num_serialize_entries == 0)
  {
    dev->num_serialize_entries = POCL_BINARY_STANDARD_ENTRY_COUNT;
    dev->serialize_entries = pocl_binary_default_entries;
  }

  if (b.root_entries > dev->num_serialize_entries
      || !valid_binary_type (state->input_type))
    return CL_INVALID_BINARY;

  char basedir[POCL_MAX_PATHNAME_LENGTH];
  pocl_cache_program_path (basedir, program, device_i);
  size_t basedir_len = strlen (basedir);

  binary_cursor payload = { buffer, binary + sizeof_buffer - buffer };
  binary_cursor program_bc = { 0 };
  cl_bool linkable = state->input_type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT
                     || state->input_type == CL_PROGRAM_BINARY_TYPE_LIBRARY;
  if (!validate_binary_records (&b, payload, basedir_len,
                                linkable ? &program_bc : NULL)
      || (linkable && !program_bc.next))
    return CL_INVALID_BINARY;

  for (i = 0; i < b.root_entries; ++i)
    {
      uint64_t bytes;
      BUFFER_READ (bytes, uint64_t);
      cl_int err = deserialize_files ((binary_cursor){ buffer, bytes },
                                      basedir_len,
                                      (binary_file_access){ .basedir = basedir });
      if (err != CL_SUCCESS)
        return err;
      buffer += bytes;
    }

  pocl_binary_kernel k;
  for (i = 0; i < b.num_kernels; i++)
    {
      cl_int err = pocl_binary_deserialize_kernel_from_buffer (
          &buffer, &k, NULL, basedir);
      if (err != CL_SUCCESS)
        return err;
    }
  if (linkable)
    {
      /* Link from the supplied bytes even when the cache already has a file
         for this container's build hash. */
      program->binaries[device_i] = malloc (program_bc.remaining);
      if (!program->binaries[device_i])
        return CL_OUT_OF_HOST_MEMORY;
      memcpy (program->binaries[device_i], program_bc.next, program_bc.remaining);
      program->binary_sizes[device_i] = program_bc.remaining;
    }
  return CL_SUCCESS;

}

cl_int
pocl_binary_get_kernels_metadata (cl_program program, unsigned device_i)
{
  unsigned char *binary = program->pocl_binaries[device_i];
  cl_device_id device = program->devices[device_i];
  size_t max_len = program->pocl_binary_sizes[device_i];
  int errcode = CL_SUCCESS;
  pocl_binary b;
  memset(&b, 0, sizeof (pocl_binary));
  pocl_binary_kernel k;
  memset(&k, 0, sizeof (pocl_binary_kernel));

  unsigned char* buffer = read_header (&b, binary, max_len);
  unsigned char* start = buffer;
  POCL_RETURN_ERROR_ON ((!buffer || !pocl_binary_check_binary (device, binary, max_len)),
                        CL_INVALID_PROGRAM,
                        "Deserialized a binary, but it doesn't seem to be "
                        "for this device.\n");
  unsigned i;
  for (i = 0; i < b.root_entries; ++i)
    {
      uint64_t len;
      BUFFER_READ(len, uint64_t);
      assert (len > 0);
      buffer += len;
      assert ((size_t) (buffer - start) <= max_len);
    }

  unsigned j;
  assert (b.num_kernels > 0);
  assert (b.num_kernels == program->num_kernels);

  /* for each kernel, setup its metadata */
  for (j = 0; j < b.num_kernels; j++)
    {
      pocl_kernel_metadata_t *km = &program->kernel_meta[j];

      memset (&k, 0, sizeof (pocl_binary_kernel));
      errcode = pocl_binary_deserialize_kernel_from_buffer (&buffer, &k, km,
                                                            NULL);
      if (errcode)
        {
          POCL_MSG_ERR ("Can't deserialize kernel %u \n", j);
          POCL_MEM_FREE (k.local_sizes);
          POCL_MEM_FREE (k.attributes);
          POCL_MEM_FREE (k.kernel_name);
          return errcode;
        }

      km->layout.num_locals = k.num_locals;
      km->layout.local_sizes = k.local_sizes;
      km->attributes = k.attributes;
      km->has_arg_metadata = k.has_arg_metadata;
      km->name = k.kernel_name;
      km->data
          = (void **)calloc (program->associated_num_devices, sizeof (void *));
      if (!km->data)
        return CL_OUT_OF_HOST_MEMORY;
      assert (km->name);

      if (k.flags & POCL_KERNEL_HAS_SUBG_META)
        {
          if (km->max_subgroups == NULL)
            km->max_subgroups = (size_t *)calloc (
                program->associated_num_devices, sizeof (size_t));
          if (km->compile_subgroups == NULL)
            km->compile_subgroups = (size_t *)calloc (
                program->associated_num_devices, sizeof (size_t));
          if (!km->max_subgroups || !km->compile_subgroups)
            return CL_OUT_OF_HOST_MEMORY;
          km->max_subgroups[device_i] = k.max_subgroups;
          km->compile_subgroups[device_i] = k.compile_subgroups;
        }

      if (k.flags & POCL_KERNEL_HAS_WORKG_META)
        {
          if (km->max_workgroup_size == NULL)
            km->max_workgroup_size = (size_t *)calloc (
                program->associated_num_devices, sizeof (size_t));
          if (km->preferred_wg_multiple == NULL)
            km->preferred_wg_multiple = (size_t *)calloc (
                program->associated_num_devices, sizeof (size_t));
          if (km->local_mem_size == NULL)
            km->local_mem_size = (cl_ulong *)calloc (
                program->associated_num_devices, sizeof (cl_ulong));
          if (km->private_mem_size == NULL)
            km->private_mem_size = (cl_ulong *)calloc (
                program->associated_num_devices, sizeof (cl_ulong));
          if (km->spill_mem_size == NULL)
            km->spill_mem_size = (cl_ulong *)calloc (
                program->associated_num_devices, sizeof (cl_ulong));
          if (!km->max_workgroup_size || !km->preferred_wg_multiple
              || !km->local_mem_size || !km->private_mem_size
              || !km->spill_mem_size)
            return CL_OUT_OF_HOST_MEMORY;
          km->max_workgroup_size[device_i] = k.max_wg_size;
          km->preferred_wg_multiple[device_i] = k.preferred_wg_multiple;
          km->local_mem_size[device_i] = k.local_mem_size;
          km->private_mem_size[device_i] = k.private_mem_size;
          km->spill_mem_size[device_i] = k.spill_mem_size;
        }

      if (k.flags & POCL_KERNEL_HAS_REQD_SUBG_SIZE)
        km->layout.reqd_sub_group_size = k.reqd_sub_group_size;

      unsigned l;
      for (l = 0; l < OPENCL_MAX_DIMENSION; l++)
        {
          km->layout.reqd_wg_size[l] = k.reqd_wg_size[l];
        }
    }

  return CL_SUCCESS;
}
