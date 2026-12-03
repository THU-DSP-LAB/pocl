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

/* pocl binary identifier */
#define POCLCC_STRING_ID "poclbin"
#define POCLCC_STRING_ID_LENGTH 8
#define POCLCC_HEADER_SIZE                                                    \
  (POCLCC_STRING_ID_LENGTH + 2 * sizeof (uint64_t) + 3 * sizeof (uint32_t)       \
   + sizeof (SHA1_digest_t))
/* changes for version 2: added program.bc right after header */
/* changes for version 3: added flush_denorms flag into header */
/* changes for version 4: kernel library is now linked into
                          program.bc, so older binaries may fail
                          to run with "undefined symbol" errors. */
/* changes for version 5: added program binary_type into header */
/* changes for version 6: added reqd_wg_size informations into
                          pocl_binary_kernel structure */
/* changes for version 7: removed dyn_arguments from storage, instead added
                          arg_info[i]->type_size; removed is_local and is_set
                          from storage, no need to store these (is_set makes
                          no sense in binary, and whether argument is local
                          is already in cl_kernel_arg_address_qualifier);
                          add has_arg_metadata & kernel attributes */
/* changes for version 8: compilation parameters are stored in module metadata
 * changes for version 9: support other than "program.bc" files in root dir
 * changes for version 10: support program scope variables
 * changes for version 11: support extra subgroup & workgroup metadata
 * changes for version 12: store the required sub-group size */

#define FIRST_SUPPORTED_POCLCC_VERSION 9
#define POCLCC_VERSION 12

/* pocl binary structures */

/* Note that structs are not 1:1 to what's serialized on-disk. In particular
 * 1) for integer values, endianness is forced to LITTLE_ENDIAN
 * 2) pointers in general are not written at all, rather reconstructed from data
 * 3) char* strings are written as: | uint32_t strlen | strlen bytes of content |
 * 4) files are written as two strings: | uint32_t | relative filename | uint32_t | content |
 */

#define POCL_KERNEL_HAS_WORKG_META (1 << 1)
#define POCL_KERNEL_HAS_SUBG_META (1 << 2)
#define POCL_KERNEL_HAS_REQD_SUBG_SIZE (1 << 3)

typedef struct pocl_binary_kernel_s
{
  /* the first 3 fields are sizes in bytes of the data pieces that follow
   * (to allow quickly jumping between records in the serialized binary;
   * this is required to e.g. extract kernel metadata without having to
   * completely deserialize everything in the binary) */

  /* size of this entire struct serialized, including all data (binaries & arginfo sizes)
   * current offset in binary + struct_size = offset of the next pocl_binary_kernel */
  uint64_t struct_size;
  /* size of kernel cachedir content serialized */
  uint64_t binaries_size;
  /* size of "arginfo" array of structs serialized */
  uint32_t arginfo_size;

  /* kernel_name string */
  char *kernel_name;

  /* number of kernel local variables */
  uint32_t num_locals;

  /* per-device subgroup metadata */
  uint32_t max_subgroups;
  uint32_t compile_subgroups;

  /* per-device workgroup metadata */
  uint32_t max_wg_size;
  uint32_t preferred_wg_multiple;
  uint32_t local_mem_size;
  uint32_t private_mem_size;
  uint32_t spill_mem_size;

  /* required work-group size */
  uint64_t reqd_wg_size[OPENCL_MAX_DIMENSION];

  /* required sub-group size */
  uint32_t reqd_sub_group_size;

  /* Stores: cl_bitfield kernel->meta->has_arg_metadata */
  uint32_t has_arg_metadata;
  /* Stores: extra flags (POCL_KERNEL_HAS) */
  uint32_t flags;

  char* attributes;

  /* arguments and argument metadata. Note that not everything is stored
   * in the serialized binary */
  size_t *local_sizes;
} pocl_binary_kernel;

typedef struct pocl_binary_s
{
  /* file format "magic" marker */
  char pocl_id[POCLCC_STRING_ID_LENGTH];
  /* llvm triple + target hash */
  uint64_t device_id;
  /* binary format version */
  uint32_t version;
  /* number of kernels in the serialized pocl binary */
  uint32_t num_kernels;
  /* various flags */
  uint64_t flags;
  /* number of files/directories serialized
   * from the main cache directory */
  uint32_t root_entries;
  /* program->build_hash[device_i], required to restore files into pocl cache */
  SHA1_digest_t program_build_hash;
  /* bytes of storage required for program scope vars */
  uint64_t program_scope_var_bytes;
} pocl_binary;

/* pocl_binary flags  */
#define POCL_BINARY_FLAG_FLUSH_DENORMS (1 << 0)
#define POCL_BINARY_HAS_PROG_SCOPE_VARS (1 << 1)
#define POCL_BINARY_REQUIRES_UNIFORM_WORK_GROUPS (1 << 2)

#define TO_LE(x)                                \
  ((sizeof(x) == 8) ? htole64((uint64_t)x) :    \
  ((sizeof(x) == 4) ? htole32((uint32_t)x) :    \
  ((sizeof(x) == 2) ? htole16((uint16_t)x) :    \
  ((sizeof(x) == 1) ? (uint8_t)(x) : 0 ))))

#define FROM_LE(x)                              \
  ((sizeof(x) == 8) ? le64toh((uint64_t)x) :    \
  ((sizeof(x) == 4) ? le32toh((uint32_t)x) :    \
  ((sizeof(x) == 2) ? le16toh((uint16_t)x) :    \
  ((sizeof(x) == 1) ? (uint8_t)(x) : 0 ))))

/***********************************************************/

#define BUFFER_STORE(elem, type)                  \
  do                                              \
    {                                             \
      type b_s_tmp = (type) TO_LE ( (type) elem); \
      memcpy (buffer, &b_s_tmp, sizeof (type));   \
      buffer += sizeof (type);                    \
    }                                             \
  while(0)

#define BUFFER_READ(elem, type)                   \
  memcpy (&elem, buffer, sizeof (type));          \
  elem = (type) FROM_LE ( (type) elem);           \
  buffer += sizeof (type)

#define BUFFER_STORE_STR2(elem, len)              \
  do {                                            \
    BUFFER_STORE(len, uint32_t);                  \
    if (len)                                      \
      {                                           \
        memcpy(buffer, elem, len);                \
        buffer += len;                            \
      }                                           \
  } while (0)

#define BUFFER_STORE_STR(elem)                    \
  do { uint32_t len = strlen(elem);               \
    BUFFER_STORE_STR2(elem, len); } while (0)

#define ADD_STRLEN(else_b)                        \
    if (serialized)                               \
      {                                           \
        unsigned char* t = buffer+res;            \
        res += *(uint32_t*)t;                     \
        res += sizeof(uint32_t);                  \
      }                                           \
    else                                          \
      {                                           \
        res += sizeof(uint32_t);                  \
        res += else_b;                            \
      }

/***********************************************************/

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
static uint64_t
pocl_binary_get_device_id(cl_device_id device)
{
  /* FNV-1A with whatever device returns
   * as its build hash string */
  uint64_t result = FNV_OFFSET;
  char *dev_hash = device->ops->build_hash(device);

  int i, length = strlen(dev_hash);
  for (i=0; i<length; i++)
    {
      result *= FNV_PRIME;
      result ^= dev_hash[i];
    }
  free(dev_hash);

  return result;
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
  uint64_t dev_id = pocl_binary_get_device_id(device);
  if (dev_id != b.device_id)
    {
      POCL_MSG_WARN ("PoCLBinary device id mismatch, DEVICE: %" PRIX64 ", BINARY: %" PRIX64 "\n",
                      dev_id, b.device_id);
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

/** Serializes a single file into the 'buffer'
 *
 * Copies the contents of a existing file pointed by 'path' +
 * 'basedir_offset' string.
 */
static unsigned char *
serialize_file (const char *path, size_t basedir_offset, unsigned char *buffer)
{
  char* content;
  uint64_t fsize;
  const char *p = path + basedir_offset;
  BUFFER_STORE_STR(p);
  pocl_read_file(path, &content, &fsize);
  BUFFER_STORE_STR2(content, fsize);
  free(content);
  return buffer;
}

/** recursively serializes files/directories by calling
 * either itself (on directory), or serialize_file (on files) */
static unsigned char *
recursively_serialize_path (const char *path, size_t basedir_offset,
                            unsigned char *buffer)
{

  switch (pocl_get_file_type (path))
    {
    default:
      POCL_MSG_WARN ("Skipping non-file/-directory: '%s'\n", path);
      return buffer;
    case POCL_FS_REGULAR:
      return serialize_file (path, basedir_offset, buffer);
    case POCL_FS_DIRECTORY:
      {
        pocl_dir_iter d;
        if (pocl_dir_iterator (path, &d))
          {
            POCL_MSG_WARN ("Failed to scan directory: '%s'\n", path);
            return buffer;
          }
        while (pocl_dir_next_entry (d))
          {
            const char *entry_path = pocl_dir_iter_get_path (d);
            buffer = recursively_serialize_path (entry_path, basedir_offset,
                                                 buffer);
          }
        pocl_release_dir_iterator (&d);
        return buffer;
      }
    }

  assert (!"UNREACHABLE!");
  return buffer;
}

/* serializes an entire pocl kernel cachedir. */
static unsigned char*
serialize_kernel_cachedir (cl_program program,
                           const char* kernel_name,
                           unsigned device_i,
                           unsigned char* buffer)
{
  char path[POCL_MAX_PATHNAME_LENGTH];
  char basedir[POCL_MAX_PATHNAME_LENGTH];

  pocl_cache_program_path (basedir, program, device_i);
  size_t basedir_len = strlen (basedir);

  pocl_cache_kernel_cachedir (path, program, device_i, kernel_name);
  POCL_MSG_PRINT_INFO ("Kernel %s: recur serializing cachedir %s\n",
                       kernel_name, path);
  if (pocl_exists (path))
    buffer = recursively_serialize_path (path, basedir_len, buffer);

  return buffer;
}

/* serializes a single kernel */
static unsigned char*
pocl_binary_serialize_kernel_to_buffer(cl_program program,
                                       pocl_kernel_metadata_t *meta,
                                       unsigned device_i,
                                       unsigned char *buf)
{
  unsigned char *buffer = buf;
  unsigned i;
  const pocl_kernel_device_layout *layout = pocl_kernel_layout (meta, device_i);
  const pocl_argument_info *arguments
      = meta->device_layouts ? layout->arg_info : meta->arg_info;
  const uint32_t has_meta
      = meta->device_layouts ? layout->has_arg_metadata : meta->has_arg_metadata;

  BUFFER_STORE(0, uint64_t); // struct_size
  BUFFER_STORE(0, uint64_t); // binaries_size
  BUFFER_STORE(0, uint32_t); // arginfo size
  uint32_t namelen = strlen (meta->name);
  BUFFER_STORE_STR2 (meta->name, namelen);
  BUFFER_STORE (meta->num_args, uint32_t);
  BUFFER_STORE (layout->num_locals, uint32_t);

  for (i = 0; i < OPENCL_MAX_DIMENSION; i++)
    {
      BUFFER_STORE (layout->reqd_wg_size[i], uint64_t);
    }

  for (i = 0; i < layout->num_locals; i++)
    {
      uint64_t temp = layout->local_sizes[i];
      BUFFER_STORE (temp, uint64_t);
    }

  uint32_t attrlen = meta->attributes ? strlen (meta->attributes) : 0;
  BUFFER_STORE_STR2(meta->attributes, attrlen);
  BUFFER_STORE (has_meta, uint32_t);
  uint32_t flags = 0;
  if ((meta->max_subgroups && meta->max_subgroups[device_i])
      || (meta->compile_subgroups && meta->compile_subgroups[device_i]))
    flags |= POCL_KERNEL_HAS_SUBG_META;
  if ((meta->local_mem_size && meta->local_mem_size[device_i])
      || (meta->private_mem_size && meta->private_mem_size[device_i])
      || (meta->spill_mem_size && meta->spill_mem_size[device_i])
      || (meta->max_workgroup_size && meta->max_workgroup_size[device_i])
      || (meta->preferred_wg_multiple
          && meta->preferred_wg_multiple[device_i]))
    flags |= POCL_KERNEL_HAS_WORKG_META;
  if (layout->reqd_sub_group_size)
    flags |= POCL_KERNEL_HAS_REQD_SUBG_SIZE;
  BUFFER_STORE (flags, uint32_t);

  if (flags & POCL_KERNEL_HAS_SUBG_META)
    {
      uint32_t tmp = 0;
      if (meta->max_subgroups)
        tmp = meta->max_subgroups[device_i];
      BUFFER_STORE (tmp, uint32_t);
      tmp = 0;
      if (meta->compile_subgroups)
        tmp = meta->compile_subgroups[device_i];
      BUFFER_STORE (tmp, uint32_t);
    }

  if (flags & POCL_KERNEL_HAS_WORKG_META)
    {
      uint32_t tmp;
      tmp = 0;
      if (meta->max_workgroup_size)
        tmp = meta->max_workgroup_size[device_i];
      BUFFER_STORE (tmp, uint32_t);
      tmp = 0;
      if (meta->preferred_wg_multiple)
        tmp = meta->preferred_wg_multiple[device_i];
      BUFFER_STORE (tmp, uint32_t);
      tmp = 0;
      if (meta->local_mem_size)
        tmp = meta->local_mem_size[device_i];
      BUFFER_STORE (tmp, uint32_t);
      tmp = 0;
      if (meta->private_mem_size)
        tmp = meta->private_mem_size[device_i];
      BUFFER_STORE (tmp, uint32_t);
      tmp = 0;
      if (meta->spill_mem_size)
        tmp = meta->spill_mem_size[device_i];
      BUFFER_STORE (tmp, uint32_t);
    }

  if (flags & POCL_KERNEL_HAS_REQD_SUBG_SIZE)
    {
      uint32_t tmp = layout->reqd_sub_group_size;
      BUFFER_STORE (tmp, uint32_t);
    }

  /***********************************************************************/
  unsigned char *start = buffer;
  for (i = 0; i < meta->num_args; i++)
    {
      const pocl_argument_info *ai = &arguments[i];
      BUFFER_STORE(ai->access_qualifier, cl_kernel_arg_access_qualifier);
      BUFFER_STORE(ai->address_qualifier, cl_kernel_arg_address_qualifier);
      BUFFER_STORE(ai->type_qualifier, cl_kernel_arg_type_qualifier);
      BUFFER_STORE(ai->type, uint32_t);
      BUFFER_STORE (ai->type_size, uint32_t);
      if (has_meta & POCL_HAS_KERNEL_ARG_NAME)
        {
          if (ai->name)
            BUFFER_STORE_STR (ai->name);
          else
            BUFFER_STORE (0, uint32_t);
        }
      else
      {
        char temp[2];
        temp[0] = 'a' + i;
        temp[1] = 0;
        BUFFER_STORE_STR(temp);
      }
      if (ai->type_name)
        BUFFER_STORE_STR(ai->type_name);
      else
        BUFFER_STORE(0, uint32_t);
    }
  /***********************************************************************/

  uint32_t arginfo_size = buffer - start;

  unsigned char *end
      = serialize_kernel_cachedir (program, meta->name, device_i, buffer);
  uint64_t binaries_size = end - buffer;

  /* write struct size properly */
  buffer = buf;
  uint64_t struct_size = end - buf;
  BUFFER_STORE(struct_size, uint64_t);
  BUFFER_STORE(binaries_size, uint64_t);
  BUFFER_STORE(arginfo_size, uint32_t);

  return end;
}

static int
valid_cache_path (const unsigned char *path, size_t length, size_t offset)
{
  const size_t temp_suffix = sizeof ("_XXXXXX.temp");
  if (offset >= POCL_MAX_PATHNAME_LENGTH - temp_suffix || length < 2
      || length >= POCL_MAX_PATHNAME_LENGTH - offset - temp_suffix
      || path[0] != '/' || memchr (path, '\0', length))
    return 0;
  size_t start = 1;
  for (size_t i = 1; i <= length; ++i)
    {
      if (i < length && path[i] != '/')
        continue;
      size_t count = i - start;
      if (count == 0 || (count == 1 && path[start] == '.')
          || (count == 2 && path[start] == '.' && path[start + 1] == '.'))
        return 0;
      start = i + 1;
    }
  return 1;
}

static cl_bool
valid_binary_type (cl_program_binary_type type)
{
  return type == CL_PROGRAM_BINARY_TYPE_NONE
         || type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT
         || type == CL_PROGRAM_BINARY_TYPE_LIBRARY
         || type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
}

typedef struct
{
  const unsigned char *next;
  size_t remaining;
} binary_cursor;

typedef struct
{
  char *basedir;
  binary_cursor *program_bc;
} binary_file_access;

static const char program_bc_entry[] = "/program.bc";

/* The same file walker validates the complete payload before any cache
 * writes, then extracts the validated records when a base path is supplied. */
static cl_int
deserialize_files (binary_cursor files, size_t offset, binary_file_access io)
{
  const unsigned char *buffer = files.next;
  const unsigned char *end = buffer + files.remaining;
  char *basedir = io.basedir;
  while (buffer < end)
    {
      if ((size_t)(end - buffer) < sizeof (uint32_t))
        return CL_INVALID_BINARY;
      uint32_t path_len;
      BUFFER_READ (path_len, uint32_t);
      if (path_len > (size_t)(end - buffer)
          || !valid_cache_path (buffer, path_len, offset))
        return CL_INVALID_BINARY;
      if (basedir)
        {
          memcpy (basedir + offset, buffer, path_len);
          basedir[offset + path_len] = '\0';
        }
      const unsigned char *path_bytes = buffer;
      buffer += path_len;
      if ((size_t)(end - buffer) < sizeof (uint32_t))
        return CL_INVALID_BINARY;
      uint32_t content_len;
      BUFFER_READ (content_len, uint32_t);
      if (content_len > (size_t)(end - buffer))
        return CL_INVALID_BINARY;
      if (io.program_bc && path_len == sizeof (program_bc_entry) - 1
          && memcmp (path_bytes, program_bc_entry, path_len) == 0)
        {
          if (io.program_bc->next || content_len == 0)
            return CL_INVALID_BINARY;
          *io.program_bc = (binary_cursor){ buffer, content_len };
        }
      if (basedir && !pocl_exists (basedir))
        {
          char *path = strdup (basedir);
          if (!path)
            return CL_OUT_OF_HOST_MEMORY;
          char *dir = pocl_parent_path (path);
          int error = pocl_mkdir_p (dir);
          free (dir);
          if (error || pocl_write_file (basedir, (const char *)buffer,
                                        content_len, 0))
            return CL_OUT_OF_RESOURCES;
        }
      buffer += content_len;
      if (basedir)
        basedir[offset] = '\0';
    }
  return CL_SUCCESS;
}

static const unsigned char *
consume_bytes (binary_cursor *cursor, size_t count)
{
  if (count > cursor->remaining)
    return NULL;
  const unsigned char *start = cursor->next;
  cursor->next += count;
  cursor->remaining -= count;
  return start;
}

static int
consume_u32 (binary_cursor *cursor, uint32_t *value)
{
  const unsigned char *buffer = consume_bytes (cursor, sizeof (*value));
  if (!buffer)
    return 0;
  BUFFER_READ (*value, uint32_t);
  return 1;
}

static int
consume_string (binary_cursor *cursor, cl_bool required)
{
  uint32_t size;
  return consume_u32 (cursor, &size) && (!required || size != 0)
         && consume_bytes (cursor, size) != NULL;
}

static int
validate_arguments (binary_cursor *cursor, uint32_t count)
{
  const size_t fields = sizeof (cl_kernel_arg_access_qualifier)
                        + sizeof (cl_kernel_arg_address_qualifier)
                        + sizeof (cl_kernel_arg_type_qualifier)
                        + 2 * sizeof (uint32_t);
  for (uint32_t i = 0; i < count; ++i)
    if (!consume_bytes (cursor, fields) || !consume_string (cursor, CL_FALSE)
        || !consume_string (cursor, CL_FALSE))
      return 0;
  return cursor->remaining == 0;
}

static int
validate_kernel_record (binary_cursor metadata, uint32_t arginfo_size)
{
  uint32_t num_args, num_locals, flags;
  if (!consume_string (&metadata, CL_TRUE)
      || !consume_u32 (&metadata, &num_args)
      || !consume_u32 (&metadata, &num_locals)
      || !consume_bytes (&metadata, OPENCL_MAX_DIMENSION * sizeof (uint64_t))
      || num_locals > metadata.remaining / sizeof (uint64_t)
      || !consume_bytes (&metadata, num_locals * sizeof (uint64_t))
      || !consume_string (&metadata, CL_FALSE)
      || !consume_bytes (&metadata, sizeof (uint32_t))
      || !consume_u32 (&metadata, &flags))
    return 0;

  size_t fields = 0;
  if (flags & POCL_KERNEL_HAS_SUBG_META)
    fields += 2;
  if (flags & POCL_KERNEL_HAS_WORKG_META)
    fields += 5;
  if (flags & POCL_KERNEL_HAS_REQD_SUBG_SIZE)
    ++fields;
  return consume_bytes (&metadata, fields * sizeof (uint32_t))
         && metadata.remaining == arginfo_size
         && validate_arguments (&metadata, num_args);
}

static int
validate_binary_records (const pocl_binary *header, binary_cursor payload,
                         size_t basedir_len, binary_cursor *program_bc)
{
  binary_file_access root_io = { .program_bc = program_bc };
  for (unsigned i = 0; i < header->root_entries; ++i)
    {
      const unsigned char *buffer = consume_bytes (&payload, sizeof (uint64_t));
      if (!buffer)
        return 0;
      uint64_t bytes;
      BUFFER_READ (bytes, uint64_t);
      if (!bytes || bytes > payload.remaining)
        return 0;
      binary_cursor files = { consume_bytes (&payload, bytes), bytes };
      if (deserialize_files (files, basedir_len, root_io) != CL_SUCCESS)
        return 0;
    }
  const size_t prefix_size = 2 * sizeof (uint64_t) + sizeof (uint32_t);
  for (unsigned i = 0; i < header->num_kernels; ++i)
    {
      const unsigned char *buffer = consume_bytes (&payload, prefix_size);
      if (!buffer)
        return 0;
      uint64_t record_size, files_size;
      uint32_t args_size;
      BUFFER_READ (record_size, uint64_t);
      BUFFER_READ (files_size, uint64_t);
      BUFFER_READ (args_size, uint32_t);
      if (record_size < prefix_size
          || record_size - prefix_size > payload.remaining
          || files_size > record_size - prefix_size)
        return 0;
      size_t metadata_size = record_size - prefix_size - files_size;
      binary_cursor metadata
          = { consume_bytes (&payload, metadata_size), metadata_size };
      binary_cursor files
          = { consume_bytes (&payload, files_size), files_size };
      if (!validate_kernel_record (metadata, args_size)
          || deserialize_files (files, basedir_len, (binary_file_access){ 0 })
                 != CL_SUCCESS)
        return 0;
    }
  return payload.remaining == 0;
}

/* The validation pass has already checked every field's bounds. */
static cl_int
read_kernel_string (unsigned char **cursor, char **value)
{
  unsigned char *buffer = *cursor;
  uint32_t size;
  BUFFER_READ (size, uint32_t);
  if (size)
    {
      *value = malloc ((size_t)size + 1);
      if (!*value)
        return CL_OUT_OF_HOST_MEMORY;
      memcpy (*value, buffer, size);
      (*value)[size] = '\0';
    }
  *cursor = buffer + size;
  return CL_SUCCESS;
}

static cl_int
decode_arguments (unsigned char *buffer, pocl_kernel_metadata_t *meta)
{
  if (meta->num_args)
    {
      meta->arg_info = calloc (meta->num_args, sizeof (*meta->arg_info));
      if (!meta->arg_info)
        return CL_OUT_OF_HOST_MEMORY;
    }
  for (unsigned i = 0; i < meta->num_args; ++i)
    {
      pocl_argument_info *arg = &meta->arg_info[i];
      BUFFER_READ (arg->access_qualifier, cl_kernel_arg_access_qualifier);
      BUFFER_READ (arg->address_qualifier, cl_kernel_arg_address_qualifier);
      BUFFER_READ (arg->type_qualifier, cl_kernel_arg_type_qualifier);
      BUFFER_READ (arg->type, uint32_t);
      BUFFER_READ (arg->type_size, uint32_t);
      if (read_kernel_string (&buffer, &arg->name)
          || read_kernel_string (&buffer, &arg->type_name))
        return CL_OUT_OF_HOST_MEMORY;
    }
  return CL_SUCCESS;
}

static cl_int
decode_kernel_metadata (unsigned char *buffer, pocl_binary_kernel *kernel,
                        pocl_kernel_metadata_t *meta)
{
  int error = read_kernel_string (&buffer, &kernel->kernel_name);
  if (error)
    return error;
  BUFFER_READ (meta->num_args, uint32_t);
  BUFFER_READ (kernel->num_locals, uint32_t);

  for (unsigned i = 0; i < OPENCL_MAX_DIMENSION; ++i)
    {
      BUFFER_READ (kernel->reqd_wg_size[i], uint64_t);
    }
  if (kernel->num_locals)
    {
      kernel->local_sizes = calloc (kernel->num_locals, sizeof (size_t));
      if (!kernel->local_sizes)
        return CL_OUT_OF_HOST_MEMORY;
    }
  for (unsigned i = 0; i < kernel->num_locals; ++i)
    {
      uint64_t size;
      BUFFER_READ (size, uint64_t);
      kernel->local_sizes[i] = size;
    }
  if (read_kernel_string (&buffer, &kernel->attributes))
    return CL_OUT_OF_HOST_MEMORY;
  BUFFER_READ (kernel->has_arg_metadata, uint32_t);
  BUFFER_READ (kernel->flags, uint32_t);

  if (kernel->flags & POCL_KERNEL_HAS_SUBG_META)
    {
      BUFFER_READ (kernel->max_subgroups, uint32_t);
      BUFFER_READ (kernel->compile_subgroups, uint32_t);
    }
  if (kernel->flags & POCL_KERNEL_HAS_WORKG_META)
    {
      BUFFER_READ (kernel->max_wg_size, uint32_t);
      BUFFER_READ (kernel->preferred_wg_multiple, uint32_t);
      BUFFER_READ (kernel->local_mem_size, uint32_t);
      BUFFER_READ (kernel->private_mem_size, uint32_t);
      BUFFER_READ (kernel->spill_mem_size, uint32_t);
    }
  if (kernel->flags & POCL_KERNEL_HAS_REQD_SUBG_SIZE)
    {
      BUFFER_READ (kernel->reqd_sub_group_size, uint32_t);
    }
  return decode_arguments (buffer, meta);
}

static cl_int
pocl_binary_deserialize_kernel_from_buffer (unsigned char **cursor,
                                            pocl_binary_kernel *kernel,
                                            pocl_kernel_metadata_t *meta,
                                            char *basedir)
{
  unsigned char *buffer = *cursor;
  memset (kernel, 0, sizeof (*kernel));
  BUFFER_READ (kernel->struct_size, uint64_t);
  BUFFER_READ (kernel->binaries_size, uint64_t);
  BUFFER_READ (kernel->arginfo_size, uint32_t);
  *cursor += kernel->struct_size;
  if (meta)
    return decode_kernel_metadata (buffer, kernel, meta);
  binary_cursor files
      = { *cursor - kernel->binaries_size, kernel->binaries_size };
  return deserialize_files (files, strlen (basedir),
                            (binary_file_access){ .basedir = basedir });
}

/***********************************************************/

static const char *DEFAULT_ENTRIES[]
    = { program_bc_entry, "/" POCL_GVAR_INIT_KERNEL_NAME };
static const unsigned NUM_DEFAULT_ENTRIES = 2;

cl_int
pocl_binary_serialize(cl_program program, unsigned device_i, size_t *size)
{
  unsigned i;

  cl_device_id dev = program->devices[device_i];
  unsigned char *buffer = program->pocl_binaries[device_i];
  size_t sizeof_buffer = program->pocl_binary_sizes[device_i];
  unsigned char *end_of_buffer = buffer + sizeof_buffer;
  unsigned char *start = buffer;

  const pocl_program_device_state *state = &program->device_state[device_i];
  unsigned num_kernels = state->output_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE
                             ? program->num_kernels : 0;

  char basedir[POCL_MAX_PATHNAME_LENGTH];
  pocl_cache_program_path (basedir, program, device_i);
  size_t basedir_len = strlen (basedir);

  memcpy(buffer, POCLCC_STRING_ID, POCLCC_STRING_ID_LENGTH);
  buffer += POCLCC_STRING_ID_LENGTH;
  BUFFER_STORE(pocl_binary_get_device_id(program->devices[device_i]), uint64_t);
  BUFFER_STORE(POCLCC_VERSION, uint32_t);
  BUFFER_STORE(num_kernels, uint32_t);
  uint64_t flags = POCL_BINARY_HAS_PROG_SCOPE_VARS;
  if (state->flush_denorms)
    flags |= POCL_BINARY_FLAG_FLUSH_DENORMS;
  if (state->requires_uniform_work_groups)
    flags |= POCL_BINARY_REQUIRES_UNIFORM_WORK_GROUPS;
  flags |= ((uint64_t)state->output_type << 32);
  BUFFER_STORE (flags, uint64_t);

  unsigned char *root_entries_save = buffer;
  // to be replaced with actual number of saved entries later
  BUFFER_STORE (0, uint32_t);

  memcpy(buffer, program->build_hash[device_i], sizeof(SHA1_digest_t));
  buffer += sizeof(SHA1_digest_t);
  BUFFER_STORE (program->global_var_total_size[device_i], uint64_t);
  assert(buffer < end_of_buffer);

  unsigned actually_serialized_entries = 0;
  if (dev->num_serialize_entries == 0)
  {
    dev->num_serialize_entries = NUM_DEFAULT_ENTRIES;
    dev->serialize_entries = DEFAULT_ENTRIES;
  }
  for (i = 0; i < dev->num_serialize_entries; ++i)
  {
    unsigned char *saved_b = buffer;
    BUFFER_STORE(0, uint64_t); // size of the following binaries;
    char temp[POCL_MAX_PATHNAME_LENGTH];
    strcpy(temp, basedir);
    strcat(temp, dev->serialize_entries[i]);
    POCL_MSG_PRINT_INFO ("serializing %s\n", temp);
    unsigned char* new_buffer = recursively_serialize_path (temp, basedir_len, buffer);
    uint64_t size = new_buffer - buffer;
    buffer = saved_b;
    if (size > 0) {
      BUFFER_STORE (size, uint64_t);
      buffer = new_buffer;
      ++actually_serialized_entries;
    }
  }
  unsigned char* temp = buffer;
  buffer = root_entries_save;
  BUFFER_STORE (actually_serialized_entries, uint32_t);
  buffer = temp;


  for (i=0; i < num_kernels; i++)
    {
      buffer = pocl_binary_serialize_kernel_to_buffer
                 (program, &program->kernel_meta[i], device_i, buffer);
      assert(buffer <= end_of_buffer);
    }

  if (size)
    *size = (buffer - start);
  return CL_SUCCESS;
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
    dev->num_serialize_entries = NUM_DEFAULT_ENTRIES;
    dev->serialize_entries = DEFAULT_ENTRIES;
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

#define MAX_BINARY_SIZE (256 << 20)

size_t
pocl_binary_sizeof_binary(cl_program program, unsigned device_i)
{
  if (program->pocl_binary_sizes[device_i])
    return program->pocl_binary_sizes[device_i];

  assert(program->pocl_binaries[device_i] == NULL);
  /* dumb solution, but
       * 1) it's simple,
       * 2) we'll likely need the binary itself soon anyway,
       * 3) memory is COW these days.. */
  size_t res = 0;
  unsigned char *temp_buf = malloc (MAX_BINARY_SIZE);
  if (!temp_buf)
    return 0;
  program->pocl_binaries[device_i] = temp_buf;
  program->pocl_binary_sizes[device_i] = MAX_BINARY_SIZE;

  if (pocl_binary_serialize(program, device_i, &res) != CL_SUCCESS)
    {
      POCL_MEM_FREE(program->pocl_binaries[device_i]);
      program->pocl_binary_sizes[device_i] = 0;
      return 0;
    }

  unsigned char *binary = realloc (temp_buf, res);
  program->pocl_binaries[device_i] = binary ? binary : temp_buf;
  program->pocl_binary_sizes[device_i] = res;
  return res;

}

/***********************************************************/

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
