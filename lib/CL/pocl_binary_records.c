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

/* The same file walker validates the complete payload before any cache
 * writes, then extracts the validated records when a base path is supplied. */
cl_int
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
      if (io.program_bc && path_len == sizeof (pocl_binary_program_bc_entry) - 1
          && memcmp (path_bytes, pocl_binary_program_bc_entry, path_len) == 0)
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

int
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

cl_int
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
