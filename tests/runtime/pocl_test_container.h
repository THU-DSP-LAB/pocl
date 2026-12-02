/* Helpers for tests that round-trip genuine PoCL program containers. */
#ifndef POCL_TEST_CONTAINER_H
#define POCL_TEST_CONTAINER_H

#include <CL/cl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The writer stores little-endian integers and a 41-byte build hash. */
enum
{
  POCL_TEST_KERNEL_COUNT = 8 + 8 + 4,
  POCL_TEST_ROOT_COUNT = POCL_TEST_KERNEL_COUNT + 4 + 8,
  POCL_TEST_HEADER_SIZE = POCL_TEST_ROOT_COUNT + 4 + 41 + 8
};

static uint64_t
container_uint (const unsigned char *bytes, unsigned width)
{
  uint64_t value = 0;
  for (unsigned i = 0; i < width; ++i)
    value |= (uint64_t)bytes[i] << (8 * i);
  return value;
}

static unsigned char *
serialize_program (cl_program program, size_t *size)
{
  if (clGetProgramInfo (program, CL_PROGRAM_BINARY_SIZES, sizeof (*size), size,
                        NULL)
          != CL_SUCCESS
      || *size <= POCL_TEST_HEADER_SIZE)
    return NULL;
  unsigned char *bytes = malloc (*size);
  if (!bytes)
    return NULL;
  if (clGetProgramInfo (program, CL_PROGRAM_BINARIES, sizeof (bytes), &bytes,
                        NULL)
          == CL_SUCCESS
      && memcmp (bytes, "poclbin", sizeof ("poclbin")) == 0)
    return bytes;
  free (bytes);
  return NULL;
}

#endif
