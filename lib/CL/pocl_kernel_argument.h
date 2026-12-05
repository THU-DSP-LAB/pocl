/* pocl_kernel_argument.h - kernel argument representation.

   Copyright (c) 2011 Universidad Rey Juan Carlos
                 2011-2019 Pekka Jääskeläinen
                 2023-2024 Pekka Jääskeläinen / Intel Finland Oy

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

#ifndef POCL_KERNEL_ARGUMENT_H
#define POCL_KERNEL_ARGUMENT_H

/* fields for cl_kernel -> has_arg_metadata */
#define POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER  1
#define POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER   2
#define POCL_HAS_KERNEL_ARG_TYPE_NAME          4
#define POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER     8
#define POCL_HAS_KERNEL_ARG_NAME               16
#define POCL_HAS_LEGACY_SPIR_ARG_INFO          32
#define POCL_EXPLICIT_ARG_METADATA            128
#define POCL_OPTIONAL_ARG_METADATA                                            \
  (POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER | POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER \
   | POCL_HAS_KERNEL_ARG_TYPE_NAME | POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER         \
   | POCL_HAS_KERNEL_ARG_NAME)

/* Reserve a bit outside the OpenCL type qualifier flags. A zero type
   qualifier is CL_KERNEL_ARG_TYPE_NONE and is valid metadata. */
#define POCL_ARG_TYPE_QUALIFIER_UNAVAILABLE UINT32_C (0x80000000)

/* pocl specific flag, for "hidden" default queues allocated in each context */
#define CL_QUEUE_HIDDEN (1 << 10)

#define POCL_GVAR_INIT_KERNEL_NAME "pocl.gvar.init"

/* Stores kernel argument data defined by clSetKernelArg(). */
typedef struct pocl_argument {
  size_t size;
  /* The "offset" is used to simplify subbuffer handling.
   * At enqueue time, subbuffers are converted to buffers + offset into them.
   */
  size_t offset;
  void *value;
  /* 1 if this argument has been set by clSetKernelArg. */
  char is_set;
  /* 1 if the argument is read-only according to kernel metadata. So either
   * a buffer with "const" qualifier, or an image with read_only qualifier.  */
  char is_readonly;
  /* 1 if the argument pointer is a raw pointer (SVM, USM or device),
     not a cl_mem handle. */
  char is_raw_ptr;
} pocl_argument;

typedef struct event_node event_node;

/**
 * Enumeration for kernel argument types
 */
typedef enum
{
  POCL_ARG_TYPE_NONE = 0,
  POCL_ARG_TYPE_POINTER = 1,
  POCL_ARG_TYPE_IMAGE = 2,
  POCL_ARG_TYPE_SAMPLER = 3,
  POCL_ARG_TYPE_PIPE = 4,
  POCL_ARG_TYPE_MUTABLE = 0, /* POD type with mutable size, only used by DBKs */
} pocl_argument_type;

#define ARG_IS_LOCAL(a) (a.address_qualifier == CL_KERNEL_ARG_ADDRESS_LOCAL)
#define ARGP_IS_LOCAL(a) (a->address_qualifier == CL_KERNEL_ARG_ADDRESS_LOCAL)

/* Kernel argument metadata. */
typedef struct pocl_argument_info {
  char *type_name;
  char *name;
  cl_kernel_arg_address_qualifier address_qualifier;
  cl_kernel_arg_access_qualifier access_qualifier;
  cl_kernel_arg_type_qualifier type_qualifier;
  pocl_argument_type type;
  unsigned type_size;
  /* Used by the shared signature when fields are known for only some args. */
  cl_uchar metadata;
} pocl_argument_info;

static inline cl_bitfield
pocl_argument_metadata (const pocl_argument_info *arg, cl_bitfield kernel_flags)
{
  if (arg->metadata & POCL_EXPLICIT_ARG_METADATA)
    return arg->metadata & POCL_OPTIONAL_ARG_METADATA;
  kernel_flags &= POCL_OPTIONAL_ARG_METADATA;
  if (!arg->name || !arg->name[0])
    kernel_flags &= ~POCL_HAS_KERNEL_ARG_NAME;
  if (!arg->type_name || !arg->type_name[0])
    kernel_flags &= ~POCL_HAS_KERNEL_ARG_TYPE_NAME;
  if (!arg->address_qualifier)
    kernel_flags &= ~POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER;
  if (!arg->access_qualifier)
    kernel_flags &= ~POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER;
  if (arg->type_qualifier == POCL_ARG_TYPE_QUALIFIER_UNAVAILABLE)
    kernel_flags &= ~POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER;
  return kernel_flags;
}

#endif /* POCL_KERNEL_ARGUMENT_H */
