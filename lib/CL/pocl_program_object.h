/* pocl_program_object.h - program and kernel representation.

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

#ifndef POCL_PROGRAM_OBJECT_H
#define POCL_PROGRAM_OBJECT_H

typedef uint8_t SHA1_digest_t[SHA1_DIGEST_SIZE * 2 + 1];

typedef struct
{
  cl_uint num_locals;
  size_t *local_sizes;
  size_t reqd_wg_size[OPENCL_MAX_DIMENSION];
  size_t reqd_sub_group_size;
  struct pocl_argument_info *arg_info;
  cl_bitfield has_arg_metadata;
} pocl_kernel_device_layout;

typedef struct pocl_kernel_metadata_s
{
  cl_uint num_args;
  /* Extractors fill layout for one device. Multi-device programs move it
     into device_layouts at that device's associated-program index. */
  pocl_kernel_device_layout layout;
  pocl_kernel_device_layout *device_layouts;
  char *name;
  char *attributes;
  /* Multi-device shared arguments borrow strings from the executable slots. */
  struct pocl_argument_info *arg_info;
  cl_bitfield has_arg_metadata;
  size_t wg_size_hint[OPENCL_MAX_DIMENSION];
  char vectypehint[16];

  /* if we know the size of _every_ kernel argument, we store
   * the total size here. see struct _cl_kernel on why */
  size_t total_argument_storage_size;

  /****** subgroups *******/
  /* per-device value for CL_KERNEL_MAX_NUM_SUB_GROUPS */
  size_t *max_subgroups;
  /* per-device value for CL_KERNEL_COMPILE_NUM_SUB_GROUPS */
  size_t *compile_subgroups;

  /****** workgroups *******/
  /* per-device value for CL_KERNEL_WORK_GROUP_SIZE */
  size_t *max_workgroup_size;
  /* per-device value for CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE */
  size_t *preferred_wg_multiple;
  /* per-device value for CL_KERNEL_LOCAL_MEM_SIZE */
  cl_ulong *local_mem_size;
  /* per-device value for CL_KERNEL_PRIVATE_MEM_SIZE */
  cl_ulong *private_mem_size;
  /* per-device value for CL_KERNEL_SPILL_MEM_SIZE_INTEL */
  cl_ulong *spill_mem_size;

  /* per-device array of hashes */
  pocl_kernel_hash_t *build_hash;

  /* enum cl_dbk_id_exp */
  unsigned builtin_kernel_id;
  /* only for defined builtin kernels */
  void *builtin_kernel_attrs;
  /* maximum global work size usable with the kernel.
   * Only applies to builtin kernels */
  size_t_3 builtin_max_global_work;

  /* device-specific METAdata, void* array[program->num_devices] */
  void **data;
} pocl_kernel_metadata_t;

static inline const pocl_kernel_device_layout *
pocl_kernel_layout (const pocl_kernel_metadata_t *meta, unsigned device_i)
{
  return meta->device_layouts ? &meta->device_layouts[device_i] : &meta->layout;
}

#define MAIN_PROGRAM_LOG_SIZE 6400

typedef struct
{
  cl_build_status status;
  cl_program_binary_type input_type;
  cl_program_binary_type output_type;
  unsigned char *input_binary;
  size_t input_size;
  char *options;
  char *effective_options;
  cl_bool input_is_pocl;
  cl_bool input_flush_denorms;
  cl_bool flush_denorms;
  cl_bool requires_uniform_work_groups;
} pocl_program_device_state;

struct _cl_program {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  /* queries */
  cl_context context;
  /* -cl-denorms-are-zero build option */
  /* Enqueue must reject any non-uniform NDRange for this program. */
  cl_bool requires_uniform_work_group_size;

  /* list of devices "associated with the program" (quote from Specs)
   * ... IOW for which we *can* build the program.
   * this is setup once, at clCreateProgramWith{Source,Binaries,...} time */
  cl_device_id *associated_devices;
  cl_uint associated_num_devices;
  /* Stable driver slots alias the associated-device list. All per-device
   * program and kernel arrays use this index, including after subset builds. */
  cl_uint num_devices;
  cl_device_id *devices;

  cl_bool has_binary_inputs;

  /* all the program sources appended together, terminated with a zero */
  char *source;
  /* The options in the last clBuildProgram call for this Program. */
  char *compiler_options;

  /* per-device binaries, in device-specific format */
  size_t *binary_sizes;
  pocl_program_device_state *device_state;
  unsigned char **binaries;

  /* If this is a program with built-in kernels, this is the list of kernel
     names it contains. */
  size_t num_builtin_kernels;
  /* Names of builtin kernels, as array of char*,
   * and also as semicolon-separated string. */
  char **builtin_kernel_names;
  char *concated_builtin_names;
  // relevant only for DefinedBuiltinKernels:
  cl_dbk_id_exp *builtin_kernel_ids;
  void **builtin_kernel_attributes;

  /* Poclcc binary format.  */
  /* per-device poclbinary-format binaries.  */
  size_t *pocl_binary_sizes;
  unsigned char **pocl_binaries;
  /* device-specific data, per each device */
  void **data;

  /* kernel number and the metadata for each kernel */
  size_t num_kernels;
  pocl_kernel_metadata_t *kernel_meta;

  /* list of attached cl_kernel instances */
  cl_kernel kernels;
  /* Per-device program hash after build */
  SHA1_digest_t* build_hash;
  /* Per-device build logs, for the case when we don't yet have the program's cachedir */
  char** build_log;
  /* Per-program build log, for the case when we aren't yet building for devices */
  char main_build_log[MAIN_PROGRAM_LOG_SIZE];
  /* Argument visibility from the build supplying shared kernel metadata. */
  cl_bool metadata_arg_info_visible;
  /* total size of program-scope variables. This depends on alignments
   * & type sizes, hence it is device-dependent */
  size_t *global_var_total_size;
  /* per-device pointer to a llmv::Module instance;
   * optional - for devices which use PoCL's LLVM passes */
  void** llvm_irs;
  /* per-device buffers for storing program-scope vars. Allocated lazily.
   * these are not cl_mem because the Specs explicitly say these are not
   * migrated between devices. */
  void** gvar_storage;

  /* Store SPIR-V binary from clCreateProgramWithIL() */
  char *program_il;
  size_t program_il_size;
  /* for SPIR-V store also specialization constants */
  size_t num_spec_consts;
  cl_uint *spec_const_ids;
  cl_uint *spec_const_sizes;
  uint64_t *spec_const_values;
  char *spec_const_is_set;
};

typedef struct _pocl_ptr_list_node pocl_ptr_list;
struct _pocl_ptr_list_node
{
  void *ptr;
  struct _pocl_ptr_list_node *prev, *next;
};


struct _cl_kernel {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  /* -------- */
  cl_context context;
  cl_program program;
  pocl_kernel_metadata_t *meta;
  /* device-specific data, per each device. This is different from meta->data,
   * as this is per-instance of cl_kernel, while there is just one meta->data
   * for all instances of the kernel of the same name. */
  void **data;
  /* just a convenience pointer to meta->name */
  const char *name;

  /* The kernel arguments that are set with clSetKernelArg().
     These are copied to the command queue command at enqueue. */
  struct pocl_argument *dyn_arguments;

  /* if total_argument_storage_size is known, we preallocate storage for
   * actual kernel arguments here, instead of allocating it by one for
   * each argument separately. The "offsets" store pointers calculated as
   * "dyn_argument_storage + offset-of-argument-N".
   *
   * The pointer to actual value for argument N, used by drivers, is stored
   * in dyn_arguments[N].value; if total_argument_storage_size is not known,
   * the .value must be allocated separately for every argument in
   * clSetKernelArg; if it is known, clSetKernelArg sets the .value to
   * dyn_argument_offsets[N] and copies the value there.
   *
   * We must keep both ways, because not every driver can know kernel
   * argument sizes beforehand.
   */
  char *dyn_argument_storage;
  void **dyn_argument_offsets;

  /* The SVM, USM or device allocations accessed by the kernel which were set
     explicitly using clSetKernelExecInfo(). */
  pocl_ptr_list *indirect_raw_ptrs;
  pocl_kernel_pointer_list *svm_exec_info;
  pocl_kernel_pointer_list *bda_exec_info;

  /* Set to true, in case the kernel might access any of the raw buffers
     indirectly. All USM indirect access flags will set this currently.
     We should ensure at enqueue time that all of the known raw buffers
     will be synchronized to the device. */
  char can_access_all_raw_buffers_indirectly;

  /* for program's linked list of kernels */
  struct _cl_kernel *next;
};

#endif /* POCL_PROGRAM_OBJECT_H */
