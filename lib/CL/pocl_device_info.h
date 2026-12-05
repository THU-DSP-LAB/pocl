/* pocl_device_info.h - device representation.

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

#ifndef POCL_DEVICE_INFO_H
#define POCL_DEVICE_INFO_H

typedef struct pocl_global_mem_t {
  cl_ulong max_ever_allocated;
  cl_ulong currently_allocated;
  cl_ulong total_alloc_limit;
} pocl_global_mem_t;

#define NUM_OPENCL_IMAGE_TYPES 6

/* typedef for intrinsics replacement function. TODO this is a hack,
 * remove when OpenASIP has memcpy implemented.*/
typedef const char *(*llvm_intrin_replace_fn) (const char *intrin_name,
                                               size_t size);

struct _cl_device_id {
  POCL_ICD_OBJECT
  POCL_OBJECT;
  /* queries */
  cl_device_type type;
  cl_uint vendor_id;
  cl_uint max_compute_units;

  /* for subdevice support */
  cl_device_id parent_device;
  unsigned core_start;
  unsigned core_count;

  cl_uint max_work_item_dimensions;
  /* when enabled, Workgroup LLVM pass will replace all printf() calls
   * with calls to pocl_printf_alloc_stub and recursively change functions to
   * add printf buffer arguments from pocl_context.
   * Currently the pthread/basic devices require this; other devices
   * implement printf their own way. */
  int device_side_printf;
  size_t max_work_item_sizes[3];
  size_t max_work_group_size;
  size_t preferred_wg_size_multiple;
  cl_bool non_uniform_work_group_support;
  cl_bool generic_as_support;
  cl_bool wg_collective_func_support;
  cl_uint preferred_vector_width_char;
  cl_uint preferred_vector_width_short;
  cl_uint preferred_vector_width_int;
  cl_uint preferred_vector_width_long;
  cl_uint preferred_vector_width_float;
  cl_uint preferred_vector_width_double;
  cl_uint preferred_vector_width_half;
  cl_uint native_vector_width_char;
  cl_uint native_vector_width_short;
  cl_uint native_vector_width_int;
  cl_uint native_vector_width_long;
  cl_uint native_vector_width_float;
  cl_uint native_vector_width_double;
  cl_uint native_vector_width_half;
  cl_uint max_clock_frequency;
  cl_uint address_bits;
  cl_ulong max_mem_alloc_size;
  cl_bool image_support;
  cl_uint max_read_image_args;
  cl_uint max_write_image_args;
  cl_uint max_read_write_image_args;
  size_t image2d_max_width;
  size_t image2d_max_height;
  size_t image3d_max_width;
  size_t image3d_max_height;
  size_t image3d_max_depth;
  size_t image_max_buffer_size;
  size_t image_max_array_size;
  cl_uint max_samplers;
  size_t max_parameter_size;
  cl_uint mem_base_addr_align;
  cl_uint min_data_type_align_size;
  cl_device_fp_config half_fp_config;
  cl_device_fp_config single_fp_config;
  cl_device_fp_config double_fp_config;
  cl_device_fp_atomic_capabilities_ext single_fp_atomic_caps;
  cl_device_fp_atomic_capabilities_ext half_fp_atomic_caps;
  cl_device_fp_atomic_capabilities_ext double_fp_atomic_caps;
  cl_device_integer_dot_product_capabilities_khr dot_product_caps;
  cl_device_integer_dot_product_acceleration_properties_khr
    dot_product_accel_props_8bit;
  cl_device_integer_dot_product_acceleration_properties_khr
    dot_product_accel_props_4x8bit;
  cl_device_kernel_clock_capabilities_khr kernel_clock_caps;
  cl_device_mem_cache_type global_mem_cache_type;
  cl_uint global_mem_cacheline_size;
  cl_ulong global_mem_cache_size;
  cl_ulong global_mem_size;
  size_t global_var_pref_size;
  size_t global_var_max_size;
  cl_ulong max_constant_buffer_size;
  cl_uint max_constant_args;
  cl_device_local_mem_type local_mem_type;
  cl_ulong local_mem_size;
  cl_bool error_correction_support;
  cl_bool host_unified_memory;
  size_t profiling_timer_resolution;
  cl_bool endian_little;
  cl_bool *available;
  cl_bool compiler_available;
  cl_bool linker_available;
  /* Is the target a Single Program Multiple Data machine? If not,
     we need to generate work-item loops to execute all the work-items
     in the WG. For SPMD machines, the hardware spawns the WIs. */
  cl_bool spmd;

  /**
   * The device uses an HSA-like kernel ABI with a single argument buffer as
   * an input.
   */
  cl_bool arg_buffer_launcher;

  /**
   * The device uses a grid launcher which iterates through the whole
   * index space.
   */
  cl_bool grid_launcher;

  /* The Workgroup pass creates launcher functions and replaces work-item
     placeholder global variables (e.g. _local_size_, _global_offset_ etc) with
     loads from the context struct passed as a kernel argument. This flag
     enables or disables this pass. */
  cl_bool run_workgroup_pass;
  /* The program scope variable pass takes program-scope variables and replaces
     them by references into a buffer, and creates an initializer kernel. */
  cl_bool run_program_scope_variables_pass;
  /* Some architectures (x86) trap when encountering undefined behavior (UB)
   * of div/rem, and have no way to disable this behavior. ARM has optional
   * trapping, and RISC-V has mandatory non-trapping. OpenCL explicitly
   * forbids raising exceptions on division for any values that trigger UB.
   * This pass adds checks of input operands to div/rem so that UB is
   * never triggered. */
  cl_bool run_sanitize_divrem_pass;

  /* If CL_TRUE, pocl_llvm_build_program will ignore pocl's OpenCL headers
   * that perform built-in renames during OpenCL C build and relies on
   * Clang's OpenCL header augmented with extra declarations in
   * _clang_opencl.h. For most drivers, this should default to CL_FALSE. */
  cl_bool use_only_clang_opencl_headers;
  /* device supports command buffer execution natively, meaning pocl does
   * not need to split the command buffer into individual commands in the
   * clEnqueueCommandBuffer time. */
  cl_bool native_command_buffers;
  cl_device_exec_capabilities execution_capabilities;
  cl_platform_id platform;
  cl_uint max_sub_devices;
  size_t num_partition_properties;
  cl_device_partition_property *partition_properties;
  size_t num_partition_types;
  cl_device_partition_property *partition_type;
  size_t printf_buffer_size;
  const char *short_name;
  const char *long_name;

  const char *vendor;
  const char *driver_version;
  const char *profile;
  const char *extensions;

  /* these are Device versions, not OpenCL C versions */
  const char *version;
  unsigned version_as_int;  /* e.g. 200 */
  cl_version version_as_cl; /* cl_version format */

  /* highest OpenCL C version supported by the compiler */
  const char *opencl_c_version_as_opt;
  cl_version opencl_c_version_as_cl;
  /* Holds data specifically unique to each device type,
   * needed for internal device functions. */
  void *data;

  const char* llvm_target_triplet; /* the llvm target triplet to use */
  const char* kernellib_name;      /* bitcode kernel library name */
  const char* kernellib_fallback_name; /* bitcode kernel fallback library name */
  const char* kernellib_subdir; /* bitcode kernel library subdir */
  const char* llvm_cpu; /* the llvm CPU variant to use */
  const char *llvm_abi; /* the ABI to use */
  const char* llvm_fp_contract_mode; /* the floating point contract mde to use */
  /* function to replace intrinsic at linking stage */
  llvm_intrin_replace_fn llvm_intrin_replace;

  /* A running number (starting from zero) across all the device instances.
     Used for indexing arrays in data structures with device specific
     entries. */
  int dev_id;
  /* Identifier for a physical device global memory. */
  int global_mem_id;
  /* Pointer to an accounting struct for global memory */
  pocl_global_mem_t *global_memory;
  /* Does the device have 64bit longs */
  int has_64bit_long;
  /* Does the device set the event times in update_event() callback ?
   * if zero, the default event change handlers set the event times based on
   * the host's system time (pocl_gettimemono_ns). */
  int has_own_timer;

  /* whether this device supports OpenGL / EGL interop */
  int has_gl_interop;

  /* Convert automatic local variables to kernel arguments? */
  pocl_autolocals_to_args_strategy autolocals_to_args;
  /* Allocate local buffers device side in the work-group launcher instead of
     having a disjoint physical local memory per work-group or having the
     runtime/driver allocate the local space. */
  int device_alloca_locals;

  /* Optional property. If the device uses stack for work-item context data and
   * has limited stack size, this property can be used to guide the work-group
   * size computation selection to take the stack size in account. It should
   * be set to the maximum number of bytes that can be stored on the stack.
   *
   * If the property is zero, the work-group size computation is only limited
   * by device's max_work_group_size property, and PoCL assumes the device's
   * compiler can always handle the work-item context data correctly. */
  size_t work_group_stack_size;

  /* If > 0, specialized versions of the work-group functions are generated
     which assume each grid dimension is of at most the given width. This
     assumption can be then taken in account in IR optimization and codegen
     to reduce address computation overheads etc. */
  size_t grid_width_specialization_limit;

  /* Device-specific linker flags that should be appended to the clang's
     argument list for a final linkage call when producing the final binary
     that can be uploaded to the device using the default LLVM-based
     codegen. The final entry in the list must be NULL.

     The flags will be added after the following command line:
     clang -o final.bin input.obj [flags]
  */
  const char **final_linkage_flags;

  /* Auxiliary functions required by the device binary which should
     be retained across the kernel compilation unused code pruning
     process. */
  const char **device_aux_functions;

  /* semicolon separated list of builtin kernels*/
  char *builtin_kernel_list;
  unsigned num_builtin_kernels;
  /* relative path to file with OpenCL sources of the builtin kernels */
  const char* builtins_sources_path;

  /* list of extra filenames or directories to serialize, from
   * the program's directory in pocl cache. By default
   * "program.bc" is serialized so that shouldn't be included here.
   * Useful for adding extra files not related to any particular kernel
   * (which have their own subdirectories in program's cache dir). */
  const char **serialize_entries;
  unsigned num_serialize_entries;

  /* The target specific IDs for the different OpenCL address spaces. */
  unsigned global_as_id;
  unsigned local_as_id;
  unsigned constant_as_id;

  /* optional device property for devices using PoCL's LLVM stack.
   * if nonzero, functions with arguments larger than
   * this will be force-inlined.
   */
  unsigned native_vector_width_in_bits;

  /* The address space where the argument data is passed. */
  unsigned args_as_id;

  /* The address space where the grid context data is passed. */
  unsigned context_as_id;

  /* Set to >0 if the device supports SVM.
   * When creating context with multiple devices, the device with
   * largest priority will have the responsibility of allocating
   * shared buffers residing in Shared Virtual Memory areas.
   * This allows using both CPU and HSA for SVM allocations,
   * with HSA having priority in multi-device context */
  cl_uint svm_allocation_priority;

  /* OpenCL 2.0 properties */
  cl_device_svm_capabilities svm_caps;
  cl_uint max_events;
  cl_uint max_queues;
  cl_uint max_pipe_args;
  cl_uint max_pipe_active_res;
  cl_uint max_pipe_packet_size;
  cl_uint dev_queue_pref_size;
  cl_uint dev_queue_max_size;
  cl_command_queue_properties on_dev_queue_props;
  cl_command_queue_properties on_host_queue_props;
  cl_bool mutable_host_queue_properties;
  cl_bool binary_semaphores;
  cl_bool opaque_fd_semaphores;
  cl_bool bda_single_device;
  cl_bool bda_isolated_devices;
  /* OpenCL 2.1 */

  cl_uint max_num_sub_groups;
  cl_bool sub_group_independent_forward_progress;

  /* image formats supported by the device, per image type */
  const cl_image_format *image_formats[NUM_OPENCL_IMAGE_TYPES];
  /* Optional explicit kernel read-write subset for each image type. */
  const cl_image_format *image_rw_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_uint num_image_formats[NUM_OPENCL_IMAGE_TYPES];
  cl_uint num_image_rw_formats[NUM_OPENCL_IMAGE_TYPES];

  /* Device operations, shared among devices of the same type */
  struct pocl_device_ops *ops;

  /* cl_khr_il_program / CL_DEVICE_IL_VERSION, this only includes SPIR-V
   * NOTE: this must be kept ordered from highest to lowest version */
  const char *supported_spir_versions;
  const char *supported_spir_v_versions;
  cl_bool spirv_optnone_supported;
  /* list of supported SPIRV extensions in the form:
   * +SPV_KHR_linkonce_odr,+SPV_KHR_shader_clock,... */
  const char *supported_spirv_extensions;

  /* OpenCL 3.0 properties */

  /* list of compiler features, e.g. __opencl_c_fp64 */
  const char *features;

  cl_device_atomic_capabilities atomic_memory_capabilities;
  cl_device_atomic_capabilities atomic_fence_capabilities;

  const char *version_of_latest_passed_cts;

  cl_bool pipe_support;

  /* extensions as listed in device->extensions,
   * but with version */
  size_t num_extensions_with_version;
  const cl_name_version *extensions_with_version;

  /* ILs and their versions supported by
   * the compiler of the device */
  size_t num_ils_with_version;
  const cl_name_version *ils_with_version;

  /* list of builtin kernels as in device->builtin_kernel_list,
   * but with their versions */
  cl_name_version *builtin_kernels_with_version;

  /* OpenCL C language versions supported by the device compiler */
  size_t num_opencl_c_with_version;
  const cl_name_version *opencl_c_with_version;

  /* OpenCL C features supported by the device compiler */
  size_t num_opencl_features_with_version;
  const cl_name_version *opencl_features_with_version;

  /* cl_khr_spirv_queries */
  size_t num_spirv_extended_instruction_sets;
  const char **spirv_extended_instruction_sets;

  size_t num_spirv_extensions;
  const char **spirv_extensions;

  size_t num_spirv_capabilities;
  const cl_uint *spirv_capabilities;

  /* cl_intel_unified_shared_memory */
  cl_device_unified_shared_memory_capabilities_intel host_usm_capabs;
  cl_device_unified_shared_memory_capabilities_intel device_usm_capabs;
  cl_device_unified_shared_memory_capabilities_intel single_shared_usm_capabs;
  cl_device_unified_shared_memory_capabilities_intel cross_shared_usm_capabs;
  cl_device_unified_shared_memory_capabilities_intel system_shared_usm_capabs;

  // cl_khr_device_uuid
  cl_uchar device_uuid[CL_UUID_SIZE_KHR];
  cl_uchar driver_uuid[CL_UUID_SIZE_KHR];
  cl_bool luid_is_valid;
  cl_uint device_node_mask;
  cl_uchar device_luid[CL_LUID_SIZE_KHR];

  /* cl_khr_pci_bus_info */
  cl_device_pci_bus_info_khr pci_bus_info;
  cl_bool has_pci_bus_info;

  /* command buffer related properties */
  cl_bool cmdbuf_khr_1_0;
  cl_mutable_dispatch_fields_khr cmdbuf_mutable_dispatch_capabilities;
  cl_command_queue_properties cmdbuf_supported_properties;
  cl_command_queue_properties cmdbuf_required_properties;
  cl_device_command_buffer_capabilities_khr cmdbuf_capabilities;

  struct _cl_device_id *next;
};

#define DEVICE_SVM_FINEGR(dev) (dev->svm_caps & (CL_DEVICE_SVM_FINE_GRAIN_BUFFER \
                                              | CL_DEVICE_SVM_FINE_GRAIN_SYSTEM))
#define DEVICE_SVM_ATOM(dev) (dev->svm_caps & CL_DEVICE_SVM_ATOMICS)

#define DEVICE_IS_SVM_CAPABLE(dev)                                            \
  (dev->svm_caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)

#define DEVICE_MMAP_IS_NOP(dev) (DEVICE_SVM_FINEGR(dev) && DEVICE_SVM_ATOM(dev))

#define CHECK_DEVICE_AVAIL_RET(dev)                                           \
  if (*(dev->available) == CL_FALSE)                                          \
    {                                                                         \
      POCL_MSG_ERR ("This cl_device is not available.\n");                    \
      return CL_INVALID_DEVICE;                                               \
    }
#define CHECK_DEVICE_AVAIL_RETV(dev)                                          \
  if (*(dev->available) == CL_FALSE)                                          \
    {                                                                         \
      POCL_MSG_ERR ("This cl_device is not available.\n");                    \
      return;                                                                 \
    }

#define OPENCL_MAX_DIMENSION 3
#ifndef HAVE_SIZE_T_3
#define HAVE_SIZE_T_3
typedef struct
{
  size_t size[3];
} size_t_3;
#endif

#endif /* POCL_DEVICE_INFO_H */
