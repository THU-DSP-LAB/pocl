/* Collect each executable's kernel interface before running post-build hooks.
 */
typedef struct
{
  size_t count;
  pocl_kernel_metadata_t *kernels;
} kernel_metadata_set;

static cl_int
extract_device_kernel_metadata (cl_program program, cl_uint slot)
{
  if (program->pocl_binaries[slot])
    {
      const size_t count = pocl_binary_get_kernel_count (program, slot);
      if (!count)
        return CL_SUCCESS;
      program->kernel_meta = calloc (count, sizeof (pocl_kernel_metadata_t));
      if (!program->kernel_meta)
        return CL_OUT_OF_HOST_MEMORY;
      program->num_kernels = count;
      return pocl_binary_get_kernels_metadata (program, slot);
    }

  cl_device_id device = program->devices[slot];
  if (device->ops->setup_metadata)
    {
      int status = device->ops->setup_metadata (device, program, slot);
      if (status != 0)
        return status > 0 ? CL_SUCCESS : status;
    }
  return CL_INVALID_BINARY;
}

static size_t
argument_storage_size (const pocl_kernel_metadata_t *meta)
{
  size_t total = 0;
  for (cl_uint i = 0; i < meta->num_args; ++i)
    {
      unsigned size = meta->arg_info[i].type_size;
      if (size == 0)
        return 0;
      size_t alignment = pocl_size_ceil2 (size);
      total = (total + alignment - 1) & ~(alignment - 1);
      total += size;
    }
  return total;
}

static int
compare_kernel_names (const void *left, const void *right)
{
  const pocl_kernel_metadata_t *a = left;
  const pocl_kernel_metadata_t *b = right;
  return strcmp (a->name, b->name);
}

static cl_int
prepare_kernel_slot (cl_program program, pocl_kernel_metadata_t *meta,
                     cl_uint slot)
{
  if (!meta->name || (meta->num_args && !meta->arg_info))
    return CL_INVALID_BINARY;
  if (!meta->layout.num_locals || meta->local_mem_size)
    return CL_SUCCESS;

  /* Some backends report static local memory only through the layout. */
  meta->local_mem_size
      = calloc (program->num_devices, sizeof (*meta->local_mem_size));
  if (!meta->local_mem_size)
    return CL_OUT_OF_HOST_MEMORY;
  for (cl_uint i = 0; i < meta->layout.num_locals; ++i)
    meta->local_mem_size[slot] += meta->layout.local_sizes[i];
  return CL_SUCCESS;
}

static cl_int
prepare_kernel_set (cl_program program, kernel_metadata_set set, cl_uint slot)
{
  if (set.count && !set.kernels)
    return CL_INVALID_BINARY;
  for (size_t i = 0; i < set.count; ++i)
    {
      pocl_kernel_metadata_t *meta = &set.kernels[i];
      if (program->builtin_kernel_attributes)
        {
          free (meta->name);
          meta->name = strdup (program->builtin_kernel_names[i]);
        }
      cl_int err = prepare_kernel_slot (program, meta, slot);
      if (err != CL_SUCCESS)
        return err;
    }

  /* Executables need not enumerate the same kernel names in the same order. */
  if (program->num_devices > 1 && set.count > 1)
    {
      qsort (set.kernels, set.count, sizeof (*set.kernels),
             compare_kernel_names);
      for (size_t i = 1; i < set.count; ++i)
        if (compare_kernel_names (&set.kernels[i - 1], &set.kernels[i]) == 0)
          return CL_INVALID_BINARY;
    }
  return CL_SUCCESS;
}

static cl_bool
argument_signatures_match (const pocl_argument_info *a,
                           const pocl_argument_info *b, cl_bitfield known)
{
  /* Some backends cannot supply sizes or optional argument metadata. */
  return a->type == b->type
         && (!a->type_size || !b->type_size || a->type_size == b->type_size)
         && (a->type != POCL_ARG_TYPE_POINTER || !a->address_qualifier
             || !b->address_qualifier
             || ARGP_IS_LOCAL (a) == ARGP_IS_LOCAL (b))
         && (!(known & POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER)
             || a->address_qualifier == b->address_qualifier)
         && (!(known & POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER)
             || a->access_qualifier == b->access_qualifier)
         && (!(known & POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER)
             || a->type_qualifier == b->type_qualifier)
         && (!(known & POCL_HAS_KERNEL_ARG_NAME)
             || strcmp (a->name, b->name) == 0)
         && (!(known & POCL_HAS_KERNEL_ARG_TYPE_NAME)
             || strcmp (a->type_name, b->type_name) == 0);
}

static cl_bool
kernel_arguments_match (const pocl_kernel_device_layout *device,
                        const pocl_kernel_metadata_t *candidate)
{
  if (!device->arg_info)
    return CL_TRUE;
  for (cl_uint i = 0; i < candidate->num_args; ++i)
    {
      const pocl_argument_info *a = &device->arg_info[i];
      const pocl_argument_info *b = &candidate->arg_info[i];
      cl_bitfield known
          = pocl_argument_metadata (a, device->has_arg_metadata)
            & pocl_argument_metadata (b, candidate->has_arg_metadata);
      if (!argument_signatures_match (a, b, known))
        return CL_FALSE;
    }
  return CL_TRUE;
}

static cl_bool
kernel_signatures_match (const pocl_kernel_metadata_t *a,
                         const pocl_kernel_metadata_t *b, cl_program program)
{
  if (strcmp (a->name, b->name) != 0 || a->num_args != b->num_args)
    return CL_FALSE;
  /* Compare only executable slots. The shared signature can include fields
     supplied by a slot that is being rebuilt. */
  for (cl_uint slot = 0; slot < program->num_devices; ++slot)
    if (pocl_program_device_executable (program, slot)
        && !kernel_arguments_match (&a->device_layouts[slot], b))
      return CL_FALSE;
  return CL_TRUE;
}

static pocl_argument_info
merge_argument_info (pocl_argument_info dst, const pocl_argument_info *src,
                     cl_bitfield known)
{
  if (!dst.metadata)
    dst = *src;
  if (!dst.type_size)
    dst.type_size = src->type_size;
  if (known & POCL_HAS_KERNEL_ARG_NAME)
    dst.name = src->name;
  if (known & POCL_HAS_KERNEL_ARG_TYPE_NAME)
    dst.type_name = src->type_name;
  if (!dst.address_qualifier || (known & POCL_HAS_KERNEL_ARG_ADDRESS_QUALIFIER))
    dst.address_qualifier = src->address_qualifier;
  if (known & POCL_HAS_KERNEL_ARG_ACCESS_QUALIFIER)
    dst.access_qualifier = src->access_qualifier;
  if (known & POCL_HAS_KERNEL_ARG_TYPE_QUALIFIER)
    dst.type_qualifier = src->type_qualifier;
  dst.metadata |= POCL_EXPLICIT_ARG_METADATA | known;
  return dst;
}

static void
merge_layout_arguments (pocl_kernel_metadata_t *meta,
                        const pocl_kernel_device_layout *layout)
{
  meta->has_arg_metadata
      |= layout->has_arg_metadata & POCL_HAS_LEGACY_SPIR_ARG_INFO;
  for (cl_uint i = 0; i < meta->num_args; ++i)
    {
      const pocl_argument_info *arg = &layout->arg_info[i];
      cl_bitfield known = pocl_argument_metadata (arg, layout->has_arg_metadata);
      meta->arg_info[i] = merge_argument_info (meta->arg_info[i], arg, known);
      meta->has_arg_metadata |= known;
    }
}

static void
refresh_shared_kernel_arguments (cl_program program,
                                 pocl_kernel_metadata_t *meta)
{
  if (meta->num_args)
    memset (meta->arg_info, 0, meta->num_args * sizeof (*meta->arg_info));
  meta->has_arg_metadata = 0;
  for (cl_uint slot = 0; slot < program->num_devices; ++slot)
    {
      const pocl_kernel_device_layout *layout = &meta->device_layouts[slot];
      if (pocl_program_device_executable (program, slot)
          && (!meta->num_args || layout->arg_info))
        merge_layout_arguments (meta, layout);
    }
  meta->total_argument_storage_size = argument_storage_size (meta);
}

static cl_bool
slot_argument_info_visible (cl_program program, cl_uint slot)
{
  const char *options = program->device_state[slot].effective_options;
  return !options || strstr (options, "-cl-kernel-arg-info") != NULL;
}

static void
refresh_shared_arguments (cl_program program)
{
  if (program->num_devices == 1)
    return;
  for (size_t i = 0; i < program->num_kernels; ++i)
    refresh_shared_kernel_arguments (program, &program->kernel_meta[i]);
  program->metadata_arg_info_visible = CL_FALSE;
  for (cl_uint slot = 0; slot < program->num_devices; ++slot)
    if (pocl_program_device_executable (program, slot)
        && slot_argument_info_visible (program, slot))
      program->metadata_arg_info_visible = CL_TRUE;
}

static void
move_kernel_slot (pocl_kernel_metadata_t *dst, pocl_kernel_metadata_t *src,
                  cl_uint slot)
{
#define MOVE_SLOT(field)                                                      \
  do                                                                          \
    {                                                                         \
      if (!dst->field)                                                        \
        {                                                                     \
          dst->field = src->field;                                            \
          src->field = NULL;                                                  \
        }                                                                     \
      else                                                                    \
        {                                                                     \
          dst->field[slot] = src->field ? src->field[slot] : 0;               \
          if (src->field)                                                     \
            src->field[slot] = 0;                                             \
        }                                                                     \
    }                                                                         \
  while (0)
  MOVE_SLOT (max_subgroups);
  MOVE_SLOT (compile_subgroups);
  MOVE_SLOT (max_workgroup_size);
  MOVE_SLOT (preferred_wg_multiple);
  MOVE_SLOT (local_mem_size);
  MOVE_SLOT (private_mem_size);
  MOVE_SLOT (spill_mem_size);
  MOVE_SLOT (data);
#undef MOVE_SLOT
}

static cl_int
merge_kernel_set (cl_program program, cl_uint slot, kernel_metadata_set set)
{
  if (program->num_kernels != set.count)
    {
      pocl_append_to_build_log (program, slot,
                                "Kernel counts differ across devices\n");
      return CL_BUILD_PROGRAM_FAILURE;
    }
  for (size_t i = 0; i < set.count; ++i)
    if (!kernel_signatures_match (&program->kernel_meta[i], &set.kernels[i],
                                  program))
      {
        pocl_append_to_build_log (
            program, slot, "Kernel signature mismatch across devices: %s\n",
            set.kernels[i].name);
        return CL_BUILD_PROGRAM_FAILURE;
      }
  for (size_t i = 0; i < set.count; ++i)
    {
      pocl_kernel_metadata_t *dst = &program->kernel_meta[i];
      pocl_kernel_metadata_t *src = &set.kernels[i];
      pocl_kernel_device_layout *layout = &dst->device_layouts[slot];
      if (program->builtin_kernel_names == NULL)
        free (layout->local_sizes);
      *layout = src->layout;
      src->layout.local_sizes = NULL;
      layout->arg_info = src->arg_info;
      layout->has_arg_metadata = src->has_arg_metadata;
      src->arg_info = NULL;
      move_kernel_slot (dst, src, slot);
    }
  return CL_SUCCESS;
}

static cl_int
create_shared_arguments (pocl_kernel_metadata_t *meta, cl_uint count,
                         cl_uint slot)
{
  pocl_kernel_device_layout *layouts = calloc (count, sizeof (*layouts));
  if (!layouts)
    return CL_OUT_OF_HOST_MEMORY;
  pocl_argument_info *shared = NULL;
  if (meta->num_args)
    {
      shared = calloc (meta->num_args, sizeof (*shared));
      if (!shared)
        {
          free (layouts);
          return CL_OUT_OF_HOST_MEMORY;
        }
    }
  layouts[slot] = meta->layout;
  layouts[slot].arg_info = meta->arg_info;
  layouts[slot].has_arg_metadata = meta->has_arg_metadata;
  meta->layout.local_sizes = NULL;
  meta->device_layouts = layouts;
  meta->arg_info = shared;
  return CL_SUCCESS;
}

static cl_int
adopt_kernel_set (cl_program program, cl_uint slot, kernel_metadata_set set)
{
  for (size_t i = 0; i < set.count; ++i)
    {
      pocl_kernel_metadata_t *meta = &set.kernels[i];
      meta->total_argument_storage_size = argument_storage_size (meta);
      if (program->num_devices == 1)
        continue;
      cl_int err = create_shared_arguments (meta, program->num_devices, slot);
      if (err != CL_SUCCESS)
        return err;
    }
  program->num_kernels = set.count;
  program->kernel_meta = set.kernels;
  program->metadata_arg_info_visible
      = slot_argument_info_visible (program, slot);
  return CL_SUCCESS;
}

static cl_int
setup_device_kernel_metadata (cl_program program, cl_uint slot,
                              cl_bool have_signature)
{
  /* Driver callbacks populate the program's metadata fields. Give each
     callback an empty destination while the program build lock is held. */
  kernel_metadata_set shared = { program->num_kernels, program->kernel_meta };
  program->num_kernels = 0;
  program->kernel_meta = NULL;
  cl_int err = extract_device_kernel_metadata (program, slot);
  kernel_metadata_set extracted
      = { program->num_kernels, program->kernel_meta };
  program->num_kernels = shared.count;
  program->kernel_meta = shared.kernels;

  if (err == CL_SUCCESS)
    err = prepare_kernel_set (program, extracted, slot);
  if (err == CL_SUCCESS && !have_signature)
    {
      err = adopt_kernel_set (program, slot, extracted);
      if (err == CL_SUCCESS)
        return CL_SUCCESS;
    }
  else if (err == CL_SUCCESS)
    err = merge_kernel_set (program, slot, extracted);
  else
    pocl_append_to_build_log (
        program, slot, "Could not extract kernel metadata for this device\n");

  if (extracted.kernels)
    for (size_t i = 0; i < extracted.count; ++i)
      pocl_free_kernel_metadata (program, &extracted.kernels[i]);
  free (extracted.kernels);
  return err;
}
