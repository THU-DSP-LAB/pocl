static int
pocl_cuda_build_cuda_builtins (cl_program program, cl_uint device_i)
{
  POCL_MSG_PRINT_CUDA ("preparing CUDA builtin kernels\n");
  cl_device_id dev = program->devices[device_i];
  pocl_cuda_device_data_t *ddata = (pocl_cuda_device_data_t *)dev->data;
  /* these only need to be built once per device */
  if (ddata->cuda_builtin_kernels_built)
    {
      POCL_MSG_PRINT_CUDA ("CUDA builtin kernels already built\n");
      return 0;
    }

  int have_sm70 = (ddata->sm >= 70);

  uint64_t builtins_file_len = 0;
  char *builtins_file = NULL;
  char builtin_path[POCL_MAX_PATHNAME_LENGTH];

  char filename[64];
  filename[0] = '/';
  pocl_str_tolower (filename + 1, dev->ops->device_name);
  strcat (filename, "/");
  if (have_sm70)
    strcat (filename, "builtins_sm70.ptx");
  else
    strcat (filename, "builtins_sm50.ptx");

  pocl_get_srcdir_or_datadir (builtin_path, "/lib/CL/devices", "", filename);

  if (pocl_read_file (builtin_path, &builtins_file, &builtins_file_len) < 0)
    {
      POCL_MSG_ERR ("can't read cuda builtins from file %s\n", builtin_path);
      return -1;
    }

  CUresult res;
  CUfunction ff;
  CUmodule mod;
  res = cuModuleLoadData (&mod, builtins_file);
  if (CUDA_CHECK_ERROR (res, "cuModuleLoadData CudaBuiltinKernelsPTX"))
    return -1;

  memset (&ddata->cuda_builtin_kernels_program, 0,
          sizeof (pocl_cuda_program_data_t));
  ddata->cuda_builtin_kernels_program.module = mod;
  ddata->cuda_builtin_kernels_program.module_offsets = mod; // TODO fix this

  static size_t cuda_builtin_kernel_zero_alignments[20] = { 0 };

  res = cuModuleGetFunction (&ff, mod, "pocl_mul_i32");
  if (CUDA_CHECK_ERROR (res, "cuModuleGetFunction  pocl_mul_i32"))
    return -1;
  ddata->cuda_builtin_kernels_data[0].kernel = ff;
  ddata->cuda_builtin_kernels_data[0].kernel_offsets = ff; // TODO fix this
  ddata->cuda_builtin_kernels_data[0].alignments
      = cuda_builtin_kernel_zero_alignments;
  ddata->cuda_builtin_kernels_data[0].alignment_capacity
      = sizeof (cuda_builtin_kernel_zero_alignments) / sizeof (cuda_builtin_kernel_zero_alignments[0]);
  ddata->cuda_builtin_kernels_data[0].refcount = 1;

  res = cuModuleGetFunction (&ff, mod, "pocl_add_i32");
  if (CUDA_CHECK_ERROR (res, "cuModuleGetFunction  pocl_add_i32"))
    return -1;
  ddata->cuda_builtin_kernels_data[1].kernel = ff;
  ddata->cuda_builtin_kernels_data[1].kernel_offsets = ff; // TODO fix this
  ddata->cuda_builtin_kernels_data[1].alignments
      = cuda_builtin_kernel_zero_alignments;
  ddata->cuda_builtin_kernels_data[1].alignment_capacity
      = sizeof (cuda_builtin_kernel_zero_alignments) / sizeof (cuda_builtin_kernel_zero_alignments[0]);
  ddata->cuda_builtin_kernels_data[1].refcount = 1;

  res = cuModuleGetFunction (&ff, mod, "pocl_dnn_conv2d_int8_relu");
  if (CUDA_CHECK_ERROR (res, "cuModuleGetFunction  pocl_dnn_conv2d_int8_relu"))
    return -1;
  ddata->cuda_builtin_kernels_data[2].kernel = ff;
  ddata->cuda_builtin_kernels_data[2].kernel_offsets = ff; // TODO fix this
  ddata->cuda_builtin_kernels_data[2].alignments
      = cuda_builtin_kernel_zero_alignments;
  ddata->cuda_builtin_kernels_data[2].alignment_capacity
      = sizeof (cuda_builtin_kernel_zero_alignments) / sizeof (cuda_builtin_kernel_zero_alignments[0]);
  ddata->cuda_builtin_kernels_data[2].refcount = 1;

  res = cuModuleGetFunction (&ff, mod, "pocl_sgemm_local_f32");
  if (CUDA_CHECK_ERROR (res, "cuModuleGetFunction  pocl_sgemm_local_f32"))
    return -1;
  ddata->cuda_builtin_kernels_data[3].kernel = ff;
  ddata->cuda_builtin_kernels_data[3].kernel_offsets = ff; // TODO fix this
  // 3 pointers, 3 unsigned
  static size_t sgemm_local_alignments[] = {0, 0, 0, 4, 4, 4,};
  ddata->cuda_builtin_kernels_data[3].alignments = sgemm_local_alignments;
  ddata->cuda_builtin_kernels_data[3].alignment_capacity
      = sizeof (sgemm_local_alignments) / sizeof (sgemm_local_alignments[0]);
  ddata->cuda_builtin_kernels_data[3].refcount = 1;

  if (have_sm70)
  {
    res = cuModuleGetFunction (&ff, mod, "pocl_sgemm_tensor_f16f16f32");
    if (CUDA_CHECK_ERROR (res,
                          "cuModuleGetFunction  pocl_sgemm_tensor_f16f16f32"))
      return -1;
    ddata->cuda_builtin_kernels_data[4].kernel = ff;
    ddata->cuda_builtin_kernels_data[4].kernel_offsets = ff; // TODO fix this
    // 3 pointers, 3 unsigned
    static size_t sgemm_tensor_alignments[] = { 0, 0, 0, 4, 4, 4 };
    ddata->cuda_builtin_kernels_data[4].alignments = sgemm_tensor_alignments;
    ddata->cuda_builtin_kernels_data[4].alignment_capacity
      = sizeof (sgemm_tensor_alignments) / sizeof (sgemm_tensor_alignments[0]);
  ddata->cuda_builtin_kernels_data[4].refcount = 1;

    res = cuModuleGetFunction (&ff, mod, "pocl_sgemm_scale_tensor_f16f16f32");
    if (CUDA_CHECK_ERROR (
            res, "cuModuleGetFunction  pocl_sgemm_scale_tensor_f16f16f32"))
      return -1;
    ddata->cuda_builtin_kernels_data[5].kernel = ff;
    ddata->cuda_builtin_kernels_data[5].kernel_offsets = ff; // TODO fix this
    // 3 pointers, 3 unsigned, 2 floats
    static size_t sgemm_tensor_scale_alignments[] = { 0, 0, 0, 4, 4, 4, 4, 4 };
    ddata->cuda_builtin_kernels_data[5].alignments
        = sgemm_tensor_scale_alignments;
    ddata->cuda_builtin_kernels_data[5].alignment_capacity
      = sizeof (sgemm_tensor_scale_alignments) / sizeof (sgemm_tensor_scale_alignments[0]);
  ddata->cuda_builtin_kernels_data[5].refcount = 1;
  }
  ddata->cuda_builtin_kernels_built = CL_TRUE;
  return 0;
}


int
pocl_cuda_build_builtin (cl_program program, cl_uint device_i)
{
  if (pocl_cuda_build_cuda_builtins (program, device_i) != 0)
    {
      POCL_MSG_ERR ("pocl-cuda: failed to build CUDA builtin kernels\n");
      return -1;
    }

  if (pocl_driver_build_opencl_builtins (program, device_i) != 0)
    {
      POCL_MSG_ERR ("pocl-cuda: failed to build OpenCL builtin kernels\n");
      return -1;
    }

  return 0;
}

static pocl_ptx_gen_result_t
pocl_cuda_prepare_ptx (const pocl_ptx_gen_options_t *options)
{
  if (!options->cached_ptx || options->typed_profile)
    return pocl_ptx_gen (options);

  void *alignments = NULL;
  const int status = pocl_cuda_create_alignments (
      options->llvm_module, options->program, &alignments);
  if (status != CL_SUCCESS)
    {
      POCL_MSG_ERR ("pocl-cuda: failed to create Alignments from BC\n");
      return (pocl_ptx_gen_result_t){ CL_BUILD_PROGRAM_FAILURE, NULL };
    }
  return (pocl_ptx_gen_result_t){ CL_SUCCESS, alignments };
}

typedef struct
{
  CUresult status;
  CUmodule module;
} pocl_cuda_module_load;

#ifdef POCL_DEBUG_MESSAGES
static pocl_cuda_module_load
pocl_cuda_load_debug_ptx (const char *path)
{
  const size_t log_capacity = 4096;
  char *content = NULL;
  uint64_t content_size = 0;

  if (pocl_read_file (path, &content, &content_size) || content_size == 0)
    {
      free (content);
      POCL_MSG_ERR ("failed to read PTX file: %s\n", path);
      return (pocl_cuda_module_load){ CUDA_ERROR_INVALID_IMAGE, NULL };
    }

  char *log = malloc (log_capacity);
  if (log == NULL)
    {
      free (content);
      POCL_MSG_ERR ("unable to allocate CUDA JIT log\n");
      return (pocl_cuda_module_load){ CUDA_ERROR_OUT_OF_MEMORY, NULL };
    }

  CUjit_option opt[]
      = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
  void *val[] = { log, (void *)(uintptr_t)log_capacity };
  CUmodule module = NULL;
  const CUresult result = cuModuleLoadDataEx (
      &module, content, sizeof (opt) / sizeof (opt[0]), opt, val);

  if ((uintptr_t)val[1] > 0 || result != CUDA_SUCCESS)
    POCL_MSG_PRINT_CUDA ("cuModuleLoadDataEx(%s) log: %s\n", path, log);

  free (content);
  free (log);
  return (pocl_cuda_module_load){ result, module };
}
#endif

static pocl_cuda_module_load
pocl_cuda_load_ptx (const char *path)
{
#ifdef POCL_DEBUG_MESSAGES
  if (pocl_debug_messages_filter & POCL_DEBUG_FLAG_CUDA)
    return pocl_cuda_load_debug_ptx (path);
#endif
  CUmodule module = NULL;
  const CUresult result = cuModuleLoad (&module, path);
  return (pocl_cuda_module_load){ result, module };
}

static pocl_cuda_module_load
pocl_cuda_load_program (const char *path, pocl_typed_kernels *typed)
{
  const pocl_cuda_module_load loaded = pocl_cuda_load_ptx (path);
  CUresult status = loaded.status;
#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
  if (status == CUDA_SUCCESS)
    status = (CUresult)pocl_cuda_install_typed_kernels (
        typed, loaded.module, pocl_cuda_install_typed_kernel);
#endif
  pocl_cuda_free_typed_kernels (typed);
  return (pocl_cuda_module_load){ status, loaded.module };
}

typedef struct
{
  cl_int status;
  CUdeviceptr address;
  size_t bytes;
  cl_bool present;
} pocl_cuda_program_region;

static pocl_cuda_program_region
pocl_cuda_query_program_region (CUmodule module, const char *name)
{
  CUdeviceptr address = 0;
  size_t bytes = 0;
  const CUresult status = cuModuleGetGlobal (&address, &bytes, module, name);
  if (status == CUDA_ERROR_NOT_FOUND)
    return (pocl_cuda_program_region){ CL_SUCCESS, 0, 0, CL_FALSE };
  if (CUDA_CHECK_ERROR (status, "cuModuleGetGlobal"))
    return (pocl_cuda_program_region){ CL_BUILD_PROGRAM_FAILURE, 0, 0, CL_FALSE };
  return (pocl_cuda_program_region){ CL_SUCCESS, address, bytes, CL_TRUE };
}

static pocl_cuda_program_region
pocl_cuda_query_printf_buffer (cl_device_id device, CUmodule module)
{
  if (!device->device_side_printf)
    return (pocl_cuda_program_region){ CL_SUCCESS, 0, 0, CL_FALSE };

  const pocl_cuda_program_region region
      = pocl_cuda_query_program_region (module, POCL_CUDA_PRINTF_BUFFER);
  if (region.present && region.bytes != device->printf_buffer_size + sizeof (pocl_cuda_printf_header))
    {
      POCL_MSG_ERR ("[CUDA] buffered printf symbol has an unexpected size\n");
      return (pocl_cuda_program_region){ CL_BUILD_PROGRAM_FAILURE, 0, 0, CL_FALSE };
    }
  return region;
}

static cl_int
pocl_cuda_publish_program_data (cl_program program, unsigned device_i,
                                const pocl_cuda_program_data_t *candidate)
{
  pocl_cuda_program_data_t *pdata = calloc (1, sizeof (*pdata));
  if (!pdata)
    return CL_OUT_OF_HOST_MEMORY;
  const pocl_cuda_resource_api api = {
    candidate->module_offsets, cuModuleGetFunction, cuFuncGetAttribute
  };
  cl_int result = pocl_cuda_refresh_local_sizes (program, device_i, &api);
  if (result != CL_SUCCESS)
    {
      free (pdata);
      return result;
    }
  *pdata = *candidate;
  if (pdata->printf_buffer)
    POCL_INIT_LOCK (pdata->printf_lock);
  program->data[device_i] = pdata;
  return CL_SUCCESS;
}

static cl_int
pocl_cuda_post_build_locked (cl_program program, unsigned device_i,
                             pocl_cuda_device_data_t *ddata)
{
  cl_device_id device = program->devices[device_i];
  void *llvm_ir = program->llvm_irs[device_i];
  char program_bc[POCL_MAX_PATHNAME_LENGTH];
  pocl_cache_program_bc_path (program_bc, program, device_i);

  char ofs_ptx_filename[POCL_MAX_PATHNAME_LENGTH];
  strcpy (ofs_ptx_filename, program_bc);
  strncat (ofs_ptx_filename, ".Ofs.ptx", POCL_MAX_PATHNAME_LENGTH - 1);

  assert (llvm_ir);
  cl_int result = pocl_cuda_define_sub_group_size (llvm_ir, program, ddata->warp_size);
  if (result != CL_SUCCESS)
    return result;
  result = pocl_llvm_run_passes_on_program (program, device_i);
  if (result != CL_SUCCESS)
    return result;

  const pocl_ptx_gen_options_t options = {
    .device = device,
    .program = program,
    .llvm_module = llvm_ir,
    .ptx_filename = ofs_ptx_filename,
    .ptx_version = ddata->ptx,
    .cached_ptx = pocl_exists (ofs_ptx_filename),
    .typed_profile = ddata->typed_kernel_profile,
    .flush_denorms = program->device_state[device_i].flush_denorms,
    .libdevice_path = ddata->libdevice,
  };
  const pocl_ptx_gen_result_t prepared = pocl_cuda_prepare_ptx (&options);
  if (prepared.status != CL_SUCCESS)
    return prepared.status;

  const pocl_cuda_module_load loaded
      = pocl_cuda_load_program (ofs_ptx_filename, prepared.typed_kernels);
  result = CL_BUILD_PROGRAM_FAILURE;
  if (CUDA_CHECK_ERROR (loaded.status, "load PTX"))
    goto ERROR_CLEANUP;

  const pocl_cuda_program_region constant = pocl_cuda_query_program_region (
      loaded.module, "_constant_memory_region_");
  if (constant.status != CL_SUCCESS)
    goto ERROR_CLEANUP;

  size_t global_storage_bytes = 0;
  result = pocl_cuda_measure_global_storage (llvm_ir, device, &global_storage_bytes);
  if (result != CL_SUCCESS)
    goto ERROR_CLEANUP;
  const pocl_cuda_program_region printf_buffer
      = pocl_cuda_query_printf_buffer (device, loaded.module);
  result = printf_buffer.status;
  if (result != CL_SUCCESS)
    goto ERROR_CLEANUP;
  const pocl_cuda_program_data_t candidate = {
    .module_offsets = loaded.module,
    .constant_mem_base_offsets = constant.address,
    .constant_mem_size_offsets = constant.bytes,
    .align_map_offsets = prepared.alignment_map,
    .printf_buffer = printf_buffer.address,
    .printf_buffer_size = printf_buffer.bytes,
  };
  result = pocl_cuda_publish_program_data (program, device_i, &candidate);
  if (result != CL_SUCCESS)
    goto ERROR_CLEANUP;
  program->global_var_total_size[device_i] = global_storage_bytes;
  return result;

ERROR_CLEANUP:
  if (loaded.module != NULL)
    CUDA_CHECK_ERROR (cuModuleUnload (loaded.module),
                      "cuModuleUnload after program/resource failure");
  pocl_cuda_destroy_alignments (llvm_ir, prepared.alignment_map);
  return result;
}

int
pocl_cuda_post_build_program (cl_program program, cl_uint device_i)
{
  cl_device_id device = program->devices[device_i];
  pocl_cuda_device_data_t *ddata = device->data;
  if (CUDA_CHECK_ERROR (cuCtxSetCurrent (ddata->context), "cuCtxSetCurrent"))
    return CL_OUT_OF_RESOURCES;
  POCL_LOCK (ddata->compile_lock);
  cl_int result = pocl_cuda_post_build_locked (program, device_i, ddata);
  POCL_UNLOCK (ddata->compile_lock);
  return result;
}

int
pocl_cuda_free_program (cl_device_id device, cl_program program,
                        unsigned device_i)
{
  pocl_driver_free_program (device, program, device_i);

  CUresult result;
  pocl_cuda_device_data_t *ddata = (pocl_cuda_device_data_t *)device->data;
  if (program->data[device_i] == NULL)
    return CL_SUCCESS;
  if (CUDA_CHECK_ERROR (cuCtxSetCurrent (ddata->context), "cuCtxSetCurrent"))
    return CL_OUT_OF_RESOURCES;

  pocl_cuda_program_data_t *pdata
      = (pocl_cuda_program_data_t *)program->data[device_i];
  /*
      if (pdata->module)
      {
        result = cuModuleUnload(pdata->module);
        CUDA_CHECK (result, "cuModuleUnload");
        pdata->module = NULL;
      }
  */
  if (pdata->module_offsets)
    {
      result = cuModuleUnload (pdata->module_offsets);
      if (result != CUDA_SUCCESS)
        {
          POCL_MSG_ERR ("cuModuleUnload failed\n");
        }
      pdata->module_offsets = NULL;
    }
  if (pdata->align_map_offsets)
    {
      pocl_cuda_destroy_alignments (program->llvm_irs[device_i],
                                    pdata->align_map_offsets);
      pdata->align_map_offsets = NULL;
    }
  if (pdata->printf_buffer)
    POCL_DESTROY_LOCK (pdata->printf_lock);
  POCL_MEM_FREE (program->data[device_i]);
  return CL_SUCCESS;
}
