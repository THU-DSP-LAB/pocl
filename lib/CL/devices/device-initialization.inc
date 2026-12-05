cl_int
pocl_uninit_devices ()
{
  cl_int retval = CL_SUCCESS;

  POCL_LOCK (pocl_init_lock);
  if ((!devices_active) || (POCL_ATOMIC_LOAD (pocl_num_devices) == 0))
    goto FINISH;

  POCL_MSG_PRINT_GENERAL ("UNINIT all devices\n");

  pocl_event_tracing_finish ();
  pocl_async_callback_finish ();

  unsigned i, j;
  cl_device_id device = pocl_devices;

  cl_device_id d;
  for (i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    {
      if (pocl_devices_init_ops[i] == NULL)
        continue;
      assert (pocl_device_ops[i].init);

      j = 0;
      LL_FOREACH_ATOMIC (device, device)
      {
        d = device;
        if (*(d->available) == CL_FALSE)
          continue;
        if (d->ops->reinit == NULL || d->ops->uninit == NULL)
          continue;
        cl_int ret = d->ops->uninit (j, d);
        if (ret != CL_SUCCESS)
          {
            retval = ret;
            goto FINISH;
          }
#ifdef ENABLE_LOADABLE_DRIVERS
          if (pocl_device_handles[i] != NULL)
          pocl_dynlib_close (pocl_device_handles[i]);
#endif
          j++;
        }
    }

  retval = register_async_callback_exit_handler ();

FINISH:
#ifdef ENABLE_SIGFPE_HANDLER
  pocl_destroy_sigfpe_handler ();
#endif

  devices_active = 0;
  POCL_UNLOCK (pocl_init_lock);

  return retval;
}

static cl_int
pocl_reinit_devices ()
{
  assert (first_init_done);
  cl_int retval = CL_SUCCESS;

  if (devices_active)
    return retval;

  if (POCL_ATOMIC_LOAD (pocl_num_devices) == 0)
    return CL_DEVICE_NOT_FOUND;

  POCL_MSG_WARN ("REINIT all devices\n");

  /*  TODO: reinit tracing */
  /* pocl_event_tracing_init (); */
  pocl_async_callback_init ();

  unsigned i, j;
  cl_device_id device = pocl_devices;

  char env_name[1024];
  char dev_name[MAX_DEV_NAME_LEN] = { 0 };
  cl_device_id d;
  /* Init infos for each probed devices */
  for (i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    {
      pocl_str_toupper (dev_name, pocl_device_ops[i].device_name);
      assert (pocl_device_ops[i].init);

      j = 0;
      LL_FOREACH_ATOMIC (device, device)
      {
        d = device;
        if (*(d->available) == CL_FALSE)
          continue;
        if (d->ops->reinit == NULL || d->ops->uninit == NULL)
          continue;
        snprintf (env_name, 1024, "POCL_%s%d_PARAMETERS", dev_name, j);
        cl_int ret = d->ops->reinit (j, d, getenv (env_name));
        if (ret != CL_SUCCESS)
          {
            retval = ret;
            goto FINISH;
          }

        j++;
        }
    }

FINISH:

  devices_active = 1;
  return retval;
}

/**
 * Callback function that dynamically adds and initializes devices. It is
 * registered by pocl_init_device_discovery(), for device drivers that support
 * device discovery. Can be called by any and more than one device drivers.
 */
cl_int
add_discovered_device_callback (const char *dev_parameters,
                                unsigned pocl_dev_type_idx,
                                cl_platform_id pocl_dev_platform)
{
  assert (first_init_done);

  POCL_LOCK (pocl_init_lock);
  int errcode = CL_SUCCESS;

  char dev_name[MAX_DEV_NAME_LEN] = { 0 };
  pocl_str_toupper (dev_name, pocl_device_ops[pocl_dev_type_idx].device_name);
  assert (pocl_device_ops[pocl_dev_type_idx].init);

#ifdef POCL_DEBUG_MESSAGES
  const char *debug = pocl_get_string_option ("POCL_DEBUG", "0");
  pocl_debug_messages_setup (debug);
  pocl_stderr_is_a_tty = isatty (fileno (stderr));
#endif

  cl_device_id dev;
  dev = (cl_device_id)calloc (1, sizeof (*dev));

  dev->ops = &pocl_device_ops[pocl_dev_type_idx];
  dev->dev_id = dev_index;
  dev->global_mem_id = dev_index;
  POCL_INIT_OBJECT (dev, pocl_dev_platform);
  dev->driver_version = POCL_VERSION_FULL;
  if (dev->version == NULL)
    dev->version = "OpenCL 3.0 pocl";

  errcode = dev->ops->init (pocl_dev_type_idx, dev, dev_parameters);
  POCL_GOTO_ERROR_ON ((errcode != CL_SUCCESS), errcode,
                      "Device %i / %s initialization failed! \n",
                      pocl_dev_type_idx, dev_name);
  errcode = register_async_callback_exit_handler ();
  POCL_GOTO_ERROR_ON ((errcode != CL_SUCCESS), errcode,
                      "Could not register callback cleanup after device "
                      "initialization\n");

  LL_APPEND_ATOMIC (pocl_devices, dev);
  POCL_ATOMIC_INC (device_count[pocl_dev_type_idx]);
  POCL_ATOMIC_INC (pocl_num_devices);
  POCL_ATOMIC_INC (dev_index);
  devices_active = 1;

  POCL_UNLOCK (pocl_init_lock);
  return errcode;

ERROR:
  POCL_MEM_FREE (dev);
  POCL_UNLOCK (pocl_init_lock);
  return errcode;
}

/**
 * Initialize discovery in device driver
 */
cl_int
pocl_init_device_discovery (cl_platform_id platform, bool discovery_enabled)
{
  assert (first_init_done);
  /* Discovery initialization should happen once and only by one thread. */
  static uint64_t first_disco_init_done = 0;
  if (POCL_ATOMIC_CAS (&first_disco_init_done, 0, 1))
    return CL_SUCCESS;

  int errcode = CL_SUCCESS;

#ifdef POCL_DEBUG_MESSAGES
  const char *debug = pocl_get_string_option ("POCL_DEBUG", "0");
  pocl_debug_messages_setup (debug);
  pocl_stderr_is_a_tty = isatty (fileno (stderr));
#endif

  /* If device discovery is disabled by the env variable then return
   * CL_SUCCESS.
   */
  if (!discovery_enabled)
    goto ERROR;

  for (unsigned i = 0; i < POCL_NUM_DEVICE_TYPES; i++)
    {
      if (pocl_device_ops[i].init_discovery == NULL)
        continue;

      errcode = pocl_device_ops[i].init_discovery (
        &add_discovered_device_callback, i, platform);
      POCL_GOTO_ERROR_ON ((errcode != CL_SUCCESS), errcode,
                          "Discovery initialization failed for device: %s \n",
                          pocl_device_ops[i].device_name);
    }

ERROR:
  return errcode;
}

#ifdef ENABLE_LOADABLE_DRIVERS
static bool
pocl_load_device_operations (unsigned i)
{
  if (pocl_devices_init_ops[i] != NULL)
    {
      pocl_device_handles[i] = NULL;
      return true;
    }

  char device_library[PATH_MAX] = "";
  get_pocl_device_lib_path (device_library, pocl_device_types[i], 1);
  pocl_device_handles[i] = pocl_dynlib_open (device_library, 1, 0);
  if (pocl_device_handles[i] == NULL)
    {
      POCL_MSG_WARN ("Loading %s failed.\n", device_library);
      /* Try again with just the *.so filename. */
      device_library[0] = 0;
      get_pocl_device_lib_path (device_library, pocl_device_types[i], 0);
      pocl_device_handles[i] = pocl_dynlib_open (device_library, 1, 0);
      if (pocl_device_handles[i] == NULL)
        {
          POCL_MSG_WARN ("Loading %s failed\n", device_library);
          return false;
        }
      POCL_MSG_WARN ("Fallback loading %s succeeded\n", device_library);
    }

  char init_device_ops_name[MAX_DEV_NAME_LEN + 21] = "";
  strcat (init_device_ops_name, "pocl_");
  strcat (init_device_ops_name, pocl_device_types[i]);
  strcat (init_device_ops_name, "_init_device_ops");
  pocl_devices_init_ops[i] = (init_device_ops)pocl_dynlib_symbol_address (
      pocl_device_handles[i], init_device_ops_name);
  if (pocl_devices_init_ops[i] != NULL)
    return true;

  POCL_MSG_ERR ("Loading symbol %s from %s failed\n",
                init_device_ops_name, device_library);
  return false;
}
#endif

static void
pocl_probe_devices (void)
{
  for (unsigned i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    {
#ifdef ENABLE_LOADABLE_DRIVERS
      if (!pocl_load_device_operations (i))
        {
          device_count[i] = 0;
          continue;
        }
#else
      assert (pocl_devices_init_ops[i] != NULL);
#endif
      pocl_devices_init_ops[i] (&pocl_device_ops[i]);
      assert (pocl_device_ops[i].device_name != NULL);

      assert (pocl_device_ops[i].probe);
      device_count[i] = pocl_device_ops[i].probe (&pocl_device_ops[i]);
      pocl_num_devices += device_count[i];

    }
}

typedef struct
{
  struct _cl_device_id device;
  cl_bool single_static_root;
  cl_bool backend_init_rolled_back;
} pocl_probed_device;

static cl_bool
pocl_has_single_static_root (bool discovery_enabled)
{
  if (pocl_num_devices != 1)
    return CL_FALSE;
  if (discovery_enabled)
    for (unsigned i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
      if (pocl_device_ops[i].init_discovery != NULL)
        return CL_FALSE;
  return CL_TRUE;
}

#if GPIDL_CUDA_FUNCTIONAL_MODEL && defined(__linux__)
cl_bool
pocl_probed_device_is_single_static_root (cl_device_id device)
{
  /* Only initializers of the static probe results receive this extension. */
  if (device == NULL || !init_in_progress || first_init_done)
    return CL_FALSE;
  const pocl_probed_device *root = (const pocl_probed_device *)device;
  return root->single_static_root;
}

void
pocl_probed_device_init_rollback_complete (cl_device_id device)
{
  if (device == NULL || !init_in_progress || first_init_done)
    return;
  pocl_probed_device *root = (pocl_probed_device *)device;
  root->backend_init_rolled_back = CL_TRUE;
}
#endif

static cl_int
pocl_initialize_probed_devices (cl_platform_id platform, cl_bool single_static_root)
{
  cl_int errcode = CL_SUCCESS;
  unsigned i, j;
  char env_name[MAX_ENV_NAME_LEN] = { 0 };
  char dev_name[MAX_DEV_NAME_LEN] = { 0 };

  /* Init infos for each probed devices */
  for (i = 0; i < POCL_NUM_DEVICE_TYPES; ++i)
    {
      if (pocl_devices_init_ops[i] == NULL)
        continue;
      pocl_str_toupper (dev_name, pocl_device_ops[i].device_name);
      assert(pocl_device_ops[i].init);

      for (j = 0; j < device_count[i]; ++j)
        {
          pocl_probed_device *root = calloc (1, sizeof (*root));
          POCL_GOTO_ERROR_COND (root == NULL, CL_OUT_OF_HOST_MEMORY);
          root->single_static_root = single_static_root;
          cl_device_id dev = &root->device;

          dev->ops = &pocl_device_ops[i];
          dev->dev_id = dev_index;
          /* The default value for the global memory space identifier is
             the same as the device id. The device instance can then override
             it to point to some other device's global memory id in case of
             a shared global memory. */
          dev->global_mem_id = dev_index;
          POCL_INIT_OBJECT (dev, platform);
          dev->driver_version = pocl_get_string_option (
              "POCL_DRIVER_VERSION_OVERRIDE", POCL_VERSION_FULL);

          if (dev->version == NULL)
            dev->version = "OpenCL 3.0 pocl";

          /* Check if there are device-specific parameters set in the
             POCL_DEVICEn_PARAMETERS env. */
          POCL_GOTO_ERROR_ON (
              (snprintf (env_name, MAX_ENV_NAME_LEN,
                         "POCL_%s%d_PARAMETERS", dev_name, j)
               < 0),
              CL_OUT_OF_HOST_MEMORY, "Unable to generate the env string.");

          errcode = dev->ops->init (j, dev, getenv (env_name));
          if (errcode != CL_SUCCESS && root->backend_init_rolled_back)
            {
              POCL_DESTROY_OBJECT (dev);
              free (root);
            }
          POCL_GOTO_ERROR_ON ((errcode != CL_SUCCESS), errcode,
                              "Device %i / %s initialization failed! \n", j,
                              dev_name);

          LL_APPEND_ATOMIC (pocl_devices, dev);

          ++dev_index;
        }
      if (pocl_device_ops[i].post_init != NULL)
        {
          pocl_device_ops[i].post_init(&pocl_device_ops[i]);
        }
    }
  return CL_SUCCESS;
ERROR:
  return errcode;
}

static cl_int
pocl_initialize_platform_devices (cl_platform_id platform)
{
  /* Set a global debug flag, so we don't have to call pocl_get_bool_option
   * everytime we use the debug macros */
#ifdef POCL_DEBUG_MESSAGES
  const char* debug = pocl_get_string_option ("POCL_DEBUG", "0");
  pocl_debug_messages_setup (debug);
#endif

  POCL_RETURN_ERROR_ON ((pocl_cache_init_topdir ()), CL_DEVICE_NOT_FOUND,
                        "Cache directory initialization failed");

  pocl_init_builtin_kernel_metadata ();

  pocl_event_tracing_init ();

  pocl_async_callback_init ();

#ifdef HAVE_SLEEP
  int delay = pocl_get_int_option ("POCL_STARTUP_DELAY", 0);
  if (delay > 0)
    sleep (delay);
#endif

#ifdef ENABLE_SIGFPE_HANDLER
  pocl_install_sigfpe_handler ();
#endif
#ifdef ENABLE_SIGUSR2_HANDLER
  if (pocl_get_bool_option ("POCL_SIGUSR2_HANDLER", 0))
    {
      pocl_install_sigusr2_handler ();
    }
#endif

  pocl_offline_compile = pocl_get_bool_option ("POCL_OFFLINE_COMPILE", 0);

  const bool discovery_enabled = pocl_get_bool_option (POCL_DISCOVERY_ENV, 0);
  pocl_probe_devices ();
  dev_index = 0;

  const char *dev_env = pocl_get_string_option (POCL_DEVICES_ENV, NULL);
  if (discovery_enabled && pocl_num_devices == 0)
    {
      POCL_MSG_WARN (
          "No devices found by probing: %s=%s. Trying through discovery. \n",
          POCL_DEVICES_ENV, dev_env);
      first_init_done = 1;
      return pocl_init_device_discovery (platform, discovery_enabled);
    }
  POCL_RETURN_ERROR_ON (pocl_num_devices == 0, CL_DEVICE_NOT_FOUND,
                        "no devices found by probing. %s=%s\n",
                        POCL_DEVICES_ENV, dev_env);

  const cl_bool single_static_root = pocl_has_single_static_root (discovery_enabled);
  cl_int errcode = pocl_initialize_probed_devices (platform, single_static_root);
  if (errcode != CL_SUCCESS)
    return errcode;

  first_init_done = 1;
  devices_active = 1;
  errcode = register_async_callback_exit_handler ();
  POCL_RETURN_ERROR_ON (errcode != CL_SUCCESS, errcode,
                        "Could not register callback cleanup after device "
                        "initialization\n");
  return pocl_init_device_discovery (platform, discovery_enabled);
}

cl_int
pocl_init_devices (cl_platform_id platform)
{
  int errcode = CL_SUCCESS;

  /* This is a workaround to a nasty problem with libhwloc: When
     initializing basic, it calls libhwloc to query device info.
     In case libhwloc has the OpenCL plugin installed, it initializes
     it and it leads to initializing pocl again which leads to an
     infinite loop. This only protects against recursive calls of
     pocl_init_devices(), so must be done without pocl_init_lock held. */
  if (init_in_progress)
    return CL_SUCCESS; /* debatable, but what else can we do ? */

  POCL_LOCK (pocl_init_lock);
  init_in_progress = 1;

  if (first_init_done)
    {
      if (!devices_active)
        {
          POCL_MSG_PRINT_GENERAL ("FIRST INIT done; REINIT all devices\n");
          pocl_reinit_devices (); // TODO err check
        }
      errcode = pocl_num_devices ? CL_SUCCESS : CL_DEVICE_NOT_FOUND;
      goto ERROR;
    }
  POCL_INIT_LOCK (pocl_context_handling_lock);
  errcode = pocl_initialize_platform_devices (platform);

ERROR:
  init_in_progress = 0;
  POCL_UNLOCK (pocl_init_lock);
  return errcode;
}
