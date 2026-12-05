/* pocl_device_ops.h - device operations representation.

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

#ifndef POCL_DEVICE_OPS_H
#define POCL_DEVICE_OPS_H

/* The device driver layer operations. The device implementations override
   these hooks for their device-specific functionality. */
struct pocl_device_ops {
  const char *device_name;

  /****** The API for the out-of-order execution API and asynchronous devices.

     See this master's thesis for reference documentation:
     http://URN.fi/URN:NBN:fi:tty-201412051583
     See basic and pthread drivers for reference implementations. */

  /**
   * Passes a command for the device.
   *
   * The command may be left in the cq or stored to the device driver owning
   * the cq. submit is called with node->sync.event.event locked, and must
   * return with it unlocked. */
  /* Optional reservation of device event resources before batch publication. */
  cl_int (*prepare_event) (cl_event event);

  void (*submit) (_cl_command_node *node, cl_command_queue cq);

  /**
   * Called by clFinish and this function blocks until all the enqueued
   * commands are finished.
   *
   * Called by the user thread; see notify_cmdq_finished
   * for the driver thread counterpart. */
  void (*join) (cl_device_id device, cl_command_queue cq);

  /**
   * Called when clFlush is called.
   *
   * This function ensures that
   * commands will be eventually executed. It is up to the device what happens
   * here, if anything. See basic and pthread for reference.*/
  void (*flush) (cl_device_id device, cl_command_queue cq);

  /**
   * Used to communicate to a device driver that an event, it has
   * been waiting, has been completed.
   *
   * Upon call, both events are locked, and
   * must be locked also on return. */
  void (*notify) (cl_device_id device, cl_event event, cl_event finished);

  /**
   * Must be called by the device driver when a command is completed.
   *
   * It is used to broadcast notifications to device drivers waiting
   * this event to complete. There is a default implementation for this. Use it
   * if there is no need to do anything special here. The default
   * implementation calls notify (event, target_event) for the list of events
   * waiting on 'event'. */
  void (*broadcast) (cl_event event);

  /**
   * Called by clWaitForEvents() and blocks the execution until
   * the waited event is complete or failed.
   *
   * Called by user threads; see the
   * notify_event_finished() callback for driver thread counterpart.
   * Called (and must return) with unlocked event. */
  void (*wait_event) (cl_device_id device, cl_event event);

  /**
   * Optional: An extra callback called during handling of event status
   * changes, useful if something device specific needs to be done.
   *
   * Called via pocl_update_event_* functions in pocl_util.c
   * All pocl_update_event_* (except COMPLETE) must be called (and return)
   * with LOCKED event.
   */
  void (*update_event) (cl_device_id device, cl_event event);

  /**
   * May be called when event is freed.
   *
   * Event data may only be
   * used by the device driver owning the corresponding command.
   * No need to implement this if the device does not need any event data. */
  void (*free_event_data) (cl_event event);

  /**
   * Called from driver threads to notify every user thread waiting on
   * command queue finish.
   *
   * See join() for user counterpart.
   * The river may chose to not implement this, which will result in
   * undefined behaviour in multi-threaded user programs. */
  void (*notify_cmdq_finished) (cl_command_queue cq);

  /**
   * Called from driver threads to notify every user thread waiting on
   * a specific event.
   *
   * See wait_event() for user counterpart.
   * Driver may chose to not implement this, which will result in
   * undefined behaviour in multi-threaded user programs. */
  void (*notify_event_finished) (cl_event event);

  /****** Device init/uninit APIs. */

  /**
   * Detects & returns the number of available devices the driver finds on the
   * system. */
  unsigned int (*probe) (struct pocl_device_ops *ops);

  /**
   * Device initialization.
   *
   * @param j progressive index for the devices of the same type
   * @param device struct to initialize
   * @param parameters optional environment with device-specific parameters
   */
  cl_int (*init) (unsigned j, cl_device_id device, const char *parameters);

  /**
   * Device type initialization after all devices have been initialized
   */
  cl_int (*post_init) (struct pocl_device_ops *ops);

  /** Uninitializes the driver for a particular device.
   *
   * May free hardware resources. */
  cl_int (*uninit) (unsigned j, cl_device_id device);

  /**
   * Reinitializes the driver for a particular device.
   *
   * Called after uninit; the first initialization is done by 'init'. May be
   * NULL */
  cl_int (*reinit) (unsigned j, cl_device_id device, const char *parameters);

  /**
   * Initialize discovery mechanism in the driver to dynamically find new
   * devices
   * \param add_discovered_device callback in runtime to init found devices
   * \param pocl_dev_type_idx index for the device type in runtime's device
   *                          handle.
   */
  cl_int (*init_discovery) (cl_int (*add_discovered_device) (const char *,
                                                             unsigned,
                                                             cl_platform_id),
                            unsigned pocl_dev_type_idx,
                            cl_platform_id pocl_dev_platform);

#include "pocl_device_memory_ops.inc"

  /****** Kernel build/management APIs. */

  /** Optional: If the driver needs to do something at kernel create/destroy
   * time. */
  int (*create_kernel) (cl_device_id device, cl_program program,
                        cl_kernel kernel, unsigned program_device_i);
  int (*free_kernel) (cl_device_id device, cl_program program,
                      cl_kernel kernel, unsigned program_device_i);

  /** Program building callbacks. */
  int (*build_source) (
      cl_program program, cl_uint device_i,

      /* these are filled by clCompileProgram(), otherwise NULLs */
      cl_uint num_input_headers, const cl_program *input_headers,
      const char **header_include_names,

      /* 1 = compile & link, 0 = compile only, linked later via clLinkProgram*/
      int link_program);

  int (*build_binary) (
      cl_program program, cl_uint device_i,

      /* 1 = compile & link, 0 = compile only, linked later via clLinkProgram*/
      int link_program, int spir_build);

  /** Build a program with builtin kernels. */
  int (*build_builtin) (cl_program program, cl_uint device_i);

  /* build a program with defined builtin kernels (DBKs). */
  int (*build_defined_builtin) (cl_program program, cl_uint device_i);

  int (*link_program) (cl_program program, cl_uint device_i,

                       cl_uint num_input_programs,
                       const cl_program *input_programs,

                       /* 1 = create library, 0 = create executable*/
                       int create_library);

  /** Optional: Called after build/link and after metadata setup. */
  int (*post_build_program) (cl_program program, cl_uint device_i);

  /** Optional: Ensures that everything is built for returning a poclbinary
   * to the user.
   *
   * E.g. for CPU driver this means building a dynamic WG sized parallel.bc */
  int (*build_poclbinary) (cl_program program, cl_uint device_i);

  /** Optional: If the driver uses the default build_poclbinary implementation
   * from common_driver.c, that implementation calls this to compile a
   * "dynamic WG size" kernel. */
  int (*compile_kernel) (_cl_command_node *cmd,
                         cl_kernel kernel,
                         cl_device_id device,
                         int specialize);

  /** Optional: If the target can utilize the basic Clang-driven steps for
   * other compilation steps, but the final linkage step, this function can be
   * used to define them.
   *
   * \param final_binary The target filename for the finalized binary.
   * \param wg_func_obj The binary for the generated work-group function.
   * \return Non-zero on error.
   */
  int (*finalize_binary) (cl_device_id device,
                          const char *final_binary,
                          const char *wg_func_obj);

  /** Optional: The driver should free the content of "program->data" here,
   * if it fills it. */
  int (*free_program) (cl_device_id device, cl_program program,
                       unsigned program_device_i);

  /**
   * The driver should setup kernel metadata here, if it can, and return
   * non-zero on success.
   *
   * This is called after compilation/build/link. E.g. CPU
   * driver parses the LLVM metadata. */
  int (*setup_metadata) (cl_device_id device, cl_program program,
                         unsigned program_device_i);

  /** The driver should examine the binary and return non-zero if it can load
   * it.
   *
   * Note that it's never called with pocl-binaries; those are
   * automatically accepted if device-hash in the binary's header matches the
   * device. */
  int (*supports_binary) (cl_device_id device, const size_t length,
                          const char *binary);

  /* determine DefinedBuiltinKernel support. Driver should examine the
   * kernel_id and the content of kernel_attributes and return CL_SUCCESS
   * if it supports the required kernel+attributes combination. If it does not,
   * it should return an error indicating which attribute is the problem.
   * Note: the attributes have been already validated by runtime at this point
   */
  int (*supports_dbk) (cl_device_id device,
                       cl_dbk_id_exp kernel_id,
                       const void *kernel_attributes);

  /** Optional: If the driver needs to use hardware resources
   * for command queues, it should use these callbacks */
  int (*init_queue) (cl_device_id device, cl_command_queue queue);
  int (*free_queue) (cl_device_id device, cl_command_queue queue);

  /** Optional: If the driver needs to use per-context resources,
   * it should use these callbacks for management. */
  int (*init_context) (cl_device_id device, cl_context context);
  int (*free_context) (cl_device_id device, cl_context context);

  /* clEnqueueNDRangeKernel */
  void (*run) (void *data, _cl_command_node *cmd);

  /* For clEnqueueNativeKernel. May be NULL. */
  void (*run_native) (void *data, _cl_command_node *cmd);

  /** Perform initialization steps and can return additional
   * build options that are required for the device.
   *
   * The caller owns the returned string. May be NULL. */
  char* (*init_build) (void *data);

  /**
   * Optional: Called from the LLVM-based work-group function builder to
   * initialize the LLVM TargetMachine, if needed. */
  void (*init_target_machine) (void *data, void *target_machine);

  /** Returns a hash string that should uniquely identify the device.
   *
   * This string is used when writing/loading pocl binaries to decide
   * compatibility.
   */
  char* (*build_hash) (cl_device_id device);

  /****** Image-related APIs (all optional). */

  /* The following callbacks deal with images ONLY, with the exception of
   * IMAGE1D_BUFFER type (which is implemented as a buffer).
   * If the device does not support images, all of these may be NULL. */

  /** Creates/frees a device-specific hardware resource for sampler. May be
   * NULL
   */
  int (*create_sampler) (cl_device_id device,
                         cl_sampler samp,
                         unsigned context_device_i);
  int (*free_sampler) (cl_device_id device,
                       cl_sampler samp,
                       unsigned context_device_i);

  /** Copies image to image, on the same device (or same global memory). */
  cl_int (*copy_image_rect) (void *data,
                             cl_mem src_image,
                             cl_mem dst_image,
                             pocl_mem_identifier *src_mem_id,
                             pocl_mem_identifier *dst_mem_id,
                             const size_t *src_origin,
                             const size_t *dst_origin,
                             const size_t *region);

  /** Copies a region from host OR device buffer to device image.
   *
   * clEnqueueCopyBufferToImage: src_mem_id = buffer,
   *     src_host_ptr = NULL, src_row_pitch = src_slice_pitch = 0
   * clEnqueueWriteImage: src_mem_id = NULL,
   *     src_host_ptr = host pointer, src_offset = 0
   */
  cl_int (*write_image_rect ) (void *data,
                               cl_mem dst_image,
                               pocl_mem_identifier *dst_mem_id,
                               const void *__restrict__ src_host_ptr,
                               pocl_mem_identifier *src_mem_id,
                               const size_t *origin,
                               const size_t *region,
                               size_t src_row_pitch,
                               size_t src_slice_pitch,
                               size_t src_offset);

  /** Copies a region from device image to host or device buffer
   *
   * clEnqueueCopyImageToBuffer: dst_mem_id = buffer,
   *     dst_host_ptr = NULL, dst_row_pitch = dst_slice_pitch = 0
   * clEnqueueReadImage: dst_mem_id = NULL,
   *     dst_host_ptr = host pointer, dst_offset = 0
   */
  cl_int (*read_image_rect) (void *data,
                             cl_mem src_image,
                             pocl_mem_identifier *src_mem_id,
                             void *__restrict__ dst_host_ptr,
                             pocl_mem_identifier *dst_mem_id,
                             const size_t *origin,
                             const size_t *region,
                             size_t dst_row_pitch,
                             size_t dst_slice_pitch,
                             size_t dst_offset);

  /** Maps the entire image from device to host. */
  cl_int (*map_image) (void *data,
                       pocl_mem_identifier *mem_id,
                       cl_mem src_image,
                       mem_mapping_t *map);

  /** Unmaps the entire image from host to device. */
  cl_int (*unmap_image) (void *data,
                         pocl_mem_identifier *mem_id,
                         cl_mem dst_image,
                         mem_mapping_t *map);

  /** Fill image with pattern. */
  cl_int (*fill_image) (void *data, cl_mem image, pocl_mem_identifier *mem_id,
                        const size_t *origin, const size_t *region,
                        cl_uint4 orig_pixel, pixel_t fill_pixel,
                        size_t pixel_size);

  /****** Custom device functionality APIs (all optional). */

  /**
   * The device can override this function to perform driver-specific
   * optimizations to the local size dimensions, whenever the decision
   * is left to the runtime.
   *
   * @param max_group_size The maximum total size of the WG; either
   *        device->max_work_group_size, or if present:
   *        kernel->meta->max_workgroup_size[device_i] (this can be smaller)
   * */
  void (*compute_local_size) (cl_device_id dev,
                              cl_kernel kernel,
                              unsigned device_i,
                              size_t max_group_size,
                              size_t global_x,
                              size_t global_y,
                              size_t global_z,
                              size_t *local_x,
                              size_t *local_y,
                              size_t *local_z);

  /* verifies that the device can run the requested WG sizes/offsets.
   * better to do this at enqueueNDRange time, than handling
   * the error later in the driver */
  int (*verify_ndrange_sizes) (const size_t *global_work_offset,
                               const size_t *global_work_size,
                               const size_t *local_work_size);

  /** If the device implements an extension that introduces new
   * clGetDeviceInfo() types, it can override this function. */
  cl_int (*get_device_info_ext) (cl_device_id dev,
                                 cl_device_info param_name,
                                 size_t param_value_size,
                                 void *param_value,
                                 size_t *param_value_size_ret);

  cl_int (*get_subgroup_info_ext) (cl_device_id dev,
                                   cl_kernel kernel,
                                   unsigned program_device_i,
                                   cl_kernel_sub_group_info param_name,
                                   size_t input_value_size,
                                   const void *input_value,
                                   size_t param_value_size,
                                   void *param_value,
                                   size_t *param_value_size_ret);

  /** If the device implements an extension to the clSetKernelExecInfo,
   * it can override this function. */
  cl_int (*set_kernel_exec_info_ext) (cl_device_id dev,
                                      unsigned program_device_i,
                                      cl_kernel kernel,
                                      cl_uint param_name,
                                      size_t param_value_size,
                                      const void *param_value);

  /** Optional: Returns synchronized Device & Host timestamps. */
  cl_int (*get_synchronized_timestamps) (cl_device_id dev,
                                         cl_ulong *dev_timestamp,
                                         cl_ulong *host_timestamp);

  /** Return CL_SUCCESS if the device can be, or is associated with
   * the GL context described in properties. */
  cl_int (*get_gl_context_assoc) (cl_device_id device, cl_gl_context_info type,
                                  const cl_context_properties *properties);

  /****** cl_khr_command_buffer extension APIs (all optional). */

  cl_int (*validate_recorded_kernel) (cl_kernel kernel, unsigned device_i);

  cl_int (*create_finalized_command_buffer) (
      cl_device_id device, cl_command_buffer_khr command_buffer);

  cl_int (*free_command_buffer) (cl_device_id device,
                                 cl_command_buffer_khr command_buffer);

  /** Optional backend resource query using the same layout as its launch ABI. */
  cl_int (*get_kernel_local_mem_size) (cl_kernel kernel, unsigned device_i,
                                      cl_ulong *size);

  /* Optional public finish operation for queues with autonomous progress.
     The backend's ordinary worker continues to publish each real terminal
     event. Drivers with active legacy join keep that contract. */
  cl_int (*finish) (cl_command_queue queue);
};

#endif /* POCL_DEVICE_OPS_H */
