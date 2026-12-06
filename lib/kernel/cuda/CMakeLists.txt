#=============================================================================
#   CMake build system files
#
#   Copyright (c) 2016 pocl developers
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#   THE SOFTWARE.
#
#=============================================================================

include("bitcode_rules")

set(KERNEL_SOURCES ${SOURCES_GENERIC})

if(GPIDL_CUDA_FUNCTIONAL_MODEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND KERNEL_SOURCES
    read_image.cl write_image.cl get_image_array_size.cl get_image_channel_data_type.cl
    get_image_channel_order.cl get_image_depth.cl get_image_dim.cl get_image_height.cl
    get_image_width.cl)
endif()

list(REMOVE_ITEM KERNEL_SOURCES printf_base.c)
list(APPEND KERNEL_SOURCES
  half_cos.cl half_divide.cl half_exp.cl half_exp2.cl half_exp10.cl
  half_log.cl half_log2.cl half_log10.cl half_powr.cl half_recip.cl
  half_sin.cl half_sqrt.cl half_tan.cl
  svm_atomics.cl svm_atomics_host.cl)

# The functional-model CUDA device publishes these after selecting SM89/SBT.
if(GPIDL_CUDA_FUNCTIONAL_MODEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND KERNEL_SOURCES cuda/async_work_group_copy_fence.cl cuda/async_copy_extensions.cl)
endif()

# Linux functional-model CUDA publishes DOT per initialized device, not here.
if((GPIDL_CUDA_FUNCTIONAL_MODEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
   OR CUDA_DEVICE_EXTENSIONS MATCHES "cl_khr_integer_dot_product")
  list(APPEND KERNEL_SOURCES integer_dot_product.cl)
endif()

# The functional-model backend decides whether to publish this at device init.
if(GPIDL_CUDA_FUNCTIONAL_MODEL OR CUDA_DEVICE_EXTENSIONS MATCHES "cl_khr_extended_bit_ops")
  list(APPEND KERNEL_SOURCES extended_bitops.cl)
endif()

if((GPIDL_CUDA_FUNCTIONAL_MODEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
   OR CUDA_DEVICE_EXTENSIONS MATCHES "cl_khr_kernel_clock")
  list(APPEND KERNEL_SOURCES cuda/kernel_clock.ll)
endif()

if(CUDA_DEVICE_FEATURES_30 MATCHES "__opencl_c_work_group_collective_functions")
  list(APPEND KERNEL_SOURCES work_group.cl)
endif()

if(GPIDL_CUDA_FUNCTIONAL_MODEL OR CUDA_DEVICE_EXTENSIONS MATCHES "cl_khr_fp16")
  foreach(FILE IN ITEMS
      acosf16.cl        atan2f16.cl      exp10f16.cl      hypotf16.cl
      log2p1f16.cl      sinhf16.cl       tgammaf16.cl     acoshf16.cl
      atan2pif16.cl     cosf16.cl        exp10m1f16.cl    lgammaf16.cl
      logf16.cl         sinpif16.cl      acospif16.cl     atanf16.cl
      coshf16.cl        exp2f16.cl       log10f16.cl      powf16.cl
      asinf16.cl        atanhf16.cl      cospif16.cl      exp2m1f16.cl
      log10p1f16.cl     asinhf16.cl      atanpif16.cl
      erfcf16.cl        expf16.cl        log1pf16.cl
      tanhf16.cl        asinpif16.cl     erff16.cl
      expm1f16.cl       log2f16.cl       sinf16.cl
      rsqrtf16.cl       additionalf16.cl  promotedf16.cl)
    list(APPEND KERNEL_SOURCES "core-math/${FILE}")
  endforeach()
  if(GPIDL_CUDA_FUNCTIONAL_MODEL)
    list(APPEND KERNEL_SOURCES "cuda/gpidl-promoted-fp16.cl")
  else()
    list(APPEND KERNEL_SOURCES "core-math/tanf16.cl" "core-math/tanpif16.cl"
      "core-math/cbrtf16.cl" "core-math/sincosf16.cl")
  endif()
endif()

foreach(FILE
  async_work_group_copy.cl async_work_group_strided_copy.cl
  get_global_id.c get_global_size.c get_group_id.c
  get_local_id.c get_local_size.c get_num_groups.c
  get_global_offset.c get_linear_id.cl
  native_cos.cl native_sin.cl native_tan.cl
  native_log.cl native_log2.cl native_log10.cl
  native_exp.cl native_exp10.cl
  cbrt.cl cospi.cl erfc.cl exp10.cl fmod.cl fract.cl frexp.cl hypot.cl ilogb.cl
  lgamma.cl lgamma_r.cl logb.cl pow.cl pown.cl powr.cl remquo.cl rootn.cl
  sinpi.cl tanpi.cl
  native_powr.cl
  native_divide.cl native_recip.cl
  rsqrt.cl
  printf.c
  wait_group_events.cl
  barrier.ll nvvm_functions.ll subgroup.ll
  subgroup_core.cl
  )
  list(REMOVE_ITEM KERNEL_SOURCES "${FILE}")
  list(APPEND KERNEL_SOURCES "cuda/${FILE}")
endforeach()


if(ENABLE_SPIRV)
  generate_cuda_spir_wrapper(SPIR_WRAPPER_FILE)
  list(APPEND KERNEL_SOURCES "${SPIR_WRAPPER_FILE}")
endif()

# Select either NVPTX or NVPTX64
if( CMAKE_SIZEOF_VOID_P EQUAL 8 )
  set(LLVM_TARGET nvptx64)
else( CMAKE_SIZEOF_VOID_P EQUAL 8 )
  set(LLVM_TARGET nvptx)
endif( CMAKE_SIZEOF_VOID_P EQUAL 8 )


set(CLANG_FLAGS "-ffreestanding" "-emit-llvm" "-target" "${LLVM_TARGET}")

# Enable all extensions
set(KERNEL_CL_FLAGS "-Xclang" "-cl-std=CL${CUDA_DEVICE_CL_STD}" "-D__OPENCL_C_VERSION__=${CUDA_DEVICE_CL_VERSION}" "-Xclang" "-cl-ext=all" ${KERNEL_CL_FLAGS})

set(LLC_FLAGS "")
set(DEVICE_CL_FLAGS
  "-D__OPENCL_VERSION__=${CUDA_DEVICE_CL_VERSION} -Dcl_khr_int64 \
  -DPOCL_CORE_MATH_FP16")
if(GPIDL_CUDA_FUNCTIONAL_MODEL)
  string(APPEND DEVICE_CL_FLAGS
    " -Dcl_khr_fp16 -D__opencl_c_fp16 -DGPIDL_CUDA_FUNCTIONAL_MODEL=1")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    string(APPEND DEVICE_CL_FLAGS
      " -DPOCL_CUDA_SOFTWARE_IMAGES=1"
      " -D__IMAGE_SUPPORT__=1 -D__opencl_c_images=1 -Dcl_khr_3d_image_writes=1"
      " -D__opencl_c_read_write_images=1 -D__opencl_c_3d_image_writes=1")
  endif()
endif()
separate_arguments(CUDA_DEVICE_EXTENSIONS)
foreach(EXT ${CUDA_DEVICE_EXTENSIONS})
  set(DEVICE_CL_FLAGS "${DEVICE_CL_FLAGS} -D${EXT}")
endforeach()
if(CUDA_DEVICE_CL_VERSION_MAJOR GREATER_EQUAL 3)
  separate_arguments(CUDA_DEVICE_FEATURES_30)
  foreach(EXT ${CUDA_DEVICE_FEATURES_30})
    set(DEVICE_CL_FLAGS "${DEVICE_CL_FLAGS} -D${EXT}")
  endforeach()
endif()
separate_arguments(DEVICE_CL_FLAGS)


# Kernel bitcodes generated:
# * <triple>-sm30-ptx60lt
#   * Includes subgroup shuffles and scans.
#   * Excludes subgroup ballot and reduce (see details in subgroup_ballot.cl).
#   * Intended for targeting 3.0 <= SM <= 7.5.
# * <triple>-sm30-ptx60-63:
#   * Includes subgroup ballot, shuffles, reduces and scans.
#   * Targeted for PTX 6.0 - 6.3. This library uses intrinsics that work
#     for both the LLVM and PTX assembler.
#   * Intended for targeting 3.0 <= SM <= 7.5.
# * <triple>-sm70-ptx64:
#   * Includes subgroup shuffles (via .sync intrinsics), reduces and scans.
#   * Excludes subgroup ballot (non-sync variants are deprecated, OpenCL C
#     requires allowing thread divergence but CUDA requires non-divergent mask)
#   * Inteded for targeting SM >=7.0.

make_kernel_bc(KERNEL_BC_SM30_PTX60LT "${LLVM_TARGET}-sm30-ptx60lt"
  "sm30-ptx60-63-BCs" 0 0 0 ${KERNEL_SOURCES}
  "cuda/subgroup_legacy.cl")

make_kernel_bc(KERNEL_BC_SM30_PTX60_63 "${LLVM_TARGET}-sm30-ptx60-63"
  "sm30-ptx60-63-BCs" 0 0 0 ${KERNEL_SOURCES}
  "cuda/subgroup_ballot.cl"
  "cuda/subgroup_legacy.cl")

make_kernel_bc(KERNEL_BC_SM70_PTX64 "${LLVM_TARGET}-sm70-ptx64"
 "sm70-ptx64-BCs" 0 0 0 ${KERNEL_SOURCES}
 "cuda/subgroup_sync.cl"
 "cuda/subgroup_arithmetic.cl"
 "cuda/subgroup_sync_ballot.cl")

# just debug
#message(STATUS "${LLVM_TARGET} Kernel BC: ${KERNEL_BC_SM30_PTX60_63}")

list(APPEND KERNEL_BC_LIST "${KERNEL_BC_SM30_PTX60LT}")
list(APPEND KERNEL_BC_LIST "${KERNEL_BC_SM30_PTX60_63}")
list(APPEND KERNEL_BC_LIST "${KERNEL_BC_SM70_PTX64}")

# a target is needed...
add_custom_target("kernel_${LLVM_TARGET}_sm30_ptx60lt"
  DEPENDS ${KERNEL_BC_SM30_PTX60LT})
add_custom_target("kernel_${LLVM_TARGET}_sm30_ptx60_63"
  DEPENDS ${KERNEL_BC_SM30_PTX60_63})
add_custom_target("kernel_${LLVM_TARGET}_sm70_ptx64"
  DEPENDS ${KERNEL_BC_SM70_PTX64})

list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET}_sm30_ptx60lt")
list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET}_sm30_ptx60_63")
list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET}_sm70_ptx64")

if(GPIDL_CUDA_FUNCTIONAL_MODEL AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SIZEOF_VOID_P EQUAL 8)
  set(gpidl_generic_source "${CMAKE_CURRENT_SOURCE_DIR}/gpidl_generic_address_space.ll")
  set(gpidl_generic_lib "${CMAKE_CURRENT_BINARY_DIR}/kernel-nvptx64-sm70-ptx64-gpidl-generic.bc")
  set(gpidl_fence_source "${CMAKE_CURRENT_SOURCE_DIR}/gpidl_work_item_fence.ll")
  set(pipe_source "${CMAKE_CURRENT_SOURCE_DIR}/pipe_ring.cl")
  set(pipe_bc "${CMAKE_CURRENT_BINARY_DIR}/gpidl_pipe_ring.bc")
  compile_cl_to_bc("cuda/scoped_atomics.cl" "sm70-ptx64-BCs" GPIDL_ATOMIC_BC "")
  compile_cl_to_bc("cuda/gpidl_pointer_atomics.cl" "sm70-ptx64-BCs"
                   GPIDL_POINTER_ATOMIC_BC "")
  add_custom_command(OUTPUT "${pipe_bc}"
    COMMAND "${HOST_CLANG}" -cc1 -triple nvptx64-nvidia-cuda -target-cpu sm_70
            -cl-std=CL3.0 -cl-ext=+__opencl_c_generic_address_space
            -include opencl-c-base.h -emit-llvm-bc "${pipe_source}" -o "${pipe_bc}"
    DEPENDS "${pipe_source}" "${CMAKE_CURRENT_SOURCE_DIR}/pipe_layout.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/pipe_collectives.cl"
    VERBATIM)
  add_custom_command(OUTPUT "${gpidl_generic_lib}"
    COMMAND "${HOST_LLVM_LINK}" --suppress-warnings "${KERNEL_BC_SM70_PTX64}"
            "${gpidl_generic_source}" "${pipe_bc}" "${GPIDL_POINTER_ATOMIC_BC}"
            "--override=${GPIDL_ATOMIC_BC}" "--override=${gpidl_fence_source}"
            -o "${gpidl_generic_lib}"
    DEPENDS "${KERNEL_BC_SM70_PTX64}" "${gpidl_generic_source}" "${gpidl_fence_source}" "${pipe_bc}"
            ${GPIDL_ATOMIC_BC} "${GPIDL_POINTER_ATOMIC_BC}"
    VERBATIM)
  add_custom_target(kernel_cuda_gpidl_generic DEPENDS "${gpidl_generic_lib}")
  list(APPEND KERNEL_TARGET_LIST kernel_cuda_gpidl_generic)
  list(APPEND KERNEL_BC_LIST "${gpidl_generic_lib}")
  install(FILES "${gpidl_generic_lib}"
    DESTINATION "${POCL_INSTALL_PRIVATE_DATADIR_REL}" COMPONENT "lib")
endif()

set(KERNEL_BC_LIST "${KERNEL_BC_LIST}" PARENT_SCOPE)
set(KERNEL_TARGET_LIST "${KERNEL_TARGET_LIST}" PARENT_SCOPE)

install(FILES
  "${KERNEL_BC_SM30_PTX60LT}" "${KERNEL_BC_SM30_PTX60_63}"
  "${KERNEL_BC_SM70_PTX64}"
  DESTINATION "${POCL_INSTALL_PRIVATE_DATADIR_REL}" COMPONENT "lib")
