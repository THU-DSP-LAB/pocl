target triple = "spir64-unknown-unknown"

declare spir_func i32 @_Z10atomic_addPVU3AS1ii(ptr addrspace(1), i32)
declare spir_func i32 @_Z10atomic_addPU3AS1Vii(ptr addrspace(1), i32)
declare spir_func i64 @_Z13get_global_idj(i32)
declare spir_func <4 x i32> @_Z11read_imagei11ocl_image2d11ocl_samplerDv2_i(
    ptr addrspace(1), i32, <2 x i32>)
declare spir_func <4 x i32> @_Z11read_imagei14ocl_image2d_ro11ocl_samplerDv2_i(
    ptr addrspace(1), ptr addrspace(2), <2 x i32>)
declare spir_func i32 @_Z15get_image_width16opencl.image2d_t(ptr addrspace(1))
declare spir_func void @_Z12write_imagei16ocl_image2darrayDv4_iS_(
    ptr addrspace(1), <4 x i32>, <4 x i32>)

define spir_kernel void @atomics(ptr addrspace(1) %dest, ptr addrspace(1) %out) {
  %old = call spir_func i32 @_Z10atomic_addPVU3AS1ii(ptr addrspace(1) %dest, i32 7)
  %new = call spir_func i32 @_Z10atomic_addPU3AS1Vii(ptr addrspace(1) %dest, i32 11)
  %last = load i32, ptr addrspace(1) %dest, align 4
  %global_id = call spir_func i64 @_Z13get_global_idj(i32 0)
  %out0 = getelementptr i32, ptr addrspace(1) %out, i64 %global_id
  store i32 %old, ptr addrspace(1) %out0, align 4
  %out1 = getelementptr i32, ptr addrspace(1) %out, i64 1
  store i32 %new, ptr addrspace(1) %out1, align 4
  %out2 = getelementptr i32, ptr addrspace(1) %out, i64 2
  store i32 %last, ptr addrspace(1) %out2, align 4
  ret void
}

define spir_kernel void @images(ptr addrspace(1) %source, ptr addrspace(1) %dest,
                                i32 %sampler) {
  %width = call spir_func i32 @_Z15get_image_width16opencl.image2d_t(
      ptr addrspace(1) %source)
  %expected_width = icmp eq i32 %width, 1
  %color = call spir_func <4 x i32> @_Z11read_imagei11ocl_image2d11ocl_samplerDv2_i(
      ptr addrspace(1) %source, i32 %sampler, <2 x i32> zeroinitializer)
  %output = select i1 %expected_width, <4 x i32> %color, <4 x i32> zeroinitializer
  call spir_func void @_Z12write_imagei16ocl_image2darrayDv4_iS_(
      ptr addrspace(1) %dest, <4 x i32> zeroinitializer, <4 x i32> %output)
  ret void
}

!opencl.spir.version = !{!0}
!opencl.ocl.version = !{!0}
!opencl.kernels = !{!1, !6}
!0 = !{i32 1, i32 2}
!1 = !{ptr @atomics, !2, !3, !4, !5}
!2 = !{!"kernel_arg_addr_space", i32 1, i32 1}
!3 = !{!"kernel_arg_access_qual", !"none", !"none"}
!4 = !{!"kernel_arg_type", !"int*", !"int*"}
!5 = !{!"kernel_arg_type_qual", !"volatile", !""}
!6 = !{ptr @images, !7, !8, !9, !10, !11}
!7 = !{!"kernel_arg_addr_space", i32 1, i32 1, i32 0}
!8 = !{!"kernel_arg_access_qual", !"read_only", !"write_only", !"none"}
!9 = !{!"kernel_arg_type", !"read_only_image2d_int", !"write_only_image2d_array_int", !"sampler_t"}
!10 = !{!"kernel_arg_type_qual", !"", !"", !""}
!11 = !{!"kernel_arg_base_type", !"image2d_t", !"image2d_array_t", !"sampler_t"}
