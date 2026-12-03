target triple = "spir64-unknown-unknown"

declare spir_func i32 @_Z10atomic_addPVU3AS1ii(ptr addrspace(1), i32)
declare spir_func i64 @_Z10atomic_addPU3AS1Vii(ptr addrspace(1), i32)

define spir_kernel void @atomics(ptr addrspace(1) %dest) {
  %before = call spir_func i32 @_Z10atomic_addPVU3AS1ii(ptr addrspace(1) %dest, i32 7)
  ret void
}

!opencl.spir.version = !{!0}
!opencl.ocl.version = !{!0}
!opencl.kernels = !{!1}
!0 = !{i32 1, i32 2}
!1 = !{ptr @atomics, !2, !3, !4, !5}
!2 = !{!"kernel_arg_addr_space", i32 1}
!3 = !{!"kernel_arg_access_qual", !"none"}
!4 = !{!"kernel_arg_type", !"int*"}
!5 = !{!"kernel_arg_type_qual", !"volatile"}
