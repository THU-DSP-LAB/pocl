declare void @__pocl_cuda_work_item_fence_native_v1(i32, i32, i32)
declare i1 @__pocl_gpidl_work_item_fence_v1(<4 x i32>) noduplicate "pocl.gpidl.opencl_work_item_fence"

; The compiler replaces the marker with true only after materializing the
; fence from these exact operands. Other inputs retain the native body.
define void @_Z26_cl_atomic_work_item_fencej12memory_order12memory_scope(i32 %flags, i32 %order, i32 %scope) noduplicate {
entry:
  %v0 = insertelement <4 x i32> zeroinitializer, i32 %flags, i32 0
  %v1 = insertelement <4 x i32> %v0, i32 %order, i32 1
  %v2 = insertelement <4 x i32> %v1, i32 %scope, i32 2
  %typed = call i1 @__pocl_gpidl_work_item_fence_v1(<4 x i32> %v2)
  br i1 %typed, label %done, label %native
native:
  call void @__pocl_cuda_work_item_fence_native_v1(i32 %flags, i32 %order, i32 %scope)
  br label %done
done:
  ret void
}
