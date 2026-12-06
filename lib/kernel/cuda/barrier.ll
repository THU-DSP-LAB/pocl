declare void @llvm.nvvm.barrier0()
declare void @llvm.nvvm.membar.cta()
declare void @llvm.nvvm.membar.gl()
declare void @llvm.nvvm.membar.sys()

; this is merely to enforce non-opaque-pointers
; required because there are no other pointers in the code,
; and llvm-link just sets opaque-pointers setting to whatever default
declare void @__pocl_unused(ptr  %arg1) noduplicate

define void @_Z7barrierj(i32 %flags) noduplicate {
entry:
  call void @llvm.nvvm.barrier0()
  ret void
}

define void @_Z22_cl_work_group_barrierj(i32) noduplicate {
entry:
  call void @llvm.nvvm.barrier0()
  ret void
}


define void @_Z22_cl_work_group_barrierj12memory_scope(i32, i32) noduplicate {
entry:
  call void @llvm.nvvm.barrier0()
  ret void
}

define void @_Z18_cl_read_mem_fencej(i32) noduplicate {
entry:
  call void @llvm.nvvm.membar.cta()
  ret void
}


define void @_Z19_cl_write_mem_fencej(i32) noduplicate {
entry:
  call void @llvm.nvvm.membar.cta()
  ret void
}

define void @_Z13_cl_mem_fencej(i32) noduplicate {
entry:
  call void @llvm.nvvm.membar.cta()
  ret void
}

define void @_Z26_cl_atomic_work_item_fencej12memory_order12memory_scope(i32 %flags, i32 %order, i32 %scope) noduplicate {
entry:
  call void @__pocl_cuda_work_item_fence_native_v1(i32 %flags, i32 %order, i32 %scope)
  ret void
}

define void @__pocl_cuda_work_item_fence_native_v1(i32 %flags, i32 %order, i32 %scope) noduplicate "pocl.cuda.native_work_item_fence" {
entry:
  ; OpenCL memory_order_relaxed is Clang's __ATOMIC_RELAXED (0).
  %is_relaxed = icmp eq i32 %order, 0
  br i1 %is_relaxed, label %exit, label %ordered

ordered:
  ; CUDA membar orders all generic memory at its scope, including local,
  ; global and the software image backing. It needs no per-space flags.
  switch i32 %scope, label %system_scope [
    i32 0, label %work_item_scope
    i32 1, label %work_group_scope
    i32 2, label %device_scope
    i32 4, label %work_group_scope
  ]

work_item_scope:
  ; This scope is legal only for image memory. CUDA software images use
  ; ordinary global accesses. Keep compiler ordering within this work-item.
  call void asm sideeffect "", "~{memory}"()
  br label %exit

work_group_scope:
  call void @llvm.nvvm.membar.cta()
  br label %exit

device_scope:
  call void @llvm.nvvm.membar.gl()
  br label %exit

system_scope:
  call void @llvm.nvvm.membar.sys()
  br label %exit

exit:
  ret void
}
