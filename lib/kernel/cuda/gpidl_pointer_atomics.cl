/* Clang's unprefixed OpenCL ABI uses ptrdiff_t for the offset applied to
 * atomic_uintptr_t. The ordinary PoCL overloads already implement it. */
#undef atomic_fetch_add
#undef atomic_fetch_add_explicit
#undef atomic_fetch_sub
#undef atomic_fetch_sub_explicit

#define POCL_POINTER_RMW(NAME, SPACE)                                         \
  ulong _CL_OVERLOADABLE _cl_##NAME (volatile SPACE atomic_ulong *, long);    \
  ulong _CL_OVERLOADABLE _cl_##NAME##_explicit (                               \
      volatile SPACE atomic_ulong *, long, memory_order);                    \
  ulong _CL_OVERLOADABLE _cl_##NAME##_explicit (                               \
      volatile SPACE atomic_ulong *, long, memory_order, memory_scope);        \
                                                                              \
  ulong _CL_OVERLOADABLE NAME (volatile SPACE atomic_ulong *object,           \
                               long offset)                                   \
  {                                                                           \
    return _cl_##NAME (object, offset);                                        \
  }                                                                           \
  ulong _CL_OVERLOADABLE NAME##_explicit (                                   \
      volatile SPACE atomic_ulong *object, long offset, memory_order order)   \
  {                                                                           \
    return _cl_##NAME##_explicit (object, offset, order);                     \
  }                                                                           \
  ulong _CL_OVERLOADABLE NAME##_explicit (                                   \
      volatile SPACE atomic_ulong *object, long offset, memory_order order,   \
      memory_scope scope)                                                     \
  {                                                                           \
    return _cl_##NAME##_explicit (object, offset, order, scope);              \
  }

POCL_POINTER_RMW (atomic_fetch_add, __global)
POCL_POINTER_RMW (atomic_fetch_add, __local)
POCL_POINTER_RMW (atomic_fetch_add, __generic)
POCL_POINTER_RMW (atomic_fetch_sub, __global)
POCL_POINTER_RMW (atomic_fetch_sub, __local)
POCL_POINTER_RMW (atomic_fetch_sub, __generic)

#undef POCL_POINTER_RMW
