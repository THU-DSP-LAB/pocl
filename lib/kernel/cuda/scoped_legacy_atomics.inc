/* Legacy long/ulong entry points use the same named-space GPIDL atomic ABI
 * as modern atomics. Retain the library's acquire/release legacy ordering. */
#define POCL_LEGACY_ATOMICS(Q, T, AT, PAIR, MIN, MAX)                          \
  POCL_LEGACY_RMW (Q, T, AT, add, add)                                       \
  POCL_LEGACY_RMW (Q, T, AT, sub, sub)                                       \
  POCL_LEGACY_RMW (Q, T, AT, xchg, exchange)                                 \
  POCL_LEGACY_RMW (Q, T, AT, and, and)                                       \
  POCL_LEGACY_RMW (Q, T, AT, or, or)                                         \
  POCL_LEGACY_RMW (Q, T, AT, xor, xor)                                       \
  POCL_LEGACY_RMW (Q, T, AT, min, MIN)                                       \
  POCL_LEGACY_RMW (Q, T, AT, max, MAX)                                       \
  POCL_LEGACY_STEP (Q, T, AT, inc, add)                                      \
  POCL_LEGACY_STEP (Q, T, AT, dec, sub)                                      \
  T _CL_OVERLOADABLE atomic_cmpxchg (volatile Q T *p, T compare, T value)     \
  {                                                                         \
    return __pocl_gpidl_atomic_v1_cas (                                      \
        (volatile Q AT *)p, (PAIR)(compare, value),                          \
        (int4)(memory_order_acq_rel, memory_order_acquire,                   \
               memory_scope_device, 0));                                    \
  }                                                                         \
  T _CL_OVERLOADABLE atom_cmpxchg (volatile Q T *p, T compare, T value)       \
  {                                                                         \
    return atomic_cmpxchg (p, compare, value);                               \
  }

#define POCL_LEGACY_CONTROL                                                  \
  ((int4)(memory_order_acq_rel, memory_order_relaxed, memory_scope_device, 0))

#define POCL_LEGACY_RMW(Q, T, AT, KIND, MARKER)                               \
  T _CL_OVERLOADABLE atomic_##KIND (volatile Q T *p, T value)                \
  {                                                                         \
    return __pocl_gpidl_atomic_v1_##MARKER (                                  \
        (volatile Q AT *)p, value, POCL_LEGACY_CONTROL);                      \
  }                                                                         \
  T _CL_OVERLOADABLE atom_##KIND (volatile Q T *p, T value)                  \
  {                                                                         \
    return atomic_##KIND (p, value);                                         \
  }

#define POCL_LEGACY_STEP(Q, T, AT, KIND, MARKER)                              \
  T _CL_OVERLOADABLE atomic_##KIND (volatile Q T *p)                         \
  {                                                                         \
    return __pocl_gpidl_atomic_v1_##MARKER (                                  \
        (volatile Q AT *)p, (T)1, POCL_LEGACY_CONTROL);                       \
  }                                                                         \
  T _CL_OVERLOADABLE atom_##KIND (volatile Q T *p)                            \
  {                                                                         \
    return atomic_##KIND (p);                                                \
  }

#define POCL_LEGACY_SPACE(Q)                                                 \
  POCL_LEGACY_ATOMICS (Q, long, atomic_long, long2, smin, smax)               \
  POCL_LEGACY_ATOMICS (Q, ulong, atomic_ulong, ulong2, umin, umax)

POCL_LEGACY_SPACE (__global)
POCL_LEGACY_SPACE (__local)
#ifdef __opencl_c_generic_address_space
POCL_LEGACY_SPACE (__generic)
#endif

#undef POCL_LEGACY_SPACE
#undef POCL_LEGACY_STEP
#undef POCL_LEGACY_RMW
#undef POCL_LEGACY_CONTROL
#undef POCL_LEGACY_ATOMICS
