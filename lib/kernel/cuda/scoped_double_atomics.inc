/* GPU instructions operate on these double atomic operands as 64-bit bit
 * patterns. This also preserves the representation returned through expected. */
#define POCL_DOUBLE_CONTROL(ORDER, FAILURE, SCOPE) \
  ((int4)((ORDER), (FAILURE), (SCOPE), 0))

#define POCL_DOUBLE_CAS(QUAL, Q, EXPECTED, KIND)                              \
  bool _CL_OVERLOADABLE __pocl_atomic_compare_exchange_##KIND##QUAL (         \
      volatile Q atomic_double *object, EXPECTED double *expected,           \
      double desired, memory_order success, memory_order failure,            \
      memory_scope scope)                                                    \
  {                                                                          \
    const ulong compare = as_ulong (*expected);                              \
    const ulong old = __pocl_gpidl_atomic_v1_cas (                            \
        (volatile Q atomic_ulong *)object, (ulong2)(compare, as_ulong (desired)), \
        POCL_DOUBLE_CONTROL (success, failure, scope));                      \
    if (old != compare)                                                      \
      *expected = as_double (old);                                           \
    return old == compare;                                                    \
  }

#define POCL_DOUBLE_ATOMICS(QUAL, Q, EXPECTED)                                \
  double _CL_OVERLOADABLE __pocl_atomic_load##QUAL (                          \
      volatile Q atomic_double *object, memory_order order, memory_scope scope) \
  {                                                                          \
    return as_double (__pocl_gpidl_atomic_v1_load (                           \
        (volatile Q atomic_ulong *)object,                                   \
        POCL_DOUBLE_CONTROL (order, memory_order_relaxed, scope)));           \
  }                                                                          \
  void _CL_OVERLOADABLE __pocl_atomic_store##QUAL (                           \
      volatile Q atomic_double *object, double desired, memory_order order,  \
      memory_scope scope)                                                    \
  {                                                                          \
    __pocl_gpidl_atomic_v1_store (                                            \
        (volatile Q atomic_ulong *)object, as_ulong (desired),               \
        POCL_DOUBLE_CONTROL (order, memory_order_relaxed, scope));            \
  }                                                                          \
  double _CL_OVERLOADABLE __pocl_atomic_exchange##QUAL (                      \
      volatile Q atomic_double *object, double desired, memory_order order,  \
      memory_scope scope)                                                    \
  {                                                                          \
    return as_double (__pocl_gpidl_atomic_v1_exchange (                       \
        (volatile Q atomic_ulong *)object, as_ulong (desired),               \
        POCL_DOUBLE_CONTROL (order, memory_order_relaxed, scope)));           \
  }                                                                          \
  POCL_DOUBLE_CAS (QUAL, Q, EXPECTED, strong)                                 \
  POCL_DOUBLE_CAS (QUAL, Q, EXPECTED, weak)

POCL_DOUBLE_ATOMICS (__global, __global, __private)
POCL_DOUBLE_ATOMICS (__local, __local, __private)
#ifdef __opencl_c_generic_address_space
POCL_DOUBLE_ATOMICS (__generic, __generic, __generic)
#endif

#undef POCL_DOUBLE_ATOMICS
#undef POCL_DOUBLE_CAS
#undef POCL_DOUBLE_CONTROL
