/* Private library calls retain pointer address spaces through IR linking.
 * Control is (success order, failure order, scope, reserved). The comparison
 * operand is used only by CAS. The public library overload ABI stays fixed. */
#define POCL_JOIN_TOKENS_(A, B) A##B
#define POCL_JOIN_TOKENS(A, B) POCL_JOIN_TOKENS_ (A, B)
#define POCL_ATOMIC_PAIR POCL_JOIN_TOKENS (NONATOMIC_TYPE, 2)

NONATOMIC_TYPE _CL_OVERLOADABLE
__pocl_gpidl_atomic_v1_load (volatile Q ATOMIC_TYPE *, int4);
void _CL_OVERLOADABLE
__pocl_gpidl_atomic_v1_store (volatile Q ATOMIC_TYPE *, NONATOMIC_TYPE, int4);
NONATOMIC_TYPE _CL_OVERLOADABLE
__pocl_gpidl_atomic_v1_cas (volatile Q ATOMIC_TYPE *, POCL_ATOMIC_PAIR, int4);

#define POCL_ATOMIC_CONTROL(SUCCESS, FAILURE, SCOPE)                          \
  ((int4) ((SUCCESS), (FAILURE), (SCOPE), 0))

NONATOMIC_TYPE _CL_OVERLOADABLE
QUAL (__pocl_atomic_load) (volatile Q ATOMIC_TYPE *object, memory_order order,
                           memory_scope scope)
{
  return __pocl_gpidl_atomic_v1_load (
      object, POCL_ATOMIC_CONTROL (order, memory_order_relaxed, scope));
}

void _CL_OVERLOADABLE
QUAL (__pocl_atomic_store) (volatile Q ATOMIC_TYPE *object,
                            NONATOMIC_TYPE desired, memory_order order,
                            memory_scope scope)
{
  __pocl_gpidl_atomic_v1_store (
      object, desired, POCL_ATOMIC_CONTROL (order, memory_order_relaxed, scope));
}

#define POCL_DEFINE_SCOPED_RMW(FUNCTION, MARKER)                           \
  NONATOMIC_TYPE _CL_OVERLOADABLE                                          \
  MARKER (volatile Q ATOMIC_TYPE *, NONATOMIC_TYPE, int4);                  \
  NONATOMIC_TYPE _CL_OVERLOADABLE QUAL (FUNCTION) (                        \
      volatile Q ATOMIC_TYPE *object, NONATOMIC_TYPE value,                 \
      memory_order order, memory_scope scope)                              \
  {                                                                        \
    return MARKER (object, value,                                           \
                   POCL_ATOMIC_CONTROL (order, memory_order_relaxed, scope)); \
  }

POCL_DEFINE_SCOPED_RMW (__pocl_atomic_exchange, __pocl_gpidl_atomic_v1_exchange)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_add, __pocl_gpidl_atomic_v1_add)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_sub, __pocl_gpidl_atomic_v1_sub)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_and, __pocl_gpidl_atomic_v1_and)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_or, __pocl_gpidl_atomic_v1_or)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_xor, __pocl_gpidl_atomic_v1_xor)
#ifdef POCL_SIGNED_INTEGER
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_min, __pocl_gpidl_atomic_v1_smin)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_max, __pocl_gpidl_atomic_v1_smax)
#else
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_min, __pocl_gpidl_atomic_v1_umin)
POCL_DEFINE_SCOPED_RMW (__pocl_atomic_fetch_max, __pocl_gpidl_atomic_v1_umax)
#endif
#undef POCL_DEFINE_SCOPED_RMW

#ifdef POCL_GPIDL_ATOMIC_FLAG_WORD
bool _CL_OVERLOADABLE
QUAL (__pocl_atomic_flag_test_and_set) (volatile Q ATOMIC_TYPE *object,
                                        memory_order order, memory_scope scope)
{
  return __pocl_gpidl_atomic_v1_exchange (
             object, 1, POCL_ATOMIC_CONTROL (order, memory_order_relaxed, scope))
         != 0;
}

void _CL_OVERLOADABLE
QUAL (__pocl_atomic_flag_clear) (volatile Q ATOMIC_TYPE *object,
                                 memory_order order, memory_scope scope)
{
  __pocl_gpidl_atomic_v1_store (
      object, 0, POCL_ATOMIC_CONTROL (order, memory_order_relaxed, scope));
}
#endif

/* Hardware returns the old value with strong CAS semantics. OpenCL weak CAS
 * permits spurious failure, so the same primitive also implements weak. */
#define POCL_DEFINE_SCOPED_CAS(KIND)                                          \
  bool _CL_OVERLOADABLE QUAL (__pocl_atomic_compare_exchange_##KIND) (        \
      volatile Q ATOMIC_TYPE *object, ARG2_AS NONATOMIC_TYPE *expected,        \
      NONATOMIC_TYPE desired, memory_order success, memory_order failure,      \
      memory_scope scope)                                                    \
  {                                                                          \
    const NONATOMIC_TYPE compare = *expected;                                  \
    const NONATOMIC_TYPE old = __pocl_gpidl_atomic_v1_cas (                    \
        object, (POCL_ATOMIC_PAIR) (compare, desired),                        \
        POCL_ATOMIC_CONTROL (success, failure, scope));                       \
    if (old != compare)                                                      \
      *expected = old;                                                       \
    return old == compare;                                                    \
  }

POCL_DEFINE_SCOPED_CAS (strong)
POCL_DEFINE_SCOPED_CAS (weak)
#undef POCL_DEFINE_SCOPED_CAS
#undef POCL_ATOMIC_CONTROL
#undef POCL_ATOMIC_PAIR
#undef POCL_JOIN_TOKENS
#undef POCL_JOIN_TOKENS_
