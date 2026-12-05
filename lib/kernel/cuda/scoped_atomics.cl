/* The SM89 GPIDL library overrides the selected integer atomic bodies. */
#define POCL_GPIDL_SCOPED_ATOMICS
#include "../svm_atomics_host.cl"

#if defined(cl_khr_int64_base_atomics) && defined(cl_khr_int64_extended_atomics)
#include "scoped_legacy_atomics.inc"
#endif

#if defined(cl_khr_fp64) && defined(cl_khr_int64_base_atomics) \
    && defined(cl_khr_int64_extended_atomics)
#include "scoped_double_atomics.inc"
#endif
