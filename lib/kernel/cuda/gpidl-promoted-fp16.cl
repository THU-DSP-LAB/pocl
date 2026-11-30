#include "../core-math/common_types.h"

/* Half values widen exactly. The CUDA FP32 implementations and explicit
   half rounding meet the OpenCL half accuracy contract on the GPIDL path. */
half _CL_OVERLOADABLE tan (half x) { return convert_half_rte (tan ((float)x)); }
DEFINE_FP16_EXPR_V_V (tan)

half _CL_OVERLOADABLE tanpi (half x) { return convert_half_rte (tanpi ((float)x)); }
DEFINE_FP16_EXPR_V_V (tanpi)

half _CL_OVERLOADABLE cbrt (half x) { return convert_half_rte (cbrt ((float)x)); }
DEFINE_FP16_EXPR_V_V (cbrt)

half _CL_OVERLOADABLE sincos (half x, private half *cosval)
{
  float cosine;
  float sine = sincos ((float)x, &cosine);
  *cosval = convert_half_rte (cosine);
  return convert_half_rte (sine);
}
IMPLEMENT_BUILTIN_V_VPV_ADDRSPACE (sincos, half, local)
IMPLEMENT_BUILTIN_V_VPV_ADDRSPACE (sincos, half, global)
IMPLEMENT_BUILTIN_V_VPV (sincos, half2, half, half, lo, hi)
IMPLEMENT_BUILTIN_V_VPV (sincos, half3, half2, half, lo, s2)
IMPLEMENT_BUILTIN_V_VPV (sincos, half4, half2, half2, lo, hi)
IMPLEMENT_BUILTIN_V_VPV (sincos, half8, half4, half4, lo, hi)
IMPLEMENT_BUILTIN_V_VPV (sincos, half16, half8, half8, lo, hi)
