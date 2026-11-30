/* Float-coordinate sampling of linear device memory. Integer-valued builtins
   only admit nearest filtering. Spatial dimensions and array layers are
   independent: address modes transform the former, while layers are clamped. */
typedef struct
{
  global dev_image_t *image;
  float4 coordinates;
  dev_sampler_t sampler;
} pocl_cuda_sample;

static inline int4
pocl_cuda_texture_limits (global dev_image_t *image)
{
  return max ((int4)(image->_width, image->_height, image->_depth, 1),
              (int4)(1));
}

static inline float4
pocl_cuda_pixel_position (pocl_cuda_sample sample, int4 limits)
{
  const float4 coords = sample.coordinates;
  const int mode = sample.sampler & CLK_ADDRESS_MASK;
  const int repeat = -(mode == CLK_ADDRESS_REPEAT);
  const int mirror = -(mode == CLK_ADDRESS_MIRRORED_REPEAT);
  const int scale = -((sample.sampler & CLK_NORMALIZED_COORDS_TRUE) != 0);
  float4 normalized = select (coords, coords - floor (coords), (int4)repeat);
  const float4 mirrored = fabs (coords - 2.0f * rint (0.5f * coords));
  normalized = select (normalized, mirrored, (int4)mirror);
  return normalized * select ((float4)(1.0f), convert_float4 (limits),
                              (int4)scale);
}

static inline int4
pocl_cuda_sample_address (int4 coordinate, int4 limits, dev_sampler_t sampler)
{
  const int mode = sampler & CLK_ADDRESS_MASK;
  const int edge = -((mode == CLK_ADDRESS_CLAMP_TO_EDGE)
                     | (mode == CLK_ADDRESS_MIRRORED_REPEAT));
  const int4 wrapped = select (select (coordinate, coordinate + limits,
                                       coordinate < (int4)(0)),
                               coordinate - limits, coordinate >= limits);
  const int4 clamped = clamp (coordinate, (int4)(0), limits - 1);
  const int repeat = -(mode == CLK_ADDRESS_REPEAT);
  return select (select (coordinate, wrapped, (int4)repeat), clamped,
                 (int4)edge);
}

static inline uint4
pocl_cuda_read_linear (pocl_cuda_sample sample, float4 position, int4 limits)
{
  global dev_image_t *image = sample.image;
  const float4 shifted = position - (float4)(0.5f);
  const float4 lower = floor (shifted);
  const int y_axis = image->_height != 0;
  const int z_axis = image->_depth != 0;
  /* Half-pixel centering yields -1 on a missing axis. Such an axis must
     contribute zero to the storage address, regardless of address mode.
     The array layer is set separately after spatial addressing. */
  const int4 active = -(int4)(1, y_axis, z_axis, 0);
  const int4 first = select ((int4)(0), convert_int4_sat (lower), active);
  const float4 fraction = shifted - lower;
  const uint taps = 2U << (y_axis + z_axis);
  const float4 rest = 1.0f - fraction;
  float4 sum = (float4)(0.0f);
#pragma clang loop unroll(disable)
  for (uint tap = 0; tap < taps; ++tap)
    {
      const int4 upper = -(int4)((tap & 1U) != 0, (tap & 2U) != 0,
                                 (tap & 4U) != 0, 0);
      const int4 addressed = pocl_cuda_sample_address (
          first - upper, limits, sample.sampler);
      const int4 coord = get_image_array_offset_float (
          image, addressed, sample.coordinates);
      const float4 weights = select (rest, fraction, upper);
      const float weight = weights.x * (y_axis ? weights.y : 1.0f)
                           * (z_axis ? weights.z : 1.0f);
      sum += weight * as_float4 (
          pocl_read_pixel (image, coord, POCL_IMAGE_RESULT_f));
    }
  return as_uint4 (sum);
}

static inline __attribute__ ((always_inline)) uint4
pocl_cuda_read_pixel_floatc (pocl_cuda_sample sample, pocl_image_result kind)
{
  const int4 limits = pocl_cuda_texture_limits (sample.image);
  const float4 position = pocl_cuda_pixel_position (sample, limits);
  if (kind == POCL_IMAGE_RESULT_f && (sample.sampler & CLK_FILTER_LINEAR))
    return pocl_cuda_read_linear (sample, position, limits);
  const int4 addressed = pocl_cuda_sample_address (
      convert_int4_sat (floor (position)), limits, sample.sampler);
  const int4 coord = get_image_array_offset_float (
      sample.image, addressed, sample.coordinates);
  return pocl_read_pixel (sample.image, coord, kind);
}
