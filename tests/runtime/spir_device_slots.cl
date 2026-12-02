#ifdef SLOT_SIGNATURE_MISMATCH
#define SLOT_TYPE uint
#else
#define SLOT_TYPE int
#endif

__attribute__ ((reqd_work_group_size (SLOT_WORK_GROUP_SIZE, 1, 1)))
kernel void write_value (global SLOT_TYPE *out)
{
  volatile local int scratch[SLOT_VALUE];
  if (get_local_id (0) == 0)
    {
      uint index = ((uint)out[0]) % SLOT_VALUE;
      scratch[index] = SLOT_VALUE;
      out[0] = scratch[index];
    }
}
