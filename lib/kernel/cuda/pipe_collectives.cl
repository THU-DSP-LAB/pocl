/* Shared by the work-group and sub-group forms of the Clang pipe ABI. */
size_t get_local_linear_id (void) __attribute__ ((overloadable));

typedef struct {
  bool subgroup;
  pipe_direction direction;
} pipe_collective;

typedef struct {
  uint lane;
  uint leader;
} pipe_participants;

static inline pipe_participants
pipe_group_participants (bool subgroup)
{
  if (!subgroup)
    return (pipe_participants){ (uint)get_local_linear_id (), 0 };

  uint lane;
  __asm__ volatile ("mov.u32 %0, %%laneid;" : "=r"(lane));
  return (pipe_participants){ lane, 0 };
}

static inline ulong
pipe_wg_broadcast (ulong token, uint lane)
{
  ulong result;
  __asm__ volatile (
      "{\n\t"
      ".shared .align 8 .b8 pipe_token[8];\n\t"
      ".reg .pred leader;\n\t"
      "setp.eq.u32 leader, %2, 0;\n\t"
      "@leader st.shared.b64 [pipe_token], %1;\n\t"
      "bar.sync 0;\n\t"
      "ld.shared.b64 %0, [pipe_token];\n\t"
      "bar.sync 0;\n\t"
      "}"
      : "=l"(result) : "l"(token), "r"(lane) : "memory");
  return result;
}

static inline ulong
pipe_sg_broadcast (ulong token, pipe_participants participants)
{
  uint low = (uint)token;
  uint high = (uint)(token >> 32);
  uint result_low, result_high;
  __asm__ volatile (
      "{\n\t"
      ".reg .b32 collective_mask;\n\t"
      "activemask.b32 collective_mask;\n\t"
      "shfl.sync.idx.b32 %0, %2, %4, 31, collective_mask;\n\t"
      "shfl.sync.idx.b32 %1, %3, %4, 31, collective_mask;\n\t"
      "}"
      : "=&r"(result_low), "=r"(result_high)
      : "r"(low), "r"(high), "r"(participants.leader)
      : "memory");
  return ((ulong)result_high << 32) | result_low;
}

static inline ulong
pipe_collective_claim (__global pocl_cuda_pipe_header *ring, uint count,
                       pipe_collective collective)
{
  pipe_participants participants = pipe_group_participants (collective.subgroup);
  ulong token = 0;
  if (participants.lane == participants.leader)
    token = pocl_cuda_pipe_claim (ring, count, collective.direction);
  token = collective.subgroup ? pipe_sg_broadcast (token, participants)
                              : pipe_wg_broadcast (token, participants.lane);
  pipe_fence ();
  return token;
}

static inline void
pipe_collective_publish (__global pocl_cuda_pipe_header *ring, ulong token,
                         pipe_collective collective)
{
  pipe_participants participants = pipe_group_participants (collective.subgroup);
  pipe_fence ();
  if (collective.subgroup)
    token = pipe_sg_broadcast (token, participants);
  else
    __asm__ volatile ("bar.sync 0;" ::: "memory");

  if (participants.lane == participants.leader && pipe_valid_token (token))
    pocl_cuda_pipe_publish (ring, token, collective.direction);

  if (collective.subgroup)
    {
      token = pipe_sg_broadcast (token, participants);
      if (pipe_valid_token (token))
        pipe_observe (pipe_done (pipe_slot (ring, token - 1),
                                 collective.direction));
    }
  else
    __asm__ volatile ("bar.sync 0;" ::: "memory");
  pipe_fence ();
}

#define DEFINE_COLLECTIVE_PIPE(GROUP, NAME, SCOPE, DIRECTION)                 \
  __generic void *__##GROUP##_reserve_##NAME##_pipe (                       \
      __global pocl_cuda_pipe_header *ring, uint count, uint size,           \
      uint alignment)                                                       \
  {                                                                         \
    const pipe_collective collective = { SCOPE, DIRECTION };                 \
    return (__generic void *)(size == ring->packet_size                      \
                                  ? pipe_collective_claim (ring, count,     \
                                                           collective)      \
                                  : 0);                                     \
  }                                                                         \
  void __##GROUP##_commit_##NAME##_pipe (                                   \
      __global pocl_cuda_pipe_header *ring, __generic void *token,           \
      uint size, uint alignment)                                           \
  {                                                                         \
    const pipe_collective collective = { SCOPE, DIRECTION };                 \
    if (size == ring->packet_size)                                          \
      pipe_collective_publish (ring, (ulong)token, collective);              \
  }

DEFINE_COLLECTIVE_PIPE (work_group, read, false, PIPE_READ)
DEFINE_COLLECTIVE_PIPE (work_group, write, false, PIPE_WRITE)
DEFINE_COLLECTIVE_PIPE (sub_group, read, true, PIPE_READ)
DEFINE_COLLECTIVE_PIPE (sub_group, write, true, PIPE_WRITE)
