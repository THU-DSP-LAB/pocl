#include "pipe_layout.h"

typedef enum { PIPE_READ, PIPE_WRITE } pipe_direction;

typedef struct {
  __global pocl_pipe_sequence *claim;
  __global pocl_pipe_sequence *bound;
  __global pocl_pipe_sequence *frontier;
} pipe_cursors;

static inline ulong
pipe_cas (__global ulong *address, ulong expected, ulong value)
{
  ulong previous;
  __asm__ volatile ("atom.global.cas.b64 %0, [%1], %2, %3;"
                    : "=l"(previous)
                    : "l"(address), "l"(expected), "l"(value)
                    : "memory");
  return previous;
}

static inline uint
pipe_load_count (__global uint *address)
{
  uint count;
  __asm__ volatile ("atom.global.cas.b32 %0, [%1], 0, 0;"
                    : "=r"(count) : "l"(address) : "memory");
  return count;
}

static inline void
pipe_store_count (__global uint *address, uint count)
{
  uint previous;
  __asm__ volatile ("atom.global.exch.b32 %0, [%1], %2;"
                    : "=r"(previous) : "l"(address), "r"(count) : "memory");
}

static inline bool
pipe_valid_token (ulong token)
{
  return token != 0 && token != (ulong)-1;
}

static inline void
pipe_fence (void)
{
  // Publish packet data before marking its slot done, and acquire the
  // preceding owner's writes after observing a completed reservation.
  __asm__ volatile ("fence.acq_rel.gpu;" ::: "memory");
}

static inline ulong
pipe_observe (__global ulong *address)
{
  return pipe_cas (address, 0, 0);
}

static inline void
pipe_record (__global ulong *address, ulong value)
{
  ulong previous;
  __asm__ volatile ("atom.global.exch.b64 %0, [%1], %2;"
                    : "=l"(previous) : "l"(address), "l"(value) : "memory");
}

static inline pipe_cursors
pipe_direction_cursors (__global pocl_cuda_pipe_header *ring,
                        pipe_direction direction)
{
  if (direction == PIPE_WRITE)
    return (pipe_cursors){ &ring->write_claimed, &ring->read_reclaimed,
                           &ring->write_published };
  return (pipe_cursors){ &ring->read_claimed, &ring->write_published,
                         &ring->read_reclaimed };
}

static inline __global pocl_cuda_pipe_slot *
pipe_slots (__global pocl_cuda_pipe_header *ring)
{
  return (__global pocl_cuda_pipe_slot *)(ring + 1);
}

/* floor(2^64 / capacity) gives a quotient at most one below the
   exact quotient; the final correction handles every capacity. */
static inline ulong
pipe_index (__global pocl_cuda_pipe_header *ring, ulong sequence)
{
  ulong quotient;
  __asm__ ("mul.hi.u64 %0, %1, %2;"
           : "=l"(quotient) : "l"(sequence), "l"(ring->reciprocal));
  ulong capacity = ring->capacity;
  ulong remainder = sequence - quotient * capacity;
  ulong corrected = remainder >= capacity ? remainder - capacity : remainder;
  return capacity == 1 ? 0 : corrected;
}

static inline __global pocl_cuda_pipe_slot *
pipe_slot (__global pocl_cuda_pipe_header *ring, ulong sequence)
{
  return pipe_slots (ring) + pipe_index (ring, sequence);
}

static inline __global uint *
pipe_count (__global pocl_cuda_pipe_slot *slot, pipe_direction direction)
{
  return direction == PIPE_WRITE ? &slot->write_count : &slot->read_count;
}

static inline __global ulong *
pipe_done (__global pocl_cuda_pipe_slot *slot, pipe_direction direction)
{
  return direction == PIPE_WRITE ? &slot->write_done : &slot->read_done;
}

static __attribute__ ((noinline)) ulong
pocl_cuda_pipe_claim (__global pocl_cuda_pipe_header *ring, uint count,
            pipe_direction direction)
{
  if (count == 0 || count > ring->capacity)
    return 0;

  pipe_cursors cursors = pipe_direction_cursors (ring, direction);
  ulong start, observed, available;
  uint amount;
  do
    {
      start = pipe_observe (cursors.claim);
      ulong bound = pipe_observe (cursors.bound);
      available = direction == PIPE_WRITE
                      ? (ulong)ring->capacity - (start - bound)
                      : bound - start;
      // A no-op CAS validates an unavailable snapshot. An out-of-range
      // distance implies another claim has already changed start.
      amount = available <= ring->capacity && available >= count ? count : 0;
      observed = pipe_cas (cursors.claim, start, start + amount);
    }
  while (observed != start);

  if (amount == 0)
    return 0;
  pipe_fence ();
  pipe_store_count (pipe_count (pipe_slot (ring, start), direction), amount);
  return start + 1;
}

static __attribute__ ((noinline)) void
pocl_cuda_pipe_publish (__global pocl_cuda_pipe_header *ring, ulong token,
              pipe_direction direction)
{
  pipe_cursors cursors = pipe_direction_cursors (ring, direction);
  pipe_fence ();
  pipe_record (pipe_done (pipe_slot (ring, token - 1), direction), token);

  // Any committer can advance over a contiguous sequence of finished ranges.
  bool ready;
  do
    {
      ulong start = pipe_observe (cursors.frontier);
      __global pocl_cuda_pipe_slot *slot = pipe_slot (ring, start);
      ready = pipe_observe (pipe_done (slot, direction)) == start + 1;
      if (ready)
        {
          pipe_fence ();
          uint count = pipe_load_count (pipe_count (slot, direction));
          pipe_cas (cursors.frontier, start, start + count);
        }
    }
  while (ready);
  pipe_fence ();
}

typedef struct {
  ulong token;
  uint index;
  pipe_direction direction;
} pipe_access;

static __attribute__ ((noinline)) __global uchar *
pocl_cuda_pipe_packet (__global pocl_cuda_pipe_header *ring, ulong token,
                      ulong index_and_direction)
{
  uint index = (uint)index_and_direction;
  pipe_direction direction = (pipe_direction)(index_and_direction >> 32);
  ulong start = token - 1;
  uint count = pipe_load_count (pipe_count (pipe_slot (ring, start), direction));
  bool valid = pipe_valid_token (token) & (index < count);
  __global uchar *storage
      = (__global uchar *)(pipe_slots (ring) + ring->capacity);
  ulong slot = pipe_index (ring, start + index);
  return valid ? storage + slot * ring->packet_size : 0;
}

static inline int
pipe_transfer (__global pocl_cuda_pipe_header *ring, __generic uchar *packet,
               pipe_access access)
{
  ulong index_and_direction = ((ulong)access.direction << 32) | access.index;
  __global uchar *data
      = pocl_cuda_pipe_packet (ring, access.token, index_and_direction);
  if (!data)
    return -1;

  for (uint i = 0; i < ring->packet_size; ++i)
    if (access.direction == PIPE_WRITE)
      data[i] = packet[i];
    else
      packet[i] = data[i];
  return 0;
}

static inline int
pipe_single (__global pocl_cuda_pipe_header *ring, __generic uchar *packet,
             pipe_direction direction)
{
  ulong token = pocl_cuda_pipe_claim (ring, 1, direction);
  if (!pipe_valid_token (token))
    return -1;
  int result = pipe_transfer (ring, packet, (pipe_access){ token, 0, direction });
  pocl_cuda_pipe_publish (ring, token, direction);
  return result;
}

static inline uint
pipe_occupancy (__global pocl_cuda_pipe_header *ring)
{
  while (true)
    {
      ulong read = pipe_observe (&ring->read_claimed);
      ulong available = pipe_observe (&ring->write_published) - read;
      if (available <= ring->capacity)
        return (uint)available;
    }
}

#define DEFINE_WORK_ITEM_PIPE(NAME, MODE, DIRECTION)                          \
  int __##NAME##_pipe_2 (__global pocl_cuda_pipe_header *ring,                \
                        __generic uchar *packet, uint size, uint alignment)  \
  {                                                                           \
    return size == ring->packet_size ? pipe_single (ring, packet, DIRECTION)   \
                                     : -1;                                    \
  }                                                                           \
  __generic void *__reserve_##NAME##_pipe (                                   \
      __global pocl_cuda_pipe_header *ring, uint count, uint size,             \
      uint alignment)                                                         \
  {                                                                           \
    return (__generic void *)(size == ring->packet_size                       \
                                  ? pocl_cuda_pipe_claim (ring, count, DIRECTION)       \
                                  : 0);                                       \
  }                                                                           \
  int __##NAME##_pipe_4 (__global pocl_cuda_pipe_header *ring,                  \
                        __generic void *token, uint index,                    \
                        __generic uchar *packet, uint size, uint alignment)  \
  {                                                                           \
    return size == ring->packet_size                                         \
               ? pipe_transfer (ring, packet, (pipe_access){ (ulong)token, index, DIRECTION })\
               : -1;                                                         \
  }                                                                           \
  void __commit_##NAME##_pipe (__global pocl_cuda_pipe_header *ring,            \
                               __generic void *token, uint size,             \
                               uint alignment)                               \
  {                                                                           \
    if (pipe_valid_token ((ulong)token) && size == ring->packet_size)                                   \
      pocl_cuda_pipe_publish (ring, (ulong)token, DIRECTION);                            \
  }                                                                           \
  uint __get_pipe_max_packets_##MODE (__global pocl_cuda_pipe_header *ring,    \
                                      uint size, uint alignment)             \
  {                                                                           \
    return ring->capacity;                                                    \
  }                                                                           \
  uint __get_pipe_num_packets_##MODE (__global pocl_cuda_pipe_header *ring,    \
                                      uint size, uint alignment)             \
  {                                                                           \
    return pipe_occupancy (ring);                                             \
  }

DEFINE_WORK_ITEM_PIPE (read, ro, PIPE_READ)
DEFINE_WORK_ITEM_PIPE (write, wo, PIPE_WRITE)

bool
pocl_pipe_is_valid (__generic void *token)
  __asm__ ("_Z19is_valid_reserve_id13ocl_reserveid");

bool
pocl_pipe_is_valid (__generic void *token)
{
  return pipe_valid_token ((ulong)token);
}

#include "pipe_collectives.cl"
