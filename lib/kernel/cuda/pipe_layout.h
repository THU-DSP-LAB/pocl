#ifndef POCL_CUDA_PIPE_LAYOUT_H
#define POCL_CUDA_PIPE_LAYOUT_H

#ifdef __OPENCL_C_VERSION__
typedef ulong pocl_pipe_sequence;
typedef uint pocl_pipe_word;
#else
#include <stdint.h>
typedef uint64_t pocl_pipe_sequence;
typedef uint32_t pocl_pipe_word;
#endif

typedef struct {
  pocl_pipe_sequence write_claimed;
  pocl_pipe_sequence write_published;
  pocl_pipe_sequence read_claimed;
  pocl_pipe_sequence read_reclaimed;
  pocl_pipe_sequence reciprocal;
  pocl_pipe_word capacity;
  pocl_pipe_word packet_size;
} pocl_cuda_pipe_header;

typedef struct {
  pocl_pipe_sequence write_done;
  pocl_pipe_sequence read_done;
  pocl_pipe_word write_count;
  pocl_pipe_word read_count;
} pocl_cuda_pipe_slot;

#endif
