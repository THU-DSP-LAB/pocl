/* Retirement requires evidence about the submitted stream work. */

#ifndef POCL_CUDA_COMPLETION_H
#define POCL_CUDA_COMPLETION_H

typedef enum
{
  POCL_CUDA_NOT_ISSUED,
  POCL_CUDA_STREAM_DRAINED,
  POCL_CUDA_END_RECORDED,
  POCL_CUDA_COMPLETION_UNPROVED,
} pocl_cuda_submission;

typedef enum
{
  POCL_CUDA_NOT_OBSERVED,
  POCL_CUDA_NOT_READY,
  POCL_CUDA_OBSERVED_COMPLETE,
} pocl_cuda_observation;

typedef enum
{
  POCL_CUDA_RETIRE,
  POCL_CUDA_POLL,
  POCL_CUDA_HOLD,
} pocl_cuda_completion_action;

static inline pocl_cuda_completion_action
pocl_cuda_completion_next (pocl_cuda_submission submission,
                           pocl_cuda_observation observation)
{
  if (submission == POCL_CUDA_NOT_ISSUED)
    return POCL_CUDA_RETIRE;
  if (submission == POCL_CUDA_COMPLETION_UNPROVED)
    return POCL_CUDA_HOLD;
  if (observation == POCL_CUDA_OBSERVED_COMPLETE)
    return POCL_CUDA_RETIRE;
  if (submission == POCL_CUDA_END_RECORDED
      && observation == POCL_CUDA_NOT_READY)
    return POCL_CUDA_POLL;
  return POCL_CUDA_HOLD;
}

#endif
