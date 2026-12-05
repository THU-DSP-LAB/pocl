/* SPDX-License-Identifier: MIT */

#include "pocl_cmdbuf_profiling.h"

#include <stdlib.h>

typedef enum
{
  REPLAY_PROFILE_GATE,
  REPLAY_PROFILE_COMMAND,
  REPLAY_PROFILE_COMPLETE,
} replay_profile_role;

struct pocl_replay_profile
{
  cl_ulong queued;
  cl_ulong submitted;
  cl_ulong first_start;
  cl_ulong last_end;
  cl_bool invalid;
};

static void
profile_event (const pocl_cmdbuf_replay *replay, size_t index,
               struct pocl_replay_profile *profile)
{
  cl_event event = replay->nodes[index]->sync.event.event;
  event->replay_profile = profile;
  event->replay_profile_role = REPLAY_PROFILE_COMMAND;
}

cl_int
pocl_prepare_replay_profiling (const pocl_cmdbuf_replay *replay)
{
  const size_t end = replay->count - 1;
  cl_event completion = replay->nodes[end]->sync.event.event;
  if (!completion->profiling_available)
    return CL_SUCCESS;
  struct pocl_replay_profile *profile = calloc (1, sizeof (*profile));
  if (profile == NULL)
    return CL_OUT_OF_HOST_MEMORY;

  cl_event gate = replay->nodes[POCL_REPLAY_GATE]->sync.event.event;
  gate->replay_profile = profile;
  gate->replay_profile_role = REPLAY_PROFILE_GATE;
  completion->replay_profile = profile;
  completion->replay_profile_role = REPLAY_PROFILE_COMPLETE;
  const size_t first
      = end == POCL_REPLAY_FIRST_COMMAND ? POCL_REPLAY_READY
                                         : POCL_REPLAY_FIRST_COMMAND;
  for (size_t i = first; i < end; ++i)
    profile_event (replay, i, profile);
  return CL_SUCCESS;
}

static void
capture_command_times (cl_event event)
{
  struct pocl_replay_profile *profile = event->replay_profile;
  if (event->time_start == 0 || event->time_end < event->time_start)
    {
      profile->invalid = CL_TRUE;
      return;
    }
  if (profile->first_start == 0 || event->time_start < profile->first_start)
    profile->first_start = event->time_start;
  if (event->time_end > profile->last_end)
    profile->last_end = event->time_end;
}

static void
set_completion_times (cl_event event)
{
  const struct pocl_replay_profile *profile = event->replay_profile;
  if (profile->invalid || profile->queued == 0
      || profile->submitted < profile->queued || profile->first_start == 0
      || profile->first_start < profile->submitted)
    {
      POCL_MSG_ERR ("Invalid timestamp ordering for command buffer replay\n");
      event->profiling_available = CL_FALSE;
      return;
    }
  event->time_queue = profile->queued;
  event->time_submit = profile->submitted;
  event->time_start = profile->first_start;
  event->time_end = profile->last_end;
}

/* All profiled nodes use the execution queue. Its lock serializes updates,
 * and the completion node follows every profiled command in the replay DAG. */
void
pocl_record_replay_profiling (cl_event event, cl_int status)
{
  struct pocl_replay_profile *profile = event->replay_profile;
  if (profile == NULL || status != CL_COMPLETE)
    return;
  switch (event->replay_profile_role)
    {
    case REPLAY_PROFILE_GATE:
      profile->queued = event->time_queue;
      profile->submitted = event->time_submit;
      break;
    case REPLAY_PROFILE_COMMAND:
      capture_command_times (event);
      break;
    case REPLAY_PROFILE_COMPLETE:
      set_completion_times (event);
      break;
    }
}

void
pocl_release_replay_profiling (cl_event event)
{
  if (event->replay_profile != NULL
      && event->replay_profile_role == REPLAY_PROFILE_COMPLETE)
    free (event->replay_profile);
  event->replay_profile = NULL;
}
