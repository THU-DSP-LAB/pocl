/* SPDX-License-Identifier: MIT */

#ifndef POCL_CMDBUF_PROFILING_H
#define POCL_CMDBUF_PROFILING_H

#include "pocl_cmdbuf_replay.h"

cl_int pocl_prepare_replay_profiling (const pocl_cmdbuf_replay *replay);
void pocl_record_replay_profiling (cl_event event, cl_int status);
void pocl_release_replay_profiling (cl_event event);

#endif
