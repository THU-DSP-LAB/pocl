#ifndef POCL_DEBUG_SYNC_H
#define POCL_DEBUG_SYNC_H

#include "pocl_threads.h"

typedef struct
{
  pocl_lock_t console;
  pocl_lock_t graph;
  pocl_cond_t graph_ready;
} pocl_debug_sync;

#if defined(ENABLE_LLVM_PLATFORM_SUPPORT) && !defined(BUILDING_POCLD)
#ifdef __cplusplus
extern "C" {
#endif

const pocl_debug_sync *pocl_process_debug_sync (void);

#ifdef __cplusplus
}
#endif
#endif

#endif
