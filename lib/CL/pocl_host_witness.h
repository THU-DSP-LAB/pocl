#ifndef POCL_HOST_WITNESS_H
#define POCL_HOST_WITNESS_H

#include <stdio.h>

extern int pocl_host_witness_enabled;

/* Keep formatting and argument evaluation off the ordinary API path. */
#define POCL_WITNESS(fmt, ...)                                                \
  do                                                                          \
    {                                                                         \
      if (pocl_host_witness_enabled)                                           \
        fprintf (stderr, "YANG_HOST_WITNESS|%s|" fmt "\n", __func__,            \
                 __VA_ARGS__);                                                \
    }                                                                         \
  while (0)

#define POCL_WITNESS_INFO(param, status, fmt, ...)                            \
  POCL_WITNESS ("param=0x%x value=%d size=%d status=%d " fmt,                 \
                (unsigned)(param), param_value != NULL,                        \
                param_value_size_ret != NULL, (int)(status), __VA_ARGS__)

#endif
