#ifndef POCL_SEMAPHORE_OPAQUE_FD_H
#define POCL_SEMAPHORE_OPAQUE_FD_H

#include <stdint.h>

typedef struct pocl_semaphore_opaque_fd pocl_semaphore_opaque_fd;

pocl_semaphore_opaque_fd *pocl_semaphore_fd_create (void);
pocl_semaphore_opaque_fd *pocl_semaphore_fd_import (int fd);
int pocl_semaphore_fd_export (const pocl_semaphore_opaque_fd *handle);
void pocl_semaphore_fd_release (pocl_semaphore_opaque_fd *handle);
uint32_t pocl_semaphore_fd_payload (const pocl_semaphore_opaque_fd *handle);
int pocl_semaphore_fd_transition (pocl_semaphore_opaque_fd *handle,
                                  uint32_t expected, uint32_t desired);

int pocl_semaphore_fd_same (const pocl_semaphore_opaque_fd *left,
                            const pocl_semaphore_opaque_fd *right);
int pocl_semaphore_fd_reserve (pocl_semaphore_opaque_fd *handle, uint32_t expected);
void pocl_semaphore_fd_unreserve (pocl_semaphore_opaque_fd *handle);
/* Wait for a payload change or return ETIMEDOUT for a scheduler recheck. */
int pocl_semaphore_fd_wait_change (const pocl_semaphore_opaque_fd *handle,
                                  uint32_t observed);

#endif
