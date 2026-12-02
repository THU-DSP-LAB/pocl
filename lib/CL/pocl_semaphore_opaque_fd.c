#define _GNU_SOURCE
#include "pocl_semaphore_opaque_fd.h"

#ifdef __linux__

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <stdio.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/inotify.h>
#include <stddef.h>
#include <unistd.h>

enum { GPIDL_SEMAPHORE_FD_ABI = 2 };
static const uint64_t semaphore_magic = UINT64_C (0x475049444c53454d);
static const int size_seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;

typedef struct
{
  uint64_t magic;
  uint32_t abi;
  uint32_t payload;
  unsigned char notification;
} shared_semaphore;

struct pocl_semaphore_opaque_fd
{
  int fd;
  shared_semaphore *state;
  dev_t device;
  ino_t inode;
  int reserved;
};

static pocl_semaphore_opaque_fd *
map_owned_semaphore (int fd)
{
  struct stat identity;
  if (fstat (fd, &identity) != 0)
    {
      close (fd);
      return NULL;
    }
  shared_semaphore *state = mmap (NULL, sizeof (*state), PROT_READ | PROT_WRITE,
                                  MAP_SHARED, fd, 0);
  if (state == MAP_FAILED)
    {
      close (fd);
      return NULL;
    }
  pocl_semaphore_opaque_fd *handle = malloc (sizeof (*handle));
  if (handle == NULL)
    {
      munmap (state, sizeof (*state));
      close (fd);
      return NULL;
    }
  *handle = (pocl_semaphore_opaque_fd){ fd, state, identity.st_dev, identity.st_ino, 0 };
  return handle;
}

pocl_semaphore_opaque_fd *
pocl_semaphore_fd_create (void)
{
  int fd = memfd_create ("pocl-gpidl-semaphore", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (fd < 0)
    return NULL;
  if (ftruncate (fd, sizeof (shared_semaphore)) != 0
      || fcntl (fd, F_ADD_SEALS, size_seals) < 0)
    {
      close (fd);
      return NULL;
    }
  pocl_semaphore_opaque_fd *handle = map_owned_semaphore (fd);
  if (handle != NULL)
    *handle->state = (shared_semaphore){ semaphore_magic, GPIDL_SEMAPHORE_FD_ABI, 0, 0 };
  return handle;
}

static int
reopen_fd (int fd)
{
  char path[64];
  snprintf (path, sizeof (path), "/proc/self/fd/%d", fd);
  return open (path, O_RDWR | O_CLOEXEC);
}

pocl_semaphore_opaque_fd *
pocl_semaphore_fd_import (int fd)
{
  const int owned = fcntl (fd, F_DUPFD_CLOEXEC, 0);
  if (owned < 0)
    return NULL;
  struct stat metadata;
  const int seals = fcntl (owned, F_GET_SEALS);
  if (seals < 0 || (seals & size_seals) != size_seals
      || fstat (owned, &metadata) != 0 || !S_ISREG (metadata.st_mode)
      || metadata.st_size != sizeof (shared_semaphore))
    {
      close (owned);
      errno = EINVAL;
      return NULL;
    }
  /* Reopen to give each importer a distinct open-file-description lock.
     The temporary duplicate pins the identity while /proc resolves it. */
  const int independent = reopen_fd (owned);
  const int saved_errno = errno;
  close (owned);
  if (independent < 0)
    {
      errno = saved_errno;
      return NULL;
    }
  pocl_semaphore_opaque_fd *handle = map_owned_semaphore (independent);
  if (handle != NULL && (handle->state->magic != semaphore_magic
                         || handle->state->abi != GPIDL_SEMAPHORE_FD_ABI
                         || pocl_semaphore_fd_payload (handle) > 1))
    {
      pocl_semaphore_fd_release (handle);
      errno = EINVAL;
      return NULL;
    }
  return handle;
}

int
pocl_semaphore_fd_export (const pocl_semaphore_opaque_fd *handle)
{
  return reopen_fd (handle->fd);
}

void
pocl_semaphore_fd_release (pocl_semaphore_opaque_fd *handle)
{
  if (handle == NULL)
    return;
  munmap (handle->state, sizeof (*handle->state));
  close (handle->fd);
  free (handle);
}

uint32_t
pocl_semaphore_fd_payload (const pocl_semaphore_opaque_fd *handle)
{
  return __atomic_load_n (&handle->state->payload, __ATOMIC_ACQUIRE);
}

int
pocl_semaphore_fd_transition (pocl_semaphore_opaque_fd *handle,
                              uint32_t expected, uint32_t desired)
{
  if (!__atomic_compare_exchange_n (&handle->state->payload, &expected, desired,
                                    0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    return 0;
  return 1;
}

int
pocl_semaphore_fd_same (const pocl_semaphore_opaque_fd *left,
                       const pocl_semaphore_opaque_fd *right)
{
  return left && right && left->device == right->device && left->inode == right->inode;
}

int
pocl_semaphore_fd_reserve (pocl_semaphore_opaque_fd *handle, uint32_t expected)
{
  if (handle->reserved)
    return 0;
  if (flock (handle->fd, LOCK_EX | LOCK_NB) != 0)
    return errno == EWOULDBLOCK || errno == EINTR ? 0 : -1;
  if (pocl_semaphore_fd_payload (handle) == expected)
    {
      handle->reserved = 1;
      return 1;
    }
  pocl_semaphore_fd_unreserve (handle);
  return 0;
}

void
pocl_semaphore_fd_unreserve (pocl_semaphore_opaque_fd *handle)
{
  handle->reserved = 0;
  while (flock (handle->fd, LOCK_UN) != 0)
    if (errno != EINTR)
      abort ();

  /* A write through the fd wakes importers after the reservation is gone.
     Changes through a mapped page alone do not generate inotify events. */
  static const unsigned char value = 0;
  ssize_t written;
  do
    written = pwrite (handle->fd, &value, sizeof (value),
                       offsetof (shared_semaphore, notification));
  while (written < 0 && errno == EINTR);
  if (written != sizeof (value))
    {
      perror ("pocl semaphore reservation notification");
      abort ();
    }
}

int
pocl_semaphore_fd_watch (int watcher, const pocl_semaphore_opaque_fd *handle)
{
  char path[64];
  snprintf (path, sizeof (path), "/proc/self/fd/%d", handle->fd);
  return inotify_add_watch (watcher, path, IN_MODIFY | IN_CLOSE_WRITE);
}

#else
#include <errno.h>
#include <stddef.h>

pocl_semaphore_opaque_fd *pocl_semaphore_fd_create (void)
{
  errno = ENOSYS;
  return NULL;
}
pocl_semaphore_opaque_fd *pocl_semaphore_fd_import (int fd)
{
  (void)fd;
  return pocl_semaphore_fd_create ();
}
int pocl_semaphore_fd_export (const pocl_semaphore_opaque_fd *handle)
{
  (void)handle;
  errno = ENOSYS;
  return -1;
}
void pocl_semaphore_fd_release (pocl_semaphore_opaque_fd *handle)
{
  (void)handle;
}
uint32_t pocl_semaphore_fd_payload (const pocl_semaphore_opaque_fd *handle)
{
  (void)handle;
  return 0;
}
int pocl_semaphore_fd_transition (pocl_semaphore_opaque_fd *handle,
                                 uint32_t expected, uint32_t desired)
{
  (void)handle;
  (void)expected;
  (void)desired;
  return 0;
}
int pocl_semaphore_fd_same (const pocl_semaphore_opaque_fd *left,
                            const pocl_semaphore_opaque_fd *right)
{
  (void)left;
  (void)right;
  return 0;
}
int pocl_semaphore_fd_reserve (pocl_semaphore_opaque_fd *handle, uint32_t expected)
{
  (void)handle;
  (void)expected;
  return -1;
}
void pocl_semaphore_fd_unreserve (pocl_semaphore_opaque_fd *handle)
{
  (void)handle;
}
int pocl_semaphore_fd_watch (int watcher, const pocl_semaphore_opaque_fd *handle)
{
  (void)watcher;
  (void)handle;
  errno = ENOSYS;
  return -1;
}

#endif
