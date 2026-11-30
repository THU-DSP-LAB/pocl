/* SPDX-License-Identifier: MIT */
#include "pocl_mutable_dispatch.h"

static pocl_lock_t mutable_handles_lock = POCL_LOCK_INITIALIZER;
static _cl_command_node *mutable_handles;

void
pocl_register_mutable_handle (_cl_command_node *node)
{
  POCL_LOCK (mutable_handles_lock);
  node->mutable_handle_next = mutable_handles;
  mutable_handles = node;
  node->mutable_handle_registered = CL_TRUE;
  POCL_UNLOCK (mutable_handles_lock);
}

void
pocl_unregister_mutable_handle (_cl_command_node *node)
{
  if (!node->mutable_handle_registered)
    return;
  POCL_LOCK (mutable_handles_lock);
  _cl_command_node **link = &mutable_handles;
  while (*link != node)
    link = &(*link)->mutable_handle_next;
  *link = node->mutable_handle_next;
  POCL_UNLOCK (mutable_handles_lock);
}

cl_command_buffer_khr
pocl_retain_mutable_handle_owner (cl_mutable_command_khr handle)
{
  cl_command_buffer_khr retained = NULL;
  POCL_LOCK (mutable_handles_lock);
  for (_cl_command_node *node = mutable_handles; node != NULL;
       node = node->mutable_handle_next)
    if (node == handle)
      {
        cl_command_buffer_khr buffer = node->cmd_buffer;
        POCL_LOCK_OBJ (buffer);
        if (buffer->pocl_refcount > 0)
          {
            POCL_RETAIN_OBJECT_UNLOCKED (buffer);
            retained = buffer;
          }
        POCL_UNLOCK_OBJ (buffer);
        break;
      }
  POCL_UNLOCK (mutable_handles_lock);
  return retained;
}
