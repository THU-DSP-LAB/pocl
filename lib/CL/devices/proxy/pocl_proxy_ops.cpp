/* proxy.c - a pocl device driver which delegates to proxied OpenCL devices

   Copyright (c) 2021 Michal Babej / Tampere University
                 2024 Robin Bijl / Tampere University

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/
#include "pocl_proxy.hpp"

#include "common.h"
#include "common_driver.h"
#include "pocl-queue-finish.h"
#include "pocl_util.h"

void
pocl_proxy_init_device_ops (struct pocl_device_ops *ops)
{
  memset (ops, 0, sizeof (struct pocl_device_ops));
  ops->device_name = proxy_device_name;

  ops->probe = pocl_proxy_probe;
  ops->init = pocl_proxy_init;
  ops->uninit = pocl_proxy_uninit;
  ops->reinit = pocl_proxy_reinit;

  ops->alloc_mem_obj = pocl_proxy_alloc_mem_obj;
  ops->free = pocl_proxy_free;
  ops->can_migrate_d2d = pocl_proxy_can_migrate_d2d;
  ops->get_mapping_ptr = pocl_driver_get_mapping_ptr;
  ops->free_mapping_ptr = pocl_driver_free_mapping_ptr;

  ops->create_kernel = pocl_proxy_create_kernel;
  ops->free_kernel = pocl_proxy_free_kernel;
  ops->init_queue = pocl_proxy_init_queue;
  ops->free_queue = pocl_proxy_free_queue;
  ops->init_context = pocl_proxy_init_context;
  ops->free_context = pocl_proxy_free_context;

  ops->build_source = pocl_proxy_build_source;
  ops->link_program = pocl_proxy_link_program;
  ops->build_binary = pocl_proxy_build_binary;
  ops->free_program = pocl_proxy_free_program;
  ops->setup_metadata = pocl_proxy_setup_metadata;
  ops->supports_binary = pocl_proxy_supports_binary;

  ops->join = pocl_proxy_join;
  ops->finish = pocl_finish_autonomous_queue;
  ops->submit = pocl_proxy_submit;
  ops->broadcast = pocl_broadcast;
  ops->notify = pocl_proxy_notify;
  ops->flush = pocl_proxy_flush;
  ops->wait_event = pocl_proxy_wait_event;
  ops->free_event_data = pocl_proxy_free_event_data;
  ops->notify_cmdq_finished = pocl_proxy_notify_cmdq_finished;
  ops->notify_event_finished = pocl_proxy_notify_event_finished;
  ops->build_hash = pocl_proxy_build_hash;

  ops->create_sampler = pocl_proxy_create_sampler;
  ops->free_sampler = pocl_proxy_free_sampler;

#ifdef ENABLE_CL_GET_GL_CONTEXT
  ops->get_gl_context_assoc = pocl_proxy_get_gl_context_assoc;
#endif
}
