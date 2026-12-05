/* pocl_tracing.c: event update and tracing system

   Copyright (c) 2015 Clément Léger / Kalray
   Copyright (c) 2016-2021 Tampere University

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

#define _DEFAULT_SOURCE

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

#include "pocl_cq_profiling.h"
#include "pocl_util.h"
#include "pocl_tracing.h"
#include "pocl_timing.h"
#include "pocl_runtime_config.h"

#include "devices.h"

#ifdef HAVE_LTTNG_UST
#include "pocl_lttng.h"
static const struct pocl_event_tracer lttng_tracer;
#endif

static int tracing_initialized = 0;
static uint8_t event_trace_filter = 0xF;

static const struct pocl_event_tracer *event_tracer = NULL;

/* Called with the event locked and its trace payload still live. */
void
pocl_trace_event_update (cl_event event, int status)
{
  if (status < CL_COMPLETE || status > CL_QUEUED)
    return;
  if (event_tracer && event_tracer->event_updated
      && ((1 << status) & event_trace_filter))
    event_tracer->event_updated (event, status);
}

void
pocl_event_updated (cl_event event, int status)
{
  pocl_trace_event_update (event, status);
  if (event->callback_list)
    pocl_event_cb_push (event, status);
}

static void
pocl_parse_event_filter ()
{
  const char *trace_filter;
  char *tmp_str, *save_ptr, *token;

  trace_filter = pocl_get_string_option ("POCL_TRACING_FILTER", NULL);
  if (trace_filter == NULL)
    return;

  tmp_str = strdup (trace_filter);
  if (tmp_str == NULL)
    return;

  event_trace_filter = 0;
  while (1)
    {
      token = strtok_r (tmp_str, ",", &save_ptr);
      if (token == NULL)
        goto PARSE_OUT;
      if (strcmp (token, "queued") == 0)
        event_trace_filter |= (1 << CL_QUEUED);
      else if (strcmp (token, "submitted") == 0)
        event_trace_filter |= (1 << CL_SUBMITTED);
      else if (strcmp (token, "running") == 0)
        event_trace_filter |= (1 << CL_RUNNING);
      else if (strcmp (token, "complete") == 0)
        event_trace_filter |= (1 << CL_COMPLETE);

      tmp_str = NULL;
    }

PARSE_OUT:
  free (tmp_str);
}

//#################################################################
extern const struct pocl_event_tracer pocl_text_logger;

static const struct pocl_event_tracer cq_profiler
    = { "cq", pocl_cq_profiling_init,
        /* Avoid a callback after every event change to minimize impact to the
           profiling run. Instead just store the event timestamps with as
           little impact as possible for later collection/analysis. */
        NULL, NULL };

//#################################################################

#ifdef HAVE_LTTNG_UST
/* LTTNG tracer */

static void
lttng_tracer_init ()
{

}

static void
lttng_tracer_event_updated (cl_event event, int status)
{
  _cl_command_node *node = event->command;
  cl_command_queue cq = event->queue;
  cl_device_id dev = cq->device;

  if (node == NULL)
    return;

  switch (event->command_type)
    {
    case CL_COMMAND_NDRANGE_KERNEL:
      tracepoint (pocl_trace, ndrange_kernel,
                  event->id, status,
                  dev->dev_id, cq->id,
                  node->command.run.kernel->id,
                  node->command.run.kernel->name);
      break;

    case CL_COMMAND_READ_BUFFER:
      tracepoint (pocl_trace, read_buffer, event->id, status, dev->dev_id,
                  cq->id, node->command.read.src->id);
      break;

    case CL_COMMAND_WRITE_BUFFER:
      tracepoint (pocl_trace, write_buffer, event->id, status, dev->dev_id,
                  cq->id, node->command.write.dst->id);
      break;

    case CL_COMMAND_COPY_BUFFER:
      tracepoint (pocl_trace, copy_buffer,
                  event->id, status,
                  dev->dev_id, cq->id,
                  node->command.copy.src->id,
                  node->command.copy.dst->id);
      break;

    case CL_COMMAND_FILL_BUFFER:
      tracepoint (pocl_trace, fill_buffer, event->id, status, dev->dev_id,
                  cq->id, node->command.memfill.dst->id);
      break;

    case CL_COMMAND_READ_BUFFER_RECT:
      tracepoint (pocl_trace, read_buffer_rect, event->id, status, dev->dev_id,
                  cq->id, node->command.read_rect.src->id);
      break;

    case CL_COMMAND_WRITE_BUFFER_RECT:
      tracepoint (pocl_trace, write_buffer_rect, event->id, status,
                  dev->dev_id, cq->id, node->command.write_rect.dst->id);
      break;

    case CL_COMMAND_COPY_BUFFER_RECT:
      tracepoint (pocl_trace, copy_buffer_rect,
                  event->id, status,
                  dev->dev_id,
                  cq->id,
                  node->command.copy_rect.src->id,
                  node->command.copy_rect.dst->id);
      break;

    case CL_COMMAND_READ_IMAGE:
      tracepoint (pocl_trace, read_image_rect, event->id, status, dev->dev_id,
                  cq->id, node->command.read_image.dst->id);
      break;
    case CL_COMMAND_WRITE_IMAGE:
      tracepoint (pocl_trace, write_image_rect, event->id, status, dev->dev_id,
                  cq->id, node->command.write_image.dst->id);
      break;

    case CL_COMMAND_COPY_IMAGE:
      tracepoint (pocl_trace, copy_image_rect,
                  event->id, status,
                  dev->dev_id,
                  cq->id,
                  node->command.copy_image.src->id,
                  node->command.copy_image.dst->id);
      break;

    case CL_COMMAND_FILL_IMAGE:
      tracepoint (pocl_trace, fill_image, event->id, status, dev->dev_id,
                  cq->id, node->command.fill_image.dst->id);
      break;

    case CL_COMMAND_COPY_IMAGE_TO_BUFFER:
      tracepoint (pocl_trace, copy_image2buf,
                  event->id, status,
                  dev->dev_id,
                  cq->id,
                  node->command.read_image.src->id,
                  node->command.read_image.dst->id);
      break;

    case CL_COMMAND_COPY_BUFFER_TO_IMAGE:
      tracepoint (pocl_trace, copy_buf2image,
                  event->id, status,
                  dev->dev_id,
                  cq->id,
                  node->command.write_image.src->id,
                  node->command.write_image.dst->id);
      break;

    case CL_COMMAND_MAP_BUFFER:
      tracepoint (pocl_trace, map_buffer, event->id, status, dev->dev_id,
                  cq->id, node->command.map.buffer->id);
      break;

    case CL_COMMAND_MAP_IMAGE:
      tracepoint (pocl_trace, map_image, event->id, status, dev->dev_id,
                  cq->id, node->command.map.buffer->id);
      break;

    case CL_COMMAND_UNMAP_MEM_OBJECT:
      tracepoint (pocl_trace, unmap_memobj, event->id, status, dev->dev_id,
                  cq->id, node->command.unmap.buffer->id);
      break;

    case CL_COMMAND_MIGRATE_MEM_OBJECTS:
      {
        assert (node->command.migrate.num_buffers > 0);
        switch (node->command.migrate.type)
          {

          case ENQUEUE_MIGRATE_TYPE_H2D:
            tracepoint (pocl_trace, migrate_mem_obj, event->id, status,
                        dev->dev_id, cq->id, node->command.migrate.num_buffers,
                        node->migr_infos->buffer->id, 0, "H2D");
            break;

          case ENQUEUE_MIGRATE_TYPE_D2H:
            tracepoint (pocl_trace, migrate_mem_obj, event->id, status,
                        dev->dev_id, cq->id, node->command.migrate.num_buffers,
                        node->migr_infos->buffer->id, 0, "D2H");
            break;

          case ENQUEUE_MIGRATE_TYPE_D2D:
            tracepoint (pocl_trace, migrate_mem_obj, event->id, status,
                        dev->dev_id, cq->id, node->command.migrate.num_buffers,
                        node->migr_infos->buffer->id,
                        node->command.migrate.src_device->id, "D2D");
            break;

          case ENQUEUE_MIGRATE_TYPE_NOP:
            tracepoint (pocl_trace, migrate_mem_obj, event->id, status,
                        dev->dev_id, cq->id, node->command.migrate.num_buffers,
                        node->migr_infos->buffer->id, 0, "NOP");
            break;
          }
        break;
      }
    }
}

static const struct pocl_event_tracer lttng_tracer = {
  "lttng",
  lttng_tracer_init,
  NULL,
  lttng_tracer_event_updated,
};

#endif

// #################################################################

/* List of tracers
 */
static const struct pocl_event_tracer *pocl_event_tracers[]
    = { &pocl_text_logger,
#ifdef HAVE_LTTNG_UST
        &lttng_tracer,
#endif
        &cq_profiler };

#define POCL_TRACER_COUNT                                                     \
  (sizeof (pocl_event_tracers) / sizeof ((pocl_event_tracers)[0]))

void
pocl_event_tracing_init ()
{
  const char *trace_env;
  unsigned i;

  if (tracing_initialized)
    return;

  trace_env = pocl_get_string_option ("POCL_TRACING", NULL);
  if (trace_env == NULL)
    goto EVENT_INIT_OUT;

  /* Check if a tracer has a name matching the supplied one */
  for (i = 0; i < POCL_TRACER_COUNT; i++)
    {
      if (strcmp (trace_env, pocl_event_tracers[i]->name) == 0)
        {
          event_tracer = pocl_event_tracers[i];
          break;
        }
    }
  if (event_tracer == NULL)
    goto EVENT_INIT_OUT;

  pocl_parse_event_filter ();

  event_tracer->init ();

EVENT_INIT_OUT:
  tracing_initialized = 1;
}

int pocl_is_tracing_enabled ()
{
  return event_tracer != NULL;
}

void
pocl_event_tracing_finish ()
{
  if (event_tracer && event_tracer->destroy)
    event_tracer->destroy ();
}
