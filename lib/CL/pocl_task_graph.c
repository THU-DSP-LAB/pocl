/* SPDX-License-Identifier: MIT */

#include "pocl_task_graph.h"
#include "pocl_debug.h"
#include "pocl_util.h"
#include "utlist.h"

#ifdef POCL_DEBUG_MESSAGES

static const char *
command_color (const cl_event event)
{
  switch (event->command_type)
    {
    case CL_COMMAND_NDRANGE_KERNEL: return "blue";
    case CL_COMMAND_READ_BUFFER: return "green";
    case CL_COMMAND_WRITE_BUFFER: return "red";
    case CL_COMMAND_MIGRATE_MEM_OBJECTS:
      if (POCL_ATOMIC_LOAD (event->graph_implicit_migration))
        return "red,style=\"dotted\"";
      break;
    }
  return "black";
}

static void
write_migration_buffer (FILE *stream,
                        const pocl_buffer_migration_info *migration,
                        cl_command_type command_type)
{
  const cl_mem buffer = migration->buffer;
  if (buffer->parent != NULL)
    {
      fprintf (stream, "sbuf#%zu/#%zu", buffer->id, buffer->parent->id);
      if (command_type == CL_COMMAND_MIGRATE_MEM_OBJECTS)
        fprintf (stream, "\\ns:%zu\\ne:%zu", buffer->origin,
                 buffer->origin + buffer->size);
    }
  else
    fprintf (stream, "buf#%zu", buffer->id);
  if (migration->read_only)
    fprintf (stream, " ro");
  if (migration->next != NULL)
    fprintf (stream, "\\n");
}

/* The queue owns the pending list. The event lock protects the attached
   payload until retirement takes ownership of it. */
static void
write_event_node (FILE *stream, cl_event event)
{
  POCL_LOCK_OBJ (event);
  fprintf (stream, "\t\tevent%zu [label=\"%zu: %s\\n", event->id, event->id,
           pocl_command_type_to_str (event->command_type, 1));
  const _cl_command_node *command = event->command;
  if (event->completion_in_progress)
    fprintf (stream, "(retiring)");
  else if (command)
    {
      if (event->command_type == CL_COMMAND_NDRANGE_KERNEL)
        fprintf (stream, "%s\\n", command->command.run.kernel->name);

      const pocl_buffer_migration_info *migration;
      LL_FOREACH (command->migr_infos, migration)
        write_migration_buffer (stream, migration, event->command_type);
    }
  fprintf (stream, "\", color=%s];\n", command_color (event));
  POCL_UNLOCK_OBJ (event);
}

static void
write_queue_nodes (FILE *stream, cl_command_queue queue, size_t cluster_id)
{
  const char *label
    = (POCL_ATOMIC_LOAD (queue->properties) & CL_QUEUE_HIDDEN)
        ? " (default)" : "";
  fprintf (stream, "\tsubgraph cluster%zu {\n", cluster_id);
  fprintf (stream, "\t\tlabel=\"CQ #%zu%s\";\n", queue->id, label);
  POCL_LOCK_OBJ (queue);
  cl_event event;
  DL_FOREACH (queue->events, event)
    write_event_node (stream, event);
  POCL_UNLOCK_OBJ (queue);
  fprintf (stream, "\t}\n\n");
}

static void
write_event_edges (FILE *stream, cl_event target, cl_bool label_edge)
{
  POCL_LOCK_OBJ (target);
  const event_node *edge;
  LL_FOREACH (target->wait_list, edge)
    {
      const cl_event source = edge->event;
      fprintf (stream, "\t\tevent%zu -> event%zu", source->id, target->id);
      if (label_edge)
        fprintf (stream, " [labelfontsize=8.0, headlabel=\"%zu\"%s]",
                 source->id,
                 POCL_ATOMIC_LOAD (source->graph_implicit_migration)
                   ? ", color=\"red\", style=\"dotted\"" : "");
      fprintf (stream, ";\n");
    }
  POCL_UNLOCK_OBJ (target);
}

static void
write_queue_edges (FILE *stream, cl_command_queue queue, cl_bool label_edge)
{
  POCL_LOCK_OBJ (queue);
  cl_event event;
  DL_FOREACH (queue->events, event)
    write_event_edges (stream, event, label_edge);
  POCL_UNLOCK_OBJ (queue);
}

static void
write_device_nodes (FILE *stream, cl_context context)
{
  size_t cluster_id = 0;
  for (cl_uint dev = 0; dev < context->num_devices; ++dev)
    {
      const cl_device_id device = context->devices[dev];
      fprintf (stream, "subgraph cluster%zu {\n", cluster_id++);
      fprintf (stream, "\tlabel=\"Device %d: %s\";\n", dev, device->short_name);

      cl_command_queue queue;
      DL_FOREACH (context->command_queues, queue)
        if (pocl_real_dev (queue->device) == device)
          write_queue_nodes (stream, queue, cluster_id++);

      queue = context->default_queues[dev];
      if (queue)
        write_queue_nodes (stream, queue, cluster_id++);
      fprintf (stream, "}\n");
    }
}

static void
write_graph (FILE *stream, cl_context context)
{
  fputs ("digraph {\n", stream);
  POCL_LOCK_OBJ (context);
  write_device_nodes (stream, context);

  cl_command_queue queue;
  DL_FOREACH (context->command_queues, queue)
    write_queue_edges (stream, queue, CL_TRUE);
  for (cl_uint dev = 0; dev < context->num_devices; ++dev)
    if (context->default_queues[dev])
      write_queue_edges (stream, context->default_queues[dev], CL_FALSE);
  POCL_UNLOCK_OBJ (context);
  fputs ("}\n", stream);
}

void
pocl_write_dot_task_graph (cl_context context, const char *file_name)
{
  FILE *stream = fopen (file_name, "w");
  if (!stream)
    {
      fprintf (stderr, "Unable to write to '%s'\n", file_name);
      return;
    }

  write_graph (stream, context);
  fclose (stream);
}

#endif
