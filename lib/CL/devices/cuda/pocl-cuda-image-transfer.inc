/* A staged image read becomes visible to the host before OpenCL completion.
 * Native CUDA dependents can retire the same staging after waiting for end. */
typedef struct pocl_cuda_image_transfer
{
  pthread_mutex_t lock;
  void *staging;
  void *host_destination;
  pocl_image_rect host_rect;
} pocl_cuda_image_transfer;

typedef struct
{
  CUstream stream;
  cl_device_id device;
  pocl_cuda_event_data_t *event;
} pocl_cuda_image_command;

typedef struct
{
  cl_mem memory;
  pocl_image_box box;
} pocl_cuda_image_view;

typedef struct
{
  CUdeviceptr device;
  void *host;
  pocl_image_rect rect;
} pocl_cuda_image_endpoint;

static int
pocl_cuda_image_needs_host_publish (const pocl_cuda_event_data_t *event)
{
  /* Read by dependent submission only after acquiring events_ready. */
  return event->image_transfer && event->image_transfer->host_rect.span;
}

static void
pocl_cuda_retire_image_transfer (pocl_cuda_event_data_t *event)
{
  pocl_cuda_image_transfer *transfer = event->image_transfer;
  if (!transfer)
    return;
  PTHREAD_CHECK (pthread_mutex_lock (&transfer->lock));
  if (transfer->host_destination)
    {
      const pocl_image_rect *rect = &transfer->host_rect;
      const size_t origin[] = { 0, 0, 0 };
      const size_t region[] = { rect->extent.width, rect->extent.rows,
                                rect->extent.slices };
      const pocl_cuda_host_rect_t host = {
        transfer->host_destination, origin, region, rect->pitch.row,
        rect->pitch.slice
      };
      pocl_cuda_unpack_host_rect (transfer->staging, &host);
      transfer->host_destination = NULL;
    }
  if (transfer->staging)
    {
      pocl_cuda_free_staging (transfer->staging);
      transfer->staging = NULL;
    }
  PTHREAD_CHECK (pthread_mutex_unlock (&transfer->lock));
}

static cl_int
pocl_cuda_image_staging (pocl_cuda_event_data_t *event, size_t bytes)
{
  pocl_cuda_image_transfer *transfer = calloc (1, sizeof (*transfer));
  if (!transfer)
    return CL_OUT_OF_HOST_MEMORY;
  PTHREAD_CHECK (pthread_mutex_init (&transfer->lock, NULL));
  event->image_transfer = transfer;
  CUresult result = cuMemAllocHost (&transfer->staging, bytes);
  if (CUDA_CHECK_ERROR (result, "allocate pinned image transfer staging"))
    return CL_OUT_OF_HOST_MEMORY;
  return CL_SUCCESS;
}

static size_t
pocl_cuda_image_copy_height (pocl_image_rect rect)
{
  return rect.extent.slices > 1 ? rect.pitch.slice / rect.pitch.row
                                : rect.extent.rows;
}

static cl_int
pocl_cuda_copy_image_endpoints (CUstream stream, pocl_cuda_image_endpoint src,
                                pocl_cuda_image_endpoint dst)
{
  const pocl_image_extent ext = src.rect.extent;
  CUDA_MEMCPY3D params = {
    .WidthInBytes = ext.width,
    .Height = ext.rows,
    .Depth = ext.slices,
    .srcMemoryType = src.host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE,
    .srcDevice = src.device + src.rect.offset,
    .srcHost = src.host,
    .srcPitch = src.rect.pitch.row,
    .srcHeight = pocl_cuda_image_copy_height (src.rect),
    .dstMemoryType = dst.host ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE,
    .dstDevice = dst.device + dst.rect.offset,
    .dstHost = dst.host,
    .dstPitch = dst.rect.pitch.row,
    .dstHeight = pocl_cuda_image_copy_height (dst.rect),
  };
  CUresult result = cuMemcpy3DAsync (&params, stream);
  if (CUDA_CHECK_ERROR (result, "enqueue linear image copy"))
    return CL_OUT_OF_RESOURCES;
  return CL_SUCCESS;
}

static int
pocl_cuda_make_image_endpoint (const pocl_cuda_image_command *command,
                               pocl_cuda_image_view view,
                               pocl_cuda_image_endpoint *out)
{
  pocl_mem_identifier *mem
      = &POCL_MEM_BS (view.memory)->device_ptrs[command->device->global_mem_id];
  *out = (pocl_cuda_image_endpoint){ .device = (CUdeviceptr)mem->mem_ptr };
  return pocl_image_device_rect (view.memory, view.box, &out->rect);
}

static pocl_image_rect
pocl_cuda_image_packed_rect (pocl_image_extent extent)
{
  const size_t slice = extent.width * extent.rows;
  return (pocl_image_rect){
    .extent = extent,
    .pitch = { extent.width, slice },
    .span = slice * extent.slices
  };
}

static pocl_cuda_image_endpoint
pocl_cuda_image_buffer_endpoint (const pocl_cuda_image_command *command,
                                 cl_mem buffer, pocl_image_rect packed)
{
  pocl_mem_identifier *mem
      = &buffer->device_ptrs[command->device->global_mem_id];
  return (pocl_cuda_image_endpoint){ .device = (CUdeviceptr)mem->mem_ptr,
                                     .rect = packed };
}

static cl_int
pocl_cuda_read_image_host (const pocl_cuda_image_command *command,
                           pocl_cuda_image_endpoint device,
                           pocl_cuda_image_endpoint host)
{
  pocl_image_rect packed = pocl_cuda_image_packed_rect (device.rect.extent);
  cl_int status = pocl_cuda_image_staging (command->event, packed.span);
  if (status != CL_SUCCESS)
    return status;
  pocl_cuda_image_transfer *transfer = command->event->image_transfer;
  const pocl_cuda_image_endpoint staging = { 0, transfer->staging, packed };
  status = pocl_cuda_copy_image_endpoints (command->stream, device, staging);
  if (status == CL_SUCCESS)
    {
      transfer->host_destination = host.host;
      transfer->host_rect = host.rect;
    }
  return status;
}

static cl_int
pocl_cuda_write_image_host (const pocl_cuda_image_command *command,
                            pocl_cuda_image_endpoint device,
                            pocl_cuda_image_endpoint host)
{
  pocl_image_rect packed = pocl_cuda_image_packed_rect (device.rect.extent);
  cl_int status = pocl_cuda_image_staging (command->event, packed.span);
  if (status != CL_SUCCESS)
    return status;
  void *staging = command->event->image_transfer->staging;
  const size_t origin[] = { 0, 0, 0 };
  const size_t region[] = { packed.extent.width, packed.extent.rows,
                            packed.extent.slices };
  const pocl_cuda_host_rect_t host_rect = {
    host.host, origin, region, host.rect.pitch.row, host.rect.pitch.slice
  };
  pocl_cuda_pack_host_rect (staging, &host_rect);
  return pocl_cuda_copy_image_endpoints (
      command->stream, (pocl_cuda_image_endpoint){ 0, staging, packed },
      device);
}

static cl_int
pocl_cuda_enqueue_read_image_rect (const pocl_cuda_image_command *command,
                           const _cl_command_read_image *read)
{
  pocl_cuda_image_endpoint device;
  const pocl_cuda_image_view view = { read->src, { read->origin, read->region } };
  if (!pocl_cuda_make_image_endpoint (command, view, &device))
    return CL_INVALID_VALUE;
  if (read->dst)
    {
      pocl_image_rect packed = pocl_cuda_image_packed_rect (device.rect.extent);
      packed.offset = read->dst_offset;
      return pocl_cuda_copy_image_endpoints (
          command->stream, device,
          pocl_cuda_image_buffer_endpoint (command, read->dst, packed));
    }
  const pocl_image_host_layout layout = {
    read->src->type, device.rect.extent,
    { read->dst_row_pitch, read->dst_slice_pitch }
  };
  pocl_cuda_image_endpoint host = { .host = read->dst_host_ptr };
  if (!pocl_image_host_rect (layout, &host.rect))
    return CL_INVALID_VALUE;
  return pocl_cuda_read_image_host (command, device, host);
}

static cl_int
pocl_cuda_enqueue_write_image_rect (const pocl_cuda_image_command *command,
                            const _cl_command_write_image *write)
{
  pocl_cuda_image_endpoint device;
  const pocl_cuda_image_view view = { write->dst, { write->origin, write->region } };
  if (!pocl_cuda_make_image_endpoint (command, view, &device))
    return CL_INVALID_VALUE;
  if (write->src)
    {
      pocl_image_rect packed = pocl_cuda_image_packed_rect (device.rect.extent);
      packed.offset = write->src_offset;
      return pocl_cuda_copy_image_endpoints (
          command->stream,
          pocl_cuda_image_buffer_endpoint (command, write->src, packed),
          device);
    }
  const pocl_image_host_layout layout = {
    write->dst->type, device.rect.extent,
    { write->src_row_pitch, write->src_slice_pitch }
  };
  pocl_cuda_image_endpoint host = { .host = (void *)write->src_host_ptr };
  if (!pocl_image_host_rect (layout, &host.rect))
    return CL_INVALID_VALUE;
  return pocl_cuda_write_image_host (command, device, host);
}

static cl_int
pocl_cuda_enqueue_copy_image_rect (const pocl_cuda_image_command *command,
                           const _cl_command_copy_image *copy)
{
  pocl_cuda_image_endpoint src, dst;
  const pocl_cuda_image_view source = { copy->src,
                                       { copy->src_origin, copy->region } };
  const pocl_cuda_image_view target = { copy->dst,
                                       { copy->dst_origin, copy->region } };
  if (!pocl_cuda_make_image_endpoint (command, source, &src)
      || !pocl_cuda_make_image_endpoint (command, target, &dst))
    return CL_INVALID_VALUE;
  return pocl_cuda_copy_image_endpoints (command->stream, src, dst);
}

static cl_int
pocl_cuda_enqueue_map_image (const pocl_cuda_image_command *command, cl_mem image,
                     const mem_mapping_t *mapping)
{
  pocl_mem_identifier *mem
      = &POCL_MEM_BS (image)->device_ptrs[command->device->global_mem_id];
  if ((mapping->map_flags & CL_MAP_WRITE_INVALIDATE_REGION)
      || (mem->extra_ptr && mapping->host_ptr == (char *)mem->extra_ptr
                                                 + mapping->offset))
    return CL_SUCCESS;
  pocl_cuda_image_endpoint device;
  const pocl_cuda_image_view view = { image, { mapping->origin, mapping->region } };
  if (!pocl_cuda_make_image_endpoint (command, view, &device))
    return CL_INVALID_VALUE;
  pocl_cuda_image_endpoint host = { .host = mapping->host_ptr,
                                    .rect = device.rect };
  host.rect.offset = 0;
  return pocl_cuda_read_image_host (command, device, host);
}

static cl_int
pocl_cuda_enqueue_unmap_image (const pocl_cuda_image_command *command, cl_mem image,
                       const mem_mapping_t *mapping)
{
  pocl_mem_identifier *mem
      = &image->device_ptrs[command->device->global_mem_id];
  if (mapping->command_failed)
    return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
  if (mapping->map_flags == CL_MAP_READ
      || (mem->extra_ptr && mapping->host_ptr == (char *)mem->extra_ptr
                                                 + mapping->offset))
    return CL_SUCCESS;
  pocl_cuda_image_endpoint device;
  const pocl_cuda_image_view view = { image, { mapping->origin, mapping->region } };
  if (!pocl_cuda_make_image_endpoint (command, view, &device))
    return CL_INVALID_VALUE;
  pocl_cuda_image_endpoint host = { .host = mapping->host_ptr,
                                    .rect = device.rect };
  host.rect.offset = 0;
  return pocl_cuda_write_image_host (command, device, host);
}

static cl_int
pocl_cuda_copy_fill_tiles (CUstream stream, pocl_cuda_image_endpoint tile,
                           pocl_cuda_image_endpoint dst)
{
  const pocl_image_extent extent = dst.rect.extent;
  const size_t tile_rows = tile.rect.extent.rows;
  const size_t start = dst.rect.offset;
  dst.rect.extent.slices = 1;
  for (size_t z = 0; z < extent.slices; ++z)
    for (size_t y = 0; y < extent.rows; y += tile_rows)
      {
        const size_t remaining = extent.rows - y;
        dst.rect.extent.rows = min (remaining, tile_rows);
        tile.rect.extent.rows = dst.rect.extent.rows;
        dst.rect.offset = start + z * dst.rect.pitch.slice
                          + y * dst.rect.pitch.row;
        cl_int status = pocl_cuda_copy_image_endpoints (stream, tile, dst);
        if (status != CL_SUCCESS)
          return status;
      }
  return CL_SUCCESS;
}

static cl_int
pocl_cuda_enqueue_fill_image (const pocl_cuda_image_command *command,
                      const _cl_command_fill_image *fill)
{
  /* Reuse an integral number of rows per tile, up to a MiB of pinned data. */
  const size_t tile_limit = 1024 * 1024;
  pocl_cuda_image_endpoint dst;
  const pocl_cuda_image_view view = { fill->dst, { fill->origin, fill->region } };
  if (!pocl_cuda_make_image_endpoint (command, view, &dst))
    return CL_INVALID_VALUE;
  const size_t width = dst.rect.extent.width;
  const pocl_image_extent tile_extent = {
    width, min (dst.rect.extent.rows, max ((size_t)1, tile_limit / width)), 1
  };
  const pocl_image_rect tile = pocl_cuda_image_packed_rect (tile_extent);
  cl_int status = pocl_cuda_image_staging (command->event, tile.span);
  if (status != CL_SUCCESS)
    return status;
  char *pixels = command->event->image_transfer->staging;
  for (size_t offset = 0; offset < tile.span; offset += fill->pixel_size)
    memcpy (pixels + offset, fill->fill_pixel, fill->pixel_size);
  return pocl_cuda_copy_fill_tiles (
      command->stream, (pocl_cuda_image_endpoint){ 0, pixels, tile }, dst);
}

static cl_int
pocl_cuda_submit_image (const pocl_cuda_image_command *command,
                        cl_command_type type, const _cl_command_t *cmd)
{
  switch (type)
    {
    case CL_COMMAND_READ_IMAGE:
    case CL_COMMAND_COPY_IMAGE_TO_BUFFER:
      return pocl_cuda_enqueue_read_image_rect (command, &cmd->read_image);
    case CL_COMMAND_WRITE_IMAGE:
    case CL_COMMAND_COPY_BUFFER_TO_IMAGE:
      return pocl_cuda_enqueue_write_image_rect (command, &cmd->write_image);
    case CL_COMMAND_COPY_IMAGE:
      return pocl_cuda_enqueue_copy_image_rect (command, &cmd->copy_image);
    case CL_COMMAND_FILL_IMAGE:
      return pocl_cuda_enqueue_fill_image (command, &cmd->fill_image);
    case CL_COMMAND_MAP_IMAGE:
      return pocl_cuda_enqueue_map_image (command, cmd->map.buffer, cmd->map.mapping);
    case CL_COMMAND_UNMAP_MEM_OBJECT:
      return pocl_cuda_enqueue_unmap_image (command, cmd->unmap.buffer,
                                    cmd->unmap.mapping);
    default:
      return CL_INVALID_OPERATION;
    }
}
