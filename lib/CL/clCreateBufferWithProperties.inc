typedef struct
{
  const cl_tensor_desc_exp *tensor;
  cl_bool has_bda;
  cl_bool private_address;
  size_t count;
} buffer_properties;

static cl_int
pocl_parse_cl_mem_properties (const cl_mem_properties *properties,
                              buffer_properties *parsed)
{
  if (properties == NULL)
    return CL_SUCCESS;

  const cl_mem_properties *prop = properties;
  for (; *prop != 0; prop += 2)
    {
      switch (*prop)
        {
        case CL_MEM_DEVICE_PRIVATE_ADDRESS_EXT:
          POCL_RETURN_ERROR_COND (
              parsed->has_bda || (prop[1] != CL_TRUE && prop[1] != CL_FALSE),
              CL_INVALID_PROPERTY);
          parsed->has_bda = CL_TRUE;
          parsed->private_address = prop[1];
          break;
        case CL_MEM_TENSOR_EXP:
          parsed->tensor = (const cl_tensor_desc_exp *)prop[1];
          POCL_RETURN_ERROR_COND (pocl_check_tensor_desc (parsed->tensor),
                                  CL_INVALID_PROPERTY);
          break;
        default:
          POCL_RETURN_ERROR (CL_INVALID_PROPERTY, "Unknown cl_mem property %zu", *prop);
        }
    }
  parsed->count = (size_t)(prop + 1 - properties);
  POCL_RETURN_ERROR_COND (parsed->has_bda && parsed->count
                            > sizeof (((struct _cl_mem *)0)->properties) / sizeof (*prop),
                          CL_INVALID_PROPERTY);
  return CL_SUCCESS;
}

CL_API_ENTRY cl_mem CL_API_CALL POname (clCreateBufferWithProperties)(
                               cl_context                context,
                               const cl_mem_properties * properties,
                               cl_mem_flags              flags,
                               size_t                    size,
                               void *                    host_ptr,
                               cl_int *                  errcode_ret)
CL_API_SUFFIX__VERSION_3_0
{
  int errcode;
  buffer_properties parsed = { 0 };
  errcode = pocl_parse_cl_mem_properties (properties, &parsed);
  if (errcode != CL_SUCCESS)
    {
      goto ERROR;
    }

  const memobject_create_info info = {
    .context = context, .flags = flags, .size = size, .type = CL_MEM_OBJECT_BUFFER,
    .host_ptr = host_ptr, .private_address = parsed.private_address,
  };
  cl_mem mem = create_buffer (&info, errcode_ret);
  if (mem == NULL)
    return NULL;

  if (parsed.count == 1 || parsed.has_bda)
    {
      mem->num_properties = parsed.count;
      memcpy (mem->properties, properties, parsed.count * sizeof (*properties));
    }
  if (parsed.tensor != NULL)
    {
      if (mem->num_properties == 0)
        {
          mem->num_properties = 1;
          mem->properties[0] = CL_MEM_TENSOR_EXP;
        }
      if (pocl_copy_tensor_desc2mem (mem, parsed.tensor))
        {
          POname (clReleaseMemObject) (mem);
          errcode = CL_OUT_OF_HOST_MEMORY;
          goto ERROR;
        }
    }

  return mem;

ERROR:
  if (errcode_ret)
    {
      *errcode_ret = errcode;
    }

  return NULL;
}
POsym (clCreateBufferWithProperties)
