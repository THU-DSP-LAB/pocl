/* OpenCL runtime library: pocl_util utility functions

   Copyright (c) 2012-2019 Pekka Jääskeläinen
                 2020-2024 PoCL Developers
                 2024 Pekka Jääskeläinen / Intel Finland Oy
                 2024 Henry Linjamäki / Intel Finland Oy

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

#include "pocl_cl.h"
#include "pocl_llvm.h"
#include "pocl_util.h"

/* For a subdevice parameter, return the actual device it belongs to. */
cl_device_id
pocl_real_dev (const cl_device_id dev)
{
  cl_device_id ret = dev;
  while (ret->parent_device)
    ret = ret->parent_device;
  return ret;
}

cl_uint
pocl_program_device_index (cl_program program, cl_device_id device)
{
  for (cl_uint i = 0; i < program->num_devices; ++i)
    if (program->devices[i] == device)
      return i;

  /* Source programs use the same compiled slot for subdevices of one root.
   * Binary programs keep the exact public device identities. */
  if (!program->has_binary_inputs)
    {
      cl_device_id root = pocl_real_dev (device);
      for (cl_uint i = 0; i < program->num_devices; ++i)
        if (program->devices[i] == root)
          return i;
    }
  return CL_UINT_MAX;
}

cl_bool
pocl_program_has_executable (cl_program program)
{
  for (cl_uint i = 0; i < program->num_devices; ++i)
    if (pocl_program_device_executable (program, i))
      return CL_TRUE;
  return CL_FALSE;
}

void
pocl_free_program_device_states (cl_program program)
{
  if (!program->device_state)
    return;
  for (cl_uint i = 0; i < program->num_devices; ++i)
    {
      free (program->device_state[i].input_binary);
      free (program->device_state[i].options);
      free (program->device_state[i].effective_options);
    }
  POCL_MEM_FREE (program->device_state);
}

/* Make a list of unique devices. If any device is a subdevice,
 * replace with parent, then remove duplicate parents. */
cl_device_id * pocl_unique_device_list(const cl_device_id * in, cl_uint num, cl_uint *real)
{
  cl_uint real_num = num;
  cl_device_id *out = (cl_device_id *)calloc (num, sizeof (cl_device_id));
  if (!out)
    return NULL;

  unsigned i;
  for (i=0; i < num; ++i)
    out[i] = (in[i] ? pocl_real_dev (in[i]) : NULL);

  i=1;
  unsigned device_i=0;
  while (i < real_num)
    {
      device_i=0;
      while (device_i < i)
        {
          if (out[device_i] == out[i])
            {
              out[device_i] = out[--real_num];
              out[real_num] = NULL;
            }
          else
            device_i++;
        }
      i++;
    }

  *real = real_num;
  return out;
}

int
pocl_device_supports_builtin_kernel (cl_device_id dev, const char *kernel_name)
{
  if (kernel_name == NULL)
    return 0;

  if (dev->builtin_kernel_list == NULL)
    return 0;

  for (unsigned i = 0; i < dev->num_builtin_kernels; ++i)
    {
      if (strcmp (dev->builtin_kernels_with_version[i].name, kernel_name) == 0)
        {
          return 1;
        }
    }

  return 0;
}

/* SPIR-V magic header */
#define SPIRV_MAGIC 0x07230203U
/* Opcode for capability used by module */
#define OpCapab 0x00020011
/* execution model = Kernel is used by OpenCL SPIR-V modules */
#define KernelExecModel 0x6
/* execution model = Shader is used by Vulkan SPIR-V modules */
#define ShaderExecModel 0x1

#define OpMemoryModel 0x0003000e
#define Physical64 2
#define SPIRV_HEADER_WORDS 5

struct spirv_requirements
{
  uint32_t execution_model;
  uint32_t address_bits;
};

static uint32_t
read_spirv_word (const char *bitcode, size_t index)
{
  uint32_t word;
  memcpy (&word, bitcode + index * sizeof (word), sizeof (word));
  return le32toh (word);
}

static int
bitcode_is_spirv_execmodel (const char *bitcode, size_t size,
                           struct spirv_requirements required)
{
  const size_t words = size / sizeof (uint32_t);
  if (!bitcode || words < SPIRV_HEADER_WORDS || size % sizeof (uint32_t)
      || read_spirv_word (bitcode, 0) != SPIRV_MAGIC)
    return 0;

  int model_matches = 0;
  int size_matches = required.address_bits == 0;
  for (size_t location = SPIRV_HEADER_WORDS; location < words;)
    {
      uint32_t instruction = read_spirv_word (bitcode, location);
      uint32_t count = instruction >> 16;
      if (count == 0 || count > words - location)
        return 0;
      if (instruction == OpCapab
          && read_spirv_word (bitcode, location + 1) == required.execution_model)
        model_matches = 1;
      if (instruction == OpMemoryModel && required.address_bits != 0)
        {
          uint32_t addressing = read_spirv_word (bitcode, location + 1);
          uint32_t pointer_bits = addressing == Physical64 ? 64 : 32;
          size_matches = pointer_bits == required.address_bits;
        }
      location += count;
    }
  return model_matches && size_matches;
}

int
pocl_bitcode_is_spirv_execmodel_kernel (const char *bitcode,
                                        size_t size,
                                        cl_uint addr_bits)
{
  return bitcode_is_spirv_execmodel (
      bitcode, size, (struct spirv_requirements){ KernelExecModel, addr_bits });
}

int
pocl_bitcode_is_spirv_execmodel_shader (const char *bitcode, size_t size)
{
  return bitcode_is_spirv_execmodel (
      bitcode, size, (struct spirv_requirements){ ShaderExecModel, 0 });
}

cl_bool
pocl_program_has_associated_device (cl_program program, cl_device_id device)
{
  cl_uint count;
  const cl_device_id *devices = pocl_program_query_devices (program, &count);
  for (cl_uint i = 0; i < count; ++i)
    if (devices[i] == device)
      return CL_TRUE;
  return CL_FALSE;
}

static void
free_kernel_arg_info (pocl_argument_info *args, unsigned count)
{
  if (!args)
    return;
  for (unsigned i = 0; i < count; ++i)
    {
      free (args[i].name);
      free (args[i].type_name);
    }
  free (args);
}

void
pocl_clear_kernel_device_signature (pocl_kernel_metadata_t *meta,
                                    unsigned slot)
{
  if (!meta->device_layouts)
    return;
  pocl_kernel_device_layout *layout = &meta->device_layouts[slot];
  free_kernel_arg_info (layout->arg_info, meta->num_args);
  layout->arg_info = NULL;
  layout->has_arg_metadata = 0;
}

void
pocl_free_kernel_metadata (cl_program program, pocl_kernel_metadata_t *meta)
{
  unsigned j;
  POCL_MEM_FREE (meta->attributes);
  POCL_MEM_FREE (meta->name);
  for (j = 0; meta->device_layouts && j < program->num_devices; ++j)
    pocl_clear_kernel_device_signature (meta, j);
  if (meta->device_layouts)
    free (meta->arg_info);
  else
    free_kernel_arg_info (meta->arg_info, meta->num_args);
  POCL_MEM_FREE (meta->max_subgroups);
  POCL_MEM_FREE (meta->compile_subgroups);
  POCL_MEM_FREE (meta->max_workgroup_size);
  POCL_MEM_FREE (meta->preferred_wg_multiple);
  POCL_MEM_FREE (meta->local_mem_size);
  POCL_MEM_FREE (meta->private_mem_size);
  POCL_MEM_FREE (meta->spill_mem_size);
  if (meta->data != NULL)
    for (j = 0; j < program->num_devices; ++j)
      if (meta->data[j] != NULL)
        {
          POCL_MSG_WARN ("kernel metadata not freed\n");
          meta->data[j] = NULL; // TODO free data in driver callback
        }
  POCL_MEM_FREE (meta->data);
  if (program->builtin_kernel_names == NULL)
    {
      POCL_MEM_FREE (meta->layout.local_sizes);
      if (meta->device_layouts)
        for (j = 0; j < program->num_devices; ++j)
          POCL_MEM_FREE (meta->device_layouts[j].local_sizes);
    }
  POCL_MEM_FREE (meta->device_layouts);
  POCL_MEM_FREE (meta->build_hash);
}
