/* SPDX-License-Identifier: MIT */

#include "pocl_proxy_kernel_handles.hh"
#include <cstring>
#include <cstdio>

struct _cl_kernel {
  const char *name;
  cl_int name_status;
  unsigned releases;
};

struct _cl_program {
  cl_kernel first;
  cl_kernel second;
  bool fail_create;
};

static cl_int CL_API_CALL release_kernel(cl_kernel kernel) {
  ++kernel->releases;
  return CL_SUCCESS;
}

static cl_int CL_API_CALL create_kernels(cl_program program, cl_uint,
                                        cl_kernel *kernels, cl_uint *) {
  kernels[0] = program->first;
  if (program->fail_create) {
    release_kernel(kernels[0]);
    return CL_OUT_OF_RESOURCES;
  }
  kernels[1] = program->second;
  return CL_SUCCESS;
}

static cl_int CL_API_CALL query_kernel(cl_kernel kernel, cl_kernel_info,
                                      size_t size, void *out, size_t *written) {
  if (kernel->name_status != CL_SUCCESS)
    return kernel->name_status;
  if (written)
    *written = std::strlen(kernel->name) + 1;
  if (out)
    std::memcpy(out, kernel->name, size);
  return CL_SUCCESS;
}

static bool try_index(_cl_program &program, cl_int expected) {
  ProxyKernelHandles handles(release_kernel);
  if (handles.acquire(&program, 2, create_kernels) != CL_SUCCESS)
    return false;
  ProxyKernelNames names;
  if (handles.index(names, query_kernel) != expected)
    return false;
  return expected != CL_SUCCESS ||
         (names.at("alpha") == program.second && names.at("zeta") == program.first);
}

int main() {
  _cl_kernel zeta{"zeta", CL_SUCCESS, 0};
  _cl_kernel alpha{"alpha", CL_SUCCESS, 0};
  _cl_program program{&zeta, &alpha, false};
  if (!try_index(program, CL_SUCCESS) || zeta.releases != 1 || alpha.releases != 1)
    return 1;
  alpha.name_status = CL_INVALID_KERNEL;
  if (!try_index(program, CL_INVALID_KERNEL) || zeta.releases != 2 ||
      alpha.releases != 2)
    return 2;
  alpha.name_status = CL_SUCCESS;
  alpha.name = "zeta";
  if (!try_index(program, CL_INVALID_KERNEL_DEFINITION) || zeta.releases != 3 ||
      alpha.releases != 3)
    return 3;
  program.fail_create = true;
  {
    ProxyKernelHandles handles(release_kernel);
    if (handles.acquire(&program, 2, create_kernels) != CL_OUT_OF_RESOURCES)
      return 4;
  }
  if (zeta.releases != 4 || alpha.releases != 3)
    return 5;
  std::puts("Proxy names and rollback passed");
  return 0;
}
