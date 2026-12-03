/* SPDX-License-Identifier: MIT */

#ifndef POCL_PROXY_KERNEL_HANDLES_HH
#define POCL_PROXY_KERNEL_HANDLES_HH

#include <CL/cl.h>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

using ProxyKernelNames = std::map<std::string, cl_kernel>;

struct ProxyKernelQuery {
  cl_kernel kernel;
  decltype(&clGetKernelInfo) query;

  cl_int string(cl_kernel_info param, char **value) const {
    size_t size = 0;
    cl_int err = query(kernel, param, 0, nullptr, &size);
    if (err != CL_SUCCESS)
      return err;
    if (!size)
      return param == CL_KERNEL_ATTRIBUTES ? CL_SUCCESS
                                          : CL_INVALID_KERNEL_DEFINITION;
    *value = static_cast<char *>(malloc(size));
    if (!*value)
      return CL_OUT_OF_HOST_MEMORY;
    err = query(kernel, param, size, *value, nullptr);
    if (err == CL_SUCCESS && (*value)[size - 1] != '\0')
      return CL_INVALID_KERNEL_DEFINITION;
    return err;
  }
};

class ProxyKernelHandles {
public:
  explicit ProxyKernelHandles(decltype(&clReleaseKernel) release)
      : release_(release) {}
  ProxyKernelHandles(const ProxyKernelHandles &) = delete;
  ProxyKernelHandles &operator=(const ProxyKernelHandles &) = delete;

  ~ProxyKernelHandles() {
    for (cl_kernel kernel : kernels_)
      if (kernel)
        release_(kernel);
  }

  cl_int acquire(cl_program program, cl_uint count,
                 decltype(&clCreateKernelsInProgram) create) {
    if (!kernels_.empty())
      return CL_INVALID_OPERATION;
    std::vector<cl_kernel> pending(count);
    const cl_int err = create(program, count, pending.data(), nullptr);
    // A failed provider call may have rolled back partially created handles.
    if (err == CL_SUCCESS)
      kernels_.swap(pending);
    return err;
  }

  const std::vector<cl_kernel> &kernels() const { return kernels_; }

  cl_int index(ProxyKernelNames &by_name,
               decltype(&clGetKernelInfo) query) const {
    for (cl_kernel kernel : kernels_) {
      if (!kernel)
        return CL_INVALID_KERNEL;
      char *name = nullptr;
      const ProxyKernelQuery info{kernel, query};
      cl_int err = info.string(CL_KERNEL_FUNCTION_NAME, &name);
      std::unique_ptr<char, decltype(&free)> owned_name(name, free);
      if (err != CL_SUCCESS)
        return err;
      if (!by_name.emplace(name, kernel).second)
        return CL_INVALID_KERNEL_DEFINITION;
    }
    return CL_SUCCESS;
  }

private:
  decltype(&clReleaseKernel) release_;
  std::vector<cl_kernel> kernels_;
};

#endif
