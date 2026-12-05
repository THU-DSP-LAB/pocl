/* SPDX-License-Identifier: MIT */
#ifndef POCL_CUDA_PCI_H
#define POCL_CUDA_PCI_H

#include <CL/cl_ext.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
  bool valid;
  cl_device_pci_bus_info_khr info;
} pocl_cuda_pci_address;

static inline pocl_cuda_pci_address
pocl_cuda_parse_pci_address (const char *bdf)
{
  enum { PCI_DEVICE_NUMBER_MAX = 31, PCI_FUNCTION_NUMBER_MAX = 7 };
  static const struct
  {
    size_t max_digits;
    cl_uint max_value;
    char separator;
  } fields[] = {
    { 8, UINT32_MAX, ':' },
    { 2, UINT8_MAX, ':' },
    { 2, PCI_DEVICE_NUMBER_MAX, '.' },
    { 1, PCI_FUNCTION_NUMBER_MAX, '\0' },
  };

  const char *field = bdf;
  cl_uint values[sizeof (fields) / sizeof (fields[0])];
  for (size_t i = 0; i < sizeof (fields) / sizeof (fields[0]); ++i)
    {
      size_t digits = strspn (field, "0123456789ABCDEFabcdef");
      if (digits == 0 || digits > fields[i].max_digits
          || field[digits] != fields[i].separator)
        return (pocl_cuda_pci_address){ 0 };

      unsigned long value = strtoul (field, NULL, 16);
      if (value > fields[i].max_value)
        return (pocl_cuda_pci_address){ 0 };

      values[i] = (cl_uint)value;
      field += digits + 1;
    }

  return (pocl_cuda_pci_address){ true,
                                { values[0], values[1], values[2], values[3] } };
}

#endif
