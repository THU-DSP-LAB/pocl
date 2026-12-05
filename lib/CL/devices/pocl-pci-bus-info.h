/* SPDX-License-Identifier: MIT */
#ifndef POCL_PCI_BUS_INFO_H
#define POCL_PCI_BUS_INFO_H

#include <CL/cl_ext.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum { POCL_PCI_DEVICE_NUMBER_MAX = 31, POCL_PCI_FUNCTION_NUMBER_MAX = 7 };

static inline bool
pocl_pci_bus_info_is_valid (cl_device_pci_bus_info_khr info)
{
  return info.pci_bus <= UINT8_MAX
         && info.pci_device <= POCL_PCI_DEVICE_NUMBER_MAX
         && info.pci_function <= POCL_PCI_FUNCTION_NUMBER_MAX;
}

static inline const char *
pocl_pci_bus_info_extension_token (const char *extensions)
{
  const char separators[] = " \t\r\n\v\f";
  const char name[] = CL_KHR_PCI_BUS_INFO_EXTENSION_NAME;
  const char *token = extensions;
  while (*token)
    {
      token += strspn (token, separators);
      size_t length = strcspn (token, separators);
      if (length == sizeof (name) - 1 && memcmp (token, name, length) == 0)
        return token;
      token += length;
    }
  return NULL;
}

/* These extension strings are owned by the device initialization path. */
static inline void
pocl_remove_pci_bus_info_extension (char *extensions)
{
  const char separators[] = " \t\r\n\v\f";
  const char *token;
  while ((token = pocl_pci_bus_info_extension_token (extensions)) != NULL)
    {
      const char *tail = token + sizeof (CL_KHR_PCI_BUS_INFO_EXTENSION_NAME) - 1;
      tail += strspn (tail, separators);
      if (*tail == '\0')
        while (token > extensions && strchr (separators, token[-1]))
          --token;
      memmove ((char *)token, tail, strlen (tail) + 1);
    }
}

#endif
