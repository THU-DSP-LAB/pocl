/* SPDX-License-Identifier: MIT */
#include "pocl-cuda-pci.h"
#include <stdio.h>

static int
test_valid_addresses (void)
{
  const struct
  {
    const char *text;
    cl_device_pci_bus_info_khr expected;
  } cases[] = {
    { "0000:00:00.0", { 0, 0, 0, 0 } },
    { "abcd:8F:13.3", { 0xabcd, 0x8f, 0x13, 3 } },
    { "ffffffff:ff:1f.7", { UINT32_MAX, UINT8_MAX, 0x1f, 7 } },
  };
  for (size_t i = 0; i < sizeof (cases) / sizeof (cases[0]); ++i)
    {
      const pocl_cuda_pci_address address
          = pocl_cuda_parse_pci_address (cases[i].text);
      const cl_device_pci_bus_info_khr expected = cases[i].expected;
      if (!address.valid || address.info.pci_domain != expected.pci_domain
          || address.info.pci_bus != expected.pci_bus
          || address.info.pci_device != expected.pci_device
          || address.info.pci_function != expected.pci_function)
        {
          fprintf (stderr, "Incorrect PCI address: %s\n", cases[i].text);
          return 1;
        }
    }
  return 0;
}

static int
test_invalid_addresses (void)
{
  const char *cases[] = {
    "",                   ":81:00.0",        "81:00.0",
    "0000:81:00",         "0000:81:00.",     "0000:81:00.0extra",
    "0000:81:00.0\n",    "0000:81:00.+0",   "0000:81:00.-1",
    "0000:100:00.0",      "0000:81:20.0",    "0000:81:00.8",
    "100000000:81:00.0",  "0x0:81:00.0",     "0000:8g:00.0",
  };
  for (size_t i = 0; i < sizeof (cases) / sizeof (cases[0]); ++i)
    if (pocl_cuda_parse_pci_address (cases[i]).valid)
      {
        fprintf (stderr, "Accepted malformed PCI address: %s\n", cases[i]);
        return 1;
      }
  return 0;
}

static int
test_extension_filter (void)
{
  char extensions[] = "cl_khr_pci_bus_info_other cl_khr_pci_bus_info\t"
                      "cl_khr_fp16 cl_khr_pci_bus_info";
  char only_pci[] = "cl_khr_pci_bus_info";
  pocl_remove_pci_bus_info_extension (extensions);
  pocl_remove_pci_bus_info_extension (only_pci);
  if (strcmp (extensions, "cl_khr_pci_bus_info_other cl_khr_fp16") != 0
      || only_pci[0] != '\0'
      || pocl_pci_bus_info_extension_token (extensions) != NULL)
    {
      fputs ("Incorrect PCI extension filtering\n", stderr);
      return 1;
    }
  return 0;
}

int
main (void)
{
  return test_valid_addresses () || test_invalid_addresses ()
         || test_extension_filter ();
}
