/* SPDX-License-Identifier: MIT */

__kernel void mixed(__global int *output, int value,
                    __global const volatile int *restrict input) {
  *output = *input + value;
}
