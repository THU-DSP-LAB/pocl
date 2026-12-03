/* SPDX-License-Identifier: MIT */

__kernel void mixed(__global int *output, int value) {
  *output = value;
}
