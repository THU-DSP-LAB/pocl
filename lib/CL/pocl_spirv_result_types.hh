/*
 * Copyright (c) 2014-2024 The Khronos Group Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and/or associated documentation files (the "Materials"),
 * to deal in the Materials without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Materials, and to permit persons to whom the
 * Materials are furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Materials.
 *
 * MODIFICATIONS TO THIS FILE MAY MEAN IT NO LONGER ACCURATELY REFLECTS KHRONOS
 * STANDARDS. THE UNMODIFIED, NORMATIVE VERSIONS OF KHRONOS SPECIFICATIONS AND
 * HEADER INFORMATION ARE LOCATED AT https://www.khronos.org/registry/ 
 *
 * THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM,OUT OF OR IN CONNECTION WITH THE MATERIALS OR THE USE OR OTHER DEALINGS
 * IN THE MATERIALS.
 */

// Typed result opcode ranges from Khronos SPIR-V 1.6 revision 4 core grammar.
#ifndef POCL_SPIRV_RESULT_TYPES_HH
#define POCL_SPIRV_RESULT_TYPES_HH
#include <algorithm>
#include <cstdint>

namespace pocl {
namespace spirv {

static inline bool hasTypedResult(uint32_t Opcode) {
  struct Range { uint32_t First, Last; };
  static constexpr Range Ranges[] = {
    {1, 1},
    {12, 12},
    {41, 46},
    {48, 52},
    {54, 55},
    {57, 57},
    {59, 61},
    {65, 70},
    {77, 84},
    {86, 98},
    {100, 107},
    {109, 124},
    {126, 152},
    {154, 191},
    {194, 205},
    {207, 215},
    {227, 227},
    {229, 242},
    {245, 245},
    {259, 259},
    {261, 271},
    {274, 279},
    {282, 286},
    {291, 296},
    {299, 300},
    {303, 316},
    {318, 318},
    {320, 321},
    {323, 326},
    {328, 328},
    {333, 366},
    {400, 403},
    {4160, 4162},
    {4418, 4425},
    {4428, 4433},
    {4447, 4447},
    {4450, 4455},
    {4457, 4457},
    {4459, 4463},
    {4477, 4477},
    {4479, 4483},
    {4500, 4503},
    {5000, 5007},
    {5011, 5012},
    {5056, 5056},
    {5074, 5074},
    {5078, 5078},
    {5090, 5090},
    {5101, 5101},
    {5110, 5111},
    {5252, 5255},
    {5257, 5258},
    {5265, 5265},
    {5267, 5278},
    {5283, 5283},
    {5289, 5289},
    {5292, 5293},
    {5296, 5296},
    {5300, 5302},
    {5334, 5334},
    {5340, 5340},
    {5345, 5346},
    {5359, 5359},
    {5361, 5362},
    {5366, 5367},
    {5369, 5369},
    {5372, 5379},
    {5381, 5382},
    {5384, 5384},
    {5390, 5396},
    {5398, 5398},
    {5427, 5439},
    {5571, 5575},
    {5577, 5577},
    {5580, 5580},
    {5585, 5598},
    {5600, 5601},
    {5610, 5611},
    {5614, 5615},
    {5631, 5631},
    {5699, 5699},
    {5713, 5816},
    {5818, 5819},
    {5840, 5843},
    {5846, 5882},
    {5923, 5934},
    {5938, 5938},
    {5946, 5947},
    {5949, 5949},
    {6016, 6032},
    {6035, 6035},
    {6096, 6096},
    {6116, 6117},
    {6145, 6145},
    {6237, 6237},
    {6401, 6408},
    {6428, 6428},
  };
  const auto End = Ranges + sizeof(Ranges) / sizeof(Range);
  const auto Match = std::lower_bound(
      Ranges, End, Opcode,
      [](Range Entry, uint32_t Value) { return Entry.Last < Value; });
  return Match != End && Match->First <= Opcode;
}
} // namespace spirv
} // namespace pocl
#endif
