#ifndef POCL_SPIRV_COOPERATIVE_CASTS_HH
#define POCL_SPIRV_COOPERATIVE_CASTS_HH

#include "devices/spirv.hh"
#include "pocl_spirv_result_types.hh"

#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace pocl::spirv {

inline constexpr char MatrixCastPrefix[] = "__pocl_coopmat_cast_";
inline constexpr uint32_t MatrixTypeOpcode = 4456;
inline constexpr uint32_t MatrixLoadOpcode = 4457, MatrixStoreOpcode = 4458;
inline constexpr uint32_t MatrixVolatile = 1, MatrixAligned = 2, MatrixNontemporal = 4;

inline void emitMatrixInstruction(std::vector<uint32_t> &Out, spv::Op Op,
                                  std::initializer_list<uint32_t> Operands) {
  Out.push_back(((Operands.size() + 1) << spv::WordCountShift) | uint32_t(Op));
  Out.insert(Out.end(), Operands.begin(), Operands.end());
}

inline bool isMatrixCast(spv::Op Op) {
  switch (Op) {
  case spv::Op::OpConvertFToU: case spv::Op::OpConvertFToS:
  case spv::Op::OpConvertSToF: case spv::Op::OpConvertUToF:
  case spv::Op::OpUConvert: case spv::Op::OpSConvert:
  case spv::Op::OpFConvert: case spv::Op::OpBitcast:
    return true;
  default:
    return false;
  }
}

struct MatrixCastIndex {
  std::map<uint32_t, uint32_t> Values;
  std::map<uint32_t, uint32_t> Matrices;
  std::map<uint32_t, uint32_t> Pointees, Arrays, ScalarBytes;
  std::map<uint32_t, std::pair<uint32_t, uint32_t>> Vectors;
  uint32_t Void = 0;
  size_t FirstType = 0;
  size_t FirstFunction = 0;
  bool Linkage = false;

  void inspect(const uint32_t *Words, size_t Offset, unsigned Count) {
    auto Op = spv::Op(Words[0] & spv::OpCodeMask);
    if (!FirstType && Op >= spv::Op::OpTypeVoid &&
        Op <= spv::Op::OpTypeForwardPointer)
      FirstType = Offset;
    if (!FirstFunction && Op == spv::Op::OpFunction)
      FirstFunction = Offset;
    if (Op == spv::Op::OpCapability && Count == 2)
      Linkage |= Words[1] == uint32_t(spv::Capability::Linkage);
    if (uint32_t(Op) == MatrixTypeOpcode && Count == 7)
      Matrices.emplace(Words[1], Words[2]);
    if (Op == spv::Op::OpTypePointer && Count == 4)
      Pointees.emplace(Words[1], Words[3]);
    if (Op == spv::Op::OpTypeVoid && Count == 2)
      Void = Words[1];
    if ((Op == spv::Op::OpTypeFloat || Op == spv::Op::OpTypeInt) && Count >= 3)
      ScalarBytes.emplace(Words[1], Words[2] / 8);
    if (Op == spv::Op::OpTypeVector && Count == 4)
      Vectors.emplace(Words[1], std::make_pair(Words[2], Words[3]));
    if (Op == spv::Op::OpTypeArray && Count == 4)
      Arrays.emplace(Words[1], Words[2]);
    if (Count >= 3 && hasTypedResult(uint32_t(Op)))
      Values.emplace(Words[2], Words[1]);
  }
};

struct MatrixImport {
  uint32_t ResultType;
  uint32_t Opcode;
  std::vector<uint32_t> ParameterTypes;
  std::vector<uint32_t> Operands;
  uint32_t Index = 0;
  uint32_t Mask = 0, Alignment = 1;
  bool VoidCall = false;
};

struct MatrixReplacement {
  uint32_t Function, ResultType, VoidResult;
  std::vector<uint32_t> Args;
};

struct MatrixCastImports {
  std::vector<uint32_t> Decorations, Types, Declarations;
  std::map<size_t, MatrixReplacement> Callees;
  uint32_t Bound;

  void add(size_t Offset, const MatrixImport &Import) {
    const uint32_t Type = Bound++, Function = Bound++;
    std::string Name = MatrixCastPrefix + std::to_string(Import.Opcode) + "_" +
                       std::to_string(Import.Index) + "_" +
                       std::to_string(Import.Mask) + "_" +
                       std::to_string(Import.Alignment) + "_" +
                       std::to_string(Function);
    unsigned StringWords = Name.size() / sizeof(uint32_t) + 1;
    Decorations.push_back(((StringWords + 4) << spv::WordCountShift) |
                          uint32_t(spv::Op::OpDecorate));
    Decorations.push_back(Function);
    Decorations.push_back(uint32_t(spv::Decoration::LinkageAttributes));
    const size_t Start = Decorations.size();
    Decorations.resize(Start + StringWords, 0);
    std::memcpy(Decorations.data() + Start, Name.c_str(), Name.size());
    Decorations.push_back(uint32_t(spv::LinkageType::Import));
    Types.push_back(((3 + Import.ParameterTypes.size()) << spv::WordCountShift) |
                    uint32_t(spv::Op::OpTypeFunction));
    Types.insert(Types.end(), {Type, Import.ResultType});
    Types.insert(Types.end(), Import.ParameterTypes.begin(), Import.ParameterTypes.end());
    emitMatrixInstruction(Declarations, spv::Op::OpFunction,
                          {Import.ResultType, Function, 0, Type});
    for (uint32_t Parameter : Import.ParameterTypes)
      emitMatrixInstruction(Declarations, spv::Op::OpFunctionParameter,
                            {Parameter, Bound++});
    emitMatrixInstruction(Declarations, spv::Op::OpFunctionEnd, {});
    Callees.emplace(Offset, MatrixReplacement{Function, Import.ResultType,
                                              Import.VoidCall ? Bound++ : 0,
                                              Import.Operands});
  }
};

inline void importMatrixAccess(MatrixCastImports &Imports,
                               const MatrixCastIndex &Index,
                               const uint32_t *Inst, size_t Offset) {
  auto Base = Index.Values.find(Inst[3]);
  if (Base == Index.Values.end())
    return;
  auto Pointee = Index.Pointees.find(Base->second);
  if (Pointee == Index.Pointees.end())
    return;
  auto Array = Index.Arrays.find(Pointee->second);
  if (Array == Index.Arrays.end() || !Index.Matrices.count(Array->second))
    return;
  MatrixImport Import{Inst[1], uint32_t(spv::Op::OpAccessChain), {}, {}};
  for (unsigned I = 3; I < 6; ++I) {
    auto Type = Index.Values.find(Inst[I]);
    if (Type == Index.Values.end())
      return;
    Import.ParameterTypes.push_back(Type->second);
    Import.Operands.push_back(Inst[I]);
  }
  Imports.add(Offset, Import);
}

inline unsigned matrixPointerStride(const MatrixCastIndex &Index,
                                    uint32_t PointerType) {
  auto Ptr = Index.Pointees.find(PointerType);
  if (Ptr == Index.Pointees.end())
    return 0;
  uint32_t Scalar = Ptr->second, Width = 1;
  auto Vector = Index.Vectors.find(Scalar);
  if (Vector != Index.Vectors.end()) {
    Scalar = Vector->second.first;
    Width = Vector->second.second == 3 ? 4 : Vector->second.second;
  }
  auto Bytes = Index.ScalarBytes.find(Scalar);
  return Bytes == Index.ScalarBytes.end() ? 0 : Width * Bytes->second;
}

inline bool importMatrixMemory(MatrixCastImports &Imports,
                               const MatrixCastIndex &Index,
                               const uint32_t *Inst, size_t Offset) {
  const bool Store = (Inst[0] & spv::OpCodeMask) == MatrixStoreOpcode;
  const unsigned Count = Inst[0] >> spv::WordCountShift;
  const unsigned First = Store ? 1 : 3;
  const unsigned Mandatory = Store ? 5 : 6;
  if (Count <= Mandatory)
    return true;
  const unsigned Mask = Inst[Mandatory];
  if (Mask & ~(MatrixVolatile | MatrixAligned | MatrixNontemporal))
    return false;
  if (Count != Mandatory + 1 + bool(Mask & MatrixAligned))
    return false;
  const unsigned Alignment = (Mask & MatrixAligned) ? Inst[Mandatory + 1] : 1;
  if (!Alignment || (Alignment & (Alignment - 1)))
    return false;
  const uint32_t Result = Store ? Index.Void : Inst[1];
  MatrixImport Import{Result, Store ? MatrixStoreOpcode : MatrixLoadOpcode, {}, {}};
  for (unsigned I = First; I < Mandatory; ++I) {
    auto Type = Index.Values.find(Inst[I]);
    if (Type == Index.Values.end())
      return false;
    Import.ParameterTypes.push_back(Type->second);
    Import.Operands.push_back(Inst[I]);
  }
  Import.Index = matrixPointerStride(Index, Import.ParameterTypes.front());
  Import.Mask = Mask;
  Import.Alignment = Alignment;
  Import.VoidCall = Store;
  if (!Import.Index || !Result)
    return false;
  Imports.add(Offset, Import);
  return true;
}

inline bool importMatrixTimesScalar(MatrixCastImports &Imports,
                                    const MatrixCastIndex &Index,
                                    const uint32_t *Inst, size_t Offset) {
  const auto Matrix = Index.Matrices.find(Inst[1]);
  const auto Source = Index.Values.find(Inst[3]);
  const auto Scalar = Index.Values.find(Inst[4]);
  if (Matrix == Index.Matrices.end() || Source == Index.Values.end() ||
      Source->second != Matrix->first || Scalar == Index.Values.end() ||
      Scalar->second != Matrix->second)
    return false;
  Imports.add(Offset, {Matrix->first, uint32_t(spv::Op::OpMatrixTimesScalar),
                       {Matrix->first, Matrix->second}, {Inst[3], Inst[4]}});
  return true;
}

// LLVM-SPIRV 18 expects ordinary shader matrices for MatrixTimesScalar
// and LLVM scalar casts for matrix conversions. Preserve the typed operands
// and opcode as an imported call until fragment lowering.
inline bool prepareMatrixCasts(std::vector<uint8_t> &Bytes) {
  if (Bytes.size() < 5 * sizeof(uint32_t) || Bytes.size() % sizeof(uint32_t))
    return false;
  std::vector<uint32_t> Words(Bytes.size() / sizeof(uint32_t));
  std::memcpy(Words.data(), Bytes.data(), Bytes.size());
  MatrixCastIndex Index;
  for (size_t I = 5; I < Words.size();) {
    unsigned Count = Words[I] >> spv::WordCountShift;
    if (!Count || Count > Words.size() - I)
      return false;
    Index.inspect(Words.data() + I, I, Count);
    I += Count;
  }
  MatrixCastImports Imports{{}, {}, {}, {}, Words[3]};
  for (size_t I = 5; I < Words.size();) {
    unsigned Count = Words[I] >> spv::WordCountShift;
    auto Op = spv::Op(Words[I] & spv::OpCodeMask);
    if (Count == 4 && isMatrixCast(Op) && Index.Matrices.count(Words[I + 1])) {
      auto Source = Index.Values.find(Words[I + 3]);
      if (Source == Index.Values.end() || !Index.Matrices.count(Source->second))
        return false;
      Imports.add(I, {Words[I + 1], uint32_t(Op), {Source->second}, {Words[I + 3]}});
    } else if (Op == spv::Op::OpCompositeExtract && Count == 5) {
      auto Source = Index.Values.find(Words[I + 3]);
      if (Source != Index.Values.end() && Index.Matrices.count(Source->second))
        Imports.add(I, {Words[I + 1], uint32_t(Op), {Source->second},
                       {Words[I + 3]}, Words[I + 4]});
    } else if (Op == spv::Op::OpCompositeInsert && Count == 6 &&
               Index.Matrices.count(Words[I + 1])) {
      auto Element = Index.Values.find(Words[I + 3]);
      if (Element == Index.Values.end())
        return false;
      Imports.add(I, {Words[I + 1], uint32_t(Op), {Element->second, Words[I + 1]},
                     {Words[I + 3], Words[I + 4]}, Words[I + 5]});
    } else if (Op == spv::Op::OpAccessChain && Count == 6) {
      importMatrixAccess(Imports, Index, Words.data() + I, I);
    }
    if (Op == spv::Op::OpMatrixTimesScalar && Count >= 3
        && Index.Matrices.count(Words[I + 1])
        && (Count != 5 || !importMatrixTimesScalar (Imports, Index, Words.data() + I, I)))
      return false;
    if ((uint32_t(Op) == MatrixLoadOpcode || uint32_t(Op) == MatrixStoreOpcode) &&
        !importMatrixMemory(Imports, Index, Words.data() + I, I))
      return false;
    I += Count;
  }
  if (Imports.Callees.empty())
    return true;
  if (!Index.FirstType || !Index.FirstFunction)
    return false;
  std::vector<uint32_t> Out(Words.begin(), Words.begin() + 5);
  Out[3] = Imports.Bound;
  if (!Index.Linkage)
    emitMatrixInstruction(Out, spv::Op::OpCapability,
                          {uint32_t(spv::Capability::Linkage)});
  for (size_t I = 5; I < Words.size();) {
    unsigned Count = Words[I] >> spv::WordCountShift;
    if (I == Index.FirstType)
      Out.insert(Out.end(), Imports.Decorations.begin(), Imports.Decorations.end());
    if (I == Index.FirstFunction) {
      Out.insert(Out.end(), Imports.Types.begin(), Imports.Types.end());
      Out.insert(Out.end(), Imports.Declarations.begin(), Imports.Declarations.end());
    }
    auto Import = Imports.Callees.find(I);
    if (Import != Imports.Callees.end()) {
      const auto &[Function, ResultType, VoidResult, Args] = Import->second;
      Out.push_back(((4 + Args.size()) << spv::WordCountShift) |
                    uint32_t(spv::Op::OpFunctionCall));
      Out.insert(Out.end(), {ResultType, VoidResult ? VoidResult : Words[I + 2], Function});
      Out.insert(Out.end(), Args.begin(), Args.end());
    } else
      Out.insert(Out.end(), Words.begin() + I, Words.begin() + I + Count);
    I += Count;
  }
  Bytes.resize(Out.size() * sizeof(uint32_t));
  std::memcpy(Bytes.data(), Out.data(), Bytes.size());
  return true;
}
} // namespace pocl::spirv
#endif
