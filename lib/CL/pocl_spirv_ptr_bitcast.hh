// Adapt physical-address OpBitcast forms unsupported by LLVM-SPIRV 18.
#ifndef POCL_SPIRV_PTR_BITCAST_HH
#define POCL_SPIRV_PTR_BITCAST_HH

#include "devices/spirv.hh"
#include "pocl_spir.h"
#include "pocl_spirv_result_types.hh"
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <vector>

namespace pocl {
namespace spirv {

struct BitcastTypes {
  std::map<uint32_t, uint32_t> Integers, Values;
  std::map<uint32_t, std::pair<uint32_t, uint32_t>> Vectors;
  std::map<uint32_t, uint32_t> PointerStorage;
  uint32_t AddressWidth = 0;

  uint32_t valueType(uint32_t Id) const {
    const auto It = Values.find(Id);
    return It == Values.end() ? 0 : It->second;
  }

  int spirAddressSpace(uint32_t Type) const {
    const auto It = PointerStorage.find(Type);
    if (It == PointerStorage.end())
      return -1;
    switch (spv::StorageClass(It->second)) {
    case spv::StorageClass::UniformConstant:
      return SPIR_ADDRESS_SPACE_CONSTANT;
    case spv::StorageClass::Workgroup:
      return SPIR_ADDRESS_SPACE_LOCAL;
    case spv::StorageClass::CrossWorkgroup:
      return SPIR_ADDRESS_SPACE_GLOBAL;
    case spv::StorageClass::Private:
    case spv::StorageClass::Function:
      return SPIR_ADDRESS_SPACE_PRIVATE;
    case spv::StorageClass::Generic:
      return SPIR_ADDRESS_SPACE_GENERIC;
    default:
      return -1;
    }
  }

  uint64_t integerWidth(uint32_t Type) const {
    const auto Scalar = Integers.find(Type);
    if (Scalar != Integers.end())
      return Scalar->second;
    const auto Vector = Vectors.find(Type);
    if (Vector == Vectors.end())
      return 0;
    const auto Element = Integers.find(Vector->second.first);
    if (Element == Integers.end())
      return 0;
    return uint64_t(Element->second) * Vector->second.second;
  }

  void collect(const uint32_t *Inst, uint32_t Count) {
    switch (spv::Op(Inst[0] & spv::OpCodeMask)) {
    case spv::Op::OpMemoryModel:
      if (Count == 3) {
        if (Inst[1] == uint32_t(spv::AddressingModel::Physical32))
          AddressWidth = 32;
        else if (Inst[1] == uint32_t(spv::AddressingModel::Physical64))
          AddressWidth = 64;
      }
      return;
    case spv::Op::OpTypeInt:
      if (Count == 4)
        Integers[Inst[1]] = Inst[2];
      return;
    case spv::Op::OpTypeVector:
      if (Count == 4)
        Vectors[Inst[1]] = {Inst[2], Inst[3]};
      return;
    case spv::Op::OpTypePointer:
      if (Count == 4)
        PointerStorage[Inst[1]] = Inst[2];
      return;
    default:
      if (Count >= 3 && hasTypedResult(Inst[0] & spv::OpCodeMask))
        Values[Inst[2]] = Inst[1];
      return;
    }
  }
};

static inline void emitConversion(std::vector<uint32_t> &Out, spv::Op Op,
                                  uint32_t Type, uint32_t Result,
                                  uint32_t Operand) {
  Out.insert(Out.end(), {(4u << spv::WordCountShift) | uint32_t(Op), Type, Result, Operand});
}

static inline void insertAddressInteger(std::vector<uint32_t> &Words,
                                        uint32_t Id, uint32_t Width) {
  constexpr size_t HeaderWords = 5;
  size_t FirstType = HeaderWords;
  bool HasInt64 = false;
  while (FirstType < Words.size()) {
    const auto Op = spv::Op(Words[FirstType] & spv::OpCodeMask);
    if (Op == spv::Op::OpCapability &&
        (Words[FirstType] >> spv::WordCountShift) == 2 &&
        Words[FirstType + 1] == uint32_t(spv::Capability::Int64))
      HasInt64 = true;
    if (Op >= spv::Op::OpTypeVoid && Op <= spv::Op::OpTypeForwardPointer)
      break;
    FirstType += Words[FirstType] >> spv::WordCountShift;
  }
  Words.insert(Words.begin() + FirstType,
               {(4u << spv::WordCountShift) | uint32_t(spv::Op::OpTypeInt),
                Id, Width, 0});
  if (Width == 64 && !HasInt64)
    Words.insert(Words.begin() + HeaderWords,
                 {(2u << spv::WordCountShift) | uint32_t(spv::Op::OpCapability),
                  uint32_t(spv::Capability::Int64)});
}

static inline bool rewritePointerBitcasts(std::vector<uint8_t> &Bytes,
                                          uint32_t DeviceAddressWidth,
                                          std::set<unsigned> *AddressSpaces = nullptr) {
  std::set<unsigned> UsedAddressSpaces;
  constexpr size_t HeaderWords = 5;
  if (Bytes.size() % sizeof(uint32_t) || Bytes.size() < HeaderWords * 4)
    return false;
  std::vector<uint32_t> Words(Bytes.size() / 4);
  std::memcpy(Words.data(), Bytes.data(), Bytes.size());
  if (Words[1] < uint32_t(spv::Version15))
    return true;

  BitcastTypes Types;
  for (size_t I = HeaderWords; I < Words.size();) {
    const uint32_t Count = Words[I] >> spv::WordCountShift;
    if (!Count || Count > Words.size() - I)
      return false;
    Types.collect(&Words[I], Count);
    I += Count;
  }

  uint32_t Scalar = 0;
  bool AddedScalar = false;
  for (const auto &Type : Types.Integers)
    if (Type.second == Types.AddressWidth)
      Scalar = Type.first;
  std::vector<uint32_t> Out(Words.begin(), Words.begin() + HeaderWords);
  for (size_t I = HeaderWords; I < Words.size();) {
    const uint32_t Count = Words[I] >> spv::WordCountShift;
    const uint32_t *Inst = &Words[I];
    I += Count;
    if ((Inst[0] & spv::OpCodeMask) != uint32_t(spv::Op::OpBitcast) || Count != 4) {
      Out.insert(Out.end(), Inst, Inst + Count);
      continue;
    }
    const uint32_t SrcType = Types.valueType(Inst[3]);
    const bool FromPtr = Types.PointerStorage.count(SrcType);
    const bool ToPtr = Types.PointerStorage.count(Inst[1]);
    const uint32_t IntType = FromPtr ? Inst[1] : SrcType;
    if (FromPtr == ToPtr || !Types.integerWidth(IntType)) {
      Out.insert(Out.end(), Inst, Inst + Count);
      continue;
    }
    const uint32_t PointerType = FromPtr ? SrcType : Inst[1];
    const int AddressSpace = Types.spirAddressSpace(PointerType);
    if (AddressSpace < 0 || !Types.AddressWidth ||
        Types.AddressWidth != DeviceAddressWidth ||
        Types.integerWidth(IntType) != Types.AddressWidth)
      return false;
    UsedAddressSpaces.insert(static_cast<unsigned>(AddressSpace));
    const bool Vector = Types.Vectors.count(IntType);
    constexpr uint32_t MaxIdBound = 0x3fffff;
    if (Vector && !Scalar) {
      if (Out[3] >= MaxIdBound)
        return false;
      Scalar = Out[3]++;
      AddedScalar = true;
    }
    if (Vector && Out[3] >= MaxIdBound)
      return false;
    if (FromPtr) {
      const uint32_t Result = Vector ? Out[3]++ : Inst[2];
      emitConversion(Out, spv::Op::OpConvertPtrToU, Vector ? Scalar : IntType,
                     Result, Inst[3]);
      if (Vector)
        emitConversion(Out, spv::Op::OpBitcast, IntType, Inst[2], Result);
    } else {
      const uint32_t Operand = Vector ? Out[3]++ : Inst[3];
      if (Vector)
        emitConversion(Out, spv::Op::OpBitcast, Scalar, Operand, Inst[3]);
      emitConversion(Out, spv::Op::OpConvertUToPtr, Inst[1], Inst[2], Operand);
    }
  }
  if (AddedScalar)
    insertAddressInteger(Out, Scalar, Types.AddressWidth);
  Bytes.resize(Out.size() * sizeof(uint32_t));
  std::memcpy(Bytes.data(), Out.data(), Bytes.size());
  if (AddressSpaces)
    *AddressSpaces = std::move(UsedAddressSpaces);
  return true;
}

} // namespace spirv
} // namespace pocl

#endif
