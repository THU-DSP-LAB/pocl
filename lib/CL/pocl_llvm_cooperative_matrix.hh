#ifndef POCL_LLVM_COOPERATIVE_MATRIX_HH
#define POCL_LLVM_COOPERATIVE_MATRIX_HH

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/InstIterator.h>

namespace pocl::coopmat {
using namespace llvm;

inline constexpr unsigned TileSide = POCL_COOPMAT_SIDE;
inline constexpr unsigned SubgroupSize = POCL_COOPMAT_SUBGROUP;
inline constexpr unsigned LaneElements = TileSide * TileSide / SubgroupSize;

inline bool isMatrix(Type *Ty) {
  const auto *Matrix = dyn_cast<TargetExtType>(Ty);
  return Matrix && Matrix->getName() == "spirv.CooperativeMatrixKHR";
}

inline bool isSupportedTile(Type *Ty) {
  if (!isMatrix(Ty))
    return false;
  auto *Matrix = cast<TargetExtType>(Ty);
  Type *Component = Matrix->getTypeParameter(0);
  const bool Supported = Component->isFloatTy() || Component->isHalfTy() ||
                         Component->isIntegerTy(8) || Component->isIntegerTy(32);
  return Supported &&
         Matrix->getIntParameter(0) == 3 &&
         Matrix->getIntParameter(1) == TileSide &&
         Matrix->getIntParameter(2) == TileSide;
}

using Fragments = DenseMap<Value *, Value *>;

inline Value *laneId(IRBuilder<> &IR, Module &M) {
  auto Fn = M.getOrInsertFunction("_Z22get_sub_group_local_idv",
                                 IR.getInt32Ty());
  auto *Call = IR.CreateCall(Fn);
  Call->setCallingConv(CallingConv::SPIR_FUNC);
  return Call;
}

inline Value *shuffle(IRBuilder<> &IR, Module &M, Value *Packed, Value *Index) {
  auto Fn = M.getOrInsertFunction("_Z17sub_group_shufflejj", IR.getInt32Ty(),
                                 IR.getInt32Ty(), IR.getInt32Ty());
  Value *Lane = IR.CreateURem(Index, IR.getInt32(SubgroupSize));
  Value *Slot = IR.CreateUDiv(Index, IR.getInt32(SubgroupSize));
  auto fetch = [&](unsigned Element) {
    Value *Scalar = IR.CreateExtractElement(Packed, Element);
    Type *BitsType = IR.getIntNTy(Scalar->getType()->getScalarSizeInBits());
    Value *Bits = IR.CreateZExtOrTrunc(IR.CreateBitCast(Scalar, BitsType),
                                      IR.getInt32Ty());
    auto *Call = IR.CreateCall(Fn, {Bits, Lane});
    Call->setCallingConv(CallingConv::SPIR_FUNC);
    Call->setConvergent();
    return Call;
  };
  Value *Low = fetch(0);
  Value *High = fetch(1);
  Type *Scalar = Packed->getType()->getScalarType();
  Value *Bits = IR.CreateSelect(IR.CreateIsNull(Slot), Low, High);
  return IR.CreateBitCast(
      IR.CreateZExtOrTrunc(Bits, IR.getIntNTy(Scalar->getScalarSizeInBits())),
      Scalar);
}

inline unsigned pointerElementBytes(const CallInst &Call, bool Store) {
  StringRef Encoding = Call.getCalledFunction()->getName();
  if (Store) {
    if (!Encoding.consume_front("_Z33__spirv_CooperativeMatrixStoreKHR"))
      return 0;
  } else {
    auto Pair = Encoding.rsplit("PU3AS");
    if (Pair.second.empty())
      return 0;
    Encoding = Pair.second;
  }
  if (Encoding.consume_front("PU3AS") || !Store) {
    unsigned AddressSpace;
    if (Encoding.consumeInteger(10, AddressSpace))
      return 0;
  } else if (!Encoding.consume_front("P")) {
    return 0;
  }
  unsigned Width = 1;
  if (Encoding.consume_front("Dv") &&
      (Encoding.consumeInteger(10, Width) || !Encoding.consume_front("_")))
    return 0;
  switch (Width) {
  case 1: case 2: case 4: case 8: case 16: break;
  case 3: Width = 4; break; // OpenCL vec3 stride includes padding.
  default: return 0;
  }
  unsigned ScalarBytes = 0;
  if (Encoding.consume_front("Dh"))
    ScalarBytes = 2;
  else if (!Encoding.empty())
    ScalarBytes = StringSwitch<unsigned>(Encoding.take_front())
                      .Cases("a", "c", "h", 1).Cases("s", "t", 2)
                      .Cases("i", "j", "f", 4).Cases("l", "m", "d", 8)
                      .Cases("x", "y", 8).Default(0);
  return ScalarBytes * Width;
}

struct TileMemory {
  unsigned StrideElementBytes;
  bool Store;
  unsigned Flags = 0;
  unsigned Alignment = POCL_COOPMAT_MIN_ALIGNMENT;
};

inline TileMemory describeMemory(CallInst &Call, bool Store) {
  StringRef Name = Call.getCalledFunction()->getName();
  TileMemory Description{0, Store};
  if (!Name.consume_front(pocl::spirv::MatrixCastPrefix)) {
    Description.StrideElementBytes = pointerElementBytes(Call, Store);
    return Description;
  }
  unsigned Opcode;
  if (Name.consumeInteger(10, Opcode) || !Name.consume_front("_") ||
      Name.consumeInteger(10, Description.StrideElementBytes) ||
      !Name.consume_front("_") || Name.consumeInteger(10, Description.Flags) ||
      !Name.consume_front("_") || Name.consumeInteger(10, Description.Alignment) ||
      !isPowerOf2_32(Description.Alignment))
    return {0, Store};
  return Description;
}

inline Align memoryAlignment(TileMemory Description, Type *Scalar) {
  return commonAlignment(commonAlignment(Align(Description.Alignment),
                                         Description.StrideElementBytes),
                         Scalar->getScalarSizeInBits() / 8);
}

inline void applyMemoryHints(Instruction &Inst, TileMemory Description) {
  if (Description.Flags & pocl::spirv::MatrixNontemporal) {
    LLVMContext &Context = Inst.getContext();
    auto *One = ConstantAsMetadata::get(ConstantInt::getTrue(Context));
    Inst.setMetadata(LLVMContext::MD_nontemporal, MDNode::get(Context, One));
  }
}

inline bool validMemoryLayout(CallInst &Call, unsigned Index) {
  if (auto *Layout = dyn_cast<ConstantInt>(Call.getArgOperand(Index)))
    return Layout->getValue().ule(1);
  return Call.getArgOperand(Index)->getType()->isIntegerTy();
}

inline Value *tileAddress(IRBuilder<> &IR, CallInst &Call, Value *Index,
                          TileMemory Memory) {
  bool Store = Memory.Store;
  Value *Layout = Call.getArgOperand(Store ? 2 : 1);
  Value *Stride = Call.getArgOperand(Store ? 3 : 2);
  Value *Row = IR.CreateUDiv(Index, IR.getInt32(TileSide));
  Value *Col = IR.CreateURem(Index, IR.getInt32(TileSide));
  Value *ColumnMajor = IR.CreateICmpEQ(Layout, ConstantInt::get(Layout->getType(), 1));
  Value *Major = IR.CreateSelect(ColumnMajor, Col, Row);
  Value *Minor = IR.CreateSelect(ColumnMajor, Row, Col);
  Type *MatrixTy = Store ? Call.getArgOperand(1)->getType() : Call.getType();
  Type *Scalar = cast<TargetExtType>(MatrixTy)->getTypeParameter(0);
  unsigned ScalarBytes = Scalar->getScalarSizeInBits() / 8;
  Type *AddressTy = IR.getInt64Ty();
  Value *MajorOffset = IR.CreateMul(IR.CreateZExtOrTrunc(Major, AddressTy),
                                    IR.CreateZExtOrTrunc(Stride, AddressTy));
  Value *Offset = IR.CreateAdd(
      IR.CreateMul(MajorOffset, IR.getInt64(Memory.StrideElementBytes)),
      IR.CreateMul(IR.CreateZExt(Minor, AddressTy), IR.getInt64(ScalarBytes)));
  return IR.CreateGEP(IR.getInt8Ty(), Call.getArgOperand(0), Offset);
}

inline Value *lowerLoad(IRBuilder<> &IR, Module &M, CallInst &Call) {
  const TileMemory Memory = describeMemory(Call, false);
  if (!Memory.StrideElementBytes || !validMemoryLayout(Call, 1))
    return nullptr;
  Value *Lane = laneId(IR, M);
  Type *Scalar = cast<TargetExtType>(Call.getType())->getTypeParameter(0);
  Value *Packed = PoisonValue::get(FixedVectorType::get(Scalar, LaneElements));
  for (unsigned Slot = 0; Slot < LaneElements; ++Slot) {
    Value *Index = IR.CreateAdd(Lane, IR.getInt32(Slot * SubgroupSize));
    auto *Element = IR.CreateAlignedLoad(
        Scalar, tileAddress(IR, Call, Index, Memory), memoryAlignment(Memory, Scalar),
        Memory.Flags & pocl::spirv::MatrixVolatile);
    applyMemoryHints(*Element, Memory);
    Packed = IR.CreateInsertElement(Packed, Element, Slot);
  }
  return Packed;
}

inline bool lowerStore(IRBuilder<> &IR, Module &M, CallInst &Call,
                       Value *Packed) {
  const TileMemory Memory = describeMemory(Call, true);
  if (!Memory.StrideElementBytes || !validMemoryLayout(Call, 2))
    return false;
  Value *Lane = laneId(IR, M);
  for (unsigned Slot = 0; Slot < LaneElements; ++Slot) {
    Value *Index = IR.CreateAdd(Lane, IR.getInt32(Slot * SubgroupSize));
    Value *Element = IR.CreateExtractElement(Packed, Slot);
    auto *Store = IR.CreateAlignedStore(
        Element, tileAddress(IR, Call, Index, Memory),
        memoryAlignment(Memory, Element->getType()),
        Memory.Flags & pocl::spirv::MatrixVolatile);
    applyMemoryHints(*Store, Memory);
  }
  return true;
}

struct MadOperands {
  Value *A;
  Value *B;
  Value *Accumulator;
  unsigned Flags;
};

enum MatrixOperands : unsigned {
  SignedA = 1, SignedB = 2, SignedC = 4, SignedResult = 8, Saturating = 16,
};

inline Value *accumulate(IRBuilder<> &IR, Value *Lhs, Value *Rhs,
                         unsigned Flags) {
  if (Lhs->getType()->isFloatingPointTy())
    return IR.CreateFAdd(Lhs, Rhs);
  if (!(Flags & Saturating))
    return IR.CreateAdd(Lhs, Rhs);
  auto ID = Flags & SignedResult ? Intrinsic::sadd_sat : Intrinsic::uadd_sat;
  return IR.CreateIntrinsic(ID, {Lhs->getType()}, {Lhs, Rhs});
}

inline Value *multiply(IRBuilder<> &IR, MadOperands Args,
                       std::pair<Value *, Value *> Elements) {
  auto [A, B] = Elements;
  Type *AccumulatorTy = Args.Accumulator->getType()->getScalarType();
  if (AccumulatorTy->isFloatingPointTy())
    return IR.CreateFMul(IR.CreateFPCast(A, AccumulatorTy),
                         IR.CreateFPCast(B, AccumulatorTy));
  return IR.CreateMul(IR.CreateIntCast(A, AccumulatorTy, Args.Flags & SignedA),
                      IR.CreateIntCast(B, AccumulatorTy, Args.Flags & SignedB));
}

inline Value *lowerMad(IRBuilder<> &IR, Module &M, MadOperands Operands) {
  Value *Lane = laneId(IR, M);
  Value *Result = Operands.Accumulator;
  for (unsigned Slot = 0; Slot < LaneElements; ++Slot) {
    Value *Index = IR.CreateAdd(Lane, IR.getInt32(Slot * SubgroupSize));
    Value *RowBase = IR.CreateAnd(Index, IR.getInt32(~(TileSide - 1)));
    Value *Col = IR.CreateURem(Index, IR.getInt32(TileSide));
    Value *C = IR.CreateExtractElement(Operands.Accumulator, Slot);
    Value *Acc = Constant::getNullValue(C->getType());
    for (unsigned K = 0; K < TileSide; ++K) {
      Value *A = shuffle(IR, M, Operands.A,
                         IR.CreateAdd(RowBase, IR.getInt32(K)));
      Value *B = shuffle(IR, M, Operands.B,
                         IR.CreateAdd(IR.getInt32(K * TileSide), Col));
      Acc = accumulate(IR, Acc, multiply(IR, Operands, {A, B}),
                       Operands.Flags);
    }
    Result = IR.CreateInsertElement(
        Result, accumulate(IR, Acc, C, Operands.Flags), Slot);
  }
  return Result;
}

enum class Operation { Other, Load, Store, Mad, Length, ValueOp };

inline bool carriesMatrix(const CallInst &Call) {
  return isMatrix(Call.getType()) ||
         llvm::any_of(Call.args(), [](const Use &Arg) {
           return isMatrix(Arg->getType());
         });
}

inline StringRef opcodeName(StringRef Mangled) {
  if (Mangled.consume_front("_Z")) {
    unsigned Size;
    if (Mangled.consumeInteger(10, Size) || Size > Mangled.size())
      return {};
    Mangled = Mangled.take_front(Size);
  }
  return Mangled;
}

inline unsigned scalarOpcode(StringRef Name) {
  return StringSwitch<unsigned>(Name)
      .Case("__spirv_FAdd", Instruction::FAdd)
      .Case("__spirv_FSub", Instruction::FSub)
      .Case("__spirv_FMul", Instruction::FMul)
      .Case("__spirv_FDiv", Instruction::FDiv)
      .Case("__spirv_IAdd", Instruction::Add)
      .Case("__spirv_ISub", Instruction::Sub)
      .Case("__spirv_IMul", Instruction::Mul)
      .Case("__spirv_SDiv", Instruction::SDiv)
      .Case("__spirv_UDiv", Instruction::UDiv)
      .Default(0);
}

inline Value *lowerCast(IRBuilder<> &IR, CallInst &Call, StringRef Encoding,
                        const Fragments &Values) {
  if (Call.arg_size() != 1)
    return nullptr;
  unsigned Opcode;
  if (Encoding.consumeInteger(10, Opcode) || !Encoding.consume_front("_"))
    return nullptr;
  Value *Source = Values.lookup(Call.getArgOperand(0));
  if (!Source)
    return nullptr;
  auto *Matrix = cast<TargetExtType>(Call.getType());
  Type *Dest = FixedVectorType::get(Matrix->getTypeParameter(0), LaneElements);
  switch (spv::Op(Opcode)) {
  case spv::Op::OpConvertFToU: return IR.CreateFPToUI(Source, Dest);
  case spv::Op::OpConvertFToS: return IR.CreateFPToSI(Source, Dest);
  case spv::Op::OpConvertSToF: return IR.CreateSIToFP(Source, Dest);
  case spv::Op::OpConvertUToF: return IR.CreateUIToFP(Source, Dest);
  case spv::Op::OpUConvert: return IR.CreateIntCast(Source, Dest, false);
  case spv::Op::OpSConvert: return IR.CreateIntCast(Source, Dest, true);
  case spv::Op::OpFConvert: return IR.CreateFPCast(Source, Dest);
  case spv::Op::OpBitcast: return IR.CreateBitCast(Source, Dest);
  default: return nullptr;
  }
}

inline Value *lowerComposite(IRBuilder<> &IR, CallInst &Call,
                             StringRef Encoding, const Fragments &Values) {
  unsigned Opcode, Index;
  if (Encoding.consumeInteger(10, Opcode) || !Encoding.consume_front("_") ||
      Encoding.consumeInteger(10, Index) || Index >= LaneElements)
    return nullptr;
  if (Opcode == uint32_t(spv::Op::OpCompositeExtract) && Call.arg_size() == 1) {
    Value *Packed = Values.lookup(Call.getArgOperand(0));
    if (!Packed)
      return nullptr;
    Value *Element = IR.CreateExtractElement(Packed, Index);
    Call.replaceAllUsesWith(Element);
    return Element;
  }
  if (Opcode != uint32_t(spv::Op::OpCompositeInsert) || Call.arg_size() != 2)
    return nullptr;
  Value *Packed = Values.lookup(Call.getArgOperand(1));
  Value *Element = Call.getArgOperand(0);
  if (!Packed || Element->getType() != Packed->getType()->getScalarType())
    return nullptr;
  return IR.CreateInsertElement(Packed, Element, Index);
}

inline Value *lowerTimesScalar(IRBuilder<> &IR, CallInst &Call,
                               const Fragments &Values) {
  if (Call.arg_size() != 2 || !isSupportedTile(Call.getType()) ||
      Call.getArgOperand(0)->getType() != Call.getType())
    return nullptr;
  Type *Component = cast<TargetExtType>(Call.getType())->getTypeParameter(0);
  Value *Factor = Call.getArgOperand(1);
  Value *Fragment = Values.lookup(Call.getArgOperand(0));
  if (!Fragment || Fragment->getType() != FixedVectorType::get(Component, LaneElements)
      || Factor->getType() != Component)
    return nullptr;
  Value *Splat = IR.CreateVectorSplat(LaneElements, Factor);
  return Component->isFloatingPointTy() ? IR.CreateFMul(Fragment, Splat)
                                       : IR.CreateMul(Fragment, Splat);
}

inline Value *lowerValueOp(IRBuilder<> &IR, CallInst &Call,
                           const Fragments &Values) {
  auto Name = opcodeName(Call.getCalledFunction()->getName());
  if (Name.consume_front(pocl::spirv::MatrixCastPrefix)) {
    StringRef OpcodeText = Name.split('_').first;
    unsigned Opcode;
    if (OpcodeText.getAsInteger(10, Opcode))
      return nullptr;
    if (Opcode == uint32_t(spv::Op::OpMatrixTimesScalar))
      return lowerTimesScalar(IR, Call, Values);
    if (Opcode == uint32_t(spv::Op::OpCompositeExtract) ||
        Opcode == uint32_t(spv::Op::OpCompositeInsert))
      return lowerComposite(IR, Call, Name, Values);
    if (isSupportedTile(Call.getType()))
      return lowerCast(IR, Call, Name, Values);
    return nullptr;
  }
  if (!isSupportedTile(Call.getType()))
    return nullptr;
  Type *Scalar = cast<TargetExtType>(Call.getType())->getTypeParameter(0);
  if (Call.arg_size() == 1 &&
      (Name.starts_with("__spirv_ConstantComposite_") ||
       Name == "__spirv_CompositeConstruct") &&
      Call.getArgOperand(0)->getType() == Scalar)
    return IR.CreateVectorSplat(LaneElements, Call.getArgOperand(0));

  if (Call.arg_size() == 0)
    return nullptr;
  Value *Lhs = Values.lookup(Call.getArgOperand(0));
  if (!Lhs || Lhs->getType() != FixedVectorType::get(Scalar, LaneElements))
    return nullptr;
  if (Name == "__spirv_FNegate" && Call.arg_size() == 1 && Scalar->isFloatingPointTy())
    return IR.CreateFNeg(Lhs);
  if (Name == "__spirv_SNegate" && Call.arg_size() == 1 && Scalar->isIntegerTy())
    return IR.CreateNeg(Lhs);
  if (Call.arg_size() != 2)
    return nullptr;
  Value *Rhs = Values.lookup(Call.getArgOperand(1));
  unsigned Opcode = scalarOpcode(Name);
  if (!Rhs || Rhs->getType() != Lhs->getType() || !Opcode)
    return nullptr;
  return IR.CreateBinOp(static_cast<Instruction::BinaryOps>(Opcode), Lhs, Rhs);
}

inline Operation operation(const CallInst &Call) {
  const auto *Fn = Call.getCalledFunction();
  if (!Fn)
    return Operation::Other;
  StringRef Name = Fn->getName();
  if (Name.contains("__spirv_CooperativeMatrixLoadKHR_"))
    return Operation::Load;
  if (Name.starts_with("_Z33__spirv_CooperativeMatrixStoreKHR"))
    return Operation::Store;
  if (Name.starts_with("_Z34__spirv_CooperativeMatrixMulAddKHR"))
    return Operation::Mad;
  if (Name.starts_with("_Z34__spirv_CooperativeMatrixLengthKHR"))
    return Operation::Length;
  if (Name.consume_front(pocl::spirv::MatrixCastPrefix)) {
    unsigned Opcode;
    if (!Name.split('_').first.getAsInteger(10, Opcode)) {
      if (Opcode == pocl::spirv::MatrixLoadOpcode)
        return Operation::Load;
      if (Opcode == pocl::spirv::MatrixStoreOpcode)
        return Operation::Store;
    }
    return Operation::ValueOp;
  }
  return carriesMatrix(Call)
             ? Operation::ValueOp : Operation::Other;
}

inline bool validMadTypes(CallInst &Call, unsigned Flags) {
  for (unsigned Role = 0; Role < 3; ++Role) {
    Type *Ty = Call.getArgOperand(Role)->getType();
    if (!isSupportedTile(Ty) || cast<TargetExtType>(Ty)->getIntParameter(3) != Role)
      return false;
  }
  if (Call.getArgOperand(2)->getType() != Call.getType())
    return false;
  Type *A = cast<TargetExtType>(Call.getArgOperand(0)->getType())->getTypeParameter(0);
  Type *B = cast<TargetExtType>(Call.getArgOperand(1)->getType())->getTypeParameter(0);
  Type *C = cast<TargetExtType>(Call.getType())->getTypeParameter(0);
  if (A != B)
    return false;
  if (C->isFloatTy())
    return !Flags && (A->isHalfTy() || A->isFloatTy());
  constexpr unsigned SignedOperands = SignedA | SignedB | SignedC | SignedResult;
  unsigned Signedness = Flags & SignedOperands;
  return C->isIntegerTy(32) && A->isIntegerTy(8) &&
         (Signedness == 0 || Signedness == SignedOperands);
}

inline bool lowerCall(Module &M, CallInst &Call, Fragments &Values) {
  IRBuilder<> IR(&Call);
  switch (operation(Call)) {
  case Operation::Length:
    if (Call.arg_size() != 1 || !isSupportedTile(Call.getArgOperand(0)->getType()))
      return false;
    Call.replaceAllUsesWith(ConstantInt::get(Call.getType(), LaneElements));
    return true;
  case Operation::ValueOp:
    if (Value *Packed = lowerValueOp(IR, Call, Values)) {
      Values[&Call] = Packed;
      return true;
    }
    return false;
  case Operation::Load:
    if (Call.arg_size() != 3 || !isSupportedTile(Call.getType()))
      return false;
    if (Value *Packed = lowerLoad(IR, M, Call)) {
      Values[&Call] = Packed;
      return true;
    }
    return false;
  case Operation::Store: {
    if (Call.arg_size() != 4)
      return false;
    Value *Packed = Values.lookup(Call.getArgOperand(1));
    if (!Packed)
      return false;
    return lowerStore(IR, M, Call, Packed);
  }
  case Operation::Mad: {
    if ((Call.arg_size() != 3 && Call.arg_size() != 4) ||
        !isSupportedTile(Call.getType()))
      return false;
    unsigned Flags = 0;
    if (Call.arg_size() == 4) {
      auto *Mask = dyn_cast<ConstantInt>(Call.getArgOperand(3));
      if (!Mask || Mask->getValue().getActiveBits() > 5)
        return false;
      Flags = Mask->getZExtValue();
    }
    if (!validMadTypes(Call, Flags))
      return false;
    MadOperands Args{Values.lookup(Call.getArgOperand(0)),
                     Values.lookup(Call.getArgOperand(1)),
                     Values.lookup(Call.getArgOperand(2)), Flags};
    if (!Args.A || !Args.B || !Args.Accumulator)
      return false;
    Values[&Call] = lowerMad(IR, M, Args);
    return true;
  }
  default:
    return false;
  }
}

} // namespace pocl::coopmat

#include "pocl_llvm_cooperative_storage.hh"

#include "pocl_llvm_cooperative_pass.hh"
#endif
