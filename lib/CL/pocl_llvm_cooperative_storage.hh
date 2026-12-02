#ifndef POCL_LLVM_COOPERATIVE_STORAGE_HH
#define POCL_LLVM_COOPERATIVE_STORAGE_HH

#include <llvm/ADT/TypeSwitch.h>

namespace pocl::coopmat {

inline Type *storageType(Type *Original) {
  if (isSupportedTile(Original)) {
    auto *Scalar = cast<TargetExtType>(Original)->getTypeParameter(0);
    return FixedVectorType::get(Scalar, LaneElements);
  }
  auto *Array = dyn_cast<ArrayType>(Original);
  if (!Array)
    return Original;
  Type *Element = storageType(Array->getElementType());
  return Element == Array->getElementType()
             ? Original
             : ArrayType::get(Element, Array->getNumElements());
}

inline bool lowerMatrixAccess(CallInst &Call, const Fragments &Values) {
  if (Call.arg_size() != 3)
    return false;
  auto *Base = dyn_cast_or_null<AllocaInst>(Values.lookup(Call.getArgOperand(0)));
  if (!Base || !Call.getType()->isPointerTy())
    return false;
  auto *Array = dyn_cast<ArrayType>(Base->getAllocatedType());
  if (!Array || !Array->getElementType()->isVectorTy())
    return false;
  IRBuilder<> IR(&Call);
  Value *Address = IR.CreateGEP(
      Array, Base, {IR.getInt32(0), Call.getArgOperand(1), Call.getArgOperand(2)});
  if (Address->getType() != Call.getType())
    return false;
  Call.replaceAllUsesWith(Address);
  return true;
}

inline bool usesMatrixStorage(Instruction &Inst) {
  return TypeSwitch<Instruction *, bool>(&Inst)
      .Case<AllocaInst>([](AllocaInst *I) {
        return storageType(I->getAllocatedType()) != I->getAllocatedType();
      })
      .Case<GetElementPtrInst>([](GetElementPtrInst *I) {
        return storageType(I->getSourceElementType()) != I->getSourceElementType();
      })
      .Case<LoadInst, StoreInst>([](auto *I) {
        if constexpr (std::is_same_v<decltype(I), LoadInst *>)
          return storageType(I->getType()) != I->getType();
        else {
          Type *T = I->getValueOperand()->getType();
          return storageType(T) != T;
        }
      })
      .Case<ExtractValueInst>([](ExtractValueInst *I) {
        Type *T = I->getAggregateOperand()->getType();
        return storageType(T) != T;
      })
      .Default(false);
}

inline Value *lowerStorage(Instruction &Inst, const Fragments &Values) {
  IRBuilder<> IR(&Inst);
  return TypeSwitch<Instruction *, Value *>(&Inst)
      .Case<AllocaInst>([&](AllocaInst *I) {
        auto *New = IR.CreateAlloca(storageType(I->getAllocatedType()),
                                    I->getAddressSpace(), I->getArraySize());
        New->setAlignment(I->getAlign());
        return New;
      })
      .Case<GetElementPtrInst>([&](GetElementPtrInst *I) -> Value * {
        Value *Base = Values.lookup(I->getPointerOperand());
        if (!Base)
          return nullptr;
        SmallVector<Value *, 4> Indices(I->indices());
        Type *Source = storageType(I->getSourceElementType());
        return IR.CreateGEP(Source, Base, Indices);
      })
      .Case<LoadInst>([&](LoadInst *I) -> Value * {
        Value *Base = Values.lookup(I->getPointerOperand());
        if (!Base && isa<Argument>(I->getPointerOperand()))
          Base = I->getPointerOperand();
        if (!Base || I->isAtomic())
          return nullptr;
        return IR.CreateAlignedLoad(storageType(I->getType()), Base,
                                    I->getAlign(), I->isVolatile());
      })
      .Case<StoreInst>([&](StoreInst *I) -> Value * {
        Value *Base = Values.lookup(I->getPointerOperand());
        Value *Payload = Values.lookup(I->getValueOperand());
        if (!Base && isa<Argument>(I->getPointerOperand()))
          Base = I->getPointerOperand();
        if (!Base || !Payload || I->isAtomic())
          return nullptr;
        return IR.CreateAlignedStore(Payload, Base, I->getAlign(),
                                     I->isVolatile());
      })
      .Case<ExtractValueInst>([&](ExtractValueInst *I) -> Value * {
        Value *Aggregate = Values.lookup(I->getAggregateOperand());
        return Aggregate ? IR.CreateExtractValue(Aggregate, I->getIndices())
                         : nullptr;
      })
      .Default(static_cast<Value *>(nullptr));
}
} // namespace pocl::coopmat
#endif
