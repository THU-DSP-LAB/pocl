#ifndef POCL_LLVM_COOPERATIVE_PASS_HH
#define POCL_LLVM_COOPERATIVE_PASS_HH

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>

namespace pocl::coopmat {

inline bool isLoweredInstruction(Instruction &Inst) {
  if (auto *Call = dyn_cast<CallInst>(&Inst))
    return operation(*Call) != Operation::Other;
  return usesMatrixStorage(Inst) ||
         (isSupportedTile(Inst.getType()) && isa<PHINode, SelectInst>(Inst));
}

inline bool lowerInstruction(Module &M, Instruction &Inst, Fragments &Values) {
  if (auto *Call = dyn_cast<CallInst>(&Inst)) {
    auto *Callee = Call->getCalledFunction();
    StringRef Prefix = pocl::spirv::MatrixCastPrefix;
    if (Callee && Callee->getName().starts_with(Prefix)) {
      StringRef Encoding = Callee->getName().drop_front(Prefix.size());
      unsigned Opcode;
      if (!Encoding.split('_').first.getAsInteger(10, Opcode) &&
          Opcode == uint32_t(spv::Op::OpAccessChain))
        return lowerMatrixAccess(*Call, Values);
    }
    return lowerCall(M, *Call, Values);
  }
  if (auto *Phi = dyn_cast<PHINode>(&Inst)) {
    auto *Fragment = PHINode::Create(storageType(Phi->getType()),
                                    Phi->getNumIncomingValues(), "", Phi);
    Values[Phi] = Fragment;
    return true;
  }
  if (auto *Select = dyn_cast<SelectInst>(&Inst)) {
    Value *Yes = Values.lookup(Select->getTrueValue());
    Value *No = Values.lookup(Select->getFalseValue());
    if (!Yes || !No)
      return false;
    IRBuilder<> IR(Select);
    Values[Select] = IR.CreateSelect(Select->getCondition(), Yes, No);
    return true;
  }
  Value *Mapped = lowerStorage(Inst, Values);
  if (!Mapped)
    return false;
  Values[&Inst] = Mapped;
  return true;
}

inline void collectBlock(BasicBlock &Block,
                         SmallVectorImpl<Instruction *> &Operations) {
  for (Instruction &Inst : Block)
    if (isLoweredInstruction(Inst))
      Operations.push_back(&Inst);
}

inline bool connectPhi(PHINode &Phi, const Fragments &Values) {
  auto *Fragment = cast<PHINode>(Values.lookup(&Phi));
  for (unsigned I = 0; I < Phi.getNumIncomingValues(); ++I) {
    Value *Incoming = Values.lookup(Phi.getIncomingValue(I));
    if (!Incoming || Incoming->getType() != Fragment->getType())
      return false;
    Fragment->addIncoming(Incoming, Phi.getIncomingBlock(I));
  }
  return true;
}

inline bool eraseReplaced(ArrayRef<Instruction *> Operations,
                          const Fragments &Values) {
  SmallPtrSet<Instruction *, 32> Replaced(Operations.begin(), Operations.end());
  SmallPtrSet<Function *, 16> Declarations;
  for (Instruction *Inst : Operations) {
    if (isa<AllocaInst>(Inst))
      Inst->replaceAllUsesWith(Values.lookup(Inst));
    for (User *U : Inst->users()) {
      auto *Consumer = dyn_cast<Instruction>(U);
      if (!Consumer || !Replaced.contains(Consumer))
        return false;
    }
    if (auto *Call = dyn_cast<CallInst>(Inst))
      if (auto *Fn = Call->getCalledFunction(); Fn && Fn->isDeclaration())
        Declarations.insert(Fn);
  }
  for (Instruction *Inst : Operations)
    Inst->dropAllReferences();
  for (Instruction *Inst : Operations)
    Inst->eraseFromParent();
  for (Function *Fn : Declarations)
    if (Fn->use_empty())
      Fn->eraseFromParent();
  return true;
}

inline bool requireFullSubgroups(Module &M,
                                 ArrayRef<Instruction *> Operations) {
  SmallPtrSet<Function *, 16> Seen;
  SmallVector<Function *, 16> Pending;
  for (Instruction *Inst : Operations)
    if (Seen.insert(Inst->getFunction()).second)
      Pending.push_back(Inst->getFunction());
  while (!Pending.empty()) {
    Function *Fn = Pending.pop_back_val();
    if (Fn->getCallingConv() == CallingConv::SPIR_KERNEL) {
      auto *Required = ConstantAsMetadata::get(
          ConstantInt::get(Type::getInt32Ty(M.getContext()), SubgroupSize));
      if (auto *Prior = Fn->getMetadata("intel_reqd_sub_group_size"))
        if (Prior->getNumOperands() != 1 ||
            Prior->getOperand(0).get() != Required)
          return false;
      Fn->setMetadata("intel_reqd_sub_group_size",
                      MDNode::get(M.getContext(), Required));
      continue;
    }
    for (User *U : Fn->users())
      if (auto *Call = dyn_cast<CallBase>(U))
        if (Seen.insert(Call->getFunction()).second)
          Pending.push_back(Call->getFunction());
  }
  return true;
}

inline bool lowerCore(Module &M, bool &Changed) {
  SmallVector<Instruction *, 16> Operations;
  for (Function &Fn : M) {
    if (Fn.isDeclaration())
      continue;
    ReversePostOrderTraversal<Function *> Order(&Fn);
    SmallPtrSet<BasicBlock *, 16> Seen;
    for (BasicBlock *Block : Order) {
      Seen.insert(Block);
      collectBlock(*Block, Operations);
    }
    for (BasicBlock &Block : Fn)
      if (!Seen.contains(&Block))
        collectBlock(Block, Operations);
  }
  if (!requireFullSubgroups(M, Operations))
    return false;
  Fragments Values;
  for (Instruction *Inst : Operations)
    if (!lowerInstruction(M, *Inst, Values))
      return false;
  for (Instruction *Inst : Operations)
    if (auto *Phi = dyn_cast<PHINode>(Inst); Phi && !connectPhi(*Phi, Values))
      return false;
  Changed = !Operations.empty();
  return eraseReplaced(Operations, Values);
}
} // namespace pocl::coopmat
#endif
