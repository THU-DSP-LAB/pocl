/* Preserve GPU convergence by expanding short, statically bounded Pipe
   application loops before instruction selection. */
#include "LLVMUtils.h"

#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Metadata.h>

namespace pocl {
namespace {

using namespace llvm;

constexpr unsigned MaxExpandedTripCount = 16;

bool callsPipeReservation(const Loop &LoopToCheck) {
  for (const auto *Block : LoopToCheck.blocks()) {
    for (const auto &Inst : *Block) {
      const auto *Call = dyn_cast<CallBase>(&Inst);
      const auto *Target = Call ? Call->getCalledFunction() : nullptr;
      if (Target && (Target->getName() == "pocl_cuda_pipe_claim" ||
                     Target->getName() == "__reserve_write_pipe" ||
                     Target->getName() == "__reserve_read_pipe"))
        return true;
    }
  }
  return false;
}

void requestFullUnroll(Loop &Candidate) {
  LLVMContext &Context = Candidate.getHeader()->getContext();
  SmallVector<Metadata *, 4> Entries{nullptr};
  if (const auto *LoopId = Candidate.getLoopID()) {
    for (unsigned I = 1; I < LoopId->getNumOperands(); ++I) {
      auto *Entry = LoopId->getOperand(I).get();
      const auto *Node = dyn_cast_or_null<MDNode>(Entry);
      const auto *Name = Node && Node->getNumOperands()
                             ? dyn_cast_or_null<MDString>(Node->getOperand(0))
                             : nullptr;
      if (Name && Name->getString().starts_with("llvm.loop.unroll."))
        return;
      Entries.push_back(Entry);
    }
  }
  Entries.push_back(MDNode::get(Context, MDString::get(Context, "llvm.loop.unroll.full")));
  auto *LoopId = MDNode::getDistinct(Context, Entries);
  LoopId->replaceOperandWith(0, LoopId);
  Candidate.setLoopID(LoopId);
}

class PipeBoundedLoops : public PassInfoMixin<PipeBoundedLoops> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &Analyses) {
    if (F.isDeclaration() || F.getCallingConv() != CallingConv::SPIR_KERNEL)
      return PreservedAnalyses::all();
    auto &Loops = Analyses.getResult<LoopAnalysis>(F);
    auto &Evolution = Analyses.getResult<ScalarEvolutionAnalysis>(F);
    for (auto *L : Loops.getLoopsInPreorder()) {
      const unsigned MaxTripCount = Evolution.getSmallConstantMaxTripCount(L);
      if (MaxTripCount && MaxTripCount <= MaxExpandedTripCount &&
          callsPipeReservation(*L))
        requestFullUnroll(*L);
    }
    return PreservedAnalyses::all();
  }
};

} // namespace
void registerPipeBoundedLoops(llvm::PassBuilder &Builder) {
  Builder.registerPipelineParsingCallback(
      [](llvm::StringRef Name, llvm::FunctionPassManager &Passes,
         llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) {
        if (Name != "pipe-bounded-loops")
          return false;
        Passes.addPass(PipeBoundedLoops());
        return true;
      });
}
} // namespace pocl
