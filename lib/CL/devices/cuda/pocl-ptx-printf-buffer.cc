#include "pocl-cuda-printf-buffer.h"
#include "pocl_debug.h"

#include <limits>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

bool pocl_cuda_define_printf_buffer(llvm::Module *Module, std::size_t Capacity) {
  constexpr unsigned GlobalAddressSpace = 1;
  using Header = pocl_cuda_printf_header;
  auto *Allocator = Module->getFunction("pocl_printf_alloc_stub");
  if (!Allocator)
    return true;

  llvm::LLVMContext &Context = Module->getContext();
  llvm::IRBuilder<> Builder(Context);
  auto *GlobalPointer = Builder.getPtrTy(GlobalAddressSpace);
  auto *AllocatorType = llvm::FunctionType::get(GlobalPointer, {Builder.getInt32Ty()}, false);
  if (Allocator->getFunctionType() != AllocatorType || !Allocator->isDeclaration() ||
      Module->getNamedValue(POCL_CUDA_PRINTF_BUFFER) ||
      Capacity > std::numeric_limits<uint32_t>::max() - sizeof(Header)) {
    POCL_MSG_ERR("[CUDA] unsupported buffered printf ABI\n");
    return false;
  }

  auto *Bytes = llvm::ArrayType::get(Builder.getInt8Ty(), Capacity + sizeof(Header));
  auto *Buffer = new llvm::GlobalVariable(*Module, Bytes, false,
      llvm::GlobalValue::ExternalLinkage, llvm::ConstantAggregateZero::get(Bytes),
      POCL_CUDA_PRINTF_BUFFER, nullptr, llvm::GlobalVariable::NotThreadLocal,
      GlobalAddressSpace);
  Buffer->setAlignment(llvm::Align(alignof(Header)));
  Allocator->setLinkage(llvm::GlobalValue::InternalLinkage);
  Allocator->addFnAttr(llvm::Attribute::AlwaysInline);
  auto *Entry = llvm::BasicBlock::Create(Context, "entry", Allocator);
  auto *Claim = llvm::BasicBlock::Create(Context, "claim", Allocator);
  auto *Overflow = llvm::BasicBlock::Create(Context, "overflow", Allocator);
  auto *Good = llvm::BasicBlock::Create(Context, "ok", Allocator);
  auto *Full = llvm::BasicBlock::Create(Context, "full", Allocator);

  Builder.SetInsertPoint(Entry);
  auto *Size = Builder.CreateZExt(Allocator->getArg(0), Builder.getInt64Ty());
  auto *Limit = Builder.getInt64(Capacity);
  auto *Cursor = Builder.CreateAlignedLoad(Builder.getInt64Ty(), Buffer, llvm::Align(sizeof(uint64_t)));
  Cursor->setAtomic(llvm::AtomicOrdering::Monotonic);
  Builder.CreateCondBr(Builder.CreateAnd(Builder.CreateICmpULE(Cursor, Limit),
      Builder.CreateICmpULE(Size, Limit)), Claim, Full);

  // At most the lanes already past the bound check can reserve beyond the
  // capacity. Their 32-bit frame sizes cannot wrap the 64-bit cursor.
  Builder.SetInsertPoint(Claim);
  auto *Start = Builder.CreateAtomicRMW(llvm::AtomicRMWInst::Add, Buffer, Size,
      llvm::Align(sizeof(uint64_t)), llvm::AtomicOrdering::Monotonic);
  Builder.CreateCondBr(Builder.CreateICmpULE(Start, Builder.CreateSub(Limit, Size)), Good, Overflow);

  Builder.SetInsertPoint(Overflow);
  auto *Cutoff = Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Buffer,
                                          Builder.getInt64(offsetof(Header, cutoff)));
  auto *Clamped = Builder.CreateSelect(Builder.CreateICmpULT(Start, Limit), Start, Limit);
  Builder.CreateAtomicRMW(llvm::AtomicRMWInst::UMin, Cutoff,
      Builder.CreateTrunc(Clamped, Builder.getInt32Ty()), llvm::Align(sizeof(uint32_t)),
      llvm::AtomicOrdering::Monotonic);
  Builder.CreateBr(Full);

  Builder.SetInsertPoint(Good);
  auto *Offset = Builder.CreateAdd(Start, Builder.getInt64(sizeof(Header)));
  Builder.CreateRet(Builder.CreateInBoundsGEP(Builder.getInt8Ty(), Buffer, Offset));
  Builder.SetInsertPoint(Full);
  Builder.CreateRet(llvm::ConstantPointerNull::get(GlobalPointer));
  return true;
}
