#ifndef POCL_PTX_SCOPED_RMW_H
#define POCL_PTX_SCOPED_RMW_H

#include <array>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/Instructions.h>

namespace pocl::cuda {

struct ScopedRmw {
  using BinOp = llvm::AtomicRMWInst::BinOp;

  llvm::StringLiteral Marker;
  BinOp Operation;
  llvm::StringLiteral PtxOpcodeAndType;
  llvm::StringLiteral Shared64CasUpdate = "";
};

inline constexpr std::array ScopedRmwOperations = {
    ScopedRmw{"exchange", ScopedRmw::BinOp::Xchg, ".exch.b", "mov.b64"},
    ScopedRmw{"add", ScopedRmw::BinOp::Add, ".add.u", "add.u64"},
    ScopedRmw{"sub", ScopedRmw::BinOp::Sub, ".add.u", "add.u64"},
    ScopedRmw{"and", ScopedRmw::BinOp::And, ".and.b", "and.b64"},
    ScopedRmw{"or", ScopedRmw::BinOp::Or, ".or.b", "or.b64"},
    ScopedRmw{"xor", ScopedRmw::BinOp::Xor, ".xor.b", "xor.b64"},
    ScopedRmw{"smin", ScopedRmw::BinOp::Min, ".min.s", "min.s64"},
    ScopedRmw{"umin", ScopedRmw::BinOp::UMin, ".min.u", "min.u64"},
    ScopedRmw{"smax", ScopedRmw::BinOp::Max, ".max.s", "max.s64"},
    ScopedRmw{"umax", ScopedRmw::BinOp::UMax, ".max.u", "max.u64"},
};

inline const ScopedRmw *findScopedRmw(ScopedRmw::BinOp Operation) {
  for (const auto &Entry : ScopedRmwOperations)
    if (Entry.Operation == Operation)
      return &Entry;
  return nullptr;
}

} // namespace pocl::cuda

#endif
