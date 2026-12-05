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
};

inline constexpr std::array ScopedRmwOperations = {
    ScopedRmw{"exchange", ScopedRmw::BinOp::Xchg, ".exch.b"},
    ScopedRmw{"add", ScopedRmw::BinOp::Add, ".add.u"},
    ScopedRmw{"sub", ScopedRmw::BinOp::Sub, ".add.u"},
    ScopedRmw{"and", ScopedRmw::BinOp::And, ".and.b"},
    ScopedRmw{"or", ScopedRmw::BinOp::Or, ".or.b"},
    ScopedRmw{"xor", ScopedRmw::BinOp::Xor, ".xor.b"},
    ScopedRmw{"smin", ScopedRmw::BinOp::Min, ".min.s"},
    ScopedRmw{"umin", ScopedRmw::BinOp::UMin, ".min.u"},
    ScopedRmw{"smax", ScopedRmw::BinOp::Max, ".max.s"},
    ScopedRmw{"umax", ScopedRmw::BinOp::UMax, ".max.u"},
};

inline const ScopedRmw *findScopedRmw(ScopedRmw::BinOp Operation) {
  for (const auto &Entry : ScopedRmwOperations)
    if (Entry.Operation == Operation)
      return &Entry;
  return nullptr;
}

} // namespace pocl::cuda

#endif
