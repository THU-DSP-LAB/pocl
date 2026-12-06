#ifndef POCL_PTX_TYPED_ATOMIC_CONTRACT_H
#define POCL_PTX_TYPED_ATOMIC_CONTRACT_H

#include <optional>
#include <string_view>

namespace llvm {
class AtomicRMWInst;
class Function;
}

namespace pocl::cuda {

inline constexpr unsigned TypedGlobalSpace = 1;
inline constexpr unsigned TypedSharedSpace = 3;

struct TypedAtomicOperation {
  unsigned address_space;
  unsigned bits;
  unsigned fence_code;
  std::string_view scope;
};

std::optional<TypedAtomicOperation> analyzeTypedExchange(const llvm::AtomicRMWInst &instruction);
bool containsMixedTypedExchange(const llvm::Function &kernel);

} // namespace pocl::cuda

#endif
