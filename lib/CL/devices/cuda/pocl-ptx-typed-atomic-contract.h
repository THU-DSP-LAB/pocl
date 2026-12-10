#ifndef POCL_PTX_TYPED_ATOMIC_CONTRACT_H
#define POCL_PTX_TYPED_ATOMIC_CONTRACT_H

#include <optional>
#include <string_view>

namespace llvm {
class Function;
class Instruction;
}

namespace pocl::cuda {

inline constexpr unsigned TypedGlobalSpace = 1;
inline constexpr unsigned TypedSharedSpace = 3;

enum class TypedFence { None, AcqRel, Sequential };
enum class FencePredicate { Always, CasSuccess, CasFailure };

struct TypedAtomicOperation {
    unsigned address_space;
    unsigned bits;
    unsigned fence_scope;
    std::string_view scope;
    TypedFence before;
    TypedFence after;
    FencePredicate after_predicate;
};

std::optional<TypedAtomicOperation> analyzeTypedAtomic(const llvm::Instruction& instruction);
bool needsTypedMemoryOrder(const llvm::Function& kernel);

} // namespace pocl::cuda

#endif
