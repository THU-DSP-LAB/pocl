#ifndef POCL_PTX_TYPED_SCALAR_H
#define POCL_PTX_TYPED_SCALAR_H

#include "pocl-ptx-typed-atomic-contract.h"

#include <llvm/ADT/APInt.h>
#include <llvm/IR/DerivedTypes.h>

#include <cstdint>
#include <string>

namespace pocl::cuda::typed {

using llvm::Type;
using llvm::PointerType;
using llvm::dyn_cast;

struct UnsupportedShape {};

inline void require(bool condition)
{
    if (!condition) throw UnsupportedShape{};
}

inline unsigned width(Type* type)
{
    if (auto* ptr = dyn_cast<PointerType>(type)) {
        const auto space = ptr->getAddressSpace();
        require(space == 0 || space == TypedGlobalSpace || space == TypedSharedSpace);
        return space == TypedSharedSpace ? 32 : 64;
    }
    if (type->isFloatTy()) return 32;
    if (type->isDoubleTy()) return 64;
    require(type->isIntegerTy());
    const auto bits = type->getIntegerBitWidth();
    require(bits == 1 || bits == 32 || bits == 64);
    return bits;
}

struct Scalar {
    unsigned bits;
    unsigned reg = 0;
    uint64_t literal = 0;
    bool immediate = false;
};

inline Scalar constant(Type* type, uint64_t value)
{
    const auto bits = width(type);
    const auto payload = bits == 64 ? value : llvm::APInt(bits, value).getZExtValue();
    return {bits, 0, payload, true};
}

inline std::string vreg(unsigned number)
{
    return "R" + std::to_string(number);
}

constexpr unsigned register_words(unsigned bits)
{
    return bits == 64 ? 2 : 1;
}

inline std::string word(Scalar scalar, unsigned index = 0)
{
    if (scalar.immediate) return std::to_string(uint32_t(scalar.literal >> (index * 32)));
    if (scalar.bits < 64 && index == 1) return "RZ";
    return vreg(scalar.reg + index);
}


} // namespace pocl::cuda::typed

#endif
