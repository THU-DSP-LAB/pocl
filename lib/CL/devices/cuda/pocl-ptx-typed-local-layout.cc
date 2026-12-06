#include "pocl-ptx-typed-local-layout.h"
#include "pocl-ptx-gen-internal.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Module.h>

namespace pocl::cuda::typed {

Scalar SharedLayout::static_object(const llvm::GlobalVariable& variable)
{
    require(!dynamic_ && variable.hasLocalLinkage() && variable.hasInitializer() &&
            llvm::isa<llvm::UndefValue>(variable.getInitializer()));
    const auto& layout = variable.getParent()->getDataLayout();
    const auto alignment = layout.getValueOrABITypeAlignment(variable.getAlign(), variable.getValueType());
    const auto offset = llvm::alignTo(static_cast<uint64_t>(bytes_), alignment);
    const auto size = layout.getTypeAllocSize(variable.getValueType());
    require(!size.isScalable() && offset <= UINT32_MAX && size.getFixedValue() <= UINT32_MAX - offset);
    bytes_ = offset + size.getFixedValue();
    return constant(variable.getType(), offset);
}

Scalar SharedLayout::address(const llvm::GlobalVariable& variable)
{
    if (locations_.contains(&variable)) return locations_.lookup(&variable);
    require(variable.getAddressSpace() == TypedSharedSpace);
    if (variable.getMetadata(DynamicSharedRegionMarker)) {
        // The CUDA ABI passes offsets from the external shared segment. With
        // no named static region preceding it, that segment begins at offset zero.
        require(bytes_ == 0 && variable.isDeclaration());
        dynamic_ = true;
        return constant(variable.getType(), 0);
    }
    const auto placement = static_object(variable);
    locations_.insert({&variable, placement});
    return placement;
}

} // namespace pocl::cuda::typed
