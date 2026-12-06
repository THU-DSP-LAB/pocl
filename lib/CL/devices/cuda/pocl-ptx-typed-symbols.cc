#include "pocl-ptx-typed-symbols.h"
#include "pocl-ptx-typed-scalar.h"

#include <llvm/ADT/SmallString.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Mangler.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Constants.h>

namespace pocl::cuda::typed {
namespace {

bool used_in_kernel(const llvm::Value& value, const ControlFlow& flow)
{
    for (const auto* user : value.users()) {
        if (const auto* instruction = llvm::dyn_cast<llvm::Instruction>(user);
            instruction && flow.live.contains(instruction))
            return true;
        if (llvm::isa<llvm::ConstantExpr>(user) && used_in_kernel(*user, flow))
            return true;
    }
    return false;
}

TypedSymbol describe(const llvm::GlobalVariable& global, uint32_t slot)
{
    require(global.hasName() && global.hasInitializer() && !global.isThreadLocal());
    const auto& layout = global.getParent()->getDataLayout();
    const auto size = layout.getTypeAllocSize(global.getValueType());
    require(!size.isScalable() && size.getFixedValue() != 0);
    llvm::SmallString<64> name;
    llvm::Mangler::getNameWithPrefix(name, global.getName(), layout);
    return {name.str().str(), std::size_t(size.getFixedValue()),
            layout.getValueOrABITypeAlignment(global.getAlign(), global.getValueType()).value(), slot};
}

} // namespace

std::vector<PlannedSymbol> module_symbols(const llvm::Function& kernel,
                                          const ControlFlow& flow, uint32_t profile)
{
    require(kernel.arg_size() < UINT32_MAX);
    auto slot = static_cast<uint32_t>(kernel.arg_size());
    std::vector<PlannedSymbol> result;
    for (const auto& global : kernel.getParent()->globals()) {
        if (global.getAddressSpace() != TypedGlobalSpace || !used_in_kernel(global, flow)) continue;
        require(profile == POCL_TYPED_KERNEL_V2 && slot != UINT32_MAX);
        result.push_back({&global, describe(global, slot++)});
    }
    return result;
}

} // namespace pocl::cuda::typed
