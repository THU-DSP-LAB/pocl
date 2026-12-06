#ifndef POCL_PTX_TYPED_SYMBOLS_H
#define POCL_PTX_TYPED_SYMBOLS_H

#include "pocl-ptx-typed-cfg.h"
#include "pocl-ptx-typed-kernel-data.h"

namespace llvm {
class Function;
class GlobalVariable;
}

namespace pocl::cuda::typed {

struct PlannedSymbol {
    const llvm::GlobalVariable* variable;
    TypedSymbol object;
};

std::vector<PlannedSymbol> module_symbols(const llvm::Function& kernel,
                                          const ControlFlow& flow, uint32_t profile);

} // namespace pocl::cuda::typed
#endif
