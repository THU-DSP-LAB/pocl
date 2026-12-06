#ifndef POCL_PTX_TYPED_LOCAL_LAYOUT_H
#define POCL_PTX_TYPED_LOCAL_LAYOUT_H

#include "pocl-ptx-typed-scalar.h"
#include <llvm/ADT/DenseMap.h>

namespace llvm {
class GlobalVariable;
}

namespace pocl::cuda::typed {

class SharedLayout {
    llvm::DenseMap<const llvm::GlobalVariable*, Scalar> locations_;
    unsigned bytes_ = 0;
    bool dynamic_ = false;
    Scalar static_object(const llvm::GlobalVariable& variable);

public:
    Scalar address(const llvm::GlobalVariable& variable);
    unsigned static_bytes() const { return bytes_; }
};

} // namespace pocl::cuda::typed
#endif
