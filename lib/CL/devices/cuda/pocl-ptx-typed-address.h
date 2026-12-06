#ifndef POCL_PTX_TYPED_ADDRESS_H
#define POCL_PTX_TYPED_ADDRESS_H

namespace llvm {
class CastInst;
class ConstantExpr;
}

namespace pocl::cuda::typed {

bool supportedScalarCast(const llvm::CastInst& cast, unsigned source, unsigned destination);
bool preservingGlobalConstant(const llvm::ConstantExpr& cast);

} // namespace pocl::cuda::typed
#endif
