#include "pocl-ptx-typed-address.h"
#include "pocl-ptx-typed-atomic-contract.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

namespace pocl::cuda::typed {
namespace {

bool global_representation(const llvm::Value& pointer)
{
    if (!pointer.getType()->isPointerTy()) return false;
    if (pointer.getType()->getPointerAddressSpace() == TypedGlobalSpace) return true;
    if (const auto* gep = llvm::dyn_cast<llvm::GEPOperator>(&pointer))
        return global_representation(*gep->getPointerOperand());
    if (const auto* op = llvm::dyn_cast<llvm::Operator>(&pointer);
        op && (op->getOpcode() == llvm::Instruction::AddrSpaceCast ||
               op->getOpcode() == llvm::Instruction::BitCast))
        return global_representation(*op->getOperand(0));
    return false;
}

bool preserving_address_space(const llvm::Value& source, const llvm::Type& destination)
{
    if (!source.getType()->isPointerTy() || !destination.isPointerTy()) return false;
    const unsigned from = source.getType()->getPointerAddressSpace();
    const unsigned to = destination.getPointerAddressSpace();
    if (from == TypedGlobalSpace && to == 0) return true;
    return from == 0 && to == TypedGlobalSpace && global_representation(source);
}

bool supported_extension(unsigned source, unsigned destination)
{
    if (source == 1) return destination == 32 || destination == 64;
    return source == 32 && destination == 64;
}

bool integer_pointer_conversion(const llvm::CastInst& cast, unsigned source, unsigned destination)
{
    const auto& layout = cast.getModule()->getDataLayout();
    if (cast.getOpcode() == llvm::Instruction::PtrToInt) {
        return !layout.isNonIntegralPointerType(cast.getSrcTy()) && source >= destination && destination >= 32;
    }
    return !layout.isNonIntegralPointerType(cast.getDestTy()) && source == destination;
}

} // namespace

bool supportedScalarCast(const llvm::CastInst& cast, unsigned source, unsigned destination)
{
    using llvm::Instruction;
    switch (cast.getOpcode()) {
    case Instruction::BitCast: return source == destination;
    case Instruction::PtrToInt:
    case Instruction::IntToPtr:
        return integer_pointer_conversion(cast, source, destination);
    case Instruction::AddrSpaceCast:
        return preserving_address_space(*cast.getOperand(0), *cast.getDestTy());
    case Instruction::Trunc: return source == 64 && destination == 32;
    case Instruction::ZExt: return supported_extension(source, destination);
    default: return false;
    }
}

bool preservingGlobalConstant(const llvm::ConstantExpr& cast)
{
    return cast.getOpcode() == llvm::Instruction::AddrSpaceCast &&
           preserving_address_space(*cast.getOperand(0), *cast.getType());
}

} // namespace pocl::cuda::typed
