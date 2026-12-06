#include "pocl-ptx-typed-fence-ir.h"

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Module.h>

namespace pocl::cuda {
namespace {
using namespace llvm;

constexpr StringLiteral FenceBuiltin = "_Z26_cl_atomic_work_item_fencej12memory_order12memory_scope";
constexpr StringLiteral FenceContract = "pocl.gpidl.opencl_work_item_fence";
constexpr unsigned LocalMemory = 1;
constexpr unsigned GlobalMemory = 2;

const Function* fence_builtin(const Module& module)
{
    const auto* builtin = module.getFunction(FenceBuiltin);
    if (builtin && builtin->hasFnAttribute(FenceContract)) return builtin;
    return nullptr;
}

std::optional<AtomicOrdering> source_order(unsigned order)
{
    switch (order) {
    case 0: return AtomicOrdering::Monotonic;
    case 2: return AtomicOrdering::Acquire;
    case 3: return AtomicOrdering::Release;
    case 4: return AtomicOrdering::AcquireRelease;
    case 5: return AtomicOrdering::SequentiallyConsistent;
    default: return std::nullopt;
    }
}

struct FenceSource {
    AtomicScope scope;
    AtomicOrdering order;
};

std::optional<FenceSource> describe_fence(const CallInst& call, const Function& builtin)
{
    if (call.getCalledFunction() != &builtin || call.arg_size() != 3 || !call.getType()->isVoidTy())
        return std::nullopt;
    const auto* flags = dyn_cast<ConstantInt>(call.getArgOperand(0));
    const auto* order = dyn_cast<ConstantInt>(call.getArgOperand(1));
    const auto* scope = dyn_cast<ConstantInt>(call.getArgOperand(2));
    if (!flags || !order || !scope) return std::nullopt;
    const auto mask = flags->getZExtValue();
    if (mask == 0 || (mask & ~(LocalMemory | GlobalMemory)) != 0) return std::nullopt;
    const auto ordering = source_order(order->getZExtValue());
    if (!ordering) return std::nullopt;
    for (const auto domain : AtomicScopes)
        if (static_cast<unsigned>(domain) == scope->getZExtValue())
            return FenceSource{domain, *ordering};
    return std::nullopt;
}

Intrinsic::ID original_scope(AtomicScope scope)
{
    switch (scope) {
    case AtomicScope::WorkGroup: return Intrinsic::nvvm_membar_cta;
    case AtomicScope::Device: return Intrinsic::nvvm_membar_gl;
    case AtomicScope::System: return Intrinsic::nvvm_membar_sys;
    }
    llvm_unreachable("unknown OpenCL fence scope");
}

std::vector<FenceInst*> scoped_fences(Module& module)
{
    std::vector<FenceInst*> fences;
    for (auto& function : module)
        for (auto& instruction : instructions(function))
            if (auto* fence = dyn_cast<FenceInst>(&instruction); fence && analyzeTypedWorkItemFence(*fence))
                fences.push_back(fence);
    return fences;
}

} // namespace

bool hasTypedWorkItemFences(const llvm::Module& module)
{
    const auto* builtin = fence_builtin(module);
    return builtin && !builtin->use_empty();
}

std::optional<TypedFenceOperation> analyzeTypedWorkItemFence(const llvm::FenceInst& fence)
{
    llvm::SmallVector<llvm::StringRef> scopes;
    fence.getContext().getSyncScopeNames(scopes);
    if (fence.getSyncScopeID() >= scopes.size()) return std::nullopt;
    const auto name = scopes[fence.getSyncScopeID()];
    for (const auto scope : AtomicScopes)
        if (name == scopedAtomicName(scope))
            return TypedFenceOperation{scope, fence.getOrdering() == llvm::AtomicOrdering::SequentiallyConsistent
                                             ? TypedFence::Sequential : TypedFence::AcqRel};
    return std::nullopt;
}

std::unique_ptr<llvm::Module> materializeTypedWorkItemFences(std::unique_ptr<llvm::Module> owned)
{
    auto work = std::move(owned);
    const auto* builtin = fence_builtin(*work);
    if (!builtin) return work;
    std::vector<CallInst*> calls;
    for (auto* user : work->getFunction(FenceBuiltin)->users())
        if (auto* call = dyn_cast<CallInst>(user); call && describe_fence(*call, *builtin))
            calls.push_back(call);
    for (auto* call : calls) {
        const auto source = *describe_fence(*call, *builtin);
        if (source.order != llvm::AtomicOrdering::Monotonic) {
            llvm::IRBuilder builder(call);
            builder.CreateFence(source.order, scopedAtomicId(work->getContext(), source.scope));
        }
        call->eraseFromParent();
    }
    return work;
}

std::unique_ptr<llvm::Module> restorePtxWorkItemFences(std::unique_ptr<llvm::Module> owned)
{
    auto work = std::move(owned);
    if (fence_builtin(*work))
        work->getFunction(FenceBuiltin)->removeFnAttr(llvm::Attribute::NoInline);
    for (auto* fence : scoped_fences(*work)) {
        const auto operation = *analyzeTypedWorkItemFence(*fence);
        llvm::IRBuilder builder(fence);
        builder.CreateCall(llvm::Intrinsic::getDeclaration(work.get(), original_scope(operation.scope)));
        fence->eraseFromParent();
    }
    return work;
}

} // namespace pocl::cuda
