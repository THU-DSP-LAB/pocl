#include "pocl-ptx-typed-fence-ir.h"

#include <llvm/Analysis/VectorUtils.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/ADT/SmallPtrSet.h>

namespace pocl::cuda {
namespace {
using namespace llvm;

constexpr StringLiteral FenceMarker = "__pocl_gpidl_work_item_fence_v1";
constexpr StringLiteral FenceContract = "pocl.gpidl.opencl_work_item_fence";
constexpr unsigned LocalMemory = 1;
constexpr unsigned GlobalMemory = 2;

const Function* fence_marker(const Module& module)
{
    const auto* builtin = module.getFunction(FenceMarker);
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

std::optional<FenceSource> describe_fence(const CallInst& call)
{
    auto* control = call.getArgOperand(0);
    const auto* flags = dyn_cast_or_null<ConstantInt>(findScalarElement(control, 0));
    const auto* order = dyn_cast_or_null<ConstantInt>(findScalarElement(control, 1));
    const auto* scope = dyn_cast_or_null<ConstantInt>(findScalarElement(control, 2));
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

bool valid_marker_call(const CallInst& call, const Function& marker)
{
    return call.getCalledFunction() == &marker && call.arg_size() == 1 && call.getType()->isIntegerTy(1) &&
           call.getArgOperand(0)->getType() == FixedVectorType::get(Type::getInt32Ty(call.getContext()), 4);
}

std::optional<std::vector<CallInst*>> marker_calls(Module& module)
{
    std::vector<CallInst*> result;
    if (!fence_marker(module)) return result;
    auto* marker = module.getFunction(FenceMarker);
    for (auto* user : marker->users()) {
        auto* call = dyn_cast<CallInst>(user);
        if (!call || !valid_marker_call(*call, *marker)) return std::nullopt;
        result.push_back(call);
    }
    return result;
}

} // namespace

bool hasTypedWorkItemFences(const llvm::Module& module)
{
    const auto* marker = fence_marker(module);
    return marker && !marker->use_empty();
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
    const auto calls = marker_calls(*work);
    if (!calls) return nullptr;
    llvm::SmallPtrSet<llvm::Function*, 8> modified;
    for (auto* call : *calls) {
        const auto source = describe_fence(*call);
        if (!source) continue;
        if (source->order != llvm::AtomicOrdering::Monotonic) {
            llvm::IRBuilder builder(call);
            builder.CreateFence(source->order, scopedAtomicId(work->getContext(), source->scope));
        }
        modified.insert(call->getFunction());
        call->replaceAllUsesWith(llvm::ConstantInt::getTrue(work->getContext()));
        call->eraseFromParent();
    }
    for (auto* function : modified) llvm::removeUnreachableBlocks(*function);
    return work;
}

std::unique_ptr<llvm::Module> restorePtxWorkItemFences(std::unique_ptr<llvm::Module> owned)
{
    auto work = std::move(owned);
    const auto calls = marker_calls(*work);
    if (!calls) return nullptr;
    llvm::SmallPtrSet<llvm::Function*, 8> modified;
    for (auto* call : *calls) {
        modified.insert(call->getFunction());
        call->replaceAllUsesWith(llvm::ConstantInt::getFalse(work->getContext()));
        call->eraseFromParent();
    }
    for (auto* function : modified) llvm::removeUnreachableBlocks(*function);
    for (auto* fence : scoped_fences(*work)) {
        const auto operation = *analyzeTypedWorkItemFence(*fence);
        llvm::IRBuilder builder(fence);
        builder.CreateCall(llvm::Intrinsic::getDeclaration(work.get(), original_scope(operation.scope)));
        fence->eraseFromParent();
    }
    return work;
}

} // namespace pocl::cuda
