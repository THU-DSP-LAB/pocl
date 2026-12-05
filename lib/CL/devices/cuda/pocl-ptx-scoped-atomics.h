#ifndef POCL_PTX_SCOPED_ATOMICS_H
#define POCL_PTX_SCOPED_ATOMICS_H

#include <array>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/ErrorHandling.h>
#include <memory>

namespace llvm {
class Module;
}

namespace pocl::cuda {

enum class AtomicScope : unsigned { WorkGroup = 1, Device = 2, System = 3 };

inline constexpr std::array AtomicScopes = {
    AtomicScope::WorkGroup, AtomicScope::Device, AtomicScope::System};

inline llvm::SyncScope::ID scopedAtomicId(llvm::LLVMContext &Context,
                                          AtomicScope Scope) {
  switch (Scope) {
  case AtomicScope::WorkGroup:
    return Context.getOrInsertSyncScopeID("pocl.gpidl.work_group");
  case AtomicScope::Device:
    return Context.getOrInsertSyncScopeID("pocl.gpidl.device");
  case AtomicScope::System:
    return Context.getOrInsertSyncScopeID("pocl.gpidl.all_svm_devices");
  }
  llvm_unreachable("unknown OpenCL atomic scope");
}

bool hasGpidlScopedAtomicCalls(const llvm::Module &Module);
std::unique_ptr<llvm::Module>
materializeGpidlScopedAtomics(std::unique_ptr<llvm::Module> Module);
std::unique_ptr<llvm::Module>
emitGpidlScopedAtomics(std::unique_ptr<llvm::Module> Module);

} // namespace pocl::cuda

#endif
