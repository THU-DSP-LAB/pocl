#ifndef POCL_LLVM_SPIRV_CLOCK_HH
#define POCL_LLVM_SPIRV_CLOCK_HH

#include "devices/spirv.hh"
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

namespace pocl {

struct SpirvClockBuiltin {
  cl_device_kernel_clock_capabilities_khr capability;
  const char *scalar;
  const char *vector;
};

static inline const SpirvClockBuiltin *spirvClockBuiltin(uint64_t Scope) {
  static constexpr SpirvClockBuiltin Device{
      CL_DEVICE_KERNEL_CLOCK_SCOPE_DEVICE_KHR, "_Z21_cl_clock_read_devicev",
      "_Z26_cl_clock_read_hilo_devicev"};
  static constexpr SpirvClockBuiltin Workgroup{
      CL_DEVICE_KERNEL_CLOCK_SCOPE_WORK_GROUP_KHR, "_Z25_cl_clock_read_work_groupv",
      "_Z30_cl_clock_read_hilo_work_groupv"};
  static constexpr SpirvClockBuiltin Subgroup{
      CL_DEVICE_KERNEL_CLOCK_SCOPE_SUB_GROUP_KHR, "_Z24_cl_clock_read_sub_groupv",
      "_Z29_cl_clock_read_hilo_sub_groupv"};
  switch (Scope) {
  case static_cast<unsigned>(spv::Scope::Device):
    return &Device;
  case static_cast<unsigned>(spv::Scope::Workgroup):
    return &Workgroup;
  case static_cast<unsigned>(spv::Scope::Subgroup):
    return &Subgroup;
  default:
    return nullptr;
  }
}

static inline const SpirvClockBuiltin *spirvClockForScope(
    const llvm::Value *Scope, cl_device_kernel_clock_capabilities_khr Scopes) {
  if (!Scope->getType()->isIntegerTy(32))
    return nullptr;
  if (const auto *Constant = llvm::dyn_cast<llvm::ConstantInt>(Scope)) {
    const auto *Builtin = spirvClockBuiltin(Constant->getZExtValue());
    return Builtin && (Builtin->capability & Scopes) ? Builtin : nullptr;
  }

  constexpr auto AllScopes = CL_DEVICE_KERNEL_CLOCK_SCOPE_DEVICE_KHR |
                             CL_DEVICE_KERNEL_CLOCK_SCOPE_WORK_GROUP_KHR |
                             CL_DEVICE_KERNEL_CLOCK_SCOPE_SUB_GROUP_KHR;
  // GPIDL uses the same timer for every supported scope. A dynamic scope is
  // legal, and SPIR-V leaves the result undefined for unsupported values.
  return (Scopes & AllScopes) == AllScopes
             ? spirvClockBuiltin(static_cast<unsigned>(spv::Scope::Device))
             : nullptr;
}

static inline bool lowerSpirvClockCalls(
    llvm::Module &Module, cl_device_kernel_clock_capabilities_khr Scopes) {
  // LLVM-SPIR-V emits this builtin for both result types. LLVM appends a
  // numeric suffix when a single module uses both forms.
  constexpr llvm::StringLiteral Name("_Z20__spirv_ReadClockKHRi");
  for (llvm::Function &Function : Module) {
    if (!Function.isDeclaration() ||
        !(Function.getName() == Name ||
          (Function.getName().starts_with(Name) &&
           Function.getName().drop_front(Name.size()).starts_with("."))))
      continue;

    while (!Function.use_empty()) {
      auto *Call = llvm::dyn_cast<llvm::CallInst>(Function.user_back());
      if (!Call || Call->getCalledFunction() != &Function ||
          Call->arg_size() != 1)
        return false;

      const auto *Builtin = spirvClockForScope(Call->getArgOperand(0), Scopes);
      if (!Builtin)
        return false;

      llvm::Type *Result = Call->getType();
      const auto *Vector = llvm::dyn_cast<llvm::FixedVectorType>(Result);
      if (!Result->isIntegerTy(64) &&
          !(Vector && Vector->getNumElements() == 2 &&
            Vector->getElementType()->isIntegerTy(32)))
        return false;

      auto Target = Module.getOrInsertFunction(
          Vector ? Builtin->vector : Builtin->scalar,
          llvm::FunctionType::get(Result, false));
      auto *Read = llvm::CallInst::Create(Target, {}, "", Call);
      Read->setCallingConv(Call->getCallingConv());
      Read->setDebugLoc(Call->getDebugLoc());
      Call->replaceAllUsesWith(Read);
      Call->eraseFromParent();
    }
  }
  return true;
}

} // namespace pocl

#endif
