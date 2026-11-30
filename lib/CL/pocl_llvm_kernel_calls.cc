/* SPDX-License-Identifier: MIT */

#include "pocl_cl.h"
#include "pocl_llvm_api.h"
#include "devices/cuda/pocl-cuda-printf-buffer.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

static bool
calls_printf (const llvm::Function &kernel)
{
  llvm::SmallPtrSet<const llvm::Function *, 16> visited;
  llvm::SmallVector<const llvm::Function *, 16> unchecked;
  unchecked.push_back (&kernel);
  while (!unchecked.empty ())
    {
      const llvm::Function *function = unchecked.pop_back_val ();
      if (!visited.insert (function).second)
        continue;
      llvm::StringRef name = function->getName ();
      if (name == "printf" || name == "vprintf"
          || name == "pocl_printf_alloc_stub" || name == "__pocl_printf_alloc")
        return true;
      for (const llvm::Instruction &instruction : llvm::instructions (*function))
        {
          // The CUDA backend inlines the allocator and leaves accesses to its
          // private global in every kernel that uses buffered printf.
          for (const llvm::Use &operand : instruction.operands ())
            if (operand->getType ()->isPointerTy ()
                && llvm::getUnderlyingObject (operand)->getName ()
                       == POCL_CUDA_PRINTF_BUFFER)
              return true;

          const auto *call = llvm::dyn_cast<llvm::CallBase> (&instruction);
          if (call == nullptr)
            continue;
          const auto *target = llvm::dyn_cast<llvm::Function> (
              call->getCalledOperand ()->stripPointerCastsAndAliases ());
          if (target != nullptr)
            unchecked.push_back (target);
        }
    }
  return false;
}

cl_int
pocl_llvm_kernel_calls_printf (cl_kernel kernel, unsigned device_i,
                              cl_bool *uses_printf)
{
  cl_program program = kernel->program;
  auto *context = static_cast<PoclLLVMContextData *> (program->context->llvm_context_data);
  PoclCompilerMutexGuard lock (&context->Lock);
  auto *module = static_cast<llvm::Module *> (program->llvm_irs[device_i]);
  if (module == nullptr)
    return CL_INVALID_PROGRAM_EXECUTABLE;
  const llvm::Function *entry = module->getFunction (kernel->name);
  if (entry == nullptr)
    return CL_INVALID_KERNEL_DEFINITION;
  *uses_printf = calls_printf (*entry);
  return CL_SUCCESS;
}
