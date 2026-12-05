/* pocl-ptx-gen.cc - orchestration for CUDA PTX code generation. */

#include "config.h"

#include "pocl-cuda-gpidl-profile.h"
#include "pocl-ptx-gen-internal.h"
#include "pocl-ptx-gen.h"
#include "pocl-ptx-scoped-atomics.h"
#include "pocl-cuda-printf-buffer.h"
#include "pocl-ptx-printf.h"
#include "pocl-ptx-rotate.h"
#include "pocl-ptx-scalarize.h"
#include "pocl-ptx-vector-args.h"
#include "pocl.h"
#include "pocl_debug.h"
#include "pocl_file_util.h"
#include "pocl_llvm_api.h"
#include "pocl_runtime_config.h"

#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <cstring>
#include <memory>
#include <optional>
#include <string>

namespace pocl {
namespace cuda {

bool verifyModule(llvm::Module *Module, const char *Step) {
  std::string Error;
  llvm::raw_string_ostream ErrorStream(Error);
  if (!llvm::verifyModule(*Module, &ErrorStream))
    return true;
  POCL_MSG_ERR("[CUDA] ptx-gen step %s: module verification FAILED\n%s\n", Step,
               Error.c_str());
  return false;
}

} // namespace cuda
} // namespace pocl

namespace {

struct PtxTransformOptions {
  const char *LibDevicePath;
  bool VerifyModule;
  bool FlushDenorms;
  size_t PrintfCapacity;
};

void dumpNvvm(llvm::Module &Module, const char *Phase) {
  if (pocl_get_bool_option("POCL_CUDA_DUMP_NVVM", 0)) {
    std::string Text;
    llvm::raw_string_ostream Stream(Text);
    Module.print(Stream, nullptr);
    POCL_MSG_PRINT_INFO("%s module:\n%s\n", Phase, Text.c_str());
  }
}

bool verifyAtStep(llvm::Module *Module, const char *Step, bool Enabled) {
  return !Enabled || pocl::cuda::verifyModule(Module, Step);
}

int applyCoreTransforms(llvm::Module *Module, bool VerifyModule) {
  if (!pocl_cuda_lower_printf(Module) ||
      !verifyAtStep(Module, "lowerPrintf", VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::fixConstantMemArgs(Module);
  if (!verifyAtStep(Module, "fixConstantMemArgs", VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::fixLocalMemArgs(Module);
  if (!verifyAtStep(Module, "fixLocalMemArgs", VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::handleGetWorkDim(Module);
  if (!verifyAtStep(Module, "handleGetWorkDim", VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::handleGetGlobalOffset(Module);
  if (!verifyAtStep(Module, "handleGetGlobalOffset", VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::handleNonUniformWorkGroup(Module);
  return verifyAtStep(Module, "handleNonUniformWorkGroup", VerifyModule)
             ? CL_SUCCESS
             : CL_BUILD_PROGRAM_FAILURE;
}

int applyBackendTransforms(llvm::Module *Module,
                           const PtxTransformOptions &Options) {
  pocl_cuda_fix_vector_args(Module);
  if (!verifyAtStep(Module, "fixVectorArgs", Options.VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl_cuda_scalarize_vectors(Module);
  if (!verifyAtStep(Module, "scalarizeVectors", Options.VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::addKernelAnnotations(Module);
  if (!verifyAtStep(Module, "addAnnotations", Options.VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  pocl::cuda::mapLibDeviceCalls(Module);
  if (!verifyAtStep(Module, "mapLibDeviceCalls", Options.VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  if (pocl::cuda::linkLibDevice(Module, Options.LibDevicePath,
                                Options.FlushDenorms) != 0 ||
      !verifyAtStep(Module, "linkLibDevice", Options.VerifyModule))
    return CL_BUILD_PROGRAM_FAILURE;

  unsigned Count = pocl_cuda_lower_i64_rotates(Module);
  POCL_MSG_PRINT_CUDA("lowered %u i64 rotate implementations\n", Count);
  return verifyAtStep(Module, "lowerI64Rotates", Options.VerifyModule)
             ? CL_SUCCESS
             : CL_BUILD_PROGRAM_FAILURE;
}

std::unique_ptr<pocl::cuda::AlignmentMap>
preparePtxModule(llvm::Module *Module, const PtxTransformOptions &Options) {
  auto AlignmentMap = std::make_unique<pocl::cuda::AlignmentMap>();
  pocl::cuda::createAlignmentMap(Module, AlignmentMap.get());
  if (!verifyAtStep(Module, "getAlignmentMap", Options.VerifyModule) ||
      (Options.PrintfCapacity && !pocl_cuda_define_printf_buffer(Module, Options.PrintfCapacity)) ||
      applyCoreTransforms(Module, Options.VerifyModule) != CL_SUCCESS ||
      applyBackendTransforms(Module, Options) != CL_SUCCESS)
    return nullptr;

  dumpNvvm(*Module, "NVVM");
  return AlignmentMap;
}

std::unique_ptr<llvm::Module>
lowerOwnedGpidlMemory(std::unique_ptr<llvm::Module> Module) {
  Module = pocl::cuda::materializeGpidlScopedAtomics(std::move(Module));
  if (!Module)
    return nullptr;
  pocl::cuda::normalizeGpidlNullCasts(*Module);
  pocl::cuda::lowerGpidlNamedLocalPointers(*Module);
  pocl::cuda::partitionGpidlFlatMemory(*Module);
  if (!pocl::cuda::verifyModule(Module.get(), "partitionGpidlFlatMemory"))
    return nullptr;
  dumpNvvm(*Module, "GPIDL named-address NVVM");
  Module = pocl::cuda::emitGpidlScopedAtomics(std::move(Module));
  if (!Module || !pocl::cuda::verifyModule(Module.get(), "emitGpidlScopedAtomics"))
    return nullptr;
  dumpNvvm(*Module, "GPIDL final NVVM");
  return Module;
}

struct PtxContext {
  cl_program Program;
  cl_device_id Device;
  PoclLLVMContextData *Context;
};

PtxContext ptxContext(const pocl_ptx_gen_options_t &Options) {
  auto *Program = static_cast<cl_program>(Options.program);
  return {Program, static_cast<cl_device_id>(Options.device),
          static_cast<PoclLLVMContextData *>(Program->context->llvm_context_data)};
}

struct DeletePtxModule {
  pocl_lock_t *Lock;
  void operator()(llvm::Module *Module) const {
    PoclCompilerMutexGuard Guard(Lock);
    delete Module;
  }
};

using ScopedPtxModule = std::unique_ptr<llvm::Module, DeletePtxModule>;

struct PreparedPtxModule {
  ScopedPtxModule Owner;
  llvm::Module *IR;
  std::unique_ptr<pocl::cuda::AlignmentMap> Alignments;
};

bool isGpidlGeneric(const _cl_device_id &Device) {
  return std::strcmp(Device.kernellib_name, GPIDL_CUDA_GENERIC_KERNEL_LIBRARY) == 0;
}

std::optional<PreparedPtxModule>
prepareForCodegen(const pocl_ptx_gen_options_t &Options, PtxContext Context) {
  PoclCompilerMutexGuard Guard(&Context.Context->Lock);
  auto *Original = static_cast<llvm::Module *>(Options.llvm_module);
  const PtxTransformOptions TransformOptions = {
      Options.libdevice_path,
      pocl_get_bool_option("POCL_LLVM_VERIFY", LLVM_VERIFY_MODULE_DEFAULT) != 0,
      Options.flush_denorms != 0,
      Context.Device->device_side_printf ? Context.Device->printf_buffer_size : 0,
  };
  const bool GpidlGeneric = isGpidlGeneric(*Context.Device);
  if (GpidlGeneric && pocl::cuda::hasGpidlScopedAtomicCalls(*Original)) {
    // The canonical program IR remains available for binary serialization
    // and later resource queries. Only this PTX cache miss owns a work copy.
    auto Work = llvm::CloneModule(*Original);
    auto Alignments = preparePtxModule(Work.get(), TransformOptions);
    if (!Alignments)
      return std::nullopt;
    Work = lowerOwnedGpidlMemory(std::move(Work));
    if (!Work)
      return std::nullopt;
    auto *IR = Work.release();
    return PreparedPtxModule{ScopedPtxModule(IR, {&Context.Context->Lock}), IR,
                             std::move(Alignments)};
  }

  // Existing paths keep their established preparation and address rewrites.
  auto Alignments = preparePtxModule(Original, TransformOptions);
  if (!Alignments)
    return std::nullopt;
  if (GpidlGeneric) {
    pocl::cuda::normalizeGpidlNullCasts(*Original);
    pocl::cuda::lowerGpidlNamedLocalPointers(*Original);
    pocl::cuda::partitionGpidlFlatMemory(*Original);
    if (!pocl::cuda::verifyModule(Original, "partitionGpidlFlatMemory"))
      return std::nullopt;
  }
  return PreparedPtxModule{ScopedPtxModule(nullptr, {&Context.Context->Lock}), Original,
                           std::move(Alignments)};
}

int writeGeneratedPtx(const pocl_ptx_gen_options_t &Options, PtxContext Context,
                      llvm::Module *Module) {
  std::string Features = std::string("+ptx") + std::to_string(Options.ptx_version);
  char *Content = nullptr;
  size_t Size = 0;
  const int Status = pocl_llvm_codegen(Context.Device, Context.Program, Features.c_str(),
                                      Module, CL_TRUE, CL_FALSE, &Content, &Size);
  if (Status != CL_SUCCESS) {
    POCL_MSG_ERR("[CUDA] ptx-gen: failed codegen PTX %s\n", Options.ptx_filename);
    return CL_BUILD_PROGRAM_FAILURE;
  }
  assert(Content && Size);
  int WriteError = pocl_write_file(Options.ptx_filename, Content, Size, 0);
  free(Content);
  if (!WriteError)
    return CL_SUCCESS;
  POCL_MSG_ERR("[CUDA] ptx-gen: failed to write final PTX into %s\n", Options.ptx_filename);
  return CL_BUILD_PROGRAM_FAILURE;
}

bool validRequest(const pocl_ptx_gen_options_t *Options) {
  return Options && Options->device && Options->program && Options->llvm_module &&
         Options->ptx_filename && Options->libdevice_path && Options->alignment_map &&
         !*Options->alignment_map;
}

} // namespace

int pocl_ptx_gen(const pocl_ptx_gen_options_t *Options) {
  if (!validRequest(Options)) {
    POCL_MSG_ERR("[CUDA] ptx-gen: invalid generation options\n");
    return CL_BUILD_PROGRAM_FAILURE;
  }
  const auto Context = ptxContext(*Options);
  auto Prepared = prepareForCodegen(*Options, Context);
  if (!Prepared)
    return CL_BUILD_PROGRAM_FAILURE;
  const int Status = writeGeneratedPtx(*Options, Context, Prepared->IR);
  if (Status == CL_SUCCESS)
    *Options->alignment_map = Prepared->Alignments.release();
  return Status;
}
