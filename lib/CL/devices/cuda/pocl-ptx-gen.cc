/* pocl-ptx-gen.cc - orchestration for CUDA PTX code generation. */

#include "config.h"

#include "pocl-cuda-gpidl-profile.h"
#include "pocl-ptx-gen-internal.h"
#include "pocl-ptx-gen.h"
#include "pocl-ptx-typed-kernel.h"
#include "pocl-ptx-typed-fence-ir.h"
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

struct LoweredGpidlModule {
  std::unique_ptr<llvm::Module> IR;
  pocl::cuda::TypedKernels TypedKernels;
  int Status = CL_BUILD_PROGRAM_FAILURE;
};

LoweredGpidlModule lowerOwnedGpidlMemory(std::unique_ptr<llvm::Module> Module,
                                       uint32_t TypedProfile) {
  auto Work = pocl::cuda::materializeGpidlScopedAtomics(std::move(Module));
  if (!Work)
    return {};
  pocl::cuda::normalizeGpidlNullCasts(*Work);
  pocl::cuda::lowerGpidlNamedLocalPointers(*Work);
  pocl::cuda::partitionGpidlFlatMemory(*Work);
  if (!pocl::cuda::verifyModule(Work.get(), "partitionGpidlFlatMemory"))
    return {};
  dumpNvvm(*Work, "GPIDL named-address NVVM");
  auto Typed = TypedProfile == POCL_TYPED_KERNEL_V1
      ? pocl::cuda::lowerTypedKernels(*Work) : pocl::cuda::TypedLoweringResult{CL_SUCCESS, {}};
  if (Typed.status != CL_SUCCESS)
    return {{}, {}, Typed.status};
  Work = pocl::cuda::emitGpidlScopedAtomics(std::move(Work));
  if (!Work || !pocl::cuda::verifyModule(Work.get(), "emitGpidlScopedAtomics"))
    return {};
  dumpNvvm(*Work, "GPIDL final NVVM");
  return {std::move(Work), std::move(Typed.kernels), CL_SUCCESS};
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
  pocl::cuda::TypedKernels TypedKernels;
  int Status = CL_SUCCESS;
};

bool isGpidlGeneric(const _cl_device_id &Device) {
  return std::strcmp(Device.kernellib_name, GPIDL_CUDA_GENERIC_KERNEL_LIBRARY) == 0;
}

struct OwnedIrRequest {
  uint32_t Profile;
  pocl_lock_t *Lock;
  bool GpidlGeneric;
};

std::optional<PreparedPtxModule>
prepareOwnedGpidlCodegen(const llvm::Module &Original,
                        const PtxTransformOptions &TransformOptions,
                        OwnedIrRequest Request) {
  // The canonical program IR remains available for binary serialization
  // and later resource queries. Only this PTX cache miss owns a work copy.
  auto Work = llvm::CloneModule(Original);
  if (Request.Profile == POCL_TYPED_KERNEL_V1)
    Work = pocl::cuda::materializeTypedWorkItemFences(std::move(Work));
  if (!Work)
    return std::nullopt;
  auto Alignments = preparePtxModule(Work.get(), TransformOptions);
  if (!Alignments)
    return std::nullopt;
  auto Lowered = Request.GpidlGeneric
    ? lowerOwnedGpidlMemory(std::move(Work), Request.Profile)
    : LoweredGpidlModule{std::move(Work), {}, CL_SUCCESS};
  if (!Lowered.IR)
    return PreparedPtxModule{ScopedPtxModule(nullptr, {Request.Lock}),
                            nullptr, {}, {}, Lowered.Status};
  auto Restored = pocl::cuda::restorePtxWorkItemFences(std::move(Lowered.IR));
  if (!Restored)
    return std::nullopt;
  auto *IR = Restored.release();
  return PreparedPtxModule{ScopedPtxModule(IR, {Request.Lock}), IR,
                           std::move(Alignments), std::move(Lowered.TypedKernels)};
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
  const bool PreserveFences = pocl::cuda::hasTypedWorkItemFences(*Original);
  if (PreserveFences || (GpidlGeneric && pocl::cuda::hasGpidlScopedAtomicCalls(*Original)))
    return prepareOwnedGpidlCodegen(*Original, TransformOptions,
        {Options.typed_profile, &Context.Context->Lock, GpidlGeneric});

  if (Options.cached_ptx) {
    auto Alignments = std::make_unique<pocl::cuda::AlignmentMap>();
    pocl::cuda::createAlignmentMap(Original, Alignments.get());
    return PreparedPtxModule{ScopedPtxModule(nullptr, {&Context.Context->Lock}), Original,
                             std::move(Alignments), {}};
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
         Options->ptx_filename && Options->libdevice_path;
}

} // namespace

pocl_ptx_gen_result_t pocl_ptx_gen(const pocl_ptx_gen_options_t *Options) {
  if (!validRequest(Options)) {
    POCL_MSG_ERR("[CUDA] ptx-gen: invalid generation options\n");
    return {CL_BUILD_PROGRAM_FAILURE, nullptr};
  }
  const auto Context = ptxContext(*Options);
  auto Prepared = prepareForCodegen(*Options, Context);
  if (!Prepared)
    return {CL_BUILD_PROGRAM_FAILURE, nullptr};
  if (Prepared->Status != CL_SUCCESS)
    return {Prepared->Status, nullptr};
  const int Status = Options->cached_ptx ? CL_SUCCESS
      : writeGeneratedPtx(*Options, Context, Prepared->IR);
  if (Status != CL_SUCCESS)
    return {Status, nullptr};
  return {Status, Prepared->Alignments.release(), Prepared->TypedKernels.release()};
}
