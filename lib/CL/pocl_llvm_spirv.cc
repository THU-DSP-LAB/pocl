/* pocl_llvm_spirv.cc: implementation of SPIR-V related functions

   Copyright (c) 2025 Michal Babej / Intel Finland Oy

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
*/

#include "config.h"

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/StringRef.h>
POP_COMPILER_DIAGS
IGNORE_COMPILER_WARNING("-Wunused-parameter")
#include <llvm/Support/Casting.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/PassTimingInfo.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/SourceMgr.h>

#include <llvm/Frontend/Driver/CodeGenOptions.h>
#include <llvm/Support/CommandLine.h>

#include "LLVMUtils.h"
POP_COMPILER_DIAGS

#include "common.h"
#include "pocl.h"
#include "pocl_cache.h"
#include "pocl_compiler_macros.h"
#include "pocl_file_util.h"
#include "pocl_llvm.h"
#include "pocl_llvm_api.h"
#include "pocl_run_command.h"
#include "pocl_spir.h"
#include "pocl_cooperative_matrix.h"
#include "pocl_spirv_cooperative_casts.hh"
#include "pocl_llvm_cooperative_matrix.hh"
#include "pocl_spirv_ptr_bitcast.hh"
#include "pocl_spirv_optnone.hh"
#include "pocl_util.h"

#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef HAVE_LLVM_SPIRV_LIB
#include <LLVMSPIRVLib.h>

#if LLVM_SPIRV_LIB_MAXVER >= 0x00010600
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 6};
#elif LLVM_SPIRV_LIB_MAXVER >= 0x00010500
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 5};
#elif LLVM_SPIRV_LIB_MAXVER >= 0x00010400
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 4};
#elif LLVM_SPIRV_LIB_MAXVER >= 0x00010300
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 3};
#elif LLVM_SPIRV_LIB_MAXVER >= 0x00010200
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 2};
#elif LLVM_SPIRV_LIB_MAXVER >= 0x00010100
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 1};
#else
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 0};
#endif

#else // HAVE_LLVM_SPIRV_LIB
static const pocl_version_t MaxSPIRVLibSupportedVersion{1, 5};
#endif

#include "spirv_parser.hh"

#ifdef USE_LLVM_SPIRV_TARGET
int pocl_llvm_initialize_spirv_ext_option() {
  llvm::cl::Option *O = nullptr;
  llvm::StringMap<llvm::cl::Option *> &Opts = llvm::cl::getRegisteredOptions();
  O = Opts["spirv-ext"];
  if (O == nullptr) {
    POCL_MSG_WARN("Level0 : Note: spirv-ext LLVM option not found");
    return false;
  }
  return O->addOccurrence(1, llvm::StringRef("spirv-ext"),
                          llvm::StringRef("all"));
}
#endif


static void handleInOutPathArgs(bool &keepPath, char *Path, char *HiddenPath,
                                bool Reverse, const void *Content) {
  keepPath = false;
  if (Path) {
    keepPath = true;
    if (Path[0]) {
      strncpy(HiddenPath, Path, POCL_MAX_PATHNAME_LENGTH);
    } else {
      pocl_cache_tempname(HiddenPath, (Reverse ? ".bc" : ".spv"), NULL);
      strncpy(Path, HiddenPath, POCL_MAX_PATHNAME_LENGTH);
    }
  } else {
    assert(Content);
    pocl_cache_tempname(HiddenPath, (Reverse ? ".bc" : ".spv"), NULL);
  }
}

extern "C" int pocl_reload_program_bc(char *program_bc_path, cl_program program,
                                      cl_uint device_i);

#if defined(HAVE_LLVM_SPIRV) || defined(HAVE_LLVM_SPIRV_LIB)
static bool normalizeSpirv(cl_program Program, std::vector<uint8_t> &Output) {
  // CL_PROGRAM_IL must continue to return the original input bytes.
  return SPIRVParser::applyAtomicCmpXchgWorkaround(
      reinterpret_cast<const int32_t *>(Program->program_il),
      Program->program_il_size / sizeof(int32_t), Output);
}

static bool allocateSpecConstants(cl_program Program, size_t Count) {
  Program->spec_const_ids = (cl_uint *)calloc(Count, sizeof(cl_uint));
  Program->spec_const_sizes = (cl_uint *)calloc(Count, sizeof(cl_uint));
  Program->spec_const_values = (uint64_t *)calloc(Count, sizeof(uint64_t));
  Program->spec_const_is_set = (char *)calloc(Count, sizeof(char));
  if (!Program->spec_const_ids || !Program->spec_const_sizes ||
      !Program->spec_const_values || !Program->spec_const_is_set)
    return false;
  Program->num_spec_consts = Count;
  return true;
}
#endif

[[maybe_unused]] static bool
getMaxSpirvVersion(pocl_version_t &MaxVersion, size_t num_ils_with_version,
                   const cl_name_version *ils_with_version) {
  if (num_ils_with_version == 0) {
    MaxVersion.major = 1;
    MaxVersion.minor = 0;
    return false;
  }
  cl_version Max = CL_MAKE_VERSION(1, 0, 0);
  for (size_t i = 0; i < num_ils_with_version; ++i) {
    if (ils_with_version[i].version > Max)
      Max = ils_with_version[i].version;
  }
  MaxVersion.major = CL_VERSION_MAJOR(Max);
  MaxVersion.minor = CL_VERSION_MINOR(Max);
  return true;
}

#ifdef HAVE_LLVM_SPIRV_LIB

static std::map<std::string, SPIRV::ExtensionID> SPVExtMap = {
#define EXT(X) {#X, SPIRV::ExtensionID::X},
#include <LLVMSPIRVExtensions.inc>
#undef EXT
};

SPIRV::TranslatorOpts setupTranslOpts(const std::string &SupportedSPVExts,
                                      bool &UnrecognizedVersion,
                                      pocl_version_t TargetVersion) {
  SPIRV::TranslatorOpts::ExtensionsStatusMap EnabledExts;
  std::istringstream ISS(SupportedSPVExts);
  while (ISS) {
    std::string Token;
    std::getline(ISS, Token, ',');
    if (Token.empty())
      break;
    if (Token.front() == '+')
      Token.erase(0, 1);
    auto It = SPVExtMap.find(Token);
    if (It != SPVExtMap.end())
      EnabledExts[It->second] = true;
    else
      POCL_MSG_ERR("Unknown SPV extension: %s \n", Token.c_str());
  }

  // default to 1.2
  SPIRV::VersionNumber TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_2;
  switch (TargetVersion.major * 100 + TargetVersion.minor) {
  case 100:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_0;
    break;
  case 101:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_1;
    break;
  default:
    UnrecognizedVersion = true;
    POCL_FALLTHROUGH;
  case 102:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_2;
    break;
#if LLVM_SPIRV_LIB_MAXVER >= 0x00010300
  case 103:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_3;
    break;
#endif
#if LLVM_SPIRV_LIB_MAXVER >= 0x00010400
  case 104:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_4;
    break;
#endif
#if LLVM_SPIRV_LIB_MAXVER >= 0x00010500
  case 105:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_5;
    break;
#endif
#if LLVM_SPIRV_LIB_MAXVER >= 0x00010600
  case 106:
    TargetVersionEnum = SPIRV::VersionNumber::SPIRV_1_6;
    break;
#endif
  }

  SPIRV::TranslatorOpts Opts(TargetVersionEnum, EnabledExts);
  return Opts;
}
#endif

#if defined(HAVE_LLVM_SPIRV_LIB)

/* if some SPIR-V spec constants were changed, use LLVMSPIRVLib
 * to generate new LLVM bitcode from SPIR-V with updated SpecConstants */
int pocl_regen_spirv_binary(cl_program Program, cl_uint DeviceI) {
  cl_device_id Device = Program->devices[DeviceI];

  bool UnrecognizedVersion = false;
  // Don't limit the Max SPIR-V version when doing reverse translation
  pocl_version_t MaxSupportedVersion = MaxSPIRVLibSupportedVersion;
  SPIRV::TranslatorOpts Opts =
      setupTranslOpts(Device->supported_spirv_extensions, UnrecognizedVersion,
                      MaxSupportedVersion);
  POCL_RETURN_ERROR_ON(UnrecognizedVersion, CL_INVALID_BINARY, "LLVM-SPIRV "
                       "Translator does not recognize the SPIR-V version\n");

  /* using --spirv-target-env=CL2.0 here enables llvm-spirv to produce proper
   * OpenCL 2.0 atomics, unfortunately it also enables generic ptrs, which not
   * all PoCL devices support, hence check the device */
  if (Device->generic_as_support)
    Opts.setDesiredBIsRepresentation(SPIRV::BIsRepresentation::OpenCL20);
  else
    Opts.setDesiredBIsRepresentation(SPIRV::BIsRepresentation::OpenCL12);

  for (unsigned I = 0; I < Program->num_spec_consts; ++I) {
    if (Program->spec_const_is_set[I]) {
      Opts.setSpecConst(Program->spec_const_ids[I],
                        Program->spec_const_values[I]);
    }
  }

  llvm::LLVMContext LLVMCtx;
  std::string Errors;
  std::vector<uint8_t> Input;
  if (!normalizeSpirv(Program, Input))
    return CL_INVALID_BINARY;
  std::string InputS(reinterpret_cast<const char *>(Input.data()), Input.size());
  std::stringstream InputSS(InputS);
  llvm::Module *Mod = nullptr;
  char *Content = nullptr;
  uint64_t ContentSize = 0;

  if (!readSpirv(LLVMCtx, Opts, InputSS, Mod, Errors)) {
    POCL_MSG_ERR("LLVMSPIRVLib failed to read SPIR-V with errors:\n%s\n",
                 Errors.c_str());
    return CL_INVALID_BINARY;
  }
  std::string OutputBC;
  writeModuleIRtoString(Mod, OutputBC);
  POCL_RETURN_ERROR_ON((OutputBC.size() < 20), CL_INVALID_BINARY,
                       "The result is not a valid SPIR-V\n");
  Content = (char *)malloc(OutputBC.size());
  POCL_RETURN_ERROR_COND((Content == nullptr), CL_OUT_OF_HOST_MEMORY);
  memcpy(Content, OutputBC.data(), OutputBC.size());
  ContentSize = OutputBC.size();
  delete Mod;

  if (Program->binaries[DeviceI])
    POCL_MEM_FREE(Program->binaries[DeviceI]);
  Program->binaries[DeviceI] = (unsigned char *)Content;
  Program->binary_sizes[DeviceI] = ContentSize;

  return CL_SUCCESS;
}

int pocl_get_program_spec_constants(cl_program program, char *spirv_path,
                                    const void *spirv_content,
                                    size_t spirv_len) {
  std::string InputS((const char *)spirv_content, spirv_len);
  std::stringstream InputSS(InputS);
  std::vector<llvm::SpecConstInfoTy> SpecConstInfoVec;
  if (!llvm::getSpecConstInfo(InputSS, SpecConstInfoVec))
    return CL_INVALID_BINARY;

  size_t NumConst = SpecConstInfoVec.size();
  if (NumConst == 0)
    return CL_SUCCESS;
  if (!allocateSpecConstants(program, NumConst))
    return CL_OUT_OF_HOST_MEMORY;
  for (unsigned i = 0; i < program->num_spec_consts; ++i) {
    if (SpecConstInfoVec[i].Size == 0 ||
        SpecConstInfoVec[i].Size > sizeof(*program->spec_const_values))
      return CL_INVALID_BINARY;
    program->spec_const_ids[i] = SpecConstInfoVec[i].ID;
    program->spec_const_sizes[i] = SpecConstInfoVec[i].Size;
  }
  return CL_SUCCESS;
}

#elif defined(HAVE_LLVM_SPIRV)

/* if some SPIR-V spec constants were changed, use llvm-spirv --spec-const=...
 * to generate new LLVM bitcode from SPIR-V */
static std::string specConstantOptions(cl_program Program) {
  std::string Values;
  for (unsigned I = 0; I < Program->num_spec_consts; ++I) {
    if (!Program->spec_const_is_set[I])
      continue;
    if (!Values.empty())
      Values += ' ';
    Values += std::to_string(Program->spec_const_ids[I]) + ":i" +
              std::to_string(Program->spec_const_sizes[I] * 8) + ":" +
              std::to_string(Program->spec_const_values[I]);
  }
  return Values.empty() ? Values : "--spec-const=" + Values;
}

// Match the software kernel library's sampler overloads plus the
// trailing float LOD argument emitted by the SPIR-V translator.
static bool isCudaExplicitLodRead(const llvm::Function &Function) {
  static const std::regex Signature(
      "_Z(11read_image[fih]|12read_imageui)"
      "((14ocl_image1d|21ocl_image1d_buffer)_(ro|rw)11ocl_sampler[if]|"
      "(14ocl_image2d|20ocl_image1d_array)_(ro|rw)11ocl_samplerDv2_[if]|"
      "(14ocl_image3d|20ocl_image2d_array)_(ro|rw)11ocl_samplerDv4_[if])f");
  const auto Name = Function.getName();
  return Function.isDeclaration() && Function.arg_size() == 4
         && Function.getFunctionType()->getParamType(3)->isFloatTy()
         && std::regex_match(Name.begin(), Name.end(), Signature);
}

static bool lowerCudaBaseLevelRead(llvm::Function &Function) {
  llvm::SmallVector<llvm::CallInst *, 4> Calls;
  for (llvm::User *User : Function.users()) {
    auto *Call = llvm::dyn_cast<llvm::CallInst>(User);
    if (!Call || Call->getCalledFunction() != &Function)
      continue;
    const auto *Lod = llvm::dyn_cast<llvm::ConstantFP>(Call->getArgOperand(3));
    if (Lod && Lod->isZero())
      Calls.push_back(Call);
  }
  if (Calls.empty())
    return false;

  auto *Type = Function.getFunctionType();
  auto *BaseType = llvm::FunctionType::get(Type->getReturnType(),
                                           Type->params().take_front(3), false);
  auto Base = Function.getParent()->getOrInsertFunction(
      Function.getName().drop_back(), BaseType);
  for (auto *Call : Calls) {
    llvm::IRBuilder<> Builder(Call);
    auto *Read = Builder.CreateCall(
        Base, {Call->getArgOperand(0), Call->getArgOperand(1),
               Call->getArgOperand(2)});
    Read->setCallingConv(Call->getCallingConv());
    Call->replaceAllUsesWith(Read);
    Call->eraseFromParent();
  }
  return true;
}

// CUDA software images have one mip level. Convert base-level reads
// to ordinary software sampling without accepting nonzero mip levels.
static bool lowerCudaBaseLevelReads(llvm::Module &Module) {
  llvm::SmallVector<llvm::Function *, 4> Declarations;
  for (auto &Function : Module)
    if (isCudaExplicitLodRead(Function))
      Declarations.push_back(&Function);

  bool Changed = false;
  for (auto *Function : Declarations)
    Changed |= lowerCudaBaseLevelRead(*Function);
  return Changed;
}

static bool markOptNone(llvm::Function *Function) {
  if (!Function || Function->isDeclaration())
    return false;
  Function->removeFnAttr(llvm::Attribute::AlwaysInline);
  Function->addFnAttr(llvm::Attribute::NoInline);
  Function->addFnAttr(llvm::Attribute::OptimizeNone);
  return true;
}

static bool markOptNoneSymbols(llvm::Module &Module,
                               const pocl::spirv::OptNoneFunction &Entry) {
  llvm::Function *Kernel = nullptr;
  for (const auto &Name : Entry.EntryPoints) {
    auto *Function = Module.getFunction(Name);
    if (Function && Function->getCallingConv() == llvm::CallingConv::SPIR_KERNEL) {
      Kernel = Function;
      break;
    }
  }

  for (const auto &Symbol : Entry.Symbols) {
    auto *Function = Module.getFunction(Symbol);
    // The translator retains only one wrapper when entry names share an ID.
    if (!Function && Kernel && Entry.EntryPoints.count(Symbol)) {
      llvm::ValueToValueMapTy Mapping;
      Function = llvm::CloneFunction(Kernel, Mapping);
      Function->setName(Symbol);
    }
    if (!markOptNone(Function))
      return false;
  }
  return true;
}

static bool applyOptNone(llvm::Module &Module,
                         const pocl::spirv::OptNoneFunctions &Functions) {
  for (const auto &[Id, Entry] : Functions) {
    (void)Id;
    if (!Entry.Symbols.empty()) {
      if (!markOptNoneSymbols(Module, Entry))
        return false;
      continue;
    }
    auto *Function = Module.getFunction(Entry.Marker);
    if (!markOptNone(Function))
      return false;
    Function->setName(Entry.OriginalName);
  }
  return true;
}

static bool probeSpirvTranslator(const char *Translator, uint32_t Version) {
  // SPIR-V Kernel "probe": void probe() { return; }, marked OptNoneEXT.
  const uint32_t Words[] = {
      spv::MagicNumber, Version, 0, 5, 0,
      0x00020011, 4, 0x00020011, 6, 0x00020011,
      pocl::spirv::OptNoneCapability, 0x0005000a,
      0x5f565053, 0x5f545845, 0x6e74706f, 0x00656e6f,
      0x0003000e, 2, 2, 0x0005000f, 6, 1, 0x626f7270, 0x65,
      0x00020013, 2, 0x00030021, 3, 2,
      0x00050036, 2, 1, pocl::spirv::OptNoneControl, 3,
      0x000200f8, 4, 0x000100fd, 0x00010038,
  };
  const auto *Begin = reinterpret_cast<const uint8_t *>(Words);
  std::vector<uint8_t> Input(Begin, Begin + sizeof(Words));
  pocl::spirv::OptNoneFunctions OptNone;
  if (!pocl::spirv::prepareOptNone(Input, OptNone) || OptNone.size() != 1)
    return false;

  char Spirv[POCL_MAX_PATHNAME_LENGTH] = {};
  char Bitcode[POCL_MAX_PATHNAME_LENGTH] = {};
  const char *Command[] = {Translator, "--spirv-target-env=CL2.0",
                           "--spirv-ext=-all", "-r", "-o", Bitcode, Spirv, nullptr};
  char *Bytes = nullptr;
  uint64_t Size = 0;
  const bool Converted =
      pocl_cache_write_spirv(Spirv, reinterpret_cast<const char *>(Input.data()),
                             Input.size()) == 0 &&
      pocl_cache_tempname(Bitcode, ".bc", nullptr) == 0 &&
      pocl_run_command(Command) == 0 &&
      pocl_read_file(Bitcode, &Bytes, &Size) == 0;
  if (Bitcode[0])
    pocl_remove(Bitcode);
  if (Spirv[0])
    pocl_remove(Spirv);
  std::unique_ptr<char, decltype(&free)> Buffer(Bytes, free);
  if (!Converted)
    return false;

  llvm::LLVMContext Context;
  std::unique_ptr<llvm::Module> Module(parseModuleIRMem(Buffer.get(), Size, &Context));
  if (!Module || !applyOptNone(*Module, OptNone) || llvm::verifyModule(*Module))
    return false;
  const auto *Kernel = Module->getFunction("probe");
  return Kernel && !Kernel->isDeclaration() &&
         Kernel->getCallingConv() == llvm::CallingConv::SPIR_KERNEL &&
         Kernel->hasFnAttribute(llvm::Attribute::NoInline) &&
         Kernel->hasFnAttribute(llvm::Attribute::OptimizeNone);
}

int pocl_llvm_has_modern_spirv_translator() {
  static std::mutex Mutex;
  static std::map<std::string, bool> Capabilities;
  const std::string Translator = pocl_get_path("LLVM_SPIRV", LLVM_SPIRV);
  const std::lock_guard Lock(Mutex);
  const auto Found = Capabilities.find(Translator);
  if (Found != Capabilities.end())
    return Found->second;
  constexpr uint32_t Versions[] = {0x00010400, 0x00010500, 0x00010600};
  const bool Supported = std::all_of(std::begin(Versions), std::end(Versions),
      [&](uint32_t Version) { return probeSpirvTranslator(Translator.c_str(), Version); });
  Capabilities.emplace(Translator, Supported);
  if (!Supported)
    POCL_MSG_WARN("SPIR-V 1.4–1.6 / OptNone translation probe failed: %s\n",
                  Translator.c_str());
  return Supported;
}

struct SpirvBitcodeAdaptation {
  bool CudaImages;
  bool CudaSoftwareMatrix;
  unsigned PhysicalPointerWidth;
  const std::set<unsigned> &RewrittenAddressSpaces;
};

static bool validateSpirvPointerLayout(const llvm::Module &Module,
                                       SpirvBitcodeAdaptation Options) {
  const auto &Layout = Module.getDataLayout();
  for (unsigned Space : Options.RewrittenAddressSpaces)
    if (Layout.getPointerSizeInBits(Space) != Options.PhysicalPointerWidth)
      return false;
  return true;
}

// Inline private matrix-returning helpers before replacing the opaque
// register values. Public linkage and the SPIR-V function ABI stay intact.
static bool inlineMatrixHelpers(llvm::Module &Module) {
  llvm::SmallVector<llvm::Function *, 8> Helpers;
  for (llvm::Function &Fn : Module)
    if (Fn.hasLocalLinkage() && !Fn.isDeclaration() &&
        pocl::coopmat::isMatrix(Fn.getReturnType()))
      Helpers.push_back(&Fn);
  for (llvm::Function *Fn : Helpers) {
    while (!Fn->use_empty()) {
      auto *Call = llvm::dyn_cast<llvm::CallBase>(*Fn->user_begin());
      if (!Call || Call->getCalledFunction() != Fn || Call->getFunction() == Fn)
        return false;
      llvm::InlineFunctionInfo Info;
      if (!llvm::InlineFunction(*Call, Info).isSuccess())
        return false;
    }
    Fn->eraseFromParent();
  }
  return true;
}

static int adaptSpirvBitcode(const char *Path, SpirvBitcodeAdaptation Options,
                             const pocl::spirv::OptNoneFunctions &Functions) {
  char *Bytes = nullptr;
  uint64_t Size = 0;
  if (pocl_read_file(Path, &Bytes, &Size))
    return -1;
  llvm::LLVMContext Context;
  std::unique_ptr<llvm::Module> Module(parseModuleIRMem(Bytes, Size, &Context));
  free(Bytes);
  if (!Module || !validateSpirvPointerLayout(*Module, Options))
    return -1;
  if (!applyOptNone(*Module, Functions))
    return -1;
  const bool ChangedImage = Options.CudaImages && lowerCudaBaseLevelReads(*Module);
  bool ChangedMatrix = false;
  if (Options.CudaSoftwareMatrix &&
      (!inlineMatrixHelpers(*Module) ||
       !pocl::coopmat::lowerCore(*Module, ChangedMatrix))) {
    POCL_MSG_ERR("Unsupported software cooperative matrix operation\n");
    return -1;
  }
  if (!ChangedImage && !ChangedMatrix && Functions.empty())
    return 0;
  if (llvm::verifyModule(*Module, &llvm::errs()))
    return -1;
  return pocl_write_module(Module.get(), Path);
}

int pocl_regen_spirv_binary(cl_program Program, cl_uint DeviceI) {
  cl_device_id Device = Program->devices[DeviceI];
  std::vector<uint8_t> Input;
  if (!normalizeSpirv(Program, Input))
    return CL_INVALID_BINARY;

  pocl::spirv::OptNoneFunctions OptNone;
  if (!pocl::spirv::prepareOptNone(Input, OptNone))
    return CL_INVALID_BINARY;

  std::set<unsigned> RewrittenAddressSpaces;
  if (!pocl::spirv::rewritePointerBitcasts(Input, Device->address_bits,
                                           &RewrittenAddressSpaces))
    return CL_INVALID_BINARY;

  const bool CudaImages = Device->llvm_target_triplet &&
      llvm::StringRef(Device->llvm_target_triplet).starts_with("nvptx") &&
      Device->image_support;
  const bool CudaSoftwareMatrix =
      strstr(Device->extensions, POCL_COOPMAT_EXTENSION) != nullptr;
  if (CudaSoftwareMatrix && !pocl::spirv::prepareMatrixCasts(Input))
    return CL_INVALID_BINARY;
  const char *Target = Device->generic_as_support
                           ? "--spirv-target-env=CL2.0"
                           : "--spirv-target-env=CL1.2";
  const char *Extensions = Device->supported_spirv_extensions;
  std::string ExtOption = std::string("--spirv-ext=") +
                          ((Extensions && Extensions[0]) ? Extensions : "-all");
  if (CudaSoftwareMatrix)
    ExtOption += ",+SPV_KHR_cooperative_matrix";
  std::string SpecOption = specConstantOptions(Program);
  char SpirvPath[POCL_MAX_PATHNAME_LENGTH] = {};
  char BitcodePath[POCL_MAX_PATHNAME_LENGTH] = {};
  std::vector<const char *> Args = {pocl_get_path("LLVM_SPIRV", LLVM_SPIRV)};
  if (!SpecOption.empty())
    Args.push_back(SpecOption.c_str());
  Args.insert(Args.end(), {Target, ExtOption.c_str(), "-r", "-o",
                           BitcodePath, SpirvPath, nullptr});

  int errcode = pocl_cache_tempname(BitcodePath, ".bc", nullptr);
  POCL_GOTO_ERROR_ON(errcode, CL_BUILD_PROGRAM_FAILURE,
                     "Could not create translated bitcode file\n");
  errcode = pocl_cache_write_spirv(
      SpirvPath, reinterpret_cast<const char *>(Input.data()), Input.size());
  POCL_GOTO_ERROR_ON(errcode, CL_BUILD_PROGRAM_FAILURE,
                     "Could not write translator input\n");
  errcode = pocl_run_command(Args.data());
  POCL_GOTO_ERROR_ON(errcode, CL_INVALID_BINARY,
                     "External command (llvm-spirv translator) failed!\n");
  if (CudaImages || CudaSoftwareMatrix || !RewrittenAddressSpaces.empty() ||
      !OptNone.empty()) {
    const SpirvBitcodeAdaptation Adaptation{
        CudaImages, CudaSoftwareMatrix, Device->address_bits,
        RewrittenAddressSpaces};
    errcode = adaptSpirvBitcode(BitcodePath, Adaptation, OptNone);
    POCL_GOTO_ERROR_ON(errcode, CL_INVALID_BINARY,
                       "SPIR-V bitcode adaptation failed\n");
  }
  errcode = pocl_reload_program_bc(BitcodePath, Program, DeviceI);
  POCL_GOTO_ERROR_ON(errcode, CL_INVALID_BINARY,
                     "Can't read llvm-spirv converted bitcode file\n");

ERROR:
  if (pocl_get_bool_option("POCL_LEAVE_KERNEL_COMPILER_TEMP_FILES", 0) == 0) {
    if (BitcodePath[0])
      pocl_remove(BitcodePath);
    if (SpirvPath[0])
      pocl_remove(SpirvPath);
  }
  return errcode;
}

int pocl_get_program_spec_constants(cl_program Program, char *SpirvPath,
                                    [[maybe_unused]] const void *SpirvContent,
                                    [[maybe_unused]] size_t SpirvLength) {
  constexpr size_t CaptureLimit = 65536;
  char Output[CaptureLimit + 1];
  size_t Bytes = CaptureLimit;
  const char *Args[] = {pocl_get_path("LLVM_SPIRV", LLVM_SPIRV),
                        "--spec-const-info", SpirvPath, nullptr};
  int Error = pocl_run_command_capture_output(Output, &Bytes, Args);
  POCL_RETURN_ERROR_ON(Error, CL_INVALID_BINARY,
                       "llvm-spirv --spec-const-info failed: %.*s\n",
                       static_cast<int>(Bytes), Output);

  std::istringstream Info(std::string(Output, Bytes));
  std::string Line;
  unsigned Count = 0;
  if (!std::getline(Info, Line) ||
      sscanf(Line.c_str(), "Number of scalar specialization constants in the module = %u",
             &Count) != 1 || Count > Bytes)
    return CL_INVALID_BINARY;
  if (Count == 0)
    return CL_SUCCESS;
  if (!allocateSpecConstants(Program, Count))
    return CL_OUT_OF_HOST_MEMORY;
  for (unsigned I = 0; I < Count; ++I) {
    unsigned Id = 0;
    unsigned Size = 0;
    if (!std::getline(Info, Line) ||
        sscanf(Line.c_str(), "Spec const id = %u, size in bytes = %u", &Id, &Size) != 2 ||
        Size == 0 || Size > sizeof(*Program->spec_const_values))
      return CL_INVALID_BINARY;
    Program->spec_const_ids[I] = Id;
    Program->spec_const_sizes[I] = Size;
  }
  return CL_SUCCESS;
}

#else

int pocl_get_program_spec_constants(cl_program program, char *spirv_path,
                                    const void *spirv_content,
                                    size_t spirv_len) {
  POCL_MSG_ERR("No way to parse spec constants from SPIRV\n");
  program->num_spec_consts = 0;
  return CL_INVALID_OPERATION;
}

int pocl_regen_spirv_binary(cl_program program, cl_uint device_i) {
  POCL_MSG_ERR("No way to regenerate SPIRV with new SpecConstants\n");
  return CL_INVALID_OPERATION;
}

#endif


#if defined(HAVE_LLVM_SPIRV) || defined(HAVE_LLVM_SPIRV_LIB)

// implement IR <-> SPIRV conversion using llvm-spirv or LLVMSPIRVLib
static int convertBCorSPV(char *InputPath,
                          const char *InputContent, // LLVM bitcode as string
                          uint64_t InputSize, std::string *BuildLog,
                          const char *SPVExtensions,
                          int Reverse, // add "-r"
                          char *OutputPath, char **OutContent,
                          uint64_t *OutSize, pocl_version_t TargetVersion) {
  char HiddenOutputPath[POCL_MAX_PATHNAME_LENGTH];
  char HiddenInputPath[POCL_MAX_PATHNAME_LENGTH];
  std::vector<std::string> CompilationArgs;
  std::vector<const char *> CompilationArgs2;
  std::vector<uint8_t> FinalSpirv;
  [[maybe_unused]] llvm::Module *Mod = nullptr;
  bool keepOutputPath, keepInputPath;
  char *Content = nullptr;
  uint64_t ContentSize = 0;
  llvm::LLVMContext LLVMCtx;
  std::string Errors;
  std::string SpirvExts("--spirv-ext=");

  if (!Reverse && TargetVersion.major==0) {
    POCL_MSG_ERR("Invalid SPIR-V target version!");
    return -1;
  }

  const auto TargetVersionOpt = std::string("--spirv-max-version=") +
                                std::to_string(TargetVersion.major) + "." +
                                std::to_string(TargetVersion.minor);

#ifdef HAVE_LLVM_SPIRV_LIB
  bool UnrecognizedVersion = false;
  SPIRV::TranslatorOpts Opts =
      setupTranslOpts(SPVExtensions, UnrecognizedVersion, TargetVersion);
  Opts.setDesiredBIsRepresentation(SPIRV::BIsRepresentation::OpenCL20);

  if (UnrecognizedVersion && !Reverse) {
    POCL_MSG_ERR("Unrecognized SPIR-V version: %u.%u\n",
                 static_cast<unsigned>(TargetVersion.major),
                 static_cast<unsigned>(TargetVersion.minor));
    return -1;
  }
#endif
  int r = -1;

  handleInOutPathArgs(keepOutputPath, OutputPath, HiddenOutputPath, Reverse,
                      OutContent);

  handleInOutPathArgs(keepInputPath, InputPath, HiddenInputPath, Reverse,
                      &InputContent);

  if (InputContent && InputSize) {
    r = pocl_write_file(HiddenInputPath, InputContent, InputSize, 0);
    if (r != 0) {
      BuildLog->append("failed to write input file for llvm-spirv\n");
      goto FINISHED;
    }
  }

#ifdef HAVE_LLVM_SPIRV_LIB
  if (Reverse) {
    // SPIRV to BC
    std::string InputS;
    if (InputContent && InputSize) {
      InputS.append(InputContent, InputSize);
    } else {
      r = pocl_read_file(InputPath, &Content, &ContentSize);
      if (r != 0) {
        BuildLog->append("ConvertBC2SPIRV: failed to read input file:\n");
        BuildLog->append(InputPath);
        goto FINISHED;
      }
      InputS.append(Content, ContentSize);
      free(Content);
      Content = nullptr;
      ContentSize = 0;
    }

    std::stringstream InputSS(InputS);
    Mod = nullptr;

    // TODO maybe use context from program ?
    if (!readSpirv(LLVMCtx, Opts, InputSS, Mod, Errors)) {
      BuildLog->append("LLVMSPIRVLib: Write failed with errors:\n");
      BuildLog->append(Errors.c_str());
      goto FINISHED;
    }
    std::string OutputBC;
    writeModuleIRtoString(Mod, OutputBC);
    assert(OutputBC.size() > 20);
    Content = (char *)malloc(OutputBC.size());
    assert(Content);
    memcpy(Content, OutputBC.data(), OutputBC.size());
    ContentSize = OutputBC.size();
    delete Mod;

  } else {
    // BC to SPIRV
    std::stringstream SS;
    if (InputContent && InputSize) {
      Mod = parseModuleIRMem(InputContent, InputSize, &LLVMCtx);
    } else {
      assert(InputPath);
      Mod = parseModuleIR(InputPath, &LLVMCtx);
    }
    if (Mod == nullptr) {
      BuildLog->append("ConvertBC2SPIRV: failed to parse input module\n");
      goto FINISHED;
    }

    // TODO maybe use context from program ?
    if (!writeSpirv(Mod, Opts, SS, Errors)) {
      BuildLog->append("LLVMSPIRVLib: writeSPIRV failed with errors:\n");
      BuildLog->append(Errors.c_str());
      goto FINISHED;
    }
    SS.flush();
    std::string IntermediateSpirv = SS.str();
    assert(IntermediateSpirv.size() > 20);

    SPIRVParser::applyAtomicCmpXchgWorkaround(
        (const int32_t *)IntermediateSpirv.data(), IntermediateSpirv.size() / 4,
        FinalSpirv);

    Content = (char *)malloc(FinalSpirv.size());
    assert(Content);
    memcpy(Content, FinalSpirv.data(), FinalSpirv.size());
    ContentSize = IntermediateSpirv.size();

    delete Mod;
  }

#else

  // generate program.spv
  CompilationArgs.push_back(pocl_get_path("LLVM_SPIRV", LLVM_SPIRV));
  SpirvExts.append(SPVExtensions);
  CompilationArgs.push_back(SpirvExts);
  CompilationArgs.push_back(TargetVersionOpt);

  if (Reverse) {
    CompilationArgs.push_back("-r");
    CompilationArgs.push_back("--spirv-target-env=CL2.0");
  }
  CompilationArgs.push_back("-o");
  CompilationArgs.push_back(HiddenOutputPath);
  CompilationArgs.push_back(HiddenInputPath);
  CompilationArgs2.resize(CompilationArgs.size() + 1);
  for (unsigned i = 0; i < CompilationArgs.size(); ++i)
    CompilationArgs2[i] = (char *)CompilationArgs[i].data();
  CompilationArgs2[CompilationArgs.size()] = nullptr;

  // TODO removed output capture
  r = pocl_run_command(CompilationArgs2.data());
  if (r != 0) {
    BuildLog->append("llvm-spirv failed\n");
    goto FINISHED;
  }

  Content = nullptr;
  ContentSize = 0;
  assert(HiddenOutputPath[0]);
  r = pocl_read_file(HiddenOutputPath, &Content, &ContentSize);
  if (r != 0) {
    BuildLog->append("failed to read output file from llvm-spirv\n");
    goto FINISHED;
  }
  if (!Reverse) {
    size_t ContentWords = ContentSize / 4;
    SPIRVParser::applyAtomicCmpXchgWorkaroundInPlace((int32_t *)Content,
                                                     &ContentWords);
    ContentSize = ContentWords * 4;
  }
#endif

  if (keepOutputPath) {
    assert(HiddenOutputPath[0]);
    r = pocl_write_file(HiddenOutputPath, Content, ContentSize, 0);
    if (r != 0) {
      free(Content);
      BuildLog->append("failed to write output file\n");
      goto FINISHED;
    }
  }

  if (OutContent && OutSize) {
    *OutContent = Content;
    *OutSize = ContentSize;
  } else {
    free(Content);
  }

  r = 0;

FINISHED:
  if (pocl_get_bool_option("POCL_LEAVE_KERNEL_COMPILER_TEMP_FILES", 0) != 0) {
#if 0
    POCL_MSG_PRINT_LLVM("LLVM SPIR-V conversion tempfiles: %s -> %s",
                        HiddenInputPath, HiddenOutputPath);
#endif
  } else {
    if (!keepInputPath)
      pocl_remove(HiddenInputPath);
    if (!keepOutputPath)
      pocl_remove(HiddenOutputPath);
  }

  return r;
}

#elif defined(USE_LLVM_SPIRV_TARGET)

// implement IR -> SPIRV conversion using LLVM SPIRV backend
static int convertBCorSPV(char *InputPath,
                          const char *InputContent, // LLVM bitcode as string
                          uint64_t InputSize, std::string *BuildLog,
                          const char *SPVExtensions,
                          int Reverse, // add "-r"
                          char *OutputPath, char **OutContent,
                          uint64_t *OutSize, pocl_version_t TargetVersion) {
  char HiddenOutputPath[POCL_MAX_PATHNAME_LENGTH];
  char HiddenInputPath[POCL_MAX_PATHNAME_LENGTH];
  std::vector<uint8_t> FinalSpirv;
  bool keepOutputPath, keepInputPath;
  llvm::Module *Mod = nullptr;
  char *Content = nullptr;
  uint64_t ContentSize = 0;
  size_t ContentWords = 0;
  llvm::LLVMContext LLVMCtx;
  std::string InputS;
  std::stringstream SS;
  std::string IntermediateSpirv;
  const char *Triple = "spirv64-unknown-unknown";
  int r = 0;

  if (Reverse) {
    POCL_MSG_ERR("Called convertBCorSPV(Reverse) with SPIRV backend\n");
    return -1;
  }

  handleInOutPathArgs(keepOutputPath, OutputPath, HiddenOutputPath, Reverse,
                      *OutContent);

  handleInOutPathArgs(keepInputPath, InputPath, HiddenInputPath, Reverse,
                      InputContent);

  if (InputContent && InputSize) {
    r = pocl_write_file(HiddenInputPath, InputContent, InputSize, 0);
    if (r != 0) {
      BuildLog->append("failed to write input file for SPIRV\n");
      goto FINISHED;
    }
    InputS.append(InputContent, InputSize);
  } else {
    assert(InputPath);
    r = pocl_read_file(InputPath, &Content, &ContentSize);
    if (r != 0) {
      BuildLog->append("ConvertBC2SPIRV: failed to read input file:\n");
      BuildLog->append(InputPath);
      goto FINISHED;
    }
    InputS.append(Content, ContentSize);
    free(Content);
    Content = nullptr;
    ContentSize = 0;
  }

  // TODO: we should set --spirv-ext to the Device supported extensions,
  // however it's a global option...
  switch (TargetVersion.major * 100 + TargetVersion.minor) {
  case 100:
    Triple = "spirv64v1.0-unknown-unknown";
    break;
  case 101:
    Triple = "spirv64v1.1-unknown-unknown";
    break;
  default:
  case 102:
    Triple = "spirv64v1.2-unknown-unknown";
    break;
  case 103:
    Triple = "spirv64v1.3-unknown-unknown";
    break;
  case 104:
    Triple = "spirv64v1.4-unknown-unknown";
    break;
  case 105:
    Triple = "spirv64v1.5-unknown-unknown";
    break;
  case 106:
    Triple = "spirv64v1.6-unknown-unknown";
    break;
  }

  Mod = parseModuleIRMem((char *)InputS.data(), InputS.size(), &LLVMCtx);
  if (Mod == nullptr) {
    BuildLog->append("failed to parse input LLVM IR\n");
    r = CL_BUILD_PROGRAM_FAILURE;
    goto FINISHED;
  }
  pocl_lock_t Lock;
  POCL_INIT_LOCK(Lock);
  if (pocl_llvm_codegen2(Triple, "", "", CL_DEVICE_TYPE_GPU, &Lock,
                         Mod, CL_FALSE, CL_TRUE, &Content, &ContentSize) != CL_SUCCESS) {
    BuildLog->append("failed to convert LLVM IR to SPIR-V "
                     "using LLVM SPIRV backend\n");
    POCL_DESTROY_LOCK(Lock);
    r = CL_BUILD_PROGRAM_FAILURE;
    goto FINISHED;
  }
  POCL_DESTROY_LOCK(Lock);

  ContentWords = ContentSize / 4;
  SPIRVParser::applyAtomicCmpXchgWorkaroundInPlace((int32_t *)Content,
                                                   &ContentWords);
  ContentSize = ContentWords * 4;

  if (keepOutputPath) {
    r = pocl_write_file(HiddenOutputPath, Content, ContentSize, 0);
    if (r != 0) {
      BuildLog->append("failed to write output file\n");
      goto FINISHED;
    }
  }

  if (OutContent && OutSize) {
    *OutContent = Content;
    *OutSize = ContentSize;
  } else {
    free(Content);
  }

  r = 0;

FINISHED:
  if (pocl_get_bool_option("POCL_LEAVE_KERNEL_COMPILER_TEMP_FILES", 0) != 0) {
    POCL_MSG_PRINT_LLVM("SPIRV backend conversion tempfiles: %s -> %s",
                        HiddenInputPath, HiddenOutputPath);
  } else {
    if (!keepInputPath)
      pocl_remove(HiddenInputPath);
    if (!keepOutputPath)
      pocl_remove(HiddenOutputPath);
  }
  return r;
}

#else

// not implemented
static int convertBCorSPV(char *InputPath,
                          const char *InputContent, // LLVM bitcode as string
                          uint64_t InputSize, std::string *BuildLog,
                          const char *SPVExtensions,
                          int Reverse, // add "-r"
                          char *OutputPath, char **OutContent,
                          uint64_t *OutSize, pocl_version_t TargetVersion) {
  POCL_MSG_ERR("No way to convert SPIR-V binaries to/from IR\n");
  return -1;
}
#endif

#if defined(HAVE_LLVM_SPIRV) || defined(HAVE_LLVM_SPIRV_LIB)

/* Note: this function exists only when building with LLVM-SPIRV / LLVMSPIRVLib.
 * The LLVM SPIRV backend can only convert in IR -> SPIRV direction. */
int pocl_convert_spirv_to_bitcode(char *TempSpirvPath, const char *SpirvContent,
                                  uint64_t SpirvSize, cl_program Program,
                                  cl_uint DeviceI, const char *SPVExtensions,
                                  char *TempBitcodePathOut,
                                  char **BitcodeContent,
                                  uint64_t *BitcodeSize) {

  std::string BuildLog;

  int R = convertBCorSPV(
      TempSpirvPath, SpirvContent, SpirvSize, &BuildLog, SPVExtensions,
      1, // = Reverse.
      TempBitcodePathOut, BitcodeContent, BitcodeSize,
      // Target version for SPIR-V emission. This is necessary to pass,
      // otherwise LLVM-SPIRV might return an error like:
      // Invalid SPIR-V module: incorrect SPIR-V version number 1.4 (66560) - it conflicts with maximum allowed version which is set to 1.2 (66304)
      // For Reverse translation, set this to the maximum supported by the library
      MaxSPIRVLibSupportedVersion);
  if (!BuildLog.empty())
    pocl_append_to_buildlog(Program, DeviceI, strdup(BuildLog.c_str()),
                            BuildLog.size());
  return R;
}

#else

int pocl_convert_spirv_to_bitcode(char *TempSpirvPath, const char *SpirvContent,
                                  uint64_t SpirvSize, cl_program Program,
                                  cl_uint DeviceI, const char *SPVExtensions,
                                  char *TempBitcodePathOut,
                                  char **BitcodeContent,
                                  uint64_t *BitcodeSize) {
  POCL_MSG_ERR("No way to convert SPIR-V binaries to IR\n");
  return -1;
}
#endif

int pocl_convert_bitcode_to_spirv(char *TempBitcodePath, const char *Bitcode,
                                  uint64_t BitcodeSize, cl_program Program,
                                  cl_uint DeviceI, const char *SPVExtensions,
                                  char *TempSpirvPathOut, char **SpirvContent,
                                  uint64_t *SpirvSize,
                                  pocl_version_t TargetVersion) {

  std::string BuildLog;
  int R = convertBCorSPV(
      TempBitcodePath, Bitcode, BitcodeSize, &BuildLog, SPVExtensions,
      0, // = Reverse
      TempSpirvPathOut, SpirvContent, SpirvSize, TargetVersion);

  if (!BuildLog.empty())
    pocl_append_to_buildlog(Program, DeviceI, strdup(BuildLog.c_str()),
                            BuildLog.size());
  return R;
}

int pocl_convert_bitcode_to_spirv2(char *TempBitcodePath, const char *Bitcode,
                                   uint64_t BitcodeSize, void *BuildLog,
                                   const char *SPVExtensions,
                                   char *TempSpirvPathOut, char **SpirvContent,
                                   uint64_t *SpirvSize,
                                   pocl_version_t TargetVersion) {

  return convertBCorSPV(TempBitcodePath, Bitcode, BitcodeSize,
                        (std::string *)BuildLog, SPVExtensions, 0, // = Reverse
                        TempSpirvPathOut, SpirvContent, SpirvSize,
                        TargetVersion);
}
