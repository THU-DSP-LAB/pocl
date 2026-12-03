#include "pocl_llvm_spir_abi.hh"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>

#include <cstdlib>

static void require(bool Condition, llvm::StringRef Detail) {
  if (!Condition) {
    llvm::errs() << Detail << '\n';
    std::exit(EXIT_FAILURE);
  }
}

static void testSubstitutions() {
  const std::pair<llvm::StringLiteral, llvm::StringLiteral> Cases[] = {
      {"_Z12write_imagei16ocl_image2darrayDv4_iDv2_iDv4_fS_S0_S1_",
       "_Z12write_imagei20ocl_image2d_array_woDv4_iDv2_iDv4_fS0_S1_S2_"},
      {"_Z7combinePKU3AS1Dv4_iS1_S0_S_", "_Z7combinePU3AS1KDv4_iS1_S0_S_"},
      {"_Z7combinePVKU3AS3iS0_S_", "_Z7combinePU3AS3VKiS0_S_"},
      {"_Z11read_imagef16opencl.image2d_t16opencl.sampler_tDv2_i",
       "_Z11read_imagef14ocl_image2d_ro11ocl_samplerDv2_i"},
      {"_Z13get_image_dim19opencl.image2d_ro_t",
       "_Z13get_image_dim14ocl_image2d_ro"},
      {"_Z12write_imagei16ocl_image2darrayDv4_iS_",
       "_Z12write_imagei20ocl_image2d_array_woDv4_iS0_"},
  };
  for (const auto &[Source, Expected] : Cases) {
    pocl::spir_abi::Parser Parsed(Source);
    require(Parsed.parse(), Source);
    auto Actual = pocl::spir_abi::Mangler().mangle(Parsed);
    require(Actual == Expected, Actual);
  }

  pocl::spir_abi::Parser Invalid("_Z7combineSZZ_");
  require(!Invalid.parse(), "Rejected out-of-range substitution");
  llvm::outs() << "PASS structural substitutions and image/sampler names\n";
}

static std::unique_ptr<llvm::Module> parseModule(llvm::LLVMContext &Context,
                                                 llvm::StringRef IR) {
  llvm::SMDiagnostic Diagnostic;
  auto Module = llvm::parseAssemblyString(IR, Diagnostic, Context);
  if (!Module)
    Diagnostic.print("test_legacy_spir_abi", llvm::errs());
  require(Module != nullptr, "Invalid test fixture");
  return Module;
}

static void testTargetAlias() {
  llvm::LLVMContext Context;
  auto Library = parseModule(Context, R"(
define spir_func void @_Z12write_imagei20ocl_image2d_array_woDv4_iDv4_i(
    ptr addrspace(1) %img, <4 x i32> %coords, <4 x i32> %value) {
  ret void
}
)");
  auto Source = parseModule(Context, R"(
declare spir_func void @_Z12write_imagei20ocl_image2d_array_woDv4_iDv4_i(
    ptr addrspace(1), <4 x i32>, <4 x i32>)
declare spir_func void @_Z12write_imagei16ocl_image2darrayDv4_iS_(
    ptr addrspace(1), <4 x i32>, <4 x i32>)
@entry = global ptr @_Z12write_imagei16ocl_image2darrayDv4_iS_
define spir_kernel void @kernel(ptr addrspace(1) %img) {
  call spir_func void @_Z12write_imagei16ocl_image2darrayDv4_iS_(
      ptr addrspace(1) %img, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer)
  ret void
}
)");
  auto Error = pocl::spir_abi::normalizeBuiltins(*Source, *Library);
  require(Error.empty(), Error);
  auto *Target =
      Source->getFunction("_Z12write_imagei20ocl_image2d_array_woDv4_iDv4_i");
  require(Target && Target->getNumUses() == 2, "Expected both uses on target");
  require(!Source->getFunction("_Z12write_imagei16ocl_image2darrayDv4_iS_"),
          "Obsolete declaration was retained");
  require(!llvm::verifyModule(*Source, &llvm::errs()), "Invalid normalized IR");
  llvm::outs() << "PASS alternate target spelling and all-use replacement\n";
}

static void testIncompatibleSamplerTarget() {
  llvm::LLVMContext Context;
  auto Library = parseModule(Context, R"(
define spir_func <4 x i32> @_Z11read_imagei14ocl_image2d_ro11ocl_samplerDv2_i(
    ptr addrspace(1) %img, ptr addrspace(4) %sampler, <2 x i32> %coords) {
  ret <4 x i32> zeroinitializer
}
)");
  auto Source = parseModule(Context, R"(
declare spir_func <4 x i32> @_Z11read_imagei11ocl_image2d11ocl_samplerDv2_i(
    ptr addrspace(1), i32, <2 x i32>)
declare spir_func <4 x i32> @_Z11read_imagei14ocl_image2d_ro11ocl_samplerDv2_i(
    ptr addrspace(1), ptr addrspace(3), <2 x i32>)
)");
  auto Error = pocl::spir_abi::normalizeBuiltins(*Source, *Library);
  require(llvm::StringRef(Error).contains(
              "Incompatible legacy SPIR builtin declaration"),
          Error);
  llvm::outs() << "PASS incompatible sampler target rejection\n";
}

static void testIncompatibleExactTarget() {
  llvm::LLVMContext Context;
  auto Library = parseModule(Context, R"(
define spir_func i32 @_Z10atomic_addPU3AS1Vii(ptr addrspace(1) %p, i32 %v) {
  ret i32 0
}
)");
  auto Source = parseModule(Context, R"(
declare spir_func i64 @_Z10atomic_addPU3AS1Vii(ptr addrspace(1), i32)
)");
  auto Error = pocl::spir_abi::normalizeBuiltins(*Source, *Library);
  require(llvm::StringRef(Error).contains(
              "Incompatible legacy SPIR builtin declaration"),
          Error);
  llvm::outs() << "PASS incompatible exact target rejection\n";
}

static void testWorkItemCallingConventions() {
  llvm::LLVMContext Context;
  auto Library = parseModule(Context, R"(
define i64 @_Z13get_global_idj(i32 %dim) { ret i64 0 }
define i64 @_Z12get_local_idj(i32 %dim) { ret i64 0 }
define i64 @_Z12get_group_idj(i32 %dim) { ret i64 0 }
define i32 @_Z12get_work_dimv() { ret i32 1 }
define i32 @_Z15get_image_width14ocl_image2d_ro(ptr addrspace(1) %img) { ret i32 1 }
)");
  auto Source = parseModule(Context, R"(
declare spir_func i64 @_Z13get_global_idj(i32)
declare spir_func i64 @_Z12get_local_idj(i32)
declare spir_func i64 @_Z12get_group_idj(i32)
declare spir_func i32 @_Z12get_work_dimv()
declare spir_func i32 @_Z15get_image_width16opencl.image2d_t(ptr addrspace(1))
declare spir_func i32 @_Z15get_image_width14ocl_image2d_ro(ptr addrspace(1))
@entry = global ptr @_Z12get_local_idj
@work_dim = global ptr @_Z12get_work_dimv
@image_width = global ptr @_Z15get_image_width14ocl_image2d_ro
define spir_func i64 @tail_query(i32 %dim) {
  %id = musttail call spir_func i64 @_Z12get_group_idj(i32 %dim)
  ret i64 %id
}
define spir_kernel void @kernel(ptr addrspace(1) %out) {
  %id = call spir_func i64 @_Z13get_global_idj(i32 0)
  store i64 %id, ptr addrspace(1) %out
  ret void
}
)");
  auto Error = pocl::spir_abi::normalizeBuiltins(*Source, *Library);
  require(Error.empty(), Error);
  auto *Global = Source->getFunction("_Z13get_global_idj");
  auto *Call = llvm::dyn_cast<llvm::CallBase>(&Source->getFunction("kernel")->front().front());
  require(Call && Call->getCalledFunction() == Global &&
              Global->getCallingConv() == llvm::CallingConv::C &&
              Call->getCallingConv() == llvm::CallingConv::C,
          "Direct work-item query did not retain the canonical name and ABI");
  auto *Local = Source->getFunction("_Z12get_local_idj");
  auto *Bridge = Source->getFunction("_Z12get_local_idj.legacy_abi");
  require(Local && Bridge && Local->getCallingConv() == llvm::CallingConv::C &&
              Bridge->getCallingConv() == llvm::CallingConv::SPIR_FUNC &&
              Source->getGlobalVariable("entry")->getInitializer() == Bridge,
          "Address-taken work-item query did not retain its SPIR ABI");
  require(Source->getGlobalVariable("work_dim")->getInitializer()->getName() ==
              "_Z12get_work_dimv.legacy_abi",
          "Nullary work-item query did not retain its SPIR ABI");
  require(!Source->getFunction("_Z15get_image_width16opencl.image2d_t") &&
              Source->getGlobalVariable("image_width")->getInitializer()->getName() ==
                  "_Z15get_image_width14ocl_image2d_ro.legacy_abi",
          "Alias-before-target ordering did not preserve both ABIs");
  auto &Tail = llvm::cast<llvm::CallInst>(Source->getFunction("tail_query")->front().front());
  require(Tail.isMustTailCall() &&
              Tail.getCalledFunction()->getName() == "_Z12get_group_idj.legacy_abi",
          "Musttail work-item query lost the caller's convention");
  require(!llvm::verifyModule(*Source, &llvm::errs()), "Invalid retargeted IR");
  llvm::outs() << "PASS work-item builtin calling conventions\n";
}

static void testVariadicBuiltinCallingConvention() {
  llvm::LLVMContext Context;
  auto Library = parseModule(Context, R"(
define i32 @printf(ptr addrspace(4) %format, ...) { ret i32 0 }
)");
  auto Source = parseModule(Context, R"(
declare spir_func i32 @printf(ptr addrspace(4), ...)
define spir_kernel void @kernel(ptr addrspace(4) %format) {
  %written = call spir_func i32 (ptr addrspace(4), ...)
      @printf(ptr addrspace(4) %format, i32 10)
  ret void
}
)");
  auto Error = pocl::spir_abi::normalizeBuiltins(*Source, *Library);
  require(Error.empty(), Error);
  auto *Printf = Source->getFunction("printf");
  auto &Call = llvm::cast<llvm::CallInst>(Source->getFunction("kernel")->front().front());
  require(Printf && Printf->getCallingConv() == llvm::CallingConv::C &&
              Call.getCallingConv() == llvm::CallingConv::C &&
              Call.getCalledFunction() == Printf && Call.arg_size() == 2,
          "Exact variadic builtin lost its call arguments or ABI");
  require(!llvm::verifyModule(*Source, &llvm::errs()), "Invalid variadic builtin IR");
  llvm::outs() << "PASS unmangled variadic builtin calling convention\n";
}

int main() {
  testSubstitutions();
  testTargetAlias();
  testIncompatibleSamplerTarget();
  testIncompatibleExactTarget();
  testWorkItemCallingConventions();
  testVariadicBuiltinCallingConvention();
}
