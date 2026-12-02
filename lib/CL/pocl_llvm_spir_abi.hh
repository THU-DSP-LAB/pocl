/* Structural normalization of SPIR 1.2 OpenCL builtin symbols. */
#ifndef POCL_LLVM_SPIR_ABI_HH
#define POCL_LLVM_SPIR_ABI_HH

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

#include <deque>
#include <map>

namespace pocl::spir_abi {

// OpenCL C builtins use unscoped names and scalar, opaque, vector, pointer
// and qualified types. A substitution refers to a complete previously parsed
// type, including types nested inside another argument.
struct Type {
  std::string Prefix;
  const Type *Element;
  bool Substitutable;
  unsigned Depth;
};

inline llvm::StringRef takeSourceName(llvm::StringRef &Input) {
  unsigned Length;
  if (Input.consumeInteger(10, Length) || Length == 0 || Length > Input.size())
    return {};
  auto Name = Input.take_front(Length);
  Input = Input.drop_front(Length);
  return Name;
}

inline llvm::StringRef takeBuiltinName(llvm::StringRef &Input) {
  if (!Input.consume_front("_Z"))
    return {};
  return takeSourceName(Input);
}

inline std::string sourceName(llvm::StringRef Name) {
  return std::to_string(Name.size()) + Name.str();
}

inline bool isSpirAddressSpace(llvm::StringRef Qualifier) {
  return Qualifier.size() == 3 && Qualifier.starts_with("AS") &&
         Qualifier.back() >= '0' && Qualifier.back() <= '4';
}

struct OpaqueName {
  std::string Name;
  bool Legacy;
};

inline OpaqueName normalizeOpaqueName(llvm::StringRef Name,
                                      llvm::StringRef Builtin) {
  if (Name == "opencl.sampler_t")
    return {"ocl_sampler", true};

  bool OpenCLName = Name.starts_with("opencl.image");
  auto Image = Name;
  if (OpenCLName) {
    Image.consume_front("opencl.image");
    Image.consume_back("_t");
  } else if (!Image.consume_front("ocl_image")) {
    return {Name.str(), false};
  }

  auto Access = Image.take_back(3);
  if (Access == "_ro" || Access == "_wo" || Access == "_rw")
    Image = Image.drop_back(3);
  else
    Access = {};

  auto Dimension = llvm::StringSwitch<llvm::StringRef>(Image)
                       .Cases("1d", "2d", "3d", Image)
                       .Cases("1d_array", "1darray", "1d_array")
                       .Cases("2d_array", "2darray", "2d_array")
                       .Cases("1d_buffer", "1dbuffer", "1d_buffer")
                       .Default({});
  if (Dimension.empty())
    return {Name.str(), false};

  const bool Legacy = Access.empty();
  if (Legacy)
    Access = Builtin.starts_with("write_image") ? "_wo" : "_ro";
  return {("ocl_image" + Dimension + Access).str(), Legacy};
}

class Parser {
public:
  explicit Parser(llvm::StringRef Name) : Input(Name) {}

  bool parse() {
    Builtin = takeBuiltinName(Input);
    if (Builtin.empty() || Input.empty())
      return false;
    while (!Input.empty()) {
      const Type *Argument = parseType(0);
      if (!Argument)
        return false;
      Arguments.push_back(Argument);
    }
    return true;
  }

  llvm::StringRef builtin() const { return Builtin; }
  llvm::ArrayRef<const Type *> arguments() const { return Arguments; }

private:
  // This bounds recursion for nested pointer and vector types in imported IR.
  static constexpr unsigned MaxTypeDepth = 32;

  const Type *add(std::string Prefix, const Type *Element, bool Substitutable) {
    Types.push_back({std::move(Prefix), Element, Substitutable,
                     Element ? Element->Depth + 1 : 1});
    return &Types.back();
  }

  const Type *record(const Type *NewType) {
    Substitutions.push_back(NewType);
    return NewType;
  }

  const Type *parseSubstitution() {
    if (Input.consume_front("_"))
      return Substitutions.empty() ? nullptr : Substitutions.front();
    unsigned Index;
    if (Input.consumeInteger(36, Index) || !Input.consume_front("_") ||
        Substitutions.empty() || Index >= Substitutions.size() - 1)
      return nullptr;
    return Substitutions[Index + 1];
  }

  const Type *parseNamed() {
    auto Name = takeSourceName(Input);
    if (Name.empty())
      return nullptr;

    auto Opaque = normalizeOpaqueName(Name, Builtin);
    // SPIR 1.2 encoded the unqualified opaque types as builtin types. Their
    // source-name syntax looks substitutable, but legacy encoders skipped them.
    if (Opaque.Legacy)
      LegacyOpaque = true;
    const auto *Named = add(sourceName(Opaque.Name), nullptr, true);
    if (Opaque.Legacy ||
        (LegacyOpaque && (Name == "ocl_sampler" || Name == "ocl_event")))
      return Named;
    return record(Named);
  }

  std::string takeQualifiers() {
    std::string Vendor;
    std::string CV;
    constexpr llvm::StringLiteral CVOrder("rVK");
    while (!Input.empty()) {
      if (CVOrder.contains(Input.front())) {
        CV += Input.front();
        Input = Input.drop_front();
        continue;
      }

      // Parse an address-space qualifier together with const/volatile/restrict.
      // Other vendor qualifiers, such as U7_Atomic, form a nested type.
      auto Rest = Input;
      if (!Rest.consume_front("U") || !Vendor.empty())
        break;
      auto Qualifier = takeSourceName(Rest);
      if (!isSpirAddressSpace(Qualifier))
        break;
      Vendor = "U" + sourceName(Qualifier);
      Input = Rest;
    }
    for (char Qualifier : CVOrder)
      if (llvm::StringRef(CV).contains(Qualifier))
        Vendor += Qualifier;
    return Vendor;
  }

  std::string takeCompoundPrefix() {
    if (Input.consume_front("P"))
      return "P";
    if (Input.consume_front("Dv")) {
      unsigned Width;
      if (Input.consumeInteger(10, Width) || !Input.consume_front("_") ||
          Width == 0)
        return {};
      return "Dv" + std::to_string(Width) + "_";
    }
    auto Qualifiers = takeQualifiers();
    if (!Qualifiers.empty())
      return Qualifiers;
    if (Input.consume_front("U")) {
      auto Qualifier = takeSourceName(Input);
      if (!Qualifier.empty())
        return "U" + sourceName(Qualifier);
    }
    return {};
  }

  const Type *parseType(unsigned Depth) {
    if (Depth == MaxTypeDepth || Input.empty())
      return nullptr;
    if (Input.consume_front("S"))
      return parseSubstitution();
    if (llvm::isDigit(Input.front()))
      return parseNamed();
    if (Input.consume_front("Dh"))
      return add("Dh", nullptr, false);
    if (llvm::StringRef("vwbcahstijlmxynofdegz").contains(Input.front())) {
      auto BuiltinType = Input.take_front(1);
      Input = Input.drop_front(1);
      return add(BuiltinType.str(), nullptr, false);
    }
    auto Prefix = takeCompoundPrefix();
    if (Prefix.empty())
      return nullptr;
    const Type *Element = parseType(Depth + 1);
    if (!Element || Element->Depth == MaxTypeDepth)
      return nullptr;
    return record(add(std::move(Prefix), Element, true));
  }

  llvm::StringRef Input;
  llvm::StringRef Builtin;
  bool LegacyOpaque = false;
  std::deque<Type> Types;
  llvm::SmallVector<const Type *, 8> Substitutions;
  llvm::SmallVector<const Type *, 8> Arguments;
};

inline std::string substitution(unsigned Index) {
  if (Index == 0)
    return "S_";
  constexpr llvm::StringLiteral Digits("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ");
  std::string Number;
  for (--Index; Index != 0; Index /= Digits.size())
    Number += Digits[Index % Digits.size()];
  if (Number.empty())
    Number = "0";
  std::reverse(Number.begin(), Number.end());
  return "S" + Number + "_";
}

class Mangler {
public:
  std::string mangle(const Parser &Signature) {
    std::string Symbol = "_Z" + sourceName(Signature.builtin());
    for (const auto *Argument : Signature.arguments())
      emit(*Argument, Symbol);
    return Symbol;
  }

private:
  // Build uncompressed keys incrementally so syntactically different
  // occurrences of the same type share one substitution in the new ABI.
  const std::string &key(const Type &Argument) {
    auto It = TypeKeys.find(&Argument);
    if (It != TypeKeys.end())
      return It->second;
    auto Key = Argument.Prefix;
    if (Argument.Element)
      Key += key(*Argument.Element);
    return TypeKeys.emplace(&Argument, std::move(Key)).first->second;
  }

  void emit(const Type &Argument, std::string &Symbol) {
    if (!Argument.Substitutable) {
      Symbol += Argument.Prefix;
      return;
    }
    const auto &Key = key(Argument);
    auto It = Substitutions.find(Key);
    if (It != Substitutions.end()) {
      Symbol += substitution(It->second);
      return;
    }
    Symbol += Argument.Prefix;
    if (Argument.Element)
      emit(*Argument.Element, Symbol);
    Substitutions.emplace(Key, Substitutions.size());
  }

  std::map<const Type *, std::string> TypeKeys;
  std::map<std::string, unsigned> Substitutions;
};

inline bool sameType(const llvm::Function &A, const llvm::Function &B) {
  return A.getFunctionType() == B.getFunctionType() && A.getType() == B.getType();
}

inline bool sameABI(const llvm::Function &A, const llvm::Function &B) {
  return sameType(A, B) && A.getCallingConv() == B.getCallingConv();
}

inline bool retargetsSpirCallingConvention(const llvm::Function &Source,
                                           const llvm::Function &Target) {
  return Source.getCallingConv() == llvm::CallingConv::SPIR_FUNC &&
         Target.getCallingConv() == llvm::CallingConv::C;
}

inline void retargetDirectCalls(llvm::Function &Source,
                                const llvm::Function &Target) {
  if (!Source.isDeclaration() || !sameType(Source, Target) ||
      !retargetsSpirCallingConvention(Source, Target))
    return;
  // Keep the canonical builtin name for downstream work-item lowering. An
  // address-taken declaration needs a wrapper to retain its original ABI.
  if (!llvm::all_of(Source.uses(), [&Source](const llvm::Use &Use) {
        auto *Call = llvm::dyn_cast<llvm::CallBase>(Use.getUser());
        return Call && &Call->getCalledOperandUse() == &Use &&
               !Call->isMustTailCall() &&
               Call->getFunctionType() == Source.getFunctionType() &&
               Call->getCallingConv() == llvm::CallingConv::SPIR_FUNC;
      }))
    return;
  for (auto &Use : Source.uses())
    llvm::cast<llvm::CallBase>(Use.getUser())->setCallingConv(llvm::CallingConv::C);
  Source.setCallingConv(llvm::CallingConv::C);
}

inline bool samplerConversion(const Type &Argument, const llvm::Type &Source,
                              const llvm::Type &Target) {
  return Argument.Prefix == "11ocl_sampler" && Source.isIntegerTy(32) &&
         Target.isPointerTy();
}

inline bool canBridgeBuiltin(const llvm::Function &Legacy,
                             const llvm::Function &Target,
                             const Parser &Signature) {
  auto *SourceType = Legacy.getFunctionType();
  auto *TargetType = Target.getFunctionType();
  if (SourceType->isVarArg() || TargetType->isVarArg() ||
      SourceType->getReturnType() != TargetType->getReturnType() ||
      SourceType->getNumParams() != TargetType->getNumParams() ||
      (SourceType != TargetType &&
       SourceType->getNumParams() != Signature.arguments().size()) ||
      Legacy.getAddressSpace() != Target.getAddressSpace())
    return false;

  bool NeedsBridge = retargetsSpirCallingConvention(Legacy, Target);
  if (Legacy.getCallingConv() != Target.getCallingConv() && !NeedsBridge)
    return false;
  for (unsigned I = 0; I < SourceType->getNumParams(); ++I) {
    auto *Source = SourceType->getParamType(I);
    auto *Destination = TargetType->getParamType(I);
    if (Source == Destination)
      continue;
    if (!samplerConversion(*Signature.arguments()[I], *Source, *Destination))
      return false;
    NeedsBridge = true;
  }
  return NeedsBridge;
}

inline void bridgeBuiltin(llvm::Function &Legacy, llvm::Function &Target) {
  auto &Context = Legacy.getContext();
  llvm::IRBuilder<> Builder(
      llvm::BasicBlock::Create(Context, "entry", &Legacy));
  llvm::SmallVector<llvm::Value *, 8> Args;
  for (auto &Arg : Legacy.args()) {
    auto *Type = Target.getFunctionType()->getParamType(Arg.getArgNo());
    Args.push_back(Arg.getType() == Type ? &Arg
                                         : Builder.CreateIntToPtr(&Arg, Type));
  }
  auto *Call = Builder.CreateCall(&Target, Args);
  Call->setCallingConv(Target.getCallingConv());
  Legacy.setLinkage(llvm::GlobalValue::InternalLinkage);
  Legacy.addFnAttr(llvm::Attribute::AlwaysInline);
  if (Target.getReturnType()->isVoidTy())
    Builder.CreateRetVoid();
  else
    Builder.CreateRet(Call);
}

inline std::string mismatch(const llvm::Function &Legacy,
                            llvm::StringRef Target) {
  return ("Incompatible legacy SPIR builtin declaration '" + Legacy.getName() +
          "' for target '" + Target + "'\n")
      .str();
}

inline llvm::Function *declareTarget(llvm::Function &Legacy,
                                     const llvm::Function &Builtin) {
  const auto Name = Builtin.getName();
  if (Legacy.getName() == Name)
    Legacy.setName((Name + ".legacy_abi").str());
  auto *Target = llvm::Function::Create(
      Builtin.getFunctionType(), llvm::GlobalValue::ExternalLinkage,
      Builtin.getAddressSpace(), Name, Legacy.getParent());
  Target->setCallingConv(Builtin.getCallingConv());
  return Target;
}

inline std::string bindDeclaration(llvm::Function &Legacy,
                                   const llvm::Function &Builtin,
                                   const Parser &Signature) {
  auto &Module = *Legacy.getParent();
  const auto Name = Builtin.getName();
  auto *Existing = Module.getNamedValue(Name);
  if (Existing && Existing != &Legacy) {
    auto *Target = llvm::dyn_cast<llvm::Function>(Existing);
    if (!Target)
      return mismatch(Legacy, Name);
    retargetDirectCalls(*Target, Builtin);
    if (!sameABI(*Target, Builtin)) {
      if (!Target->isDeclaration() || !sameType(*Target, Builtin) ||
          !canBridgeBuiltin(*Target, Builtin, Signature))
        return mismatch(Legacy, Name);
      auto *Native = declareTarget(*Target, Builtin);
      bridgeBuiltin(*Target, *Native);
      Existing = Native;
    }
  }
  retargetDirectCalls(Legacy, Builtin);
  const bool Compatible = sameABI(Legacy, Builtin);
  if (!Compatible && !canBridgeBuiltin(Legacy, Builtin, Signature))
    return mismatch(Legacy, Name);
  if (!Compatible) {
    auto *Target = Existing && Existing != &Legacy
                       ? llvm::cast<llvm::Function>(Existing)
                       : declareTarget(Legacy, Builtin);
    bridgeBuiltin(Legacy, *Target);
  } else if (!Existing) {
    Legacy.setName(Name);
  } else if (Existing != &Legacy) {
    Legacy.replaceAllUsesWith(Existing);
    Legacy.eraseFromParent();
  }
  return {};
}

struct TargetMatch {
  const llvm::Function *Function;
  std::string Error;
};
inline TargetMatch findTarget(const llvm::Module &Library,
                              const Parser &Signature,
                              llvm::StringRef Canonical) {
  const auto *Exact = Library.getFunction(Canonical);
  if (Exact && !Exact->isDeclaration())
    return {Exact, {}};

  // A device library can encode equivalent types with different substitution
  // choices. Match the normalized signature, never the LLVM type alone.
  const llvm::Function *Match = nullptr;
  for (const auto &Candidate : Library) {
    auto Name = Candidate.getName();
    if (Candidate.isDeclaration() ||
        takeBuiltinName(Name) != Signature.builtin())
      continue;
    Parser Parsed(Candidate.getName());
    if (!Parsed.parse() || Mangler().mangle(Parsed) != Canonical)
      continue;
    if (Match)
      return {
          nullptr,
          ("Ambiguous legacy SPIR builtin target '" + Canonical + "'\n").str()};
    Match = &Candidate;
  }
  return {Match, {}};
}

inline std::string normalizeDeclaration(llvm::Function &Declaration,
                                        const llvm::Module &Library) {
  const auto *Original = Library.getFunction(Declaration.getName());
  if (Original && !Original->isDeclaration()) {
    retargetDirectCalls(Declaration, *Original);
    if (sameABI(Declaration, *Original))
      return {};
  }
  Parser Signature(Declaration.getName());
  if (!Signature.parse())
    return Original && !Original->isDeclaration()
               ? mismatch(Declaration, Original->getName()) : std::string();
  const auto Canonical = Mangler().mangle(Signature);
  if (Original && !Original->isDeclaration())
    return bindDeclaration(Declaration, *Original, Signature);
  if (Canonical == Declaration.getName())
    return {};
  auto Target = findTarget(Library, Signature, Canonical);
  return Target.Function
             ? bindDeclaration(Declaration, *Target.Function, Signature)
             : std::move(Target.Error);
}

inline std::string normalizeBuiltins(llvm::Module &Module,
                                     const llvm::Module &Library) {
  for (auto &Declaration : llvm::make_early_inc_range(Module)) {
    if (!Declaration.isDeclaration())
      continue;
    auto Error = normalizeDeclaration(Declaration, Library);
    if (!Error.empty())
      return Error;
  }
  return {};
}

} // namespace pocl::spir_abi
#endif
