#ifndef POCL_SPIRV_OPTNONE_HH
#define POCL_SPIRV_OPTNONE_HH

#include "devices/spirv.hh"
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace pocl {
namespace spirv {

constexpr uint32_t OptNoneCapability = uint32_t(spv::Capability::OptNoneEXT);
constexpr uint32_t OptNoneControl = 1u << 16;
constexpr uint32_t DontInlineControl = 1u << 1;

struct OptNoneFunction {
  std::string Marker;
  std::string OriginalName;
  std::set<std::string> Symbols, EntryPoints;
};

using OptNoneFunctions = std::map<uint32_t, OptNoneFunction>;

static inline std::string instructionString(const uint32_t *Words,
                                             uint32_t Count) {
  const char *Begin = reinterpret_cast<const char *>(Words);
  const auto *End = static_cast<const char *>(
      std::memchr(Begin, 0, Count * sizeof(uint32_t)));
  return End ? std::string(Begin, End) : std::string();
}

static inline void emitName(std::vector<uint32_t> &Output, uint32_t Id,
                            const std::string &Name) {
  const uint32_t StringWords = (Name.size() + sizeof(uint32_t)) / sizeof(uint32_t);
  Output.push_back(((StringWords + 2) << spv::WordCountShift) |
                    uint32_t(spv::Op::OpName));
  Output.push_back(Id);
  const size_t First = Output.size();
  Output.resize(First + StringWords, 0);
  std::memcpy(Output.data() + First, Name.data(), Name.size());
}

struct OptNoneModule {
  std::map<uint32_t, std::string> Names;
  std::map<uint32_t, std::set<std::string>> Symbols, EntryPoints;
  std::map<uint32_t, std::set<uint32_t>> DecorationGroups;
  OptNoneFunctions Functions;
  bool HasExtension = false;
  size_t InsertNamesAt = 0;

  void inspect(const uint32_t *Inst, uint32_t Count, size_t Offset) {
    const auto Op = spv::Op(Inst[0] & spv::OpCodeMask);
    if (Op == spv::Op::OpExtension && Count > 1)
      HasExtension |= instructionString(Inst + 1, Count - 1) == "SPV_EXT_optnone";
    if (Op == spv::Op::OpName && Count > 2)
      Names[Inst[1]] = instructionString(Inst + 2, Count - 2);
    if (Op == spv::Op::OpEntryPoint && Count > 3) {
      const std::string Name = instructionString(Inst + 3, Count - 3);
      Symbols[Inst[2]].insert(Name);
      EntryPoints[Inst[2]].insert(Name);
    }
    if (Op == spv::Op::OpDecorate && Count > 4 &&
        Inst[2] == uint32_t(spv::Decoration::LinkageAttributes))
      Symbols[Inst[1]].insert(instructionString(Inst + 3, Count - 4));
    if (Op == spv::Op::OpGroupDecorate && Count >= 3)
      DecorationGroups[Inst[1]].insert(Inst + 2, Inst + Count);
    if (Op == spv::Op::OpFunction && Count == 5 && (Inst[3] & OptNoneControl))
      Functions.emplace(Inst[2], OptNoneFunction{});
    if (!InsertNamesAt &&
        (Op == spv::Op::OpDecorate || Op == spv::Op::OpMemberDecorate ||
         Op == spv::Op::OpDecorationGroup ||
         (Op >= spv::Op::OpTypeVoid && Op <= spv::Op::OpTypeForwardPointer)))
      InsertNamesAt = Offset;
  }
};

static inline void emitOptNoneInstruction(std::vector<uint32_t> &Output,
                                           const uint32_t *Inst,
                                           const OptNoneModule &Module) {
  const auto &Functions = Module.Functions;
  const uint32_t Count = Inst[0] >> spv::WordCountShift;
  const auto Op = spv::Op(Inst[0] & spv::OpCodeMask);
  if (Op == spv::Op::OpCapability && Count == 2 && Inst[1] == OptNoneCapability)
    return;
  if (Op == spv::Op::OpExtension && Count > 1 &&
      instructionString(Inst + 1, Count - 1) == "SPV_EXT_optnone")
    return;
  if (Op == spv::Op::OpName && Count > 2 && Functions.count(Inst[1]) &&
      Functions.at(Inst[1]).Symbols.empty())
    return;
  // LLVM-SPIRV 18 requires LinkageAttributes on the target, even
  // when a valid input applies the same decoration through a group.
  if (Op == spv::Op::OpDecorate && Count > 4 &&
      Inst[2] == uint32_t(spv::Decoration::LinkageAttributes)) {
    const auto Group = Module.DecorationGroups.find(Inst[1]);
    if (Group != Module.DecorationGroups.end()) {
      for (uint32_t Target : Group->second) {
        const size_t Start = Output.size();
        Output.insert(Output.end(), Inst, Inst + Count);
        Output[Start + 1] = Target;
      }
      return;
    }
  }
  const size_t Start = Output.size();
  Output.insert(Output.end(), Inst, Inst + Count);
  if (Op == spv::Op::OpFunction && Count == 5 && Functions.count(Inst[2]))
    Output[Start + 3] = (Inst[3] & ~OptNoneControl) | DontInlineControl;
}

static inline bool prepareOptNone(std::vector<uint8_t> &Bytes,
                                   OptNoneFunctions &Functions) {
  constexpr size_t HeaderWords = 5;
  if (Bytes.size() % sizeof(uint32_t) || Bytes.size() < HeaderWords * 4)
    return false;
  std::vector<uint32_t> Words(Bytes.size() / sizeof(uint32_t));
  std::memcpy(Words.data(), Bytes.data(), Bytes.size());
  OptNoneModule Module;
  for (size_t I = HeaderWords; I < Words.size();) {
    const uint32_t Count = Words[I] >> spv::WordCountShift;
    if (!Count || Count > Words.size() - I)
      return false;
    Module.inspect(&Words[I], Count, I);
    I += Count;
  }
  if (!Module.HasExtension)
    return Module.Functions.empty();
  if (!Module.InsertNamesAt && !Module.Functions.empty())
    return false;

  for (const auto &[Group, Targets] : Module.DecorationGroups) {
    const auto Names = Module.Symbols.find(Group);
    if (Names == Module.Symbols.end())
      continue;
    for (uint32_t Target : Targets)
      Module.Symbols[Target].insert(Names->second.begin(), Names->second.end());
  }

  // Preserve arbitrary user names, and choose identifiers absent from OpName.
  for (auto &[Id, Function] : Module.Functions) {
    const auto Symbol = Module.Symbols.find(Id);
    if (Symbol != Module.Symbols.end()) {
      if (Symbol->second.count(""))
        return false;
      Function.Symbols = Symbol->second;
      Function.EntryPoints = Module.EntryPoints[Id];
      continue;
    }
    Function.OriginalName = Module.Names[Id];
    Function.Marker = "__pocl_spirv_optnone_" + std::to_string(Id);
    for (const auto &Name : Module.Names)
      if (Name.second == Function.Marker)
        return false;
    for (const auto &SymbolEntry : Module.Symbols)
      if (SymbolEntry.second.count(Function.Marker))
        return false;
  }

  std::vector<uint32_t> Output(Words.begin(), Words.begin() + HeaderWords);
  for (size_t I = HeaderWords; I < Words.size();) {
    if (I == Module.InsertNamesAt)
      for (const auto &[Id, Function] : Module.Functions)
        if (Function.Symbols.empty())
          emitName(Output, Id, Function.Marker);
    emitOptNoneInstruction(Output, &Words[I], Module);
    I += Words[I] >> spv::WordCountShift;
  }
  Bytes.resize(Output.size() * sizeof(uint32_t));
  std::memcpy(Bytes.data(), Output.data(), Bytes.size());
  Functions = std::move(Module.Functions);
  return true;
}

} // namespace spirv
} // namespace pocl
#endif
