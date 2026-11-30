#ifndef POCL_LLVM_ADDRESS_SPACES_HH
#define POCL_LLVM_ADDRESS_SPACES_HH

#include <llvm/ADT/ArrayRef.h>

#include <string>
#include <utility>

namespace llvm {
class Module;
}

using PoclAddressSpaceMapping = std::pair<unsigned, unsigned>;

bool pocl_llvm_remap_address_spaces(
    llvm::Module &Module, llvm::ArrayRef<PoclAddressSpaceMapping> Mappings,
    std::string &Error);

#endif
