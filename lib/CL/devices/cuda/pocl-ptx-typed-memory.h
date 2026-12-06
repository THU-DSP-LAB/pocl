#ifndef POCL_PTX_TYPED_MEMORY_H
#define POCL_PTX_TYPED_MEMORY_H

#include "pocl-ptx-typed-scalar.h"
#include "pocl-ptx-typed-fence-ir.h"

#include <string>
#include <string_view>

namespace pocl::cuda::typed {

std::string encodeWorkItemFence(TypedFenceOperation operation);

struct RmwOperands {
    Scalar address;
    Scalar data;
    Scalar result;
};

std::string encodeFence(const TypedAtomicOperation& access, TypedFence order,
                        std::string_view guard = {});
std::string encodeRmw(const TypedAtomicOperation& access, RmwOperands operands,
                      std::string_view operation);
std::string encodeStore(const TypedAtomicOperation& access, Scalar address, Scalar data);
std::string encodeLoad(const TypedAtomicOperation& access, Scalar address, Scalar result);
std::string encodeMemoryStore(Scalar address, Scalar data, unsigned space);
std::string encodeMemoryLoad(Scalar address, Scalar result, unsigned space);

} // namespace pocl::cuda::typed

#endif
