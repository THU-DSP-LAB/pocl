#include "pocl-ptx-typed-memory.h"

#include <sstream>

namespace pocl::cuda::typed {

namespace {

std::string encode_fence(unsigned scope, TypedFence order, std::string_view guard)
{
    if (order == TypedFence::None) return {};
    const bool sequential = order == TypedFence::Sequential;
    const bool cta = scope == static_cast<unsigned>(AtomicScope::WorkGroup);
    const auto leaf = cta ? "fence_cta___i" : "fence_wide___i";
    const auto code = cta ? unsigned(sequential)
                          : (scope == static_cast<unsigned>(AtomicScope::System)) | (sequential ? 2u : 0u);
    return "    " + std::string(guard) + leaf + " src0=" + std::to_string(code) + '\n';
}

} // namespace

std::string encodeWorkItemFence(TypedFenceOperation operation)
{
    return encode_fence(static_cast<unsigned>(operation.scope), operation.order, {});
}

std::string encodeFence(const TypedAtomicOperation& access, TypedFence order, std::string_view guard)
{
    const auto scope = access.scope == "sm" ? AtomicScope::WorkGroup
        : (access.fence_scope ? AtomicScope::System : AtomicScope::Device);
    return encode_fence(static_cast<unsigned>(scope), order, guard);
}

std::string encodeRmw(const TypedAtomicOperation& access, RmwOperands operands,
                      std::string_view operation)
{
    const bool local = access.address_space == TypedSharedSpace;
    std::ostringstream out;
    out << (local ? "    atoms__v_vvi" : "    atomg__v_vvi")
        << " dst=" << word(operands.result) << ", src0=" << word(operands.address)
        << ", src1=" << word(operands.data) << ", src2=0, mod.atom_op=" << operation
        << ", mod.ldst_length=b" << access.bits;
    if (!local)
        out << ", mod.atom_mem_sem=strong, mod.consistency_scope=" << access.scope
            << ", mod.cache_evict=en";
    out << '\n';
    return out.str();
}

namespace {

struct MemorySemantics {
    unsigned space;
    std::string_view kind;
    std::string_view scope;
};

std::string memory_store(Scalar address, Scalar data, MemorySemantics semantics)
{
    const bool local = semantics.space == TypedSharedSpace;
    std::ostringstream out;
    out << (local ? "    sts___vvi" : "    stg___vvi")
        << " src0=" << word(address) << ", src1=" << word(data)
        << ", src2=0, mod.ldst_length=b" << data.bits;
    if (!local)
        out << ", mod.mem_sem=" << semantics.kind << ", mod.consistency_scope="
            << semantics.scope << ", mod.cache_evict=en";
    out << '\n';
    return out.str();
}

std::string memory_load(Scalar address, Scalar result, MemorySemantics semantics)
{
    const bool local = semantics.space == TypedSharedSpace;
    std::ostringstream out;
    out << (local ? "    lds__v_vi" : "    ldg__vp_vi") << " dst=" << word(result);
    if (!local) out << ", pout0=PT";
    out << ", src0=" << word(address) << ", src1=0, mod.ldst_length=b" << result.bits;
    if (!local)
        out << ", mod.mem_sem=" << semantics.kind << ", mod.consistency_scope="
            << semantics.scope << ", mod.cache_evict=en";
    out << '\n';
    return out.str();
}

} // namespace

std::string encodeStore(const TypedAtomicOperation& access, Scalar address, Scalar data)
{
    // Shared backing is owned by one CTA executor; one aligned store commits the
    // word without reading it or creating an RMW operation in its release chain.
    return memory_store(address, data, {access.address_space, "strong", access.scope});
}

std::string encodeLoad(const TypedAtomicOperation& access, Scalar address, Scalar result)
{
    return memory_load(address, result, {access.address_space, "strong", access.scope});
}

std::string encodeMemoryStore(Scalar address, Scalar data, unsigned space)
{
    return memory_store(address, data, {space, "weak", "sys"});
}

std::string encodeMemoryLoad(Scalar address, Scalar result, unsigned space)
{
    return memory_load(address, result, {space, "weak", "sys"});
}

} // namespace pocl::cuda::typed
