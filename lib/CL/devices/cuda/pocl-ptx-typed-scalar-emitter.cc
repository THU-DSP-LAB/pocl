#include "pocl-ptx-typed-scalar-emitter.h"

#include <llvm/Support/Alignment.h>

namespace pocl::cuda::typed {

Scalar ScalarEmitter::allocate(unsigned bits)
{
    const auto words = register_words(bits);
    registers = llvm::alignTo(registers, words);
    const unsigned base = registers;
    registers += words;
    require(registers <= 255);
    return {bits, base};
}

void ScalarEmitter::move(Scalar destination, Scalar source, const std::string& guard)
{
    for (unsigned index = 0; index < register_words(destination.bits); ++index) {
        out << "    " << guard;
        out << (source.immediate ? "mov__v_i" : "mov__v_v");
        out << " dst=" << word(destination, index) << ", src0=" << word(source, index) << '\n';
    }
}

Scalar ScalarEmitter::in_register(Scalar source)
{
    if (!source.immediate) return source;
    const auto reg = allocate(source.bits);
    move(reg, source);
    return reg;
}

void ScalarEmitter::emit_word_compare(Scalar left, Scalar right, std::string_view operation)
{
    out << (right.immediate ? "    isetp__p_vip" : "    isetp__p_vvp")
        << " pout0=P0, src0=" << word(left) << ", src1=" << word(right)
        << ", pin0=PT, mod.int_cmp_type=" << operation
        << ", mod.pred_comb=and, mod.is_signed=unsigned\n";
}

void ScalarEmitter::compare_equality(Scalar left, Scalar right, bool equal)
{
    const auto operation = equal ? "eq" : "ne";
    emit_word_compare(left, right, operation);
    if (left.bits != 64) return;
    out << (right.immediate ? "    isetp__p_vip" : "    isetp__p_vvp")
        << " pout0=P0, src0=" << word(left, 1) << ", src1=" << word(right, 1)
        << ", pin0=P0, mod.int_cmp_type=" << operation
        << ", mod.pred_comb=" << (equal ? "and" : "or") << ", mod.is_signed=unsigned\n";
}

void ScalarEmitter::set_predicate(Scalar value)
{
    require(value.bits == 1);
    out << "    isetp__p_vip pout0=P0, src0=" << (value.immediate ? "RZ" : word(value))
        << ", src1=" << (value.immediate ? word(value) : "0")
        << ", pin0=PT, mod.int_cmp_type=ne, mod.pred_comb=and, mod.is_signed=unsigned\n";
}

Scalar ScalarEmitter::predicate_value()
{
    const auto result = allocate(1);
    out << "    @P0 mov__v_i dst=" << word(result) << ", src0=1\n";
    out << "    @!P0 mov__v_i dst=" << word(result) << ", src0=0\n";
    return result;
}

} // namespace pocl::cuda::typed
