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

void ScalarEmitter::emit_left_shift(Scalar destination, Scalar source, unsigned amount)
{
    for (unsigned index = 0; index < register_words(destination.bits); ++index) {
        out << "    shf__v_vvi dst=" << word(destination, index) << ", src0=" << word(source)
            << ", src1=" << word(source, 1) << ", src2=" << amount
            << ", mod.shf_dir=l, mod.bound_mode=wrap, mod.shf_fmt=u" << destination.bits
            << ", mod.shf_window=" << (index == 0 ? "lo" : "hi") << '\n';
    }
}

Scalar ScalarEmitter::shift_left(Scalar source, unsigned amount)
{
    require(amount < source.bits && source.bits > 1);
    if (amount == 0) return source;
    if (source.immediate)
        return {source.bits, 0, llvm::APInt(source.bits, source.literal).shl(amount).getZExtValue(), true};
    const auto destination = allocate(source.bits);
    if (amount < 32) {
        emit_left_shift(destination, source, amount);
        return destination;
    }
    move(Scalar{32, destination.reg}, Scalar{32, 0, 0, true});
    emit_left_shift(Scalar{32, destination.reg + 1}, Scalar{32, source.reg}, amount - 32);
    return destination;
}

Scalar ScalarEmitter::add(Scalar left, Scalar right)
{
    require(left.bits == right.bits && (left.bits == 32 || left.bits == 64));
    if (left.immediate && right.immediate)
        return {left.bits, 0, llvm::APInt(left.bits, left.literal + right.literal).getZExtValue(), true};
    if (left.immediate) return add(right, left);
    const auto result = allocate(left.bits);
    const auto leaf = right.immediate ? "iadd3__v_viv" : "iadd3__v_vvv";
    for (unsigned index = 0; index < register_words(left.bits); ++index)
        out << "    " << leaf << " dst=" << word(result, index) << ", src0=" << word(left, index)
            << ", src1=" << word(right, index) << ", src2=RZ\n";
    if (left.bits == 64) {
        emit_word_compare(result, left, "lt");
        out << "    @P0 iadd3__v_viv dst=" << word(result, 1) << ", src0=" << word(result, 1)
            << ", src1=1, src2=RZ\n";
    }
    return result;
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
