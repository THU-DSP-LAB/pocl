#include "pocl-ptx-typed-scalar-emitter.h"

#include <llvm/Support/Alignment.h>
#include <llvm/IR/IntrinsicsNVPTX.h>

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
        emit_word_compare(result, left, {"lt"});
        out << "    @P0 iadd3__v_viv dst=" << word(result, 1) << ", src0=" << word(result, 1)
            << ", src1=1, src2=RZ\n";
    }
    return result;
}

Scalar ScalarEmitter::multiply(Scalar left, Scalar right)
{
    require(left.bits == right.bits && (left.bits == 32 || left.bits == 64));
    if (left.immediate && right.immediate)
        return {left.bits, 0, llvm::APInt(left.bits, left.literal * right.literal).getZExtValue(), true};
    const auto first = in_register(left);
    const auto second = in_register(right);
    const auto result = allocate(left.bits);
    if (left.bits == 32) {
        out << "    imad__v_vvv dst=" << word(result) << ", src0=" << word(first)
            << ", src1=" << word(second) << ", src2=RZ, mod.is_signed=unsigned\n";
        return result;
    }
    out << "    imad_wide__vp_vvv dst=" << word(result) << ", pout0=PT, src0=" << word(first)
        << ", src1=" << word(second) << ", src2=RZ, mod.is_signed=unsigned\n";
    out << "    imad__v_vvv dst=" << word(result, 1) << ", src0=" << word(first, 1)
        << ", src1=" << word(second) << ", src2=" << word(result, 1) << ", mod.is_signed=unsigned\n";
    out << "    imad__v_vvv dst=" << word(result, 1) << ", src0=" << word(first)
        << ", src1=" << word(second, 1) << ", src2=" << word(result, 1) << ", mod.is_signed=unsigned\n";
    return result;
}

Scalar ScalarEmitter::special_register(unsigned intrinsic)
{
    using namespace llvm::Intrinsic;
    require(intrinsic == nvvm_read_ptx_sreg_tid_x || intrinsic == nvvm_read_ptx_sreg_ctaid_x);
    const auto destination = allocate(32);
    const auto source = intrinsic == nvvm_read_ptx_sreg_tid_x ? "tid_x" : "ctaid_x";
    out << "    s2r__v_ dst=" << word(destination) << ", mod.sr_id=" << source << ", mod.sr_sz=b32\n";
    return destination;
}

void ScalarEmitter::emit_word_compare(Scalar left, Scalar right, Comparison comparison)
{
    out << (right.immediate ? "    isetp__p_vip" : "    isetp__p_vvp")
        << " pout0=P0, src0=" << word(left, comparison.word_index)
        << ", src1=" << word(right, comparison.word_index)
        << ", pin0=" << (comparison.use_predicate ? "P0" : "PT")
        << ", mod.int_cmp_type=" << comparison.operation
        << ", mod.pred_comb=" << comparison.combination << ", mod.is_signed=unsigned\n";
}

void ScalarEmitter::compare_equality(Scalar left, Scalar right, bool equal)
{
    const auto operation = equal ? "eq" : "ne";
    emit_word_compare(left, right, {operation});
    if (left.bits == 64)
        emit_word_compare(left, right, {operation, equal ? "and" : "or", true, 1});
}

void ScalarEmitter::compare_unsigned_less(Scalar left, Scalar right)
{
    emit_word_compare(left, right, {"lt"});
    if (left.bits == 64) {
        emit_word_compare(left, right, {"eq", "and", true, 1});
        emit_word_compare(left, right, {"lt", "or", true, 1});
    }
}

void ScalarEmitter::compare_signed_less(Scalar left, Scalar right)
{
    require(right.immediate && (left.bits == 32 || (left.bits == 64 && right.literal == 0)));
    out << "    isetp__p_vip pout0=P0, src0=" << word(left, left.bits == 64 ? 1 : 0)
        << ", src1=" << word(right)
        << ", pin0=PT, mod.int_cmp_type=lt, mod.pred_comb=and, mod.is_signed=signed\n";
}

Scalar ScalarEmitter::extend_signed_word(Scalar input)
{
    require(input.bits == 32);
    if (input.immediate)
        return {64, 0, llvm::APInt(32, input.literal).sext(64).getZExtValue(), true};
    const auto destination = allocate(64);
    move(destination, input);
    compare_signed_less(input, {32, 0, 0, true});
    move({32, destination.reg + 1}, {32, 0, UINT32_MAX, true}, "@P0 ");
    return destination;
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
