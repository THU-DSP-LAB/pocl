#include "pocl-ptx-typed-scalar-emitter.h"

#include <llvm/Support/Alignment.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/Instructions.h>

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

namespace {

llvm::APInt shift_constant(llvm::APInt value, unsigned amount, unsigned opcode)
{
    switch (opcode) {
    case llvm::Instruction::Shl: return value.shl(amount);
    case llvm::Instruction::AShr: return value.ashr(amount);
    default: return value.lshr(amount);
    }
}

struct FunnelWords {
    std::string low;
    std::string high;
    bool high_window = false;
};

FunnelWords shift_words(Scalar value, bool left)
{
    // A narrow right shift uses the high half so arithmetic sign fill comes
    // from the actual 32-bit operand rather than the zero-extended low half.
    if (value.bits == 32 && !left) return {"RZ", word(value), true};
    return {word(value), word(value, 1)};
}

} // namespace

Scalar ScalarEmitter::shift_left(Scalar source, unsigned amount)
{
    return shift(llvm::Instruction::Shl, source, {source.bits, 0, amount, true});
}

Scalar ScalarEmitter::shift(unsigned opcode, Scalar source, Scalar amount)
{
    require(source.bits == amount.bits && (source.bits == 32 || source.bits == 64));
    if (amount.immediate) {
        require(amount.literal < source.bits);
        if (amount.literal == 0) return source;
        if (source.immediate) {
            const auto bits = shift_constant(llvm::APInt(source.bits, source.literal), amount.literal, opcode);
            return {source.bits, 0, bits.getZExtValue(), true};
        }
    }
    const auto result = allocate(source.bits);
    emit_funnel_shift(result, {in_register(source), amount, opcode});
    return result;
}

void ScalarEmitter::emit_funnel_shift(Scalar result, FunnelShift request)
{
    const auto& value = request.value;
    const bool small = request.amount.immediate && request.amount.literal < 32;
    const auto shift = small ? request.amount : in_register(request.amount);
    const bool left = request.opcode == llvm::Instruction::Shl;
    const auto source = shift_words(value, left);
    const auto sign = request.opcode == llvm::Instruction::AShr ? "s" : "u";
    const auto leaf = small ? "    shf__v_vvi" : "    shf__v_vvv";
    for (unsigned index = 0; index < register_words(value.bits); ++index) {
        out << leaf << " dst=" << word(result, index) << ", src0=" << source.low << ", src1=" << source.high
            << ", src2=" << word(shift) << ", mod.shf_dir=" << (left ? "l" : "r")
            << ", mod.bound_mode=wrap, mod.shf_fmt=" << sign << value.bits
            << ", mod.shf_window=" << (source.high_window || index == 1 ? "hi" : "lo") << '\n';
    }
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

Scalar ScalarEmitter::subtract(Scalar left, Scalar right)
{
    require(left.bits == right.bits && (left.bits == 32 || left.bits == 64));
    if (right.immediate) return add(left, {right.bits, 0, 0 - right.literal, true});
    const auto first = in_register(left);
    const auto result = allocate(left.bits);
    for (unsigned index = 0; index < register_words(left.bits); ++index)
        out << "    iadd3__v_vvv dst=" << word(result, index) << ", src0=" << word(first, index)
            << ", src1=" << word(right, index) << ", omod.src1.src_int_modi=neg, src2=RZ\n";
    if (left.bits == 64) {
        emit_word_compare(first, right, {"lt"});
        out << "    @P0 iadd3__v_viv dst=" << word(result, 1) << ", src0=" << word(result, 1)
            << ", src1=4294967295, src2=RZ\n";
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

Scalar ScalarEmitter::fused_double(Scalar left, Scalar right, Scalar addend)
{
    const auto result = allocate(64);
    const auto first = in_register(left);
    const auto second = in_register(right);
    const auto third = in_register(addend);
    out << "    dfma__v_vvv dst=" << word(result) << ", src0=" << word(first)
        << ", src1=" << word(second) << ", src2=" << word(third) << ", mod.rnd_mode_fp=rne\n";
    return result;
}

Scalar ScalarEmitter::count_bits(Scalar source)
{
    if (source.bits == 1) return source;
    if (source.immediate)
        return {source.bits, 0, llvm::APInt(source.bits, source.literal).popcount(), true};

    const auto result = allocate(source.bits);
    for (unsigned index = 0; index < register_words(source.bits); ++index)
        out << "    popc__v_v dst=" << word(result, index) << ", src0=" << word(source, index) << '\n';
    if (source.bits == 64) {
        out << "    iadd3__v_vvv dst=" << word(result) << ", src0=" << word(result)
            << ", src1=" << word(result, 1) << ", src2=RZ\n";
        out << "    mov__v_i dst=" << word(result, 1) << ", src0=0\n";
    }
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
