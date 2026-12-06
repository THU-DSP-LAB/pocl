#include "pocl-ptx-typed-kernel.h"
#include "pocl-ptx-typed-kernel-data.h"
#include "pocl-ptx-typed-atomic-contract.h"
#include "pocl-ptx-typed-scalar.h"
#include <CL/cl.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/IntrinsicsNVPTX.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace llvm;
using pocl::cuda::TypedGlobalSpace;
using pocl::cuda::TypedSharedSpace;
using pocl::cuda::TypedAtomicOperation;

using namespace pocl::cuda::typed;

std::string binary_leaf(unsigned opcode, bool immediate)
{
    switch (opcode) {
    case Instruction::Xor:
    case Instruction::Or:
    case Instruction::And:
        return immediate ? "lop3__v_vivi" : "lop3__v_vvvi";
    case Instruction::Add:
    case Instruction::Sub:
        return "iadd3__v_viv";
    default:
        throw UnsupportedShape{};
    }
}

uint64_t evaluate_binary(unsigned opcode, uint64_t left, uint64_t right)
{
    switch (opcode) {
    case Instruction::Xor: return left ^ right;
    case Instruction::Or: return left | right;
    case Instruction::And: return left & right;
    case Instruction::Add: return left + right;
    case Instruction::Sub: return left - right;
    default: throw UnsupportedShape{};
    }
}

class Lowering {
    std::ostringstream out;
    DenseMap<const Value*, Scalar> values;
    unsigned registers = 0;
    unsigned shared_bytes = 0;
    std::vector<pocl_typed_kernel_argument> arguments;

    Scalar allocate(unsigned bits)
    {
        const auto words = register_words(bits);
        registers = alignTo(registers, words);
        const unsigned base = registers;
        registers += words;
        require(registers <= 255);
        return {bits, base};
    }

    Scalar input(const Value* value)
    {
        if (auto* number = dyn_cast<ConstantInt>(value))
            return constant(value->getType(), number->getZExtValue());
        if (isa<ConstantPointerNull>(value)) return constant(value->getType(), 0);
        if (auto* shared = dyn_cast<GlobalVariable>(value)) return layout_shared(*shared);
        require(values.contains(value));
        return values.lookup(value);
    }

    void move(Scalar destination, Scalar source, const std::string& guard = {})
    {
        for (unsigned index = 0; index < register_words(destination.bits); ++index) {
            out << "    " << guard;
            out << (source.immediate ? "mov__v_i" : "mov__v_v");
            out << " dst=" << word(destination, index) << ", src0=" << word(source, index) << '\n';
        }
    }

    Scalar in_register(Scalar source)
    {
        if (!source.immediate) return source;
        const auto reg = allocate(source.bits);
        move(reg, source);
        return reg;
    }

    static unsigned bit_lut(unsigned opcode)
    {
        switch (opcode) {
        case Instruction::And: return 192;
        case Instruction::Or: return 252;
        case Instruction::Xor: return 60;
        default: throw UnsupportedShape{};
        }
    }

    Scalar binary(const BinaryOperator& instruction)
    {
        const auto left = input(instruction.getOperand(0));
        const auto right = input(instruction.getOperand(1));
        const auto opcode = instruction.getOpcode();
        if (left.immediate && right.immediate)
            return constant(instruction.getType(), evaluate_binary(opcode, left.literal, right.literal));
        require(!left.immediate);
        const bool logical = instruction.isBitwiseLogicOp();
        require(logical || (right.immediate && left.bits == 32));
        const auto destination = allocate(left.bits);
        for (unsigned index = 0; index < register_words(left.bits); ++index) {
            out << "    " << binary_leaf(opcode, right.immediate) << " dst=" << word(destination, index)
                << ", src0=" << word(left, index) << ", src1=";
            if (opcode == Instruction::Sub)
                out << static_cast<uint32_t>(-right.literal);
            else
                out << word(right, index);
            out << ", src2=RZ";
            if (logical) out << ", imm8=" << bit_lut(opcode);
            out << '\n';
        }
        return destination;
    }

    static bool supported_cast(const CastInst& instruction, unsigned source, unsigned destination)
    {
        switch (instruction.getOpcode()) {
        case Instruction::BitCast:
        case Instruction::PtrToInt:
        case Instruction::IntToPtr:
            return source == destination;
        case Instruction::AddrSpaceCast:
            return instruction.getSrcTy()->getPointerAddressSpace() == TypedGlobalSpace &&
                   instruction.getDestTy()->getPointerAddressSpace() == 0;
        case Instruction::Trunc: return source == 64 && destination == 32;
        case Instruction::ZExt: return (source == 32 && destination == 64) ||
                                      (source == 1 && (destination == 32 || destination == 64));
        default: return false;
        }
    }

    Scalar cast(const CastInst& instruction)
    {
        const auto source = input(instruction.getOperand(0));
        const auto bits = width(instruction.getType());
        require(supported_cast(instruction, source.bits, bits));
        if (source.immediate) return constant(instruction.getType(), source.literal);
        if (source.bits >= bits || register_words(source.bits) == register_words(bits))
            return {bits, source.reg};
        const auto destination = allocate(64);
        move(destination, source);
        return destination;
    }

    Scalar pointer_offset(const GetElementPtrInst& instruction)
    {
        const auto& layout = instruction.getModule()->getDataLayout();
        MapVector<Value*, APInt> variable_offsets;
        APInt constant_offset(64, 0);
        require(instruction.collectOffset(layout, 64, variable_offsets, constant_offset) &&
                constant_offset.isZero() && variable_offsets.size() == 1);
        const auto position = variable_offsets.front();
        const auto* widened = dyn_cast<ZExtInst>(position.first);
        require(widened && widened->getSrcTy()->isIntegerTy(32) && position.second.isIntN(32));
        const auto index = input(widened->getOperand(0));
        const auto base = in_register(input(instruction.getPointerOperand()));
        const auto destination = allocate(base.bits);
        const bool wide = base.bits == 64;
        out << (wide ? "    imad_wide__vp_viv" : "    imad__v_viv");
        out << " dst=" << word(destination) << ", src0=" << word(index)
            << ", src1=" << position.second.getZExtValue() << ", src2=" << word(base)
            << ", mod.is_signed=unsigned";
        if (wide) out << ", pout0=PT";
        out << '\n';
        return destination;
    }

    Scalar intrinsic(const IntrinsicInst& instruction)
    {
        require(instruction.getIntrinsicID() == Intrinsic::nvvm_read_ptx_sreg_tid_x);
        const auto destination = allocate(32);
        out << "    s2r__v_ dst=" << word(destination) << ", mod.sr_id=tid_x, mod.sr_sz=b32\n";
        return destination;
    }

    void emit_word_compare(Scalar left, Scalar right, std::string_view operation)
    {
        out << (right.immediate ? "    isetp__p_vip" : "    isetp__p_vvp")
            << " pout0=P0, src0=" << word(left) << ", src1=" << word(right)
            << ", pin0=PT, mod.int_cmp_type=" << operation
            << ", mod.pred_comb=and, mod.is_signed=unsigned\n";
    }

    void compare_equality(Scalar left, Scalar right, bool equal)
    {
        const auto operation = equal ? "eq" : "ne";
        emit_word_compare(left, right, operation);
        if (left.bits != 64) return;
        out << (right.immediate ? "    isetp__p_vip" : "    isetp__p_vvp")
            << " pout0=P0, src0=" << word(left, 1) << ", src1=" << word(right, 1)
            << ", pin0=P0, mod.int_cmp_type=" << operation
            << ", mod.pred_comb=" << (equal ? "and" : "or") << ", mod.is_signed=unsigned\n";
    }

    void set_predicate(Scalar value)
    {
        require(value.bits == 1);
        out << "    isetp__p_vip pout0=P0, src0=" << (value.immediate ? "RZ" : word(value))
            << ", src1=" << (value.immediate ? word(value) : "0")
            << ", pin0=PT, mod.int_cmp_type=ne, mod.pred_comb=and, mod.is_signed=unsigned\n";
    }

    Scalar predicate_value()
    {
        const auto result = allocate(1);
        out << "    @P0 mov__v_i dst=" << word(result) << ", src0=1\n";
        out << "    @!P0 mov__v_i dst=" << word(result) << ", src0=0\n";
        return result;
    }

    Scalar compare(const ICmpInst& instruction)
    {
        const auto left = input(instruction.getOperand(0));
        const auto right = input(instruction.getOperand(1));
        const auto condition = instruction.getPredicate();
        if (left.immediate && right.immediate)
            return constant(instruction.getType(),
                            ICmpInst::compare(APInt(left.bits, left.literal),
                                             APInt(right.bits, right.literal), condition));
        require(!left.immediate);
        if (condition == CmpInst::ICMP_EQ || condition == CmpInst::ICMP_NE) {
            compare_equality(left, right, condition == CmpInst::ICMP_EQ);
            return predicate_value();
        }
        require(condition == CmpInst::ICMP_SLT && right.immediate &&
                (left.bits == 32 || (left.bits == 64 && right.literal == 0)));
        out << "    isetp__p_vip pout0=P0, src0=" << word(left, left.bits == 64 ? 1 : 0)
            << ", src1=" << word(right)
            << ", pin0=PT, mod.int_cmp_type=lt, mod.pred_comb=and, mod.is_signed=signed\n";
        return predicate_value();
    }

    Scalar select(const SelectInst& instruction)
    {
        const auto condition = input(instruction.getCondition());
        const auto yes = input(instruction.getTrueValue());
        const auto no = input(instruction.getFalseValue());
        if (condition.immediate) return condition.literal ? yes : no;
        const auto destination = allocate(width(instruction.getType()));
        set_predicate(condition);
        move(destination, yes, "@P0 ");
        move(destination, no, "@!P0 ");
        return destination;
    }

    void store(const StoreInst& instruction)
    {
        require(!instruction.isAtomic());
        const auto value = in_register(input(instruction.getValueOperand()));
        const auto address = in_register(input(instruction.getPointerOperand()));
        const unsigned space = instruction.getPointerAddressSpace();
        require(space == TypedSharedSpace || space == TypedGlobalSpace);
        require(instruction.getAlign().value() >= value.bits / 8);
        require(value.bits == 32 || value.bits == 64);
        const bool local = space == TypedSharedSpace;
        out << (local ? "    sts___vvi" : "    stg___vvi");
        out << " src0=" << word(address) << ", src1=" << word(value)
            << ", src2=0, mod.ldst_length=b" << value.bits;
        if (!local)
            out << ", mod.mem_sem=weak, mod.consistency_scope=sys, mod.cache_evict=en";
        out << '\n';
    }

    std::string fence(TypedAtomicOperation operation) const
    {
        return operation.scope == "sm" ? "    fence_cta___i src0=0\n" :
            "    fence_wide___i src0=" + std::to_string(operation.fence_code) + "\n";
    }

    Scalar exchange(const AtomicRMWInst& instruction)
    {
        const auto access = pocl::cuda::analyzeTypedExchange(instruction);
        require(access.has_value());
        const auto operation = *access;
        const auto address = in_register(input(instruction.getPointerOperand()));
        const auto operand = in_register(input(instruction.getValOperand()));
        const auto destination = allocate(operation.bits);
        const bool local = operation.address_space == TypedSharedSpace;
        out << fence(operation) << (local ? "    atoms__v_vvi" : "    atomg__v_vvi")
            << " dst=" << word(destination) << ", src0=" << word(address)
            << ", src1=" << word(operand) << ", src2=0, mod.atom_op=exch, mod.ldst_length=b"
            << operation.bits;
        if (!local)
            out << ", mod.atom_mem_sem=strong, mod.consistency_scope=" << operation.scope
                << ", mod.cache_evict=en";
        out << '\n' << fence(operation);
        return destination;
    }

    void inherit_phi(const BasicBlock& predecessor, const BasicBlock& successor)
    {
        for (const auto& phi : successor.phis())
            move(input(&phi), input(phi.getIncomingValueForBlock(&predecessor)));
    }

    void emit_body(const BasicBlock& block)
    {
        for (const auto& instruction : block)
            if (!instruction.isTerminator()) lower(instruction);
    }

    void emit_arm(const BasicBlock& arm, const BasicBlock& merge)
    {
        require(arm.phis().empty());
        emit_body(arm);
        inherit_phi(arm, merge);
    }

    void emit_diamond(const BranchInst& head)
    {
        require(head.isConditional());
        const auto& taken = *head.getSuccessor(0);
        const auto& other = *head.getSuccessor(1);
        const auto* merge = taken.getUniqueSuccessor();
        require(merge && &taken != &other && merge == other.getUniqueSuccessor() &&
                &taken != merge && &other != merge && head.getParent() != merge &&
                isa<ReturnInst>(merge->getTerminator()) &&
                taken.getSinglePredecessor() == head.getParent() &&
                other.getSinglePredecessor() == head.getParent());
        set_predicate(input(head.getCondition()));
        out << "    mset___x_p dst=UR0, src0=P0, mod.mask_op=and\n";
        out << "    mbz__i target=other_arm\n";
        emit_arm(taken, *merge);
        out << "other_arm:\n";
        out << "    mset___x_x dst=URZ, src0=UR0, mod.mask_op=andn2\n";
        out << "    mbz__i target=join_arms\n";
        emit_arm(other, *merge);
        out << "join_arms:\n";
        out << "    mset___x_x dst=URZ, src0=UR0, mod.mask_op=nop\n";
        emit_body(*merge);
    }

    void lower(const Instruction& instruction)
    {
        if (auto* op = dyn_cast<BinaryOperator>(&instruction))
            values.try_emplace(op, binary(*op));
        else if (auto* op = dyn_cast<CastInst>(&instruction))
            values.try_emplace(op, cast(*op));
        else if (auto* op = dyn_cast<ICmpInst>(&instruction))
            values.try_emplace(op, compare(*op));
        else if (auto* op = dyn_cast<SelectInst>(&instruction))
            values.try_emplace(op, select(*op));
        else if (auto* op = dyn_cast<StoreInst>(&instruction))
            store(*op);
        else if (auto* op = dyn_cast<AtomicRMWInst>(&instruction))
            values.try_emplace(op, exchange(*op));
        else if (auto* op = dyn_cast<GetElementPtrInst>(&instruction))
            values.try_emplace(op, pointer_offset(*op));
        else if (auto* op = dyn_cast<IntrinsicInst>(&instruction))
            values.try_emplace(op, intrinsic(*op));
        else
            require(isa<PHINode>(instruction));
    }

    Scalar layout_shared(const GlobalVariable& variable)
    {
        if (values.contains(&variable)) return values.lookup(&variable);
        require(variable.getAddressSpace() == TypedSharedSpace && variable.hasLocalLinkage() &&
                variable.hasInitializer() && isa<UndefValue>(variable.getInitializer()));
        const auto& layout = variable.getParent()->getDataLayout();
        const auto alignment = layout.getValueOrABITypeAlignment(variable.getAlign(),
                                                                  variable.getValueType());
        const auto offset = alignTo(static_cast<uint64_t>(shared_bytes), alignment);
        const auto size = layout.getTypeAllocSize(variable.getValueType());
        require(!size.isScalable() && offset <= UINT32_MAX &&
                size.getFixedValue() <= UINT32_MAX - offset);
        const auto location = constant(variable.getType(), offset);
        values.insert({&variable, location});
        shared_bytes = offset + size.getFixedValue();
        return location;
    }

    void parameters(const Function& kernel)
    {
        for (const auto& arg : kernel.args()) {
            if (arg.use_empty()) continue;
            const auto* pointer = dyn_cast<PointerType>(arg.getType());
            require(!pointer || pointer->getAddressSpace() == TypedGlobalSpace);
            const unsigned bits = width(arg.getType());
            require(bits == 32 || bits == 64);
            const unsigned index = arg.getArgNo();
            const auto location = allocate(bits);
            values.insert({&arg, location});
            arguments.push_back({index, bits / 8});
            out << "    ldc__v_vi dst=" << word(location) << ", src0=RZ, src1="
                << index * POCL_TYPED_C0_SLOT_BYTES << ", mod.ldst_length=b" << bits << '\n';
        }
    }

public:
    TypedArtifact emit(const Function& kernel)
    {
        require(kernel.getReturnType()->isVoidTy());
        out << ".gpidl 0.6\n.kernel " << kernel.getName().str() << '\n';
        parameters(kernel);
        for (const auto& block : kernel)
            for (const auto& phi : block.phis())
                values.try_emplace(&phi, allocate(width(phi.getType())));
        require(kernel.size() == 4);
        const auto& entry = kernel.getEntryBlock();
        emit_body(entry);
        const auto* head = dyn_cast<BranchInst>(entry.getTerminator());
        require(head);
        emit_diamond(*head);
        out << "    exit__u\n.end\n";
        return {kernel.getName().str(), out.str(), std::move(arguments), shared_bytes};
    }
};

pocl::cuda::TypedKernels select_target_kernels(const llvm::Module& module)
{
    auto kernels = pocl::cuda::TypedKernels(new pocl_typed_kernels);
    for (const auto& kernel : module) {
        if (kernel.isDeclaration() || kernel.getCallingConv() != llvm::CallingConv::SPIR_KERNEL)
            continue;
        try {
            if (pocl::cuda::containsMixedTypedExchange(kernel))
                kernels->entries.push_back(Lowering().emit(kernel));
        } catch (const UnsupportedShape&) {
            // The existing PTX compiler owns source outside this lowering contract.
        }
    }
    return kernels;
}
} // namespace

pocl::cuda::TypedLoweringResult pocl::cuda::lowerTypedKernels(const llvm::Module& module)
{
    try {
        return {CL_SUCCESS, select_target_kernels(module)};
    } catch (const std::bad_alloc&) {
        return {CL_OUT_OF_HOST_MEMORY, {}};
    }
}
