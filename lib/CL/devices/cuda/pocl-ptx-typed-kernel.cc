#include "pocl-ptx-typed-kernel.h"
#include "pocl-ptx-typed-kernel-data.h"
#include "pocl-ptx-typed-control-emitter.h"
#include "pocl-ptx-typed-memory.h"
#include "pocl-ptx-typed-scalar-emitter.h"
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

#include <array>
#include <llvm/Support/MathExtras.h>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace llvm;
using namespace pocl::cuda::typed;
using pocl::cuda::TypedGlobalSpace;
using pocl::cuda::TypedSharedSpace;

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

struct CompareResult {
    Scalar old;
    Scalar success;
};

struct PhiTransfer {
    Scalar destination;
    Scalar source;
};

class Lowering : private ControlEmitter {
    DenseMap<const Value*, Scalar> values;
    DenseMap<const Value*, CompareResult> comparisons;
    std::array<std::vector<Scalar>, 2> phi_temporaries;
    unsigned shared_bytes = 0;
    std::vector<pocl_typed_kernel_argument> arguments;

    Scalar input(const Value* value) override
    {
        if (auto* number = dyn_cast<ConstantInt>(value))
            return constant(value->getType(), number->getZExtValue());
        if (isa<ConstantPointerNull>(value)) return constant(value->getType(), 0);
        if (auto* shared = dyn_cast<GlobalVariable>(value)) return layout_shared(*shared);
        require(values.contains(value));
        return values.lookup(value);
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

    Scalar emit_basic_binary(unsigned opcode, Scalar left, Scalar right)
    {
        require(!left.immediate);
        const auto logical = Instruction::isBitwiseLogicOp(opcode);
        require(logical || (right.immediate && left.bits == 32));
        const auto operand = opcode == Instruction::Sub
            ? Scalar{32, 0, uint32_t(-right.literal), true} : right;
        const auto destination = allocate(left.bits);
        for (unsigned index = 0; index < register_words(left.bits); ++index) {
            out << "    " << binary_leaf(opcode, operand.immediate) << " dst=" << word(destination, index)
                << ", src0=" << word(left, index) << ", src1=" << word(operand, index) << ", src2=RZ";
            if (logical) out << ", imm8=" << bit_lut(opcode);
            out << '\n';
        }
        return destination;
    }

    Scalar binary(const BinaryOperator& instruction)
    {
        const auto left = input(instruction.getOperand(0));
        const auto right = input(instruction.getOperand(1));
        const auto opcode = instruction.getOpcode();
        if (opcode == Instruction::Add && left.bits > 1) return add(left, right);
        if (opcode == Instruction::Shl) {
            require(right.immediate && right.literal < left.bits);
            return shift_left(left, right.literal);
        }
        if (left.immediate && right.immediate)
            return constant(instruction.getType(), evaluate_binary(opcode, left.literal, right.literal));
        return emit_basic_binary(opcode, left, right);
    }

    static bool supported_extension(unsigned source, unsigned destination)
    {
        if (source == 1) return destination == 32 || destination == 64;
        return source == 32 && destination == 64;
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
        case Instruction::ZExt: return supported_extension(source, destination);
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

    Scalar scale_i32(Scalar base, Scalar index, uint32_t scale)
    {
        const auto destination = allocate(base.bits);
        const bool wide = base.bits == 64;
        out << (wide ? "    imad_wide__vp_viv" : "    imad__v_viv");
        out << " dst=" << word(destination) << ", src0=" << word(index)
            << ", src1=" << scale << ", src2=" << word(base) << ", mod.is_signed=unsigned";
        if (wide) out << ", pout0=PT";
        out << '\n';
        return destination;
    }

    Scalar scaled_pointer(Scalar base, const Value& value, uint64_t scale)
    {
        const auto* widened = dyn_cast<ZExtInst>(&value);
        if (widened && widened->getSrcTy()->isIntegerTy(32) && scale <= UINT32_MAX)
            return scale_i32(in_register(base), in_register(input(widened->getOperand(0))), scale);
        auto offset = input(&value);
        require(offset.bits == 64 && llvm::isPowerOf2_64(scale));
        if (base.bits == 32) offset.bits = 32;
        const unsigned shift = llvm::Log2_64(scale);
        return add(base, shift_left(offset, shift));
    }

    Scalar pointer_offset(const GetElementPtrInst& instruction)
    {
        const auto& layout = instruction.getModule()->getDataLayout();
        MapVector<Value*, APInt> offsets;
        APInt fixed(64, 0);
        require(instruction.collectOffset(layout, 64, offsets, fixed) && offsets.size() <= 1);
        const auto base = input(instruction.getPointerOperand());
        const auto addend = base.bits == 32 ? uint32_t(fixed.getZExtValue()) : fixed.getZExtValue();
        const auto fixed_base = addend == 0 ? base : add(base, {base.bits, 0, addend, true});
        if (offsets.empty()) return fixed_base;
        const auto position = offsets.front();
        return scaled_pointer(fixed_base, *position.first, position.second.getZExtValue());
    }

    Scalar intrinsic(const IntrinsicInst& instruction)
    {
        require(instruction.getIntrinsicID() == Intrinsic::nvvm_read_ptx_sreg_tid_x);
        const auto destination = allocate(32);
        out << "    s2r__v_ dst=" << word(destination) << ", mod.sr_id=tid_x, mod.sr_sz=b32\n";
        return destination;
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
        const auto value = in_register(input(instruction.getValueOperand()));
        const auto address = in_register(input(instruction.getPointerOperand()));
        const unsigned space = instruction.getPointerAddressSpace();
        require(space == TypedSharedSpace || space == TypedGlobalSpace);
        require(value.bits == 32 || value.bits == 64);
        require(instruction.getAlign().value() >= value.bits / 8);
        if (!instruction.isAtomic()) {
            out << encodeMemoryStore(address, value, space);
            return;
        }
        const auto access = pocl::cuda::analyzeTypedAtomic(instruction);
        require(access.has_value());
        out << encodeFence(*access, access->before) << encodeStore(*access, address, value);
    }

    Scalar load(const LoadInst& instruction)
    {
        const unsigned space = instruction.getPointerAddressSpace();
        const auto bits = width(instruction.getType());
        require(space == TypedSharedSpace || space == TypedGlobalSpace);
        require(bits == 32 || bits == 64);
        require(instruction.getAlign().value() >= bits / 8);
        const auto address = in_register(input(instruction.getPointerOperand()));
        const auto result = allocate(bits);
        if (!instruction.isAtomic()) {
            out << encodeMemoryLoad(address, result, space);
            return result;
        }
        const auto access = pocl::cuda::analyzeTypedAtomic(instruction);
        require(access.has_value());
        out << encodeFence(*access, access->before) << encodeLoad(*access, address, result)
            << encodeFence(*access, access->after);
        return result;
    }

    Scalar exchange(const AtomicRMWInst& instruction)
    {
        const auto access = pocl::cuda::analyzeTypedAtomic(instruction);
        require(access.has_value());
        const auto address = in_register(input(instruction.getPointerOperand()));
        const auto operand = in_register(input(instruction.getValOperand()));
        const auto destination = allocate(access->bits);
        out << encodeFence(*access, access->before)
            << encodeRmw(*access, {address, operand, destination}, "exch")
            << encodeFence(*access, access->after);
        return destination;
    }

    CompareResult perform_cas(const AtomicCmpXchgInst& instruction)
    {
        const auto access = pocl::cuda::analyzeTypedAtomic(instruction);
        require(access.has_value());
        const auto address = in_register(input(instruction.getPointerOperand()));
        const unsigned bits = access->bits;
        const auto expected = input(instruction.getCompareOperand());
        const auto desired = input(instruction.getNewValOperand());
        const auto pair = allocate(64);
        if (bits == 64) (void)allocate(64);
        const Scalar packed_expected{bits, pair.reg};
        const Scalar packed_desired{bits, pair.reg + register_words(bits)};
        move(packed_expected, expected);
        move(packed_desired, desired);
        const auto old = allocate(bits);
        out << encodeFence(*access, access->before)
            << encodeRmw(*access, {address, packed_expected, old}, "cas");
        compare_equality(old, expected, true);
        out << encodeFence(*access, access->after, access->acquire_on_success ? "@P0 " : "");
        return {old, predicate_value()};
    }

    bool aggregate_phi(const PHINode& phi)
    {
        const auto* tuple = dyn_cast<StructType>(phi.getType());
        if (!tuple) return false;
        require(tuple->getNumElements() == 2 && tuple->getElementType(1)->isIntegerTy(1));
        const auto bits = width(tuple->getElementType(0));
        require(bits == 32 || bits == 64);
        comparisons.try_emplace(&phi, CompareResult{allocate(bits), allocate(1)});
        return true;
    }

    Scalar extract(const ExtractValueInst& instruction)
    {
        const auto* value = instruction.getAggregateOperand();
        require(comparisons.contains(value) && instruction.getIndices().size() == 1);
        const auto compound = comparisons.lookup(value);
        return instruction.getIndices()[0] == 0 ? compound.old : compound.success;
    }

    std::vector<PhiTransfer> phi_transfers(const BasicBlock& source, const BasicBlock& target)
    {
        std::vector<PhiTransfer> transfers;
        for (const auto& phi : target.phis()) {
            if (!flow.live.contains(&phi)) continue;
            const auto* prior = phi.getIncomingValueForBlock(&source);
            if (comparisons.contains(&phi)) {
                require(comparisons.contains(prior));
                const auto result = comparisons.lookup(&phi);
                const auto incoming = comparisons.lookup(prior);
                transfers.push_back({result.old, incoming.old});
                transfers.push_back({result.success, incoming.success});
            } else {
                transfers.push_back({input(&phi), input(prior)});
            }
        }
        return transfers;
    }

    Scalar phi_temporary(unsigned bits, unsigned position)
    {
        auto& bank = phi_temporaries[register_words(bits) - 1];
        if (bank.size() <= position) bank.push_back(allocate(bits == 64 ? 64 : 32));
        return {bits, bank[position].reg};
    }

    void inherit_phi(const BasicBlock& source, const BasicBlock& target) override
    {
        const auto transfers = phi_transfers(source, target);
        if (!flow.cyclic) {
            for (const auto& next : transfers) move(next.destination, next.source);
            return;
        }

        // At loop edges two simultaneous PHIs can exchange each other's
        // previous values. Stage all inputs before updating any destination.
        std::array<unsigned, 2> positions{};
        std::vector<PhiTransfer> commit;
        for (const auto& next : transfers) {
            const unsigned bits = next.destination.bits;
            const auto saved = phi_temporary(bits, positions[register_words(bits) - 1]++);
            move(saved, next.source);
            commit.push_back({next.destination, saved});
        }
        for (const auto& next : commit) move(next.destination, next.source);
    }

    void lower_memory(const Instruction& instruction)
    {
        if (auto* op = dyn_cast<StoreInst>(&instruction)) store(*op);
        else if (auto* op = dyn_cast<AtomicRMWInst>(&instruction))
            values.try_emplace(op, exchange(*op));
        else if (auto* op = dyn_cast<AtomicCmpXchgInst>(&instruction))
            comparisons.try_emplace(op, perform_cas(*op));
        else if (auto* op = dyn_cast<LoadInst>(&instruction))
            values.try_emplace(op, load(*op));
        else if (auto* op = dyn_cast<FenceInst>(&instruction)) {
            const auto fence = pocl::cuda::analyzeTypedWorkItemFence(*op);
            require(fence.has_value());
            out << encodeWorkItemFence(*fence);
        } else
            throw UnsupportedShape{};
    }

    void lower(const Instruction& instruction) override
    {
        if (auto* op = dyn_cast<BinaryOperator>(&instruction))
            values.try_emplace(op, binary(*op));
        else if (auto* op = dyn_cast<CastInst>(&instruction))
            values.try_emplace(op, cast(*op));
        else if (auto* op = dyn_cast<ICmpInst>(&instruction))
            values.try_emplace(op, compare(*op));
        else if (auto* op = dyn_cast<SelectInst>(&instruction))
            values.try_emplace(op, select(*op));
        else if (auto* op = dyn_cast<ExtractValueInst>(&instruction))
            values.try_emplace(op, extract(*op));
        else if (auto* op = dyn_cast<GetElementPtrInst>(&instruction))
            values.try_emplace(op, pointer_offset(*op));
        else if (auto* op = dyn_cast<IntrinsicInst>(&instruction))
            values.try_emplace(op, intrinsic(*op));
        else if (!isa<PHINode>(instruction))
            lower_memory(instruction);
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
    explicit Lowering(ControlFlow plan) : ControlEmitter(std::move(plan)) {}
    TypedArtifact emit(const Function& kernel)
    {
        require(kernel.getReturnType()->isVoidTy());
        out << ".gpidl 0.6\n.kernel " << kernel.getName().str() << '\n';
        parameters(kernel);
        for (const auto* block : flow.order)
            for (const auto& phi : block->phis())
                if (flow.live.contains(&phi) && !aggregate_phi(phi))
                    values.try_emplace(&phi, allocate(width(phi.getType())));
        emit_cfg();
        return {kernel.getName().str(), text(), std::move(arguments), shared_bytes};
    }
};

pocl::cuda::TypedKernels select_target_kernels(const llvm::Module& module)
{
    auto kernels = pocl::cuda::TypedKernels(new pocl_typed_kernels);
    for (const auto& kernel : module) {
        if (kernel.isDeclaration() || kernel.getCallingConv() != llvm::CallingConv::SPIR_KERNEL)
            continue;
        try {
            if (!pocl::cuda::needsTypedMemoryOrder(kernel)) continue;
            auto plan = planControlFlow(kernel);
            if (plan) kernels->entries.push_back(Lowering(std::move(*plan)).emit(kernel));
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
