#ifndef POCL_PTX_TYPED_SCALAR_EMITTER_H
#define POCL_PTX_TYPED_SCALAR_EMITTER_H

#include "pocl-ptx-typed-scalar.h"

#include <sstream>
#include <string>
#include <string_view>

namespace pocl::cuda::typed {

class ScalarEmitter {
    unsigned registers = 0;
    struct FunnelShift {
        Scalar value;
        Scalar amount;
        unsigned opcode;
    };
    void emit_funnel_shift(Scalar result, FunnelShift request);
    struct Comparison {
        std::string_view operation;
        std::string_view combination = "and";
        bool use_predicate = false;
        unsigned word_index = 0;
    };

    void emit_word_compare(Scalar left, Scalar right, Comparison comparison);

protected:
    std::ostringstream out;
    Scalar allocate(unsigned bits);
    void move(Scalar destination, Scalar source, const std::string& guard = {});
    Scalar in_register(Scalar source);
    Scalar shift_left(Scalar source, unsigned amount);
    Scalar shift(unsigned opcode, Scalar source, Scalar amount);
    Scalar add(Scalar left, Scalar right);
    Scalar subtract(Scalar left, Scalar right);
    Scalar multiply(Scalar left, Scalar right);
    Scalar fused_double(Scalar left, Scalar right, Scalar addend);
    Scalar count_bits(Scalar source);
    Scalar special_register(unsigned intrinsic);
    Scalar extend_signed_word(Scalar input);
    void compare_unsigned_less(Scalar left, Scalar right);
    void compare_signed_less(Scalar left, Scalar right);
    void set_predicate(Scalar value);
    Scalar predicate_value();
    void compare_equality(Scalar left, Scalar right, bool equal);
    std::string text() const { return out.str(); }
};

} // namespace pocl::cuda::typed

#endif
