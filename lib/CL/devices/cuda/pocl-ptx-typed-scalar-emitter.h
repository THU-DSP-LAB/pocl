#ifndef POCL_PTX_TYPED_SCALAR_EMITTER_H
#define POCL_PTX_TYPED_SCALAR_EMITTER_H

#include "pocl-ptx-typed-scalar.h"

#include <sstream>
#include <string>
#include <string_view>

namespace pocl::cuda::typed {

class ScalarEmitter {
    unsigned registers = 0;
    void emit_left_shift(Scalar destination, Scalar source, unsigned amount);
    void emit_word_compare(Scalar left, Scalar right, std::string_view operation);

protected:
    std::ostringstream out;
    Scalar allocate(unsigned bits);
    void move(Scalar destination, Scalar source, const std::string& guard = {});
    Scalar in_register(Scalar source);
    Scalar shift_left(Scalar source, unsigned amount);
    Scalar add(Scalar left, Scalar right);
    void set_predicate(Scalar value);
    Scalar predicate_value();
    void compare_equality(Scalar left, Scalar right, bool equal);
    std::string text() const { return out.str(); }
};

} // namespace pocl::cuda::typed

#endif
