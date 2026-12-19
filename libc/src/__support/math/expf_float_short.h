//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Short polynomial evaluation for float-only implementations of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_SHORT_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_SHORT_H

#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/math/expf_float_config.h"
#include "src/__support/math/expf_float_rounding.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace float_eval_cr_rn {
namespace expf_internal {

using fputil::FloatFloat;

// For N = 512 and 1024, let x = r.hi and z = x^2 + shift.
// The real polynomial is P(x) = 1 + x + x^2/2 + z * Q(x).
//
// Horner, second-order Horner and Horner with an Estrin tail all reduce
// to a single linear Q(x) = c2 + x * c3, with different coefficients.
// Estrin uses Q(x) = x * c3 + z * c4. Only the second-order Horner and
// Estrin fits for N = 1024 use a nonzero shift.
//
// See libc/utils/mathtools/expf_gpu/<scheme>/N_<size>.sollya.
LIBC_INLINE EvalResult exp_eval(const FloatFloat &r, const FloatFloat &t) {
#if LIBC_MATH_EXPF_TABLE_SIZE == 512 &&                                        \
    defined(LIBC_MATH_EXPF_USES_HORNER_SCHEME)
  constexpr float high = 0x1.005b18p-1f;
  constexpr float c2 = 0x1.8a36eap-27f;
  constexpr float c3 = 0x1.55533p-3f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 512 &&                                      \
    defined(LIBC_MATH_EXPF_USES_HORNER_2_SCHEME)
  constexpr float high = 0x1.00a4b6p-1f;
  constexpr float c2 = 0x1.f8ea1cp-27f;
  constexpr float c3 = 0x1.555458p-3f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 512 &&                                      \
    defined(LIBC_MATH_EXPF_USES_ESTRIN_TAIL_SCHEME)
  constexpr float high = 0x1.008ep-1f;
  constexpr float c2 = 0x1.cba15cp-27f;
  constexpr float c3 = 0x1.55532p-3f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 512 &&                                      \
    defined(LIBC_MATH_EXPF_USES_ESTRIN_SCHEME)
  constexpr float high = 0x1.00a3ccp-1f;
  constexpr float c3 = 0x1.5553e4p-3f;
  constexpr float c4 = 0x1.68218ep-5f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                     \
    defined(LIBC_MATH_EXPF_USES_HORNER_SCHEME)
  constexpr float high = 0x1.fd7766p-2f;
  constexpr float c2 = 0x1.56597ep-28f;
  constexpr float c3 = 0x1.554ffp-3f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                     \
    defined(LIBC_MATH_EXPF_USES_HORNER_2_SCHEME)
  constexpr float high = 0x1.fd881ap-2f;
  constexpr float c2 = 0x1.dba062p-29f;
  constexpr float c3 = 0x1.556838p-3f;
  constexpr float shift = -0x1.9895ccp-36f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                     \
    defined(LIBC_MATH_EXPF_USES_ESTRIN_TAIL_SCHEME)
  constexpr float high = 0x1.00a95p-1f;
  constexpr float c2 = 0x1.3786f4p-27f;
  constexpr float c3 = 0x1.5542d4p-3f;
#elif LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                     \
    defined(LIBC_MATH_EXPF_USES_ESTRIN_SCHEME)
  constexpr float high = 0x1.fed43ap-2f;
  constexpr float c3 = 0x1.554a8p-3f;
  constexpr float c4 = 0x1.53ecbp-5f;
  constexpr float shift = -0x1.1c8674p-38f;
#else
#error "Unsupported short polynomial"
#endif

  using fputil::multiply_add;
  float x = r.hi;
#if LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                       \
    (defined(LIBC_MATH_EXPF_USES_HORNER_2_SCHEME) ||                           \
     defined(LIBC_MATH_EXPF_USES_ESTRIN_SCHEME))
  float z = multiply_add(x, x, shift);
#else
  float z = x * x;
#endif

  // The fitted high word controls rounding in the table product. Its
  // bias cancels in h + residual. Always use the unshifted x^2/2 here.
  float h = multiply_add(z, high, x);
  float residual = multiply_add(0.5f * x, x, x - h);
#if defined(LIBC_MATH_EXPF_USES_ESTRIN_SCHEME)
  float q = multiply_add(z, c4, x * c3);
#else
  float q = multiply_add(x, c3, c2);
#endif
  float l = multiply_add(z, q, residual);

  // Split t.hi * (1 + h) into its rounded value and the residual v.
  float u = multiply_add(t.hi, h, t.hi);
  float v = multiply_add(t.hi, h, t.hi - u);
#if LIBC_MATH_EXPF_TABLE_SIZE == 1024 &&                                       \
    defined(LIBC_MATH_EXPF_USES_HORNER_2_SCHEME)
  // This fit groups t.lo * h with v before the round-to-odd addition.
  float base = multiply_add(t.lo, h, v);
  float corr = multiply_add(t.hi, l, multiply_add(u, r.lo, t.lo));
#else
  float base = v;
  float corr =
      multiply_add(t.hi, l, multiply_add(u, r.lo, multiply_add(t.lo, h, t.lo)));
#endif
  return {{corr, base}, u};
}

} // namespace expf_internal
} // namespace float_eval_cr_rn
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_SHORT_H
