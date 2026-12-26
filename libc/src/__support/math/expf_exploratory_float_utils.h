//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Utilities for the exploratory float-only implementation of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_UTILS_H

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/expf_exploratory_float_rounding.h"
#include "src/__support/math/expf_float_config.h"

#if defined(LIBC_MATH_EXPF_USES_HORNER_SCHEME)
#include "src/__support/math/expf_exploratory_float_horner.h"
#elif defined(LIBC_MATH_EXPF_USES_HORNER_2_SCHEME)
#include "src/__support/math/expf_exploratory_float_horner_2.h"
#elif defined(LIBC_MATH_EXPF_USES_ESTRIN_TAIL_SCHEME)
#include "src/__support/math/expf_exploratory_float_estrin_tail.h"
#elif defined(LIBC_MATH_EXPF_USES_ESTRIN_SCHEME)
#include "src/__support/math/expf_exploratory_float_estrin.h"
#endif

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace exploratory {
namespace float_eval_cr_rn {
namespace expf_internal {

using fputil::FloatFloat;

// Computes 2^k * (exp_u.hi + (exp_u.lo.base + exp_u.lo.corr)).
LIBC_INLINE float scale_result(const EvalResult &exp_u, int k,
                               bool produces_subnormal) {
  using FPBits = fputil::FPBits<float>;

#if !LIBC_MATH_EXPF_BRANCHLESS
  // For normal results the bias and its residual are zero, so the second
  // round-to-odd addition is redundant.
  if (LIBC_LIKELY(!produces_subnormal)) {
    float exp_u_lo = fadd_ro(exp_u.lo.base, exp_u.lo.corr);
    uint32_t exponent_adj = static_cast<uint32_t>(k) << FPBits::FRACTION_LEN;
    float rounded = exp_u.hi + exp_u_lo;
    return FPBits(FPBits(rounded).uintval() + exponent_adj).get_val();
  }
#endif

  // Scaling the rounded sum by 2^k is exact for normal results: only the
  // exponent changes. For subnormal results, the fixed spacing 2^-149 is
  // coarser than the scaled spacing of the rounded sum. Scaling can then
  // discard significand bits and round again.
  //
  // Choose B = 2^(-126 - k), so ulp(B) * 2^k = 2^-149. For inputs producing
  // subnormals, the biased approximation lies in B's binade [B, 2B). Rounding
  // this biased sum therefore uses the desired spacing while staying normal.
  // Use B = 0 for normal results to share the same arithmetic path.
  uint32_t bias_u = produces_subnormal ? (1U - static_cast<uint32_t>(k))
                                             << FPBits::FRACTION_LEN
                                       : 0U;
  float bias = FPBits(bias_u).get_val();

  // For inputs producing subnormals, B >= exp_u.hi, so FastTwoSum retains
  // the rounding residual exactly in RN. It is also exact when B = 0,
  // leaving the high word unchanged and the residual zero.
  FloatFloat sum_biased = fputil::exact_add(bias, exp_u.hi);

  // Rounding a low sum to nearest can create a tie in the final addition.
  // Here the midpoint offsets from bias + exp_u.hi and from sum_biased.hi
  // are exactly representable with an even low bit in the range of the
  // respective low sums. Rounding to odd preserves the side of each
  // midpoint and leaves exact ties unchanged.
  float exp_u_lo = fadd_ro(exp_u.lo.base, exp_u.lo.corr);
  float low = fadd_ro(sum_biased.lo, exp_u_lo);
  float sum_rounded = sum_biased.hi + low;
  uint32_t res_u = FPBits(sum_rounded).uintval();

  // For subnormal results, sum_rounded lies in B's binade [B, 2B):
  // sum_rounded = B + M * ulp(B), where M is the integer encoded by
  // its fraction field. Clearing the exponent makes the same fraction
  // bits represent M * 2^-149 = (sum_rounded - B) * 2^k. This removes
  // the bias and applies the scale without further rounding.
  uint32_t exponent_adj = static_cast<uint32_t>(k) << FPBits::FRACTION_LEN;
  return FPBits(produces_subnormal ? res_u & FPBits::FRACTION_MASK
                                   : res_u + exponent_adj)
      .get_val();
}

} // namespace expf_internal
} // namespace float_eval_cr_rn
} // namespace exploratory
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_UTILS_H
