//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Shared low-word rounding for float-only implementations of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_ROUNDING_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_ROUNDING_H

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math::float_eval_cr_rn::expf_internal {

// Prevent an inexact low sum from creating a midpoint for the final RN-even
// addition. Only powers of two can coincide with such a midpoint. Comparing
// corr with its recovered value gives the direction of the one-ULP adjustment.
LIBC_ALWAYS_INLINE float round_low_sum_to_odd(float base, float corr) {
  float lo_sum = base + corr;
  float recovered_corr = lo_sum - base;
  using Bits = fputil::FPBits<float>;

  bool has_residual = corr != recovered_corr;
  bool is_residual_positive = corr > recovered_corr;

  uint32_t lo_sum_u = Bits(lo_sum).uintval();
  bool should_round_to_odd =
      (lo_sum_u & Bits::FRACTION_MASK) == 0 && has_residual;
  uint32_t rounding_adj =
      ((lo_sum > 0.0f) == is_residual_positive) ? 1U : uint32_t(-1);
  lo_sum_u += should_round_to_odd ? rounding_adj : 0U;
  return Bits(lo_sum_u).get_val();
}

} // namespace math::float_eval_cr_rn::expf_internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_ROUNDING_H
