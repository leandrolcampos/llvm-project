//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exploratory double-precision implementation of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_DOUBLE_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_DOUBLE_EVAL_H

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/BasicOperations.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/math/check/exp_exceptions.h"
#include "src/__support/math/expf_double_config.h"
#include "src/__support/math/expf_exploratory_double_constants.h"
#include "src/__support/math/expf_exploratory_double_estrin.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace exploratory {
namespace double_eval_cr_rn {

// Designed for GPU performance. Correctly rounded only in round-to-nearest,
// ties-to-even mode. Requires double-precision FMA. Does not support errno
// or floating-point exception reporting.
LIBC_INLINE float expf(float x) {
  using FPBits = fputil::FPBits<float>;
  using FPBounds = math::check::exp_internal::Bounds<float>;

  // Largest binary32 input for which exp(x) rounds to zero in RN.
  constexpr float ZERO_THRESHOLD = -0x1.9fe36ap+6f;

  // Negate the comparison to include NaNs of either sign.
  bool produces_inf_or_nan = !(x < FPBounds::UPPER);

  // x <= log(2^-150)
  bool produces_zero = x <= ZERO_THRESHOLD;

  constexpr float INF = FPBits::inf().get_val();

  // Use a symmetric interval to bound the reduction index. Positive inputs
  // above the overflow threshold may still undergo range reduction, but
  // their results are discarded below.
#if defined(LIBC_TARGET_ARCH_IS_NVPTX)
  // Use inline PTX for compatibility with NVVM compilers that cannot lower
  // llvm.fabs.f32. Clang emits this intrinsic for fputil::abs.
  float x_abs;
  asm("abs.f32 %0, %1;" : "=f"(x_abs) : "f"(x));
#else
  float x_abs = fputil::abs(x);
#endif
  double x_safe = x_abs < -ZERO_THRESHOLD ? x : 0.0f;

  // Range reduction:
  //   n = round(N * x * log2(e))
  //   k = floor(n / N), j = n - N * k, with 0 <= j < N
  //   r = x - n * log(2) / N
  //   e^x = 2^k * 2^(j / N) * e^r
  using expf_internal::LOG2_E;
  using expf_internal::LOG_2_HI;
  using expf_internal::LOG_2_LO;

  constexpr int N = LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE;
  // The spacing at SHIFT is 1/N, so adding SHIFT rounds to the nearest
  // multiple of 1/N. The low 32 bits encode n, and n / N is exact.
  constexpr double SHIFT = 0x1.8p+52 / N;

  double n_shifted = fputil::multiply_add(x_safe, LOG2_E, SHIFT);
  uint32_t n_bits = static_cast<uint32_t>(cpp::bit_cast<uint64_t>(n_shifted));
  int32_t n = cpp::bit_cast<int32_t>(n_bits);
  double n_scaled = n_shifted - SHIFT;

  // n_scaled * LOG_2_HI is exact (at most 18 + 35 significant bits).
  // The subtraction is exact by Sterbenz's lemma.
  double r_hi = fputil::multiply_add(-n_scaled, LOG_2_HI, x_safe);
  double r = fputil::multiply_add(-n_scaled, LOG_2_LO, r_hi);

  int k = n;

#ifndef LIBC_MATH_EXPF_DOUBLE_USES_NO_TABLE
  // N is a power of two, so its trailing zero count equals log2(N).
  constexpr int LOG2_N = cpp::countr_zero(static_cast<unsigned>(N));

  // Keeping only the low LOG2_N bits of n computes j = n - N * floor(n / N).
  // These are the bits discarded by the right shift below.
  unsigned j = static_cast<unsigned>(n) & static_cast<unsigned>(N - 1);

  // Discarding the low bits while preserving the sign computes floor(n / N).
  k >>= LOG2_N;
#endif

  // Approximate e^u = 2^(j / N) * e^r, where u = r + j * log(2) / N. For N = 1,
  // j = 0, so u = r.
#ifdef LIBC_MATH_EXPF_DOUBLE_USES_NO_TABLE
  double exp_u = expf_internal::exp_eval(r);
#else
  double exp_u = expf_internal::exp_eval(r, expf_internal::EXPF_TABLE[j]);
#endif

  // Scale e^u by 2^k to obtain e^x. The result remains normal in double,
  // even when the final float result is subnormal.
  uint64_t exponent_adj = static_cast<uint64_t>(k)
                          << fputil::FPBits<double>::FRACTION_LEN;
  double exp_x = fputil::FPBits<double>(
                     fputil::FPBits<double>(exp_u).uintval() + exponent_adj)
                     .get_val();
  float res = static_cast<float>(exp_x);

  // Adding infinity also quiets signaling NaNs of either sign.
  res = produces_inf_or_nan ? x + INF : res;

  res = produces_zero ? 0.0f : res;

  return res;
}

} // namespace double_eval_cr_rn
} // namespace exploratory
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_DOUBLE_EVAL_H
