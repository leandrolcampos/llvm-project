//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exploratory float-only implementation of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_EVAL_H

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/BasicOperations.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/nearest_integer.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/math/check/exp_exceptions.h"
#include "src/__support/math/expf_exploratory_float_constants.h"
#include "src/__support/math/expf_exploratory_float_utils.h"
#include "src/__support/math/expf_float_config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace exploratory {
namespace float_eval_cr_rn {

// Designed for GPU performance. Correctly rounded only in round-to-nearest,
// ties-to-even mode. Requires single-precision FMA. Does not support errno
// or floating-point exception reporting.
LIBC_INLINE float expf(float x) {
  using FPBits = fputil::FPBits<float>;
  using FPBounds = math::check::exp_internal::Bounds<float>;

#if defined(LIBC_TARGET_ARCH_IS_NVPTX)
  // Use inline PTX for compatibility with NVVM compilers that cannot lower
  // llvm.fabs.f32. Clang emits this intrinsic for fputil::abs.
  float x_abs;
  asm("abs.f32 %0, %1;" : "=f"(x_abs) : "f"(x));
#else
  float x_abs = fputil::abs(x);
#endif
  uint32_t x_abs_u = FPBits(x_abs).uintval();

  // Largest binary32 input for which exp(x) rounds to zero in RN.
  constexpr float ZERO_THRESHOLD = -0x1.9fe36ap+6f;

  // |x| <= 2^-25
  bool is_tiny = x_abs_u <= 0x3300'0000U;

  // Negate the comparison to include NaNs of either sign.
  bool produces_inf_or_nan = !(x < FPBounds::UPPER);

  // x <= log(2^-150)
  bool produces_zero = x <= ZERO_THRESHOLD;

  constexpr float INF = FPBits::inf().get_val();
#if LIBC_MATH_EXPF_BRANCHLESS
  // Use a symmetric interval for range reduction to keep the conversion
  // to int defined. Positive inputs above the overflow threshold may still
  // undergo range reduction, but their results are discarded below.
  float x_safe = !(FPBits(x_abs_u).get_val() < -ZERO_THRESHOLD) ? 0.0f : x;
#else
  if (LIBC_UNLIKELY(is_tiny))
    return 1.0f;
  if (LIBC_UNLIKELY(produces_inf_or_nan))
    return x + INF; // Quiet signaling NaNs of either sign.
  if (LIBC_UNLIKELY(produces_zero))
    return 0.0f;
  float x_safe = x;
#endif

  // log(2^-150) < x < log(2^-126)
  bool produces_subnormal = x_safe <= FPBounds::LOWER;

  // Range reduction:
  //   n = round(N * x * log2(e))
  //   k = floor(n / N), j = n - N * k, with 0 <= j < N
  //   r = x - n * log(2) / N
  //   e^x = 2^k * 2^(j / N) * e^r
  using expf_internal::LOG2_E;
  using expf_internal::LOG_2_HI;
  using expf_internal::LOG_2_LO_HI;
  using expf_internal::LOG_2_LO_LO;

  constexpr int N = LIBC_MATH_EXPF_TABLE_SIZE;
  // N is a power of two, so scaling these constants is exact for all supported
  // table sizes.
  constexpr float LOG2_E_N = LOG2_E * N;
  constexpr float LOG_2_INV_N_HI = LOG_2_HI / N;
  constexpr fputil::FloatFloat LOG_2_INV_N_LO = {
      LOG_2_LO_LO / N,
      LOG_2_LO_HI / N,
  };

#if defined(LIBC_TARGET_ARCH_IS_NVPTX)
  // Use inline PTX for compatibility with NVVM compilers that cannot lower
  // llvm.rint.f32. Clang emits it for the nearest-integer helper.
  float n;
  asm("cvt.rni.f32.f32 %0, %1;" : "=f"(n) : "f"(x_safe * LOG2_E_N));
#else
  float n = fputil::nearest_integer(x_safe * LOG2_E_N);
#endif
  int k = static_cast<int>(n);

#ifndef LIBC_MATH_EXPF_USES_NO_TABLE
  // N is a power of two, so its trailing zero count equals log2(N).
  constexpr int LOG2_N = cpp::countr_zero(static_cast<unsigned>(N));

  // Keeping only the low LOG2_N bits of k computes j = n - N * floor(n / N).
  // These are the bits discarded by the right shift below.
  unsigned j = static_cast<unsigned>(k) & static_cast<unsigned>(N - 1);

  // Discarding the low bits while preserving the sign computes floor(n / N).
  k >>= LOG2_N;
#endif

  float r_hi = fputil::multiply_add(-n, LOG_2_INV_N_HI, x_safe);
  fputil::FloatFloat r_lo = fputil::quick_mult(-n, LOG_2_INV_N_LO);

  // FastTwoSum is exact in round-to-nearest even when |r_hi| < |r_lo.hi|.
  // For nonzero r_lo.hi, r_hi is an integer multiple of ulp(r_lo.hi), as
  // required by Theorem 1 of Jeannerod and Zimmermann, "FastTwoSum revisited".
  fputil::FloatFloat r = fputil::exact_add(r_hi, r_lo.hi);

  r.lo += r_lo.lo;

  // Approximate e^u = 2^(j / N) * e^r, where u = r + j * log(2) / N. For N = 1,
  // j = 0, so u = r.
#ifdef LIBC_MATH_EXPF_USES_NO_TABLE
  auto exp_u = expf_internal::exp_eval(r);
#else
  auto exp_u = expf_internal::exp_eval(
      r, {expf_internal::EXPF_TABLE[j].lo, expf_internal::EXPF_TABLE[j].hi});
#endif

  // Scale e^u by 2^k to obtain e^x.
  float res = expf_internal::scale_result(exp_u, k, produces_subnormal);

#if LIBC_MATH_EXPF_BRANCHLESS
  res = is_tiny ? 1.0f : res;

  // Adding infinity also quiets signaling NaNs of either sign.
  res = produces_inf_or_nan ? x + INF : res;

  res = produces_zero ? 0.0f : res;
#endif

  return res;
}

} // namespace float_eval_cr_rn
} // namespace exploratory
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_EVAL_H
