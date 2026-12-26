//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Addition with rounding to odd for the exploratory float-only implementation
/// of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_ROUNDING_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_ROUNDING_H

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/BasicOperations.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace exploratory {
namespace float_eval_cr_rn {
namespace expf_internal {

// Approximate exp(u) by hi + (lo.base + lo.corr). Keep the two low terms
// separate until reconstruction. Their magnitudes need not be ordered.
struct EvalResult {
  struct {
    float corr;
    float base;
  } lo;
  float hi;
};

// Add two binary32 values with rounding to odd (RO). Return the exact sum
// if representable. Otherwise, choose the adjacent binary32 value with an
// odd significand. The inputs are finite, the sum does not overflow and
// subnormals are preserved.
LIBC_INLINE float fadd_ro(float a, float b) {
  using FPBits = fputil::FPBits<float>;

#if defined(LIBC_TARGET_ARCH_IS_NVPTX)
  // Use inline PTX for compatibility with NVVM compilers that cannot lower
  // llvm.nvvm.fadd.f32 with an explicit rounding-mode operand. Clang emits
  // this form for the directed-add builtins.
  float lower;
  float upper;
  asm("add.rm.f32 %0, %1, %2;" : "=f"(lower) : "f"(a), "f"(b));
  asm("add.rp.f32 %0, %1, %2;" : "=f"(upper) : "f"(a), "f"(b));

  // For an inexact sum the directed results are consecutive, so exactly
  // one has its low bit set.
  return (FPBits(lower).uintval() & 1U) ? lower : upper;
#else
  // FastTwoSum recovers the exact error in round-to-nearest, ties-to-even.
  // Compute the sum independently of the magnitude comparison and subtract
  // the larger operand first when recovering the error.
  bool should_swap = fputil::abs(a) < fputil::abs(b);
  float sum = a + b;
  float small = should_swap ? a : b;
  float large = should_swap ? b : a;
  float error = small - (sum - large);

  // Opposite signs mean the rounded magnitude is too large. For an even
  // encoding, subtracting one before setting the low bit selects the
  // smaller neighbor in magnitude. Setting the bit alone selects the
  // larger one. Both operations leave an odd encoding unchanged.
  uint32_t sum_bits = FPBits(sum).uintval();
  uint32_t error_bits = FPBits(error).uintval();
  uint32_t decrease = ((sum_bits ^ error_bits) & FPBits::SIGN_MASK) != 0;
  uint32_t odd = (sum_bits - decrease) | 1U;
  return error == 0.0f ? sum : FPBits(odd).get_val();
#endif
}

} // namespace expf_internal
} // namespace float_eval_cr_rn
} // namespace exploratory
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_EXPLORATORY_FLOAT_ROUNDING_H
