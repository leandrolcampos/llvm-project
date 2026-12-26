//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Configuration for float-only implementations of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_CONFIG_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_CONFIG_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/architectures.h"

// Set to zero for early returns and separate normal and subnormal scaling.
#ifndef LIBC_MATH_EXPF_BRANCHLESS
#define LIBC_MATH_EXPF_BRANCHLESS 1
#endif

#if LIBC_MATH_EXPF_BRANCHLESS != 0 && LIBC_MATH_EXPF_BRANCHLESS != 1
#error "Unsupported control flow for expf"
#endif

// Logical table size. One selects an implementation without a stored table.
#ifndef LIBC_MATH_EXPF_TABLE_SIZE
#define LIBC_MATH_EXPF_TABLE_SIZE 1
#endif

#if LIBC_MATH_EXPF_TABLE_SIZE == 1
#define LIBC_MATH_EXPF_USES_NO_TABLE
#elif LIBC_MATH_EXPF_TABLE_SIZE < 1 || LIBC_MATH_EXPF_TABLE_SIZE > 1024 ||     \
    (LIBC_MATH_EXPF_TABLE_SIZE & (LIBC_MATH_EXPF_TABLE_SIZE - 1)) != 0
#error "Unsupported table size for expf"
#endif

// Tables up to this size use GPU constant memory. Zero disables it.
#ifndef LIBC_MATH_EXPF_CONSTANT_TABLE_THRESHOLD
#define LIBC_MATH_EXPF_CONSTANT_TABLE_THRESHOLD 0
#endif

// Allow a single 64-bit load per table entry on GPUs.
#if defined(LIBC_TARGET_ARCH_IS_GPU)
#define LIBC_MATH_EXPF_TABLE_ALIGN alignas(8)
#else
#define LIBC_MATH_EXPF_TABLE_ALIGN
#endif

#if defined(LIBC_TARGET_ARCH_IS_GPU) &&                                        \
    LIBC_MATH_EXPF_TABLE_SIZE <= LIBC_MATH_EXPF_CONSTANT_TABLE_THRESHOLD
#define LIBC_MATH_EXPF_TABLE_DECL                                              \
  LIBC_MATH_EXPF_TABLE_ALIGN __attribute__((opencl_constant)) LIBC_INLINE_VAR
#else
#define LIBC_MATH_EXPF_TABLE_DECL LIBC_MATH_EXPF_TABLE_ALIGN LIBC_INLINE_VAR
#endif

#define LIBC_MATH_EXPF_HORNER_SCHEME 1
#define LIBC_MATH_EXPF_HORNER_2_SCHEME 2
#define LIBC_MATH_EXPF_ESTRIN_TAIL_SCHEME 3
#define LIBC_MATH_EXPF_ESTRIN_SCHEME 4

#ifndef LIBC_MATH_EXPF_POLY_EVAL_SCHEME
#define LIBC_MATH_EXPF_POLY_EVAL_SCHEME LIBC_MATH_EXPF_HORNER_SCHEME
#endif

#if LIBC_MATH_EXPF_POLY_EVAL_SCHEME == LIBC_MATH_EXPF_HORNER_SCHEME
#define LIBC_MATH_EXPF_USES_HORNER_SCHEME
#elif LIBC_MATH_EXPF_POLY_EVAL_SCHEME == LIBC_MATH_EXPF_HORNER_2_SCHEME
#define LIBC_MATH_EXPF_USES_HORNER_2_SCHEME
#elif LIBC_MATH_EXPF_POLY_EVAL_SCHEME == LIBC_MATH_EXPF_ESTRIN_TAIL_SCHEME
#define LIBC_MATH_EXPF_USES_ESTRIN_TAIL_SCHEME
#elif LIBC_MATH_EXPF_POLY_EVAL_SCHEME == LIBC_MATH_EXPF_ESTRIN_SCHEME
#define LIBC_MATH_EXPF_USES_ESTRIN_SCHEME
#else
#error "Unsupported polynomial evaluation scheme for expf"
#endif

// Set to one to use the exploratory implementation of float_eval_cr_rn::expf.
#ifndef LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY
#define LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY 0
#endif

#if LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY != 0 &&                               \
    LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY != 1
#error "Unsupported value for LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY"
#endif

// Set to one to use the CORE-MATH implementation of float_eval_cr_rn::expf.
#ifndef LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH
#define LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH 0
#endif

#if LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH != 0 &&                                 \
    LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH != 1
#error "Unsupported value for LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH"
#endif

#if LIBC_MATH_EXPF_FLOAT_USE_EXPLORATORY && LIBC_MATH_EXPF_FLOAT_USE_CORE_MATH
#error "Cannot select both exploratory and CORE-MATH float-only expf"
#endif

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_FLOAT_CONFIG_H
