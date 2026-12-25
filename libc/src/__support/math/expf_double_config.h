//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Configuration for double-precision implementations of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_DOUBLE_CONFIG_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_DOUBLE_CONFIG_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/architectures.h"

// The double-eval implementation uses branchless control flow for all table
// sizes, independently of the control-flow option for float_eval_cr_rn.

// Logical table size. One selects an implementation without a stored table.
#ifndef LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE
#define LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE 1
#endif

#if LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE == 1
#define LIBC_MATH_EXPF_DOUBLE_USES_NO_TABLE
#elif LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE < 1 ||                                  \
    LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE > 1024 ||                                 \
    (LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE &                                        \
     (LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE - 1)) != 0
#error "Unsupported table size for double-precision expf"
#endif

// Tables up to this size use GPU constant memory. Zero disables it.
#ifndef LIBC_MATH_EXPF_DOUBLE_CONSTANT_TABLE_THRESHOLD
#define LIBC_MATH_EXPF_DOUBLE_CONSTANT_TABLE_THRESHOLD 0
#endif

// The table uses the natural alignment of double.
#if defined(LIBC_TARGET_ARCH_IS_GPU) &&                                        \
    LIBC_MATH_EXPF_DOUBLE_TABLE_SIZE <=                                        \
        LIBC_MATH_EXPF_DOUBLE_CONSTANT_TABLE_THRESHOLD
#define LIBC_MATH_EXPF_DOUBLE_TABLE_DECL                                       \
  __attribute__((opencl_constant)) LIBC_INLINE_VAR
#else
#define LIBC_MATH_EXPF_DOUBLE_TABLE_DECL LIBC_INLINE_VAR
#endif

// Use the same scheme identifier as float_eval_cr_rn.
#define LIBC_MATH_EXPF_DOUBLE_ESTRIN_SCHEME 4
#ifndef LIBC_MATH_EXPF_DOUBLE_POLY_EVAL_SCHEME
#define LIBC_MATH_EXPF_DOUBLE_POLY_EVAL_SCHEME                                 \
  LIBC_MATH_EXPF_DOUBLE_ESTRIN_SCHEME
#endif
#if LIBC_MATH_EXPF_DOUBLE_POLY_EVAL_SCHEME !=                                  \
    LIBC_MATH_EXPF_DOUBLE_ESTRIN_SCHEME
#error "Unsupported polynomial evaluation scheme for double-precision expf"
#endif

// Set to one to use the CORE-MATH implementation of double_eval::expf.
#ifndef LIBC_MATH_EXPF_DOUBLE_USE_CORE_MATH
#define LIBC_MATH_EXPF_DOUBLE_USE_CORE_MATH 0
#endif

#if LIBC_MATH_EXPF_DOUBLE_USE_CORE_MATH != 0 &&                                \
    LIBC_MATH_EXPF_DOUBLE_USE_CORE_MATH != 1
#error "Unsupported value for LIBC_MATH_EXPF_DOUBLE_USE_CORE_MATH"
#endif

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_DOUBLE_CONFIG_H
