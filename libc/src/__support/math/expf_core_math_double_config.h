//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Configuration for the double-precision CORE-MATH implementation of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_DOUBLE_CONFIG_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_DOUBLE_CONFIG_H

#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/architectures.h"

// CORE-MATH checks whether CORE_MATH_SUPPORT_ERRNO is defined.
#ifndef LIBC_MATH_HAS_NO_ERRNO
#define LIBC_MATH_EXPF_CORE_MATH_DOUBLE_SUPPORT_ERRNO
#endif

// Use -ffp-contract=off, as in the reference build.
#ifdef __clang__
#define LIBC_MATH_EXPF_CORE_MATH_DOUBLE_CONTRACT                               \
  _Pragma("clang fp contract(off)")
#else
#define LIBC_MATH_EXPF_CORE_MATH_DOUBLE_CONTRACT
#endif

// Enable FENV_ACCESS on hosts that support dynamic rounding modes.
#if defined(LIBC_COMPILER_HAS_STDC_FENV_ACCESS) &&                             \
    !defined(LIBC_TARGET_ARCH_IS_GPU)
#define LIBC_MATH_EXPF_CORE_MATH_DOUBLE_FENV_ACCESS
#endif

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_DOUBLE_CONFIG_H
