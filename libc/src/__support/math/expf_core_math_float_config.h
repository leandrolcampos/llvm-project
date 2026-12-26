//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Configuration for the float-only CORE-MATH implementation of expf.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_CONFIG_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_CONFIG_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/architectures.h"

// Both passes share the 128-entry table t0 by default. Set to one to use a
// separate 1024-entry table t1 for the fast pass (BIGTABLE in CORE-MATH).
#ifndef LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE 0
#endif

#if LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE != 0 &&                      \
    LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE != 1
#error "Unsupported value for LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE"
#endif

// Use -ffp-contract=off by default and -ffp-contract=on for BIGTABLE, as in
// the reference builds. Contracting across statements breaks FastTwoSum.
#if !defined(__clang__)
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT
#elif LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT _Pragma("clang fp contract(on)")
#else
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT                                \
  _Pragma("clang fp contract(off)")
#endif

// The GPU path in the original CUDA implementation forces all helpers inline.
#ifdef LIBC_TARGET_ARCH_IS_GPU
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCB LIBC_ALWAYS_INLINE
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI LIBC_ALWAYS_INLINE
#else
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCB LIBC_NOINLINE LIBC_INLINE
#define LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI LIBC_INLINE
#endif

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_CONFIG_H
