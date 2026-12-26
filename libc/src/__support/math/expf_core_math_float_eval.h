//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// The LLVM license above applies to the local adaptations. The original
// CORE-MATH implementation retains the MIT license reproduced below.

/* Correctly-rounded natural exponential function for binary32 value
   with internal binary32 only calculations. This version works only
   for the round-to-nearest mode.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

//===----------------------------------------------------------------------===//
///
/// \file
/// Float-only CORE-MATH implementation of expf.
///
/// Imported from https://gitlab.inria.fr/core-math/core-math
/// src/binary32/exp/expf.c (as_expf_floatonly)
/// Commit 3735f13709dc14504f5354aa2bc719aaee777480
/// Blob   caaf1312f49196f0f011b3a9403688c352300340
///
/// This port renames cr_expf to expf, uses LLVM libc headers, namespaces and
/// linkage, and prefixes configuration macros. It replaces union type punning
/// with bit casts and scopes floating-point pragmas to individual functions.
///
/// Portable bit operations and the LLVM libc underflow helper replace CUDA and
/// x86 intrinsics. NVPTX uses NVVM builtins for absolute value and rounding
/// to support CuTe. The GPU implementation retains the alignment of float2 and
/// the original inlining attributes. Index conversions are explicit and
/// exponent shifts use unsigned arithmetic. Both variants retain the accurate
/// pass to ensure correct rounding in round-to-nearest, ties-to-even mode.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_EVAL_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_EVAL_H

#include "hdr/fenv_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/math/expf_core_math_float_config.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace core_math {
namespace float_eval_cr_rn {

struct alignas(8) float2 {
  float x, y;
};

LIBC_INLINE int float_as_int(float x) { return cpp::bit_cast<int>(x); }
LIBC_INLINE float int_as_float(int x) { return cpp::bit_cast<float>(x); }

// CuTe's NVVM compiler cannot lower llvm.rint.f32 or llvm.fabs.f32. Clang
// also recognizes the sign-bit mask in as_expf_special as an absolute value.

LIBC_INLINE float round_to_nearest(float x) {
#ifdef LIBC_TARGET_ARCH_IS_NVPTX
  return __nvvm_round_f(x);
#else
  return __builtin_rintf(x);
#endif
}

LIBC_INLINE unsigned abs_bits(float x) {
#ifdef LIBC_TARGET_ARCH_IS_NVPTX
  return cpp::bit_cast<unsigned>(__nvvm_fabs_f(x));
#else
  return cpp::bit_cast<unsigned>(x) & (~0u >> 1);
#endif
}

// Preserve the original formatting to simplify comparisons with CORE-MATH.
// clang-format off

typedef int32_t i32;
typedef uint32_t u32;

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI float fasttwosum(float x, float y, float *e){
  float s = x + y, z = s - x;
  *e = y - z;
  return s;
}

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI float fastsum(float xh, float xl, float yh, float yl, float *e){
  float sl, sh = fasttwosum(xh, yh, &sl);
  *e = (xl + yl) + sl;
  return sh;
}

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI float mulff(float xh, float xl, float ch, float cl, float *l){
  LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT
  float ahhh = ch*xh;
  *l = (ch*xl + cl*xh) + __builtin_fmaf(ch, xh, -ahhh);
  return ahhh;
}

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI float as_ldexp(float x, i32 i){
  return cpp::bit_cast<float>((static_cast<u32>(i) << 23) + cpp::bit_cast<u32>(x));
}

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCFI float as_todenormal(float x){
#ifndef LIBC_TARGET_ARCH_IS_GPU
  fputil::raise_except_if_required(FE_UNDERFLOW);
#endif
  return int_as_float((~0u>>9) & float_as_int(x));
}

struct ExpEntry { float x, y, d; };
LIBC_INLINE_VAR constexpr ExpEntry db[] = {
  {0x1p-24, 0x1.000002p+0, -0x1p-25},
  {0x1.747de2p-15, 0x1.0002eap+0, -0x1p-25},
  {0x1.8d7cb6p-12, 0x1.0018dap+0, -0x1p-25},
  {0x1.cb763ap-12, 0x1.001cbap+0, -0x1p-25},
  {0x1.192e5cp-8, 0x1.0119cap+0, -0x1p-25},
  {0x1.62b666p+1, 0x1.ff48fap+3, -0x1p-22},
  {0x1.f12cdcp+3, 0x1.554462p+22, -0x1p-3},
  {0x1.112856p+6, 0x1.6f498ap+98, 0x1p+73},
  {-0x1.c1c4b8p-10, 0x1.ff1f4ep-1, 0x1p-26},
  {-0x1.e1dbe2p-8, 0x1.fc3fd2p-1, -0x1p-26},
  {-0x1.03d5bep+0, 0x1.731b82p-2,  -0x1p-27},
  {-0x1.7acc62p+3, 0x1.e51c66p-18, 0x1p-43},
  {-0x1.d2259ap+3, 0x1.fa6636p-22, -0x1p-57},
};

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCB float as_exp_database(float x, float f){
  u32 ix = cpp::bit_cast<u32>(x);
  int a = 0, b = sizeof(db)/sizeof(db[0]) - 1, m;
  while(a <= b) {
    m = (a + b)>>1;
    if(cpp::bit_cast<u32>(db[m].x) < ix){
      a = m + 1;
    } else if(cpp::bit_cast<u32>(db[m].x) == ix) {
      return db[m].y + db[m].d;
    } else {
      b = m - 1;
    }
  }
  return f;
}

// for 0 <= i < 2^7, t0[i] is a float-float approximation of 2^(i/2^7)
LIBC_INLINE_VAR constexpr float2 t0[] = {
  {0x0p+0, 0x1p+0}, {0x1.3f6666p-25, 0x1.0163dap+0}, {-0x1.887fap-28, 0x1.02c9a4p+0},
  {0x1.0dcffp-25, 0x1.04315ep+0}, {-0x1.9d4f52p-25, 0x1.059b0ep+0}, {0x1.3bbedcp-25, 0x1.0706b2p+0},
  {-0x1.e2990ep-26, 0x1.087452p+0}, {0x1.58de7p-25, 0x1.09e3ecp+0}, {0x1.9f3122p-25, 0x1.0b5586p+0},
  {0x1.6e48fep-25, 0x1.0cc922p+0}, {-0x1.a585ccp-25, 0x1.0e3ec4p+0}, {0x1.ffda64p-25, 0x1.0fb66ap+0},
  {-0x1.fdb496p-25, 0x1.11301ep+0}, {0x1.b0c73p-30, 0x1.12abdcp+0}, {0x1.d525bcp-25, 0x1.1429aap+0},
  {0x1.14b1cap-25, 0x1.15a98cp+0}, {-0x1.c15742p-27, 0x1.172b84p+0}, {-0x1.dcdc86p-26, 0x1.18af94p+0},
  {0x1.6df96ep-25, 0x1.1a35bep+0}, {0x1.011734p-26, 0x1.1bbe08p+0}, {-0x1.d2e8cap-25, 0x1.1d4874p+0},
  {0x1.7e6c8ep-27, 0x1.1ed502p+0}, {0x1.0c519ap-25, 0x1.2063b8p+0}, {-0x1.d0446ep-25, 0x1.21f49ap+0},
  {0x1.ceac48p-25, 0x1.2387a6p+0}, {0x1.f654c8p-25, 0x1.251ce4p+0}, {0x1.789f38p-26, 0x1.26b456p+0},
  {0x1.f5638p-28, 0x1.284dfep+0}, {-0x1.5c0424p-25, 0x1.29e9ep+0}, {-0x1.e4a4cep-25, 0x1.2b87fep+0},
  {0x1.b900c2p-26, 0x1.2d285ap+0}, {0x1.27c5eap-25, 0x1.2ecafap+0}, {0x1.4636e2p-25, 0x1.306fep+0},
  {-0x1.d993e8p-27, 0x1.32171p+0}, {-0x1.b37d2p-25, 0x1.33c08cp+0}, {-0x1.b5803cp-30, 0x1.356c56p+0},
  {-0x1.18aac6p-25, 0x1.371a74p+0}, {0x1.a0bb0cp-25, 0x1.38cae6p+0}, {-0x1.634c02p-25, 0x1.3a7db4p+0},
  {0x1.89d472p-27, 0x1.3c32dcp+0}, {0x1.824684p-25, 0x1.3dea64p+0}, {0x1.2b2006p-26, 0x1.3fa45p+0},
  {0x1.f72e2ap-28, 0x1.4160a2p+0}, {-0x1.abd5dap-26, 0x1.431f5ep+0}, {0x1.8624b4p-30, 0x1.44e086p+0},
  {0x1.a3a00ap-25, 0x1.46a41ep+0}, {-0x1.47d866p-25, 0x1.486a2cp+0}, {-0x1.e50584p-25, 0x1.4a32bp+0},
  {-0x1.593abcp-25, 0x1.4bfdaep+0}, {-0x1.8088bcp-26, 0x1.4dcb2ap+0}, {-0x1.2c5a6cp-25, 0x1.4f9b28p+0},
  {0x1.67b32p-27, 0x1.516daap+0}, {-0x1.2c561p-25, 0x1.5342b6p+0}, {0x1.4bb242p-25, 0x1.551a4cp+0},
  {-0x1.295b04p-25, 0x1.56f474p+0}, {-0x1.6d07p-25, 0x1.58d12ep+0}, {-0x1.5bd5ecp-27, 0x1.5ab07ep+0},
  {0x1.4b28d6p-25, 0x1.5c9268p+0}, {-0x1.4a5bd6p-25, 0x1.5e76f2p+0}, {-0x1.a248fep-26, 0x1.605e1cp+0},
  {-0x1.f8b55p-25, 0x1.6247ecp+0}, {-0x1.66679cp-25, 0x1.643464p+0}, {0x1.2a9112p-27, 0x1.662388p+0},
  {-0x1.766ad2p-25, 0x1.68155ep+0}, {0x1.9fcef4p-26, 0x1.6a09e6p+0}, {-0x1.5e84a8p-25, 0x1.6c0128p+0},
  {-0x1.cd72e8p-27, 0x1.6dfb24p+0}, {-0x1.ab9aep-26, 0x1.6ff7ep+0}, {0x1.1d8beep-25, 0x1.71f75ep+0},
  {0x1.14b02ep-25, 0x1.73f9a4p+0}, {-0x1.37b306p-25, 0x1.75feb6p+0}, {0x1.fbcba8p-25, 0x1.780694p+0},
  {-0x1.829fdp-25, 0x1.7a1148p+0}, {0x1.30c132p-28, 0x1.7c1edp+0}, {-0x1.261634p-25, 0x1.7e2f34p+0},
  {-0x1.783cbep-25, 0x1.804276p+0}, {-0x1.accc7cp-26, 0x1.82589ap+0}, {0x1.88f1ecp-26, 0x1.8471a4p+0},
  {-0x1.2edb44p-26, 0x1.868d9ap+0}, {-0x1.9d665ap-26, 0x1.88ac7ep+0}, {0x1.15506ep-27, 0x1.8ace54p+0},
  {-0x1.29576ep-25, 0x1.8cf322p+0}, {-0x1.baa232p-26, 0x1.8f1aeap+0}, {0x1.723ff8p-25, 0x1.9145bp+0},
  {-0x1.e64744p-25, 0x1.93737cp+0}, {0x1.790a42p-25, 0x1.95a44cp+0}, {-0x1.0d8d84p-31, 0x1.97d82ap+0},
  {-0x1.e6bf08p-25, 0x1.9a0f18p+0}, {0x1.51f848p-27, 0x1.9c4918p+0}, {-0x1.873738p-26, 0x1.9e8632p+0},
  {-0x1.2886a6p-26, 0x1.a0c668p+0}, {0x1.8945a6p-25, 0x1.a309bep+0}, {-0x1.b83b54p-25, 0x1.a5503cp+0},
  {-0x1.99e994p-25, 0x1.a799e2p+0}, {-0x1.50c048p-25, 0x1.a9e6b6p+0}, {-0x1.606432p-31, 0x1.ac36bcp+0},
  {-0x1.a94b14p-26, 0x1.ae89fap+0}, {0x1.31b6ccp-25, 0x1.b0e072p+0}, {-0x1.ec3a82p-26, 0x1.b33a2cp+0},
  {0x1.bcab28p-25, 0x1.b59728p+0}, {-0x1.a09438p-25, 0x1.b7f77p+0}, {-0x1.ebdf36p-25, 0x1.ba5b04p+0},
  {-0x1.f687c6p-25, 0x1.bcc1eap+0}, {-0x1.0a387ep-26, 0x1.bf2c26p+0}, {-0x1.3d56b2p-27, 0x1.c199bep+0},
  {-0x1.7c2c98p-39, 0x1.c40ab6p+0}, {0x1.cafa2ap-25, 0x1.c67f12p+0}, {-0x1.7f230ap-25, 0x1.c8f6dap+0},
  {-0x1.8837ccp-27, 0x1.cb720ep+0}, {-0x1.54478p-25, 0x1.cdf0b6p+0}, {0x1.40f13p-25, 0x1.d072d4p+0},
  {0x1.01b13ep-25, 0x1.d2f87p+0}, {-0x1.822dbcp-27, 0x1.d5818ep+0}, {-0x1.26cf8ep-25, 0x1.d80e32p+0},
  {0x1.ed9942p-27, 0x1.da9e6p+0}, {-0x1.9fc974p-25, 0x1.dd322p+0}, {-0x1.908c94p-25, 0x1.dfc974p+0},
  {-0x1.614bdap-25, 0x1.e26462p+0}, {0x1.e2cffep-26, 0x1.e502eep+0}, {-0x1.0e2cep-26, 0x1.e7a52p+0},
  {0x1.52486cp-27, 0x1.ea4afap+0}, {0x1.b1ccfep-25, 0x1.ecf482p+0}, {0x1.cc2b44p-25, 0x1.efa1bep+0},
  {-0x1.1288aep-25, 0x1.f252b4p+0}, {-0x1.246ebp-26, 0x1.f50766p+0}, {0x1.b397c2p-25, 0x1.f7bfdap+0},
  {0x1.9e90d8p-28, 0x1.fa7c18p+0}, {0x1.71ee3ep-25, 0x1.fd3c22p+0}
};

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCB float as_expf_accurate(float x){
  LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT
  static const float ch[][2] = {
    {0x1p+0f, -0x1.40fa0cp-43f}, {0x1p-1f, 0x1.7615c6p-43f},
    {0x1.55556p-3f, -0x1.4ab53p-29f}, {0x1.55554ep-5f, 0x1.caa08cp-31f}};
  const float s = 0x1.715476p+7f;
  float t = round_to_nearest(__builtin_fmaf(x,s,x*0x1.4ae0cp-19f));
  i32 jt = static_cast<int>(t), i0 = jt&0x7f, ie = jt>>7;
  float2 thl = t0[i0];
  float th = thl.y, tl = thl.x;
  const float l2h = -0x1.62e43p-8f, l2l = 0x1.05c61p-36f, l2ll = 0x1.950d88p-61f;
  float dxh = __builtin_fmaf(l2h,t,x), dxl = __builtin_fmaf(l2l,t,0.0f), dxll = l2ll*t + __builtin_fmaf(l2l,t,-dxl);
  dxh = fasttwosum(dxh, dxl, &dxl); dxl += dxll;
  float fh, fl;
  fh = dxh*__builtin_fmaf(dxh, ch[3][0], ch[2][0]);
  fh = fasttwosum(ch[1][0], fh, &fl); fl += ch[1][1];
  fh = mulff(dxh,dxl, fh,fl, &fl);
  fh = fastsum(ch[0][0],ch[0][1], fh,fl, &fl);
  fh = mulff(dxh,dxl, fh,fl, &fl);
  fh = mulff(fh,fl, th,tl, &fl);
  fh = fastsum(th,tl, fh,fl, &fl);
  if(__builtin_expect((unsigned)float_as_int(x)>=0xc2aeac50, 0)){
    float e;
    fh = fasttwosum(int_as_float((1-ie)<<23), fh, &e);
    fl += e;
    fh = as_todenormal(fh + fl);
  } else {
    fh = fasttwosum(fh,fl, &fl);
    float e; fasttwosum(fh, 2*fl, &e);
    fh = as_ldexp(fh + fl, ie);
    if(__builtin_expect(e==0.0f, 0)) fh = as_exp_database(x, fh);
  }
  return fh;
}

LIBC_MATH_EXPF_CORE_MATH_FLOAT_DVCB float as_expf_special(float x){
  unsigned ix = float_as_int(x), aix = abs_bits(x);
  if(aix > 0xffu<<23) return x + x; // x = nan
  if(aix == 0xffu<<23) return (ix>>31)?0.0f:__builtin_inff(); // x = +-inf
  if(ix>0xc2cff1b4u){ // x < -0x1.9fe368p+6 so exp(x)<2^-150
    float r = __builtin_fmaf(0x1p-49f, 0x1p-102f, 0.0f);
    return r;
  }
  // x > 0x1.62e42ep+6 so exp(x)>2^128
  float r = __builtin_fmaf(0x1p127f, 0x1p127f, 0.0f);
  return r;
}

#if !LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE
LIBC_INLINE float expf(float x){
  LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT
  int ix = float_as_int(x);
  if((ix>=0 && ix>0x42b17217) || (ix<0 && (unsigned)ix>0xc2cff1b4)) return as_expf_special(x);
  const float s = 0x1.715476p+7f;
  float t = round_to_nearest(s*x);
  int jt = static_cast<int>(t), i0 = jt&0x7f, ie = jt>>7;
  float2 thl = t0[i0];
  float th = thl.y, tl = thl.x;
  const float l2h = -0x1.62e43p-8f, l2l = 0x1.05c61p-36f;
  float tt = __builtin_fmaf(l2h,t,x), dx = __builtin_fmaf(l2l,t,tt), dxl = __builtin_fmaf(l2l,t,tt-dx);
  float p = (dx*dx)*__builtin_fmaf(dx, 0x1.55554ep-3f, 0x1.00000ap-1f);
  float fh = __builtin_fmaf(th,dx,th), fl = __builtin_fmaf(th,dx,th-fh);
  fl += __builtin_fmaf(dx,tl,tl);
  fl += (p + dxl)*th;
  if(__builtin_expect((unsigned)ix>=0xc2aeac50, 0)){
    // subnormal case: x <= -0x1.5d58ap+6
    float e;
    fh = fasttwosum(int_as_float((1-ie)<<23), fh, &e);
    fl += e;
    return as_todenormal(fh + fl);
  }
  float eps = 0x1.2ep-40f*fh;
  float ub = fh + (fl + eps), lb = fh + (fl - eps);
  if(__builtin_expect( ub != lb, 0)) return as_expf_accurate(x);
  fh = as_ldexp(lb, ie);
  return fh;
}
#else
// for 0 <= i < 2^10, t1[i] is a float-float approximation of 2^(i/2^10)
LIBC_INLINE_VAR constexpr float2 t1[1024] = {
  {0x0p+0, 0x1p+0}, {0x1.78ba34p-26, 0x1.002c6p+0}, {0x1.b68702p-26, 0x1.0058c8p+0},
  {0x1.7d77c2p-27, 0x1.008538p+0}, {-0x1.6950dp-26, 0x1.00b1bp+0}, {0x1.a1dc1ep-25, 0x1.00de2ep+0},
  {-0x1.34d0bcp-26, 0x1.010ab6p+0}, {0x1.326d6ep-26, 0x1.013744p+0}, {0x1.3f6666p-25, 0x1.0163dap+0},
  {0x1.5ad434p-25, 0x1.019078p+0}, {0x1.dc5c2ep-26, 0x1.01bd1ep+0}, {-0x1.eec114p-32, 0x1.01e9ccp+0},
  {-0x1.789fbp-25, 0x1.021682p+0}, {0x1.252dd6p-26, 0x1.02433ep+0}, {-0x1.df89dep-25, 0x1.027004p+0},
  {-0x1.98a37ep-26, 0x1.029cdp+0}, {-0x1.887fap-28, 0x1.02c9a4p+0}, {-0x1.626868p-30, 0x1.02f68p+0},
  {-0x1.5ea7ecp-27, 0x1.032364p+0}, {-0x1.1421f2p-25, 0x1.03505p+0}, {0x1.c2377ap-25, 0x1.037d42p+0},
  {0x1.70aafep-28, 0x1.03aa3ep+0}, {-0x1.cdd4aep-25, 0x1.03d742p+0}, {-0x1.76954ap-28, 0x1.04044cp+0},
  {0x1.0dcffp-25, 0x1.04315ep+0}, {0x1.eac818p-25, 0x1.045e78p+0}, {-0x1.9534c4p-25, 0x1.048b9cp+0},
  {-0x1.6f70bcp-25, 0x1.04b8c6p+0}, {-0x1.a1356ap-25, 0x1.04e5f8p+0}, {0x1.d83408p-25, 0x1.05133p+0},
  {0x1.ff05d8p-26, 0x1.054072p+0}, {-0x1.448794p-28, 0x1.056dbcp+0}, {-0x1.9d4f52p-25, 0x1.059b0ep+0},
  {0x1.480116p-26, 0x1.05c866p+0}, {-0x1.61e828p-25, 0x1.05f5c8p+0}, {0x1.4ec10cp-27, 0x1.06233p+0},
  {0x1.c783f2p-25, 0x1.0650ap+0}, {-0x1.03b27ep-25, 0x1.067e1ap+0}, {-0x1.66fe1p-30, 0x1.06ab9ap+0},
  {0x1.675e54p-26, 0x1.06d922p+0}, {0x1.3bbedcp-25, 0x1.0706b2p+0}, {0x1.8fb3aap-25, 0x1.07344ap+0},
  {0x1.b24a92p-25, 0x1.0761eap+0}, {0x1.a6410cp-25, 0x1.078f92p+0}, {0x1.6e5506p-25, 0x1.07bd42p+0},
  {0x1.0d44eep-25, 0x1.07eafap+0}, {0x1.0b9f4cp-26, 0x1.0818bap+0}, {-0x1.2a5b9ep-28, 0x1.084682p+0},
  {-0x1.e2990ep-26, 0x1.087452p+0}, {-0x1.db7342p-25, 0x1.08a22ap+0}, {0x1.1f0128p-25, 0x1.08d008p+0},
  {0x1.a3f89ap-34, 0x1.08fdfp+0}, {-0x1.333f04p-25, 0x1.092bep+0}, {0x1.859062p-25, 0x1.0959d6p+0},
  {0x1.701716p-28, 0x1.0987d6p+0}, {-0x1.372452p-25, 0x1.09b5dep+0}, {0x1.58de7p-25, 0x1.09e3ecp+0},
  {-0x1.f30b3ap-29, 0x1.0a1204p+0}, {-0x1.9c8d1ep-25, 0x1.0a4024p+0}, {0x1.c71c9cp-26, 0x1.0a6e4ap+0},
  {-0x1.3831bap-26, 0x1.0a9c7ap+0}, {0x1.e74374p-25, 0x1.0acabp+0}, {0x1.c1a72ap-27, 0x1.0af8fp+0},
  {-0x1.fbbda4p-26, 0x1.0b2738p+0}, {0x1.9f3122p-25, 0x1.0b5586p+0}, {0x1.298688p-27, 0x1.0b83dep+0},
  {-0x1.f309bp-26, 0x1.0bb23ep+0}, {0x1.d646a8p-25, 0x1.0be0a4p+0}, {0x1.791b22p-26, 0x1.0c0f14p+0},
  {-0x1.0f98c4p-27, 0x1.0c3d8cp+0}, {-0x1.284a36p-25, 0x1.0c6c0cp+0}, {-0x1.edd39ap-25, 0x1.0c9a94p+0},
  {0x1.6e48fep-25, 0x1.0cc922p+0}, {0x1.ddaee6p-26, 0x1.0cf7bap+0}, {0x1.2d482ep-26, 0x1.0d265ap+0},
  {0x1.a1ef02p-27, 0x1.0d5502p+0}, {0x1.9caef6p-27, 0x1.0d83b2p+0}, {0x1.2b03b6p-26, 0x1.0db26ap+0},
  {0x1.ec98cp-26, 0x1.0de12ap+0}, {0x1.8c5a12p-25, 0x1.0e0ff2p+0}, {-0x1.a585ccp-25, 0x1.0e3ec4p+0},
  {-0x1.3906fap-26, 0x1.0e6d9cp+0}, {0x1.546272p-26, 0x1.0e9c7cp+0}, {-0x1.ce96f2p-25, 0x1.0ecb66p+0},
  {-0x1.02b1dap-31, 0x1.0efa56p+0}, {-0x1.f35898p-25, 0x1.0f295p+0}, {0x1.994736p-27, 0x1.0f585p+0},
  {-0x1.e871dap-26, 0x1.0f875ap+0}, {0x1.ffda64p-25, 0x1.0fb66ap+0}, {0x1.455f64p-25, 0x1.0fe584p+0},
  {0x1.be5474p-26, 0x1.1014a6p+0}, {0x1.a01f0cp-26, 0x1.1043dp+0}, {0x1.1ae468p-25, 0x1.107302p+0},
  {0x1.c27e7cp-25, 0x1.10a23cp+0}, {-0x1.364c22p-25, 0x1.10d18p+0}, {0x1.9ad93p-28, 0x1.1100cap+0},
  {-0x1.fdb496p-25, 0x1.11301ep+0}, {0x1.cae1fap-28, 0x1.115f78p+0}, {-0x1.249a48p-25, 0x1.118edcp+0},
  {0x1.eb4066p-25, 0x1.11be46p+0}, {0x1.6bc556p-25, 0x1.11edbap+0}, {0x1.5fce1ap-25, 0x1.121d36p+0},
  {0x1.ca34b8p-25, 0x1.124cbap+0}, {-0x1.522c4p-25, 0x1.127c48p+0}, {0x1.b0c73p-30, 0x1.12abdcp+0},
  {0x1.ec27acp-25, 0x1.12db78p+0}, {0x1.325074p-27, 0x1.130b1ep+0}, {-0x1.9cafd8p-26, 0x1.133accp+0},
  {-0x1.61bf6ap-25, 0x1.136a82p+0}, {-0x1.6ac4dcp-25, 0x1.139a4p+0}, {-0x1.cd1478p-26, 0x1.13ca06p+0},
  {0x1.6e77aep-28, 0x1.13f9d4p+0}, {0x1.d525bcp-25, 0x1.1429aap+0}, {0x1.25996ep-29, 0x1.14598ap+0},
  {-0x1.17b57ap-25, 0x1.148972p+0}, {-0x1.a626f4p-25, 0x1.14b962p+0}, {-0x1.9619dap-25, 0x1.14e95ap+0},
  {-0x1.c9595ap-26, 0x1.15195ap+0}, {0x1.c40a5p-27, 0x1.154962p+0}, {-0x1.92299ap-25, 0x1.157974p+0},
  {0x1.14b1cap-25, 0x1.15a98cp+0}, {0x1.a1e0fap-27, 0x1.15d9aep+0}, {0x1.b03708p-27, 0x1.1609d8p+0},
  {0x1.2256d6p-25, 0x1.163a0ap+0}, {-0x1.71c788p-25, 0x1.166a46p+0}, {0x1.653056p-26, 0x1.169a88p+0},
  {-0x1.b69046p-27, 0x1.16cad4p+0}, {-0x1.9f2b78p-26, 0x1.16fb28p+0}, {-0x1.c15742p-27, 0x1.172b84p+0},
  {0x1.660664p-26, 0x1.175be8p+0}, {-0x1.62a2aep-25, 0x1.178c56p+0}, {0x1.51a112p-25, 0x1.17bccap+0},
  {0x1.a56efp-26, 0x1.17ed48p+0}, {0x1.238a0ep-25, 0x1.181dcep+0}, {-0x1.b8fd26p-25, 0x1.184e5ep+0},
  {0x1.003196p-27, 0x1.187ef4p+0}, {-0x1.dcdc86p-26, 0x1.18af94p+0}, {-0x1.418192p-25, 0x1.18e03cp+0},
  {-0x1.6c82f8p-26, 0x1.1910ecp+0}, {0x1.6c7d22p-26, 0x1.1941a4p+0}, {-0x1.f228b4p-26, 0x1.197266p+0},
  {-0x1.c14caap-25, 0x1.19a33p+0}, {-0x1.9f7c48p-25, 0x1.19d402p+0}, {-0x1.21693cp-26, 0x1.1a04dcp+0},
  {0x1.6df96ep-25, 0x1.1a35bep+0}, {0x1.7df5e4p-27, 0x1.1a66aap+0}, {0x1.1b1e7cp-27, 0x1.1a979ep+0},
  {0x1.26c882p-25, 0x1.1ac89ap+0}, {-0x1.fb1d78p-26, 0x1.1af9ap+0}, {0x1.dcb38ap-25, 0x1.1b2aacp+0},
  {0x1.b8817ep-25, 0x1.1b5bc2p+0}, {-0x1.673236p-25, 0x1.1b8ce2p+0}, {0x1.011734p-26, 0x1.1bbe08p+0},
  {-0x1.1aa2bep-26, 0x1.1bef38p+0}, {-0x1.1ba9dcp-26, 0x1.1c207p+0}, {0x1.03eb46p-26, 0x1.1c51bp+0},
  {-0x1.5afc72p-25, 0x1.1c82fap+0}, {0x1.de4a9p-25, 0x1.1cb44ap+0}, {-0x1.cf3f18p-25, 0x1.1ce5a6p+0},
  {-0x1.828a8ap-27, 0x1.1d1708p+0}, {-0x1.d2e8cap-25, 0x1.1d4874p+0}, {0x1.dce63ap-25, 0x1.1d79e6p+0},
  {-0x1.4e3d44p-25, 0x1.1dab64p+0}, {0x1.5d4b1cp-26, 0x1.1ddce8p+0}, {-0x1.4bbfdap-28, 0x1.1e0e76p+0},
  {0x1.631fdcp-28, 0x1.1e400cp+0}, {0x1.b333dp-25, 0x1.1e71aap+0}, {0x1.b7c998p-27, 0x1.1ea352p+0},
  {0x1.7e6c8ep-27, 0x1.1ed502p+0}, {0x1.8b29f4p-25, 0x1.1f06bap+0}, {-0x1.8c971ep-30, 0x1.1f387cp+0},
  {-0x1.904fbep-27, 0x1.1f6a46p+0}, {0x1.0e3394p-26, 0x1.1f9c18p+0}, {-0x1.47dd9p-25, 0x1.1fcdf4p+0},
  {-0x1.cdfb7cp-25, 0x1.1fffd8p+0}, {-0x1.0840f2p-25, 0x1.2031c4p+0}, {0x1.0c519ap-25, 0x1.2063b8p+0},
  {0x1.caf0eap-27, 0x1.2095b6p+0}, {0x1.2dff82p-25, 0x1.20c7bcp+0}, {-0x1.7dc6ep-26, 0x1.20f9ccp+0},
  {-0x1.50eafcp-25, 0x1.212be4p+0}, {-0x1.0a29fcp-26, 0x1.215e04p+0}, {0x1.a7a138p-25, 0x1.21902cp+0},
  {0x1.383ad6p-25, 0x1.21c25ep+0}, {-0x1.d0446ep-25, 0x1.21f49ap+0}, {0x1.224f58p-26, 0x1.2226dcp+0},
  {0x1.7e0f94p-27, 0x1.225928p+0}, {0x1.9dd584p-25, 0x1.228b7cp+0}, {0x1.3c8968p-27, 0x1.22bddap+0},
  {0x1.d9c2eap-27, 0x1.22f04p+0}, {-0x1.e9388p-25, 0x1.2322bp+0}, {0x1.332e0cp-25, 0x1.235526p+0},
  {0x1.ceac48p-25, 0x1.2387a6p+0}, {-0x1.3b5618p-29, 0x1.23ba3p+0}, {-0x1.c3b7e4p-27, 0x1.23ecc2p+0},
  {0x1.7417fap-26, 0x1.241f5cp+0}, {-0x1.1f7afep-26, 0x1.2452p+0}, {-0x1.2cff88p-27, 0x1.2484acp+0},
  {0x1.8a8fe2p-25, 0x1.24b76p+0}, {0x1.e97acep-26, 0x1.24ea1ep+0}, {0x1.f654c8p-25, 0x1.251ce4p+0},
  {0x1.24c558p-26, 0x1.254fb4p+0}, {0x1.97e88p-26, 0x1.25828cp+0}, {-0x1.59e8c8p-25, 0x1.25b56ep+0},
  {-0x1.dc2632p-25, 0x1.25e858p+0}, {-0x1.6f6a6ep-26, 0x1.261b4ap+0}, {-0x1.e9869p-25, 0x1.264e46p+0},
  {-0x1.6e8a68p-25, 0x1.26814ap+0}, {0x1.789f38p-26, 0x1.26b456p+0}, {0x1.3430bap-26, 0x1.26e76cp+0},
  {-0x1.d21ebap-25, 0x1.271a8cp+0}, {0x1.7abc4ap-25, 0x1.274db2p+0}, {-0x1.7c441ap-25, 0x1.2780e4p+0},
  {0x1.4bf31ap-25, 0x1.27b41cp+0}, {0x1.d67574p-25, 0x1.27e75ep+0}, {0x1.32b832p-28, 0x1.281aaap+0},
  {0x1.f5638p-28, 0x1.284dfep+0}, {-0x1.dd752ap-25, 0x1.28815cp+0}, {0x1.d507e6p-25, 0x1.28b4cp+0},
  {-0x1.4d8c4ep-26, 0x1.28e83p+0}, {-0x1.4dc892p-25, 0x1.291ba8p+0}, {-0x1.ce811cp-29, 0x1.294f28p+0},
  {-0x1.110cd4p-25, 0x1.2982b2p+0}, {-0x1.38f3d8p-28, 0x1.29b644p+0}, {-0x1.5c0424p-25, 0x1.29e9ep+0},
  {-0x1.5948bep-26, 0x1.2a1d84p+0}, {0x1.ea1accp-25, 0x1.2a513p+0}, {-0x1.94ac22p-25, 0x1.2a84e8p+0},
  {0x1.b443c4p-26, 0x1.2ab8a6p+0}, {0x1.39a07p-25, 0x1.2aec6ep+0}, {-0x1.cc517p-27, 0x1.2b204p+0},
  {-0x1.46feb8p-28, 0x1.2b541ap+0}, {-0x1.e4a4cep-25, 0x1.2b87fep+0}, {-0x1.a34584p-25, 0x1.2bbbeap+0},
  {0x1.3cb8ap-26, 0x1.2befdep+0}, {0x1.c6befep-26, 0x1.2c23dcp+0}, {-0x1.a23934p-26, 0x1.2c57e4p+0},
  {-0x1.efe05p-27, 0x1.2c8bf4p+0}, {0x1.e5ed82p-25, 0x1.2cc00cp+0}, {-0x1.a84ad8p-25, 0x1.2cf43p+0},
  {0x1.b900c2p-26, 0x1.2d285ap+0}, {0x1.777142p-25, 0x1.2d5c8ep+0}, {0x1.5d5346p-28, 0x1.2d90ccp+0},
  {0x1.f89df8p-26, 0x1.2dc512p+0}, {-0x1.37d4eep-29, 0x1.2df962p+0}, {0x1.fed38cp-26, 0x1.2e2dbap+0},
  {0x1.c14834p-28, 0x1.2e621cp+0}, {0x1.99e5c8p-25, 0x1.2e9686p+0}, {0x1.27c5eap-25, 0x1.2ecafap+0},
  {-0x1.1b1022p-25, 0x1.2eff78p+0}, {-0x1.2b7566p-25, 0x1.2f33fep+0}, {0x1.f37b48p-26, 0x1.2f688cp+0},
  {0x1.57b10ep-25, 0x1.2f9d24p+0}, {-0x1.ce51b4p-30, 0x1.2fd1c6p+0}, {0x1.94f7fap-26, 0x1.30067p+0},
  {-0x1.a599eap-29, 0x1.303b24p+0}, {0x1.4636e2p-25, 0x1.306fep+0}, {0x1.deb09ep-26, 0x1.30a4a6p+0},
  {-0x1.1bcap-25, 0x1.30d976p+0}, {-0x1.b00842p-26, 0x1.310e4ep+0}, {0x1.bdd66p-25, 0x1.31432ep+0},
  {-0x1.570d7ep-25, 0x1.31781ap+0}, {0x1.ec7dd6p-25, 0x1.31ad0cp+0}, {-0x1.d1663p-27, 0x1.31e20ap+0},
  {-0x1.d993e8p-27, 0x1.32171p+0}, {0x1.e98ac2p-25, 0x1.324c1ep+0}, {-0x1.515a98p-25, 0x1.328138p+0},
  {0x1.dc1b4ap-25, 0x1.32b658p+0}, {-0x1.15c574p-26, 0x1.32eb84p+0}, {-0x1.064674p-26, 0x1.3320b8p+0},
  {0x1.f68bc4p-25, 0x1.3355f4p+0}, {-0x1.1aa33ap-25, 0x1.338b3cp+0}, {-0x1.b37d2p-25, 0x1.33c08cp+0},
  {0x1.798daap-28, 0x1.33f5e4p+0}, {0x1.213aecp-26, 0x1.342b46p+0}, {-0x1.180a3cp-26, 0x1.3460b2p+0},
  {0x1.b8fe8cp-26, 0x1.349626p+0}, {0x1.9ac0f8p-26, 0x1.34cba4p+0}, {-0x1.6c562p-26, 0x1.35012cp+0},
  {0x1.544e62p-27, 0x1.3536bcp+0}, {-0x1.b5803cp-30, 0x1.356c56p+0}, {-0x1.db31cap-25, 0x1.35a1fap+0},
  {-0x1.10451ap-25, 0x1.35d7a6p+0}, {-0x1.a9accp-25, 0x1.360d5cp+0}, {0x1.6f441ep-27, 0x1.36431ap+0},
  {0x1.036e8ep-25, 0x1.3678e2p+0}, {0x1.419adap-27, 0x1.36aeb4p+0}, {-0x1.ba0b1p-25, 0x1.36e49p+0},
  {-0x1.18aac6p-25, 0x1.371a74p+0}, {-0x1.c83bdcp-25, 0x1.375062p+0}, {0x1.d3f668p-28, 0x1.378658p+0},
  {0x1.e585cap-26, 0x1.37bc58p+0}, {0x1.8f3aa4p-27, 0x1.37f262p+0}, {-0x1.6f1f18p-25, 0x1.382876p+0},
  {-0x1.058dfcp-26, 0x1.385e92p+0}, {-0x1.a7d238p-26, 0x1.3894b8p+0}, {0x1.a0bb0cp-25, 0x1.38cae6p+0},
  {-0x1.219974p-25, 0x1.39012p+0}, {-0x1.17a4fep-25, 0x1.393762p+0}, {0x1.c1da9cp-25, 0x1.396dacp+0},
  {-0x1.23afc4p-26, 0x1.39a402p+0}, {-0x1.ef250ep-30, 0x1.39da6p+0}, {-0x1.678aaap-26, 0x1.3a10c8p+0},
  {0x1.84880cp-25, 0x1.3a4738p+0}, {-0x1.634c02p-25, 0x1.3a7db4p+0}, {-0x1.67fbe8p-25, 0x1.3ab438p+0},
  {0x1.79be7ep-25, 0x1.3aeac4p+0}, {-0x1.75ac32p-26, 0x1.3b215cp+0}, {-0x1.3930bap-32, 0x1.3b57fcp+0},
  {-0x1.673a08p-27, 0x1.3b8ea6p+0}, {-0x1.bda20ep-25, 0x1.3bc55ap+0}, {-0x1.55204ep-28, 0x1.3bfc16p+0},
  {0x1.89d472p-27, 0x1.3c32dcp+0}, {-0x1.30c7a4p-29, 0x1.3c69acp+0}, {-0x1.87de1ap-25, 0x1.3ca086p+0},
  {0x1.d2e004p-31, 0x1.3cd768p+0}, {0x1.3b785cp-26, 0x1.3d0e54p+0}, {0x1.f602dp-28, 0x1.3d454ap+0},
  {-0x1.125bp-25, 0x1.3d7c4ap+0}, {0x1.5b6f5ap-26, 0x1.3db352p+0}, {0x1.824684p-25, 0x1.3dea64p+0},
  {0x1.6ea03ap-25, 0x1.3e218p+0}, {0x1.d8504ep-27, 0x1.3e58a6p+0}, {-0x1.640e14p-25, 0x1.3e8fd6p+0},
  {-0x1.c75d16p-29, 0x1.3ec70ep+0}, {0x1.40b772p-27, 0x1.3efe5p+0}, {-0x1.ad1782p-29, 0x1.3f359cp+0},
  {-0x1.5a21aap-25, 0x1.3f6cf2p+0}, {0x1.2b2006p-26, 0x1.3fa45p+0}, {0x1.b796dap-25, 0x1.3fdbb8p+0},
  {-0x1.f0b944p-25, 0x1.40132cp+0}, {0x1.9ff41cp-25, 0x1.404aa6p+0}, {0x1.b3d012p-27, 0x1.40822cp+0},
  {-0x1.8663fp-25, 0x1.40b9bcp+0}, {-0x1.b5ec96p-28, 0x1.40f154p+0}, {0x1.7cf788p-27, 0x1.4128f6p+0},
  {0x1.f72e2ap-28, 0x1.4160a2p+0}, {-0x1.28dbf8p-26, 0x1.419858p+0}, {0x1.e89b1ep-25, 0x1.41d016p+0},
  {-0x1.1a9756p-27, 0x1.4207ep+0}, {0x1.c251a2p-26, 0x1.423fb2p+0}, {0x1.636152p-25, 0x1.42778ep+0},
  {0x1.435e7ep-25, 0x1.42af74p+0}, {0x1.08f78p-26, 0x1.42e764p+0}, {-0x1.abd5dap-26, 0x1.431f5ep+0},
  {0x1.37870ap-25, 0x1.43576p+0}, {-0x1.4fd134p-25, 0x1.438f6ep+0}, {-0x1.a257a6p-27, 0x1.43c784p+0},
  {-0x1.ed18bp-30, 0x1.43ffa4p+0}, {-0x1.03ab82p-27, 0x1.4437cep+0}, {-0x1.f3797ap-26, 0x1.447002p+0},
  {0x1.c981b8p-25, 0x1.44a83ep+0}, {0x1.8624b4p-30, 0x1.44e086p+0}, {0x1.d1b2ccp-25, 0x1.4518d6p+0},
  {-0x1.c52f06p-26, 0x1.455132p+0}, {-0x1.a96b3ap-30, 0x1.458996p+0}, {0x1.53e918p-27, 0x1.45c204p+0},
  {0x1.1e73d2p-27, 0x1.45fa7cp+0}, {-0x1.8ff90cp-28, 0x1.4632fep+0}, {-0x1.147538p-25, 0x1.466b8ap+0},
  {0x1.a3a00ap-25, 0x1.46a41ep+0}, {-0x1.9659bep-31, 0x1.46dcbep+0}, {0x1.f104fap-25, 0x1.471566p+0},
  {-0x1.cb76cep-27, 0x1.474e1ap+0}, {0x1.a2cc8ep-26, 0x1.4786d6p+0}, {0x1.c13936p-25, 0x1.47bf9cp+0},
  {-0x1.9ffc04p-25, 0x1.47f86ep+0}, {-0x1.4ecfe8p-25, 0x1.483148p+0}, {-0x1.47d866p-25, 0x1.486a2cp+0},
  {-0x1.87aad2p-25, 0x1.48a31ap+0}, {0x1.f52414p-25, 0x1.48dc1p+0}, {0x1.320028p-25, 0x1.491512p+0},
  {0x1.92aed2p-28, 0x1.494e1ep+0}, {-0x1.066dccp-25, 0x1.498734p+0}, {0x1.8b22d8p-25, 0x1.49c052p+0},
  {-0x1.58a006p-29, 0x1.49f97cp+0}, {-0x1.e50584p-25, 0x1.4a32bp+0}, {0x1.00fdbap-28, 0x1.4a6becp+0},
  {0x1.fd55b4p-25, 0x1.4aa532p+0}, {-0x1.27cbc2p-27, 0x1.4ade84p+0}, {0x1.4db6fap-25, 0x1.4b17dep+0},
  {-0x1.383abcp-25, 0x1.4b5144p+0}, {0x1.3d5282p-28, 0x1.4b8ab2p+0}, {0x1.70d91ep-25, 0x1.4bc42ap+0},
  {-0x1.593abcp-25, 0x1.4bfdaep+0}, {-0x1.98e856p-28, 0x1.4c373ap+0}, {0x1.cd4df2p-26, 0x1.4c70dp+0},
  {0x1.f786b4p-25, 0x1.4caa7p+0}, {-0x1.fa0fbap-26, 0x1.4ce41cp+0}, {0x1.8e3b6p-30, 0x1.4d1ddp+0},
  {0x1.176b0ep-25, 0x1.4d578ep+0}, {-0x1.d8a47cp-25, 0x1.4d9158p+0}, {-0x1.8088bcp-26, 0x1.4dcb2ap+0},
  {0x1.901194p-27, 0x1.4e0506p+0}, {0x1.97af66p-25, 0x1.4e3eecp+0}, {-0x1.21c92cp-25, 0x1.4e78dep+0},
  {0x1.d8abfep-28, 0x1.4eb2d8p+0}, {0x1.b1c6cep-25, 0x1.4eecdcp+0}, {-0x1.747284p-26, 0x1.4f26ecp+0},
  {0x1.f523dcp-26, 0x1.4f6104p+0}, {-0x1.2c5a6cp-25, 0x1.4f9b28p+0}, {0x1.a8ff06p-26, 0x1.4fd554p+0},
  {-0x1.fec3b6p-26, 0x1.500f8cp+0}, {0x1.5b8082p-25, 0x1.5049ccp+0}, {-0x1.759c24p-29, 0x1.508418p+0},
  {-0x1.54706ap-25, 0x1.50be6ep+0}, {0x1.a7bd62p-25, 0x1.50f8ccp+0}, {0x1.c1623p-26, 0x1.513336p+0},
  {0x1.67b32p-27, 0x1.516daap+0}, {0x1.6f31e8p-29, 0x1.51a828p+0}, {0x1.b47628p-29, 0x1.51e2bp+0},
  {0x1.a9b5dep-27, 0x1.521d42p+0}, {0x1.07e9dep-25, 0x1.5257dep+0}, {0x1.f741bp-25, 0x1.529284p+0},
  {-0x1.880abp-26, 0x1.52cd36p+0}, {0x1.b3362ep-26, 0x1.5307fp+0}, {-0x1.2c561p-25, 0x1.5342b6p+0},
  {0x1.2daecp-25, 0x1.537d84p+0}, {-0x1.4ce51p-29, 0x1.53b85ep+0}, {-0x1.e088f6p-26, 0x1.53f342p+0},
  {-0x1.612a5cp-25, 0x1.542e3p+0}, {-0x1.63f5fp-25, 0x1.546928p+0}, {-0x1.ea393ep-26, 0x1.54a42ap+0},
  {-0x1.1132bap-29, 0x1.54df36p+0}, {0x1.4bb242p-25, 0x1.551a4cp+0}, {-0x1.b67fc4p-26, 0x1.55556ep+0},
  {0x1.7da37cp-25, 0x1.559098p+0}, {0x1.67a82ep-27, 0x1.55cbcep+0}, {-0x1.0b7798p-27, 0x1.56070ep+0},
  {-0x1.5495aep-27, 0x1.564258p+0}, {0x1.351818p-28, 0x1.567dacp+0}, {0x1.340b8ep-25, 0x1.56b90ap+0},
  {-0x1.295b04p-25, 0x1.56f474p+0}, {0x1.1200aep-25, 0x1.572fe6p+0}, {-0x1.64f568p-29, 0x1.576b64p+0},
  {-0x1.3d70e4p-26, 0x1.57a6ecp+0}, {-0x1.074eccp-26, 0x1.57e27ep+0}, {0x1.f3bd6p-28, 0x1.581e1ap+0},
  {0x1.ab394p-25, 0x1.5859cp+0}, {-0x1.ce6c6p-28, 0x1.589572p+0}, {-0x1.6d07p-25, 0x1.58d12ep+0},
  {-0x1.eadcc2p-25, 0x1.590cf4p+0}, {-0x1.afb7dap-25, 0x1.5948c4p+0}, {-0x1.70015ap-26, 0x1.59849ep+0},
  {0x1.ffc1f2p-26, 0x1.59c082p+0}, {-0x1.08f41cp-26, 0x1.59fc72p+0}, {-0x1.41784ep-25, 0x1.5a386cp+0},
  {-0x1.337faep-25, 0x1.5a747p+0}, {-0x1.5bd5ecp-27, 0x1.5ab07ep+0}, {0x1.57c1a4p-25, 0x1.5aec96p+0},
  {-0x1.1df2e2p-28, 0x1.5b28bap+0}, {-0x1.8bb1cap-26, 0x1.5b64e8p+0}, {-0x1.15e18p-26, 0x1.5ba12p+0},
  {0x1.212fd6p-26, 0x1.5bdd62p+0}, {-0x1.6fa06ep-25, 0x1.5c19bp+0}, {0x1.78054ep-25, 0x1.5c5606p+0},
  {0x1.4b28d6p-25, 0x1.5c9268p+0}, {-0x1.f29578p-25, 0x1.5cced6p+0}, {-0x1.eca534p-28, 0x1.5d0b4cp+0},
  {-0x1.923318p-25, 0x1.5d47cep+0}, {-0x1.ecce8ep-25, 0x1.5d845ap+0}, {-0x1.49c42cp-25, 0x1.5dc0fp+0},
  {0x1.6a3e32p-27, 0x1.5dfd9p+0}, {-0x1.f85e84p-26, 0x1.5e3a3cp+0}, {-0x1.4a5bd6p-25, 0x1.5e76f2p+0},
  {-0x1.18a19ap-26, 0x1.5eb3b2p+0}, {0x1.4197e2p-25, 0x1.5ef07cp+0}, {0x1.1826e8p-28, 0x1.5f2d52p+0},
  {0x1.b9d6e2p-29, 0x1.5f6a32p+0}, {0x1.2f0982p-25, 0x1.5fa71cp+0}, {-0x1.3e1cb6p-26, 0x1.5fe412p+0},
  {-0x1.4b00f6p-25, 0x1.602112p+0}, {-0x1.a248fep-26, 0x1.605e1cp+0}, {0x1.a46304p-26, 0x1.609b3p+0},
  {-0x1.754f6ap-27, 0x1.60d85p+0}, {-0x1.70236ep-27, 0x1.61157ap+0}, {0x1.b37dbep-26, 0x1.6152aep+0},
  {-0x1.709f58p-26, 0x1.618feep+0}, {-0x1.0e86d8p-25, 0x1.61cd38p+0}, {-0x1.29c2ep-28, 0x1.620a8cp+0},
  {-0x1.f8b55p-25, 0x1.6247ecp+0}, {0x1.7ab1dcp-25, 0x1.628554p+0}, {-0x1.c752a6p-25, 0x1.62c2cap+0},
  {0x1.13b7f4p-27, 0x1.630048p+0}, {-0x1.736b02p-27, 0x1.633dd2p+0}, {0x1.5c14fap-27, 0x1.637b66p+0},
  {-0x1.9bbf46p-25, 0x1.63b906p+0}, {0x1.ce8b1ap-25, 0x1.63f6aep+0}, {-0x1.66679cp-25, 0x1.643464p+0},
  {0x1.923a9p-26, 0x1.647222p+0}, {0x1.833c5cp-27, 0x1.64afecp+0}, {0x1.6463c8p-25, 0x1.64edcp+0},
  {-0x1.43704ap-28, 0x1.652bap+0}, {-0x1.07bc74p-27, 0x1.65698ap+0}, {0x1.1b9872p-25, 0x1.65a77ep+0},
  {-0x1.83da54p-30, 0x1.65e57ep+0}, {0x1.2a9112p-27, 0x1.662388p+0}, {-0x1.dc6474p-25, 0x1.66619ep+0},
  {0x1.82817cp-25, 0x1.669fbcp+0}, {-0x1.94eecap-25, 0x1.66dde8p+0}, {0x1.c20cfep-26, 0x1.671c1cp+0},
  {0x1.d03b7ep-26, 0x1.675a5cp+0}, {-0x1.7bebfap-25, 0x1.6798a8p+0}, {0x1.b8a70ep-25, 0x1.67d6fcp+0},
  {-0x1.766ad2p-25, 0x1.68155ep+0}, {0x1.f53ad8p-26, 0x1.6853c8p+0}, {0x1.0f7f7p-25, 0x1.68923ep+0},
  {-0x1.34047ap-25, 0x1.68d0cp+0}, {-0x1.cc2d58p-25, 0x1.690f4cp+0}, {-0x1.6a7326p-26, 0x1.694de2p+0},
  {-0x1.eb66e6p-25, 0x1.698c84p+0}, {-0x1.6af266p-25, 0x1.69cb3p+0}, {0x1.9fcef4p-26, 0x1.6a09e6p+0},
  {0x1.91d5e6p-26, 0x1.6a48a8p+0}, {-0x1.7c231cp-25, 0x1.6a8776p+0}, {-0x1.fb7d3p-25, 0x1.6ac64ep+0},
  {-0x1.62ba3p-26, 0x1.6b053p+0}, {-0x1.99fc02p-25, 0x1.6b441ep+0}, {-0x1.6324e2p-26, 0x1.6b8316p+0},
  {-0x1.f45842p-25, 0x1.6bc21ap+0}, {-0x1.5e84a8p-25, 0x1.6c0128p+0}, {0x1.13b1dp-25, 0x1.6c404p+0},
  {0x1.661542p-25, 0x1.6c7f64p+0}, {-0x1.8e3e4p-27, 0x1.6cbe94p+0}, {-0x1.15c4dep-27, 0x1.6cfdcep+0},
  {0x1.c43c6p-25, 0x1.6d3d12p+0}, {0x1.bd45f2p-25, 0x1.6d7c62p+0}, {-0x1.5a1c7p-27, 0x1.6dbbbep+0},
  {-0x1.cd72e8p-27, 0x1.6dfb24p+0}, {0x1.6a93cep-25, 0x1.6e3a94p+0}, {0x1.4719dcp-25, 0x1.6e7a1p+0},
  {-0x1.b3f508p-26, 0x1.6eb998p+0}, {-0x1.e9b146p-26, 0x1.6ef92ap+0}, {0x1.f4a1b8p-26, 0x1.6f38c6p+0},
  {0x1.eea7fcp-26, 0x1.6f786ep+0}, {-0x1.f3f91cp-26, 0x1.6fb822p+0}, {-0x1.ab9aep-26, 0x1.6ff7ep+0},
  {0x1.67b55cp-25, 0x1.7037a8p+0}, {0x1.c2607ep-25, 0x1.70777cp+0}, {0x1.f04a84p-28, 0x1.70b75cp+0},
  {0x1.bd0ba2p-26, 0x1.70f746p+0}, {-0x1.614d58p-27, 0x1.71373cp+0}, {0x1.3aaa62p-26, 0x1.71773cp+0},
  {-0x1.e544dcp-28, 0x1.71b748p+0}, {0x1.1d8beep-25, 0x1.71f75ep+0}, {0x1.5f9846p-26, 0x1.72378p+0},
  {-0x1.820dfep-25, 0x1.7277aep+0}, {-0x1.7427cap-25, 0x1.72b7e6p+0}, {0x1.bab422p-26, 0x1.72f828p+0},
  {0x1.765396p-25, 0x1.733876p+0}, {0x1.6a85c8p-27, 0x1.7378dp+0}, {0x1.8e20f8p-25, 0x1.73b934p+0},
  {0x1.14b02ep-25, 0x1.73f9a4p+0}, {-0x1.0dd24p-25, 0x1.743a2p+0}, {-0x1.ab0deep-26, 0x1.747aa6p+0},
  {0x1.c1720ep-25, 0x1.74bb36p+0}, {-0x1.45068p-25, 0x1.74fbd4p+0}, {-0x1.e50f42p-25, 0x1.753c7cp+0},
  {-0x1.ac6308p-29, 0x1.757d2ep+0}, {0x1.db76d6p-29, 0x1.75bdecp+0}, {-0x1.37b306p-25, 0x1.75feb6p+0},
  {-0x1.7217e2p-29, 0x1.763f8ap+0}, {-0x1.f2bcf2p-27, 0x1.76806ap+0}, {0x1.9b8926p-25, 0x1.76c154p+0},
  {-0x1.ca923ep-25, 0x1.77024cp+0}, {0x1.54e554p-25, 0x1.77434cp+0}, {-0x1.0228aep-25, 0x1.77845ap+0},
  {-0x1.97a856p-26, 0x1.77c572p+0}, {0x1.fbcba8p-25, 0x1.780694p+0}, {-0x1.4ebf7ap-26, 0x1.7847c4p+0},
  {-0x1.62d868p-26, 0x1.7888fep+0}, {0x1.e19114p-25, 0x1.78ca42p+0}, {-0x1.d4f8c2p-26, 0x1.790b94p+0},
  {-0x1.11a866p-25, 0x1.794cfp+0}, {0x1.6ff9ep-25, 0x1.798e56p+0}, {-0x1.61a8p-25, 0x1.79cfcap+0},
  {-0x1.829fdp-25, 0x1.7a1148p+0}, {0x1.11015cp-25, 0x1.7a52dp+0}, {-0x1.a2d4eap-25, 0x1.7a9466p+0},
  {-0x1.9a325cp-25, 0x1.7ad606p+0}, {0x1.2ed9fcp-25, 0x1.7b17bp+0}, {-0x1.43be42p-25, 0x1.7b5968p+0},
  {-0x1.dc1184p-26, 0x1.7b9b2ap+0}, {-0x1.cc1286p-25, 0x1.7bdcf8p+0}, {0x1.30c132p-28, 0x1.7c1edp+0},
  {0x1.d8d73ep-26, 0x1.7c60b4p+0}, {0x1.15b9e8p-26, 0x1.7ca2a4p+0}, {-0x1.f53c36p-26, 0x1.7ce4ap+0},
  {0x1.7fc378p-27, 0x1.7d26a6p+0}, {0x1.3d01fep-26, 0x1.7d68b8p+0}, {-0x1.d7af54p-28, 0x1.7daad6p+0},
  {0x1.d784ap-25, 0x1.7decfep+0}, {-0x1.261634p-25, 0x1.7e2f34p+0}, {-0x1.2fcc86p-25, 0x1.7e7174p+0},
  {0x1.be5c38p-25, 0x1.7eb3bep+0}, {-0x1.5e82eep-27, 0x1.7ef616p+0}, {0x1.247124p-26, 0x1.7f3878p+0},
  {0x1.ff9304p-27, 0x1.7f7ae6p+0}, {-0x1.153db8p-26, 0x1.7fbd6p+0}, {0x1.76abbep-25, 0x1.7fffe4p+0},
  {-0x1.783cbep-25, 0x1.804276p+0}, {-0x1.5358e8p-25, 0x1.808512p+0}, {0x1.e95756p-25, 0x1.80c7b8p+0},
  {0x1.07530cp-27, 0x1.810a6cp+0}, {0x1.ba20dcp-25, 0x1.814d2ap+0}, {-0x1.a9c236p-25, 0x1.818ff6p+0},
  {-0x1.e5d192p-25, 0x1.81d2ccp+0}, {0x1.09f654p-25, 0x1.8215acp+0}, {-0x1.accc7cp-26, 0x1.82589ap+0},
  {0x1.f476aap-27, 0x1.829b92p+0}, {0x1.0887b4p-25, 0x1.82de96p+0}, {0x1.9fbc6cp-26, 0x1.8321a6p+0},
  {-0x1.46be08p-28, 0x1.8364c2p+0}, {-0x1.dd9274p-25, 0x1.83a7eap+0}, {-0x1.2925cap-27, 0x1.83eb1cp+0},
  {0x1.2a18d2p-26, 0x1.842e5ap+0}, {0x1.88f1ecp-26, 0x1.8471a4p+0}, {0x1.201af6p-27, 0x1.84b4fap+0},
  {-0x1.b87e04p-26, 0x1.84f85cp+0}, {0x1.5bb3aap-25, 0x1.853bc8p+0}, {-0x1.0c149cp-25, 0x1.857f42p+0},
  {-0x1.f14f2ap-30, 0x1.85c2c6p+0}, {0x1.558076p-27, 0x1.860656p+0}, {0x1.35cf48p-28, 0x1.8649f2p+0},
  {-0x1.2edb44p-26, 0x1.868d9ap+0}, {-0x1.e1065cp-25, 0x1.86d14ep+0}, {0x1.380262p-27, 0x1.87150cp+0},
  {0x1.f9b8ccp-25, 0x1.8758d6p+0}, {-0x1.b396f2p-26, 0x1.879caep+0}, {-0x1.43c9f8p-28, 0x1.87e09p+0},
  {0x1.1c32aep-29, 0x1.88247ep+0}, {-0x1.380ebcp-28, 0x1.886878p+0}, {-0x1.9d665ap-26, 0x1.88ac7ep+0},
  {-0x1.e13b06p-25, 0x1.88f09p+0}, {0x1.4afa3ep-26, 0x1.8934acp+0}, {-0x1.367384p-25, 0x1.8978d6p+0},
  {0x1.1e1604p-26, 0x1.89bd0ap+0}, {0x1.fa1152p-25, 0x1.8a014ap+0}, {-0x1.e28e6ep-26, 0x1.8a4598p+0},
  {-0x1.77245ep-28, 0x1.8a89fp+0}, {0x1.15506ep-27, 0x1.8ace54p+0}, {0x1.bdf8eap-27, 0x1.8b12c4p+0},
  {0x1.4ed81p-27, 0x1.8b574p+0}, {-0x1.3cf3fap-30, 0x1.8b9bc8p+0}, {-0x1.4a7a22p-26, 0x1.8be05cp+0},
  {-0x1.7a2bfap-25, 0x1.8c24fcp+0}, {0x1.7b6ab2p-25, 0x1.8c69a6p+0}, {0x1.fd35c4p-28, 0x1.8cae5ep+0},
  {-0x1.29576ep-25, 0x1.8cf322p+0}, {0x1.44917p-25, 0x1.8d37fp+0}, {-0x1.c9f30cp-27, 0x1.8d7cccp+0},
  {0x1.b5a098p-25, 0x1.8dc1b2p+0}, {-0x1.f79928p-28, 0x1.8e06a6p+0}, {0x1.b3ec14p-25, 0x1.8e4ba4p+0},
  {-0x1.b673d4p-27, 0x1.8e90bp+0}, {0x1.60973ep-25, 0x1.8ed5c6p+0}, {-0x1.baa232p-26, 0x1.8f1aeap+0},
  {0x1.b9a1e4p-26, 0x1.8f6018p+0}, {-0x1.6cdaf6p-25, 0x1.8fa554p+0}, {0x1.274e2ep-27, 0x1.8fea9ap+0},
  {-0x1.fafa6ep-25, 0x1.902feep+0}, {-0x1.b8d8ap-28, 0x1.90754cp+0}, {0x1.999c26p-25, 0x1.90bab6p+0},
  {-0x1.0953p-26, 0x1.91002ep+0}, {0x1.723ff8p-25, 0x1.9145bp+0}, {-0x1.f5eaf4p-27, 0x1.918b4p+0},
  {0x1.b053cep-25, 0x1.91d0dap+0}, {-0x1.31fb0ap-36, 0x1.921682p+0}, {-0x1.8aba04p-25, 0x1.925c36p+0},
  {0x1.14c81cp-25, 0x1.92a1f4p+0}, {-0x1.d6f8d4p-29, 0x1.92e7cp+0}, {-0x1.1d2ffp-25, 0x1.932d98p+0},
  {-0x1.e64744p-25, 0x1.93737cp+0}, {0x1.8b7cfap-25, 0x1.93b96ap+0}, {0x1.3c5006p-25, 0x1.93ff66p+0},
  {0x1.3065d6p-25, 0x1.94456ep+0}, {0x1.6bf31cp-25, 0x1.948b82p+0}, {0x1.f32d46p-25, 0x1.94d1a2p+0},
  {-0x1.35b586p-25, 0x1.9517dp+0}, {-0x1.4fcccep-30, 0x1.955e08p+0}, {0x1.790a42p-25, 0x1.95a44cp+0},
  {-0x1.4dc66ap-26, 0x1.95ea9ep+0}, {0x1.99f248p-25, 0x1.9630fap+0}, {0x1.fe2446p-28, 0x1.967764p+0},
  {-0x1.6263d4p-26, 0x1.96bddap+0}, {-0x1.34b5c8p-25, 0x1.97045cp+0}, {-0x1.468b12p-25, 0x1.974aeap+0},
  {-0x1.c4ea16p-26, 0x1.979184p+0}, {-0x1.0d8d84p-31, 0x1.97d82ap+0}, {0x1.586fap-25, 0x1.981edcp+0},
  {-0x1.90892ap-26, 0x1.98659cp+0}, {0x1.9decd8p-25, 0x1.98ac66p+0}, {0x1.1e88a8p-26, 0x1.98f33ep+0},
  {0x1.003052p-29, 0x1.993a22p+0}, {0x1.23568p-28, 0x1.998112p+0}, {0x1.a17caep-26, 0x1.99c80ep+0},
  {-0x1.e6bf08p-25, 0x1.9a0f18p+0}, {0x1.1b66d4p-32, 0x1.9a562cp+0}, {-0x1.701b4ep-25, 0x1.9a9d4ep+0},
  {0x1.c6903ep-25, 0x1.9ae47ap+0}, {0x1.aa7fc2p-25, 0x1.9b2bb4p+0}, {-0x1.c005bp-25, 0x1.9b72fcp+0},
  {-0x1.d2e116p-27, 0x1.9bba4ep+0}, {0x1.90b08cp-25, 0x1.9c01acp+0}, {0x1.51f848p-27, 0x1.9c4918p+0},
  {-0x1.282d56p-28, 0x1.9c909p+0}, {0x1.4380f2p-28, 0x1.9cd814p+0}, {0x1.412af4p-25, 0x1.9d1fa4p+0},
  {-0x1.ad11cap-26, 0x1.9d6742p+0}, {0x1.e5a198p-25, 0x1.9daeeap+0}, {0x1.79f82cp-25, 0x1.9df6ap+0},
  {0x1.eac95ap-25, 0x1.9e3e62p+0}, {-0x1.873738p-26, 0x1.9e8632p+0}, {0x1.73194ap-25, 0x1.9ece0cp+0},
  {0x1.267192p-26, 0x1.9f15f4p+0}, {0x1.4228c4p-26, 0x1.9f5de8p+0}, {0x1.a0fe54p-25, 0x1.9fa5e8p+0},
  {-0x1.a2d99p-27, 0x1.9fedf6p+0}, {-0x1.77b606p-25, 0x1.a0361p+0}, {-0x1.87ac16p-25, 0x1.a07e36p+0},
  {-0x1.2886a6p-26, 0x1.a0c668p+0}, {0x1.66da4p-25, 0x1.a10ea6p+0}, {0x1.b80d8ap-27, 0x1.a156f2p+0},
  {0x1.0b1f2ap-26, 0x1.a19f4ap+0}, {0x1.b1d718p-25, 0x1.a1e7aep+0}, {-0x1.19a2a4p-30, 0x1.a2302p+0},
  {-0x1.4c065ep-26, 0x1.a2789ep+0}, {-0x1.0b858cp-28, 0x1.a2c128p+0}, {0x1.8945a6p-25, 0x1.a309bep+0},
  {0x1.79ef7cp-27, 0x1.a35262p+0}, {0x1.8a3afcp-27, 0x1.a39b12p+0}, {0x1.99dbdp-25, 0x1.a3e3cep+0},
  {0x1.182b5ep-30, 0x1.a42c98p+0}, {-0x1.31864ap-27, 0x1.a4756ep+0}, {0x1.3da5acp-26, 0x1.a4be5p+0},
  {-0x1.3140dcp-25, 0x1.a5074p+0}, {-0x1.b83b54p-25, 0x1.a5503cp+0}, {-0x1.e375p-26, 0x1.a59944p+0},
  {0x1.26a47ap-25, 0x1.a5e258p+0}, {0x1.2a8a68p-26, 0x1.a62b7ap+0}, {0x1.5e8c0ap-25, 0x1.a674a8p+0},
  {-0x1.e4878ep-27, 0x1.a6bde4p+0}, {-0x1.dabd64p-26, 0x1.a7072cp+0}, {0x1.8f1158p-31, 0x1.a7508p+0},
  {-0x1.99e994p-25, 0x1.a799e2p+0}, {-0x1.c96814p-25, 0x1.a7e35p+0}, {-0x1.07ac8ep-26, 0x1.a82ccap+0},
  {-0x1.c4ca7ap-25, 0x1.a87652p+0}, {-0x1.87da34p-25, 0x1.a8bfe6p+0}, {0x1.bb2e1cp-28, 0x1.a90986p+0},
  {-0x1.053d2p-26, 0x1.a95334p+0}, {0x1.3a164ep-27, 0x1.a99ceep+0}, {-0x1.50c048p-25, 0x1.a9e6b6p+0},
  {-0x1.5c01d6p-25, 0x1.aa308ap+0}, {0x1.897fd2p-28, 0x1.aa7a6ap+0}, {-0x1.4976p-26, 0x1.aac458p+0},
  {0x1.356ebap-28, 0x1.ab0e52p+0}, {-0x1.68242p-25, 0x1.ab585ap+0}, {-0x1.4cbec2p-25, 0x1.aba26ep+0},
  {0x1.f54376p-27, 0x1.abec8ep+0}, {-0x1.606432p-31, 0x1.ac36bcp+0}, {0x1.2f3e68p-25, 0x1.ac80f6p+0},
  {0x1.00301ep-28, 0x1.accb3ep+0}, {0x1.a29686p-26, 0x1.ad1592p+0}, {-0x1.70f622p-26, 0x1.ad5ff4p+0},
  {-0x1.e355b6p-27, 0x1.adaa62p+0}, {0x1.94b482p-25, 0x1.adf4dcp+0}, {0x1.749bd8p-25, 0x1.ae3f64p+0},
  {-0x1.a94b14p-26, 0x1.ae89fap+0}, {-0x1.4295p-25, 0x1.aed49cp+0}, {0x1.7a4734p-28, 0x1.af1f4ap+0},
  {-0x1.ea3e8cp-27, 0x1.af6a06p+0}, {0x1.88bccp-26, 0x1.afb4cep+0}, {-0x1.ede9dp-30, 0x1.afffa4p+0},
  {0x1.0e85dcp-25, 0x1.b04a86p+0}, {0x1.15e994p-28, 0x1.b09576p+0}, {0x1.31b6ccp-25, 0x1.b0e072p+0},
  {0x1.ff9c62p-28, 0x1.b12b7cp+0}, {0x1.51f51ap-25, 0x1.b17692p+0}, {0x1.b0f798p-27, 0x1.b1c1b6p+0},
  {0x1.93512ap-25, 0x1.b20ce6p+0}, {0x1.9765cep-26, 0x1.b25824p+0}, {-0x1.e61818p-25, 0x1.b2a37p+0},
  {0x1.8275bcp-25, 0x1.b2eec6p+0}, {-0x1.ec3a82p-26, 0x1.b33a2cp+0}, {-0x1.4b49eap-25, 0x1.b3859ep+0},
  {0x1.0eef58p-26, 0x1.b3d11cp+0}, {0x1.0d606ep-26, 0x1.b41ca8p+0}, {-0x1.4916cap-25, 0x1.b46842p+0},
  {-0x1.c6a61ep-26, 0x1.b4b3e8p+0}, {0x1.bc8678p-25, 0x1.b4ff9ap+0}, {-0x1.64fe56p-25, 0x1.b54b5cp+0},
  {0x1.bcab28p-25, 0x1.b59728p+0}, {-0x1.b3df3ep-26, 0x1.b5e304p+0}, {-0x1.24407p-25, 0x1.b62eecp+0},
  {0x1.c48f7p-26, 0x1.b67aep+0}, {0x1.3e38a6p-25, 0x1.b6c6e2p+0}, {-0x1.7ba216p-30, 0x1.b712f2p+0},
  {0x1.0897f8p-25, 0x1.b75f0ep+0}, {0x1.0053dep-26, 0x1.b7ab38p+0}, {-0x1.a09438p-25, 0x1.b7f77p+0},
  {-0x1.550eb6p-25, 0x1.b843b4p+0}, {0x1.674fp-25, 0x1.b89004p+0}, {-0x1.66e5bap-25, 0x1.b8dc64p+0},
  {-0x1.bb16c4p-25, 0x1.b928dp+0}, {0x1.bd4b5cp-27, 0x1.b97548p+0}, {0x1.1ceedp-25, 0x1.b9c1cep+0},
  {0x1.4956bep-27, 0x1.ba0e62p+0}, {-0x1.ebdf36p-25, 0x1.ba5b04p+0}, {-0x1.9915c4p-25, 0x1.baa7b2p+0},
  {0x1.4f4cf4p-25, 0x1.baf46cp+0}, {-0x1.2e1b54p-25, 0x1.bb4136p+0}, {-0x1.0cb21cp-25, 0x1.bb8e0cp+0},
  {0x1.b825fp-25, 0x1.bbdaeep+0}, {-0x1.b5ea22p-26, 0x1.bc27ep+0}, {-0x1.82c86cp-26, 0x1.bc74dep+0},
  {-0x1.f687c6p-25, 0x1.bcc1eap+0}, {-0x1.d6fcecp-27, 0x1.bd0f02p+0}, {-0x1.d34a1cp-28, 0x1.bd5c28p+0},
  {-0x1.3fe3bep-25, 0x1.bda95cp+0}, {0x1.f9d104p-27, 0x1.bdf69cp+0}, {0x1.054276p-25, 0x1.be43eap+0},
  {0x1.64adbp-27, 0x1.be9146p+0}, {-0x1.812b88p-25, 0x1.bedebp+0}, {-0x1.0a387ep-26, 0x1.bf2c26p+0},
  {-0x1.5bff8cp-26, 0x1.bf79aap+0}, {-0x1.f72e5ap-25, 0x1.bfc73cp+0}, {-0x1.6ffdacp-27, 0x1.c014dap+0},
  {0x1.41b33cp-28, 0x1.c06286p+0}, {-0x1.978ad2p-27, 0x1.c0b04p+0}, {0x1.fe603ep-25, 0x1.c0fe06p+0},
  {-0x1.4ca9e6p-26, 0x1.c14bdcp+0}, {-0x1.3d56b2p-27, 0x1.c199bep+0}, {-0x1.efe906p-26, 0x1.c1e7aep+0},
  {0x1.647cc4p-25, 0x1.c235aap+0}, {-0x1.3552ccp-25, 0x1.c283b6p+0}, {-0x1.8166b6p-26, 0x1.c2d1cep+0},
  {-0x1.38f43ap-25, 0x1.c31ff4p+0}, {0x1.669c0cp-25, 0x1.c36e26p+0}, {-0x1.baa072p-26, 0x1.c3bc68p+0},
  {-0x1.7c2c98p-39, 0x1.c40ab6p+0}, {0x1.9768bap-32, 0x1.c45912p+0}, {-0x1.9dfa6cp-26, 0x1.c4a77cp+0},
  {0x1.8e2b86p-25, 0x1.c4f5f2p+0}, {-0x1.c14138p-26, 0x1.c54478p+0}, {-0x1.6aa6c2p-29, 0x1.c5930ap+0},
  {-0x1.e73d4cp-30, 0x1.c5e1aap+0}, {-0x1.8b2c88p-26, 0x1.c63058p+0}, {0x1.cafa2ap-25, 0x1.c67f12p+0},
  {-0x1.6338aep-27, 0x1.c6cddcp+0}, {0x1.a79808p-26, 0x1.c71cb2p+0}, {0x1.5584dp-25, 0x1.c76b96p+0},
  {0x1.311926p-25, 0x1.c7ba88p+0}, {0x1.ad1b08p-27, 0x1.c80988p+0}, {-0x1.ee6798p-26, 0x1.c85896p+0},
  {0x1.0e68dep-25, 0x1.c8a7bp+0}, {-0x1.7f230ap-25, 0x1.c8f6dap+0}, {-0x1.362cf8p-26, 0x1.c9461p+0},
  {-0x1.02be76p-27, 0x1.c99554p+0}, {-0x1.acaf04p-27, 0x1.c9e4a6p+0}, {-0x1.15c764p-25, 0x1.ca3406p+0},
  {0x1.c441ccp-25, 0x1.ca8372p+0}, {0x1.3da7ccp-28, 0x1.cad2eep+0}, {-0x1.e6a7ep-25, 0x1.cb2278p+0},
  {-0x1.8837ccp-27, 0x1.cb720ep+0}, {0x1.7494cep-26, 0x1.cbc1b2p+0}, {0x1.7329a4p-25, 0x1.cc1164p+0},
  {0x1.cd5912p-25, 0x1.cc6124p+0}, {0x1.cda2cep-25, 0x1.ccb0f2p+0}, {0x1.78d1dp-25, 0x1.cd00cep+0},
  {0x1.a763c4p-26, 0x1.cd50b8p+0}, {-0x1.cf05fcp-29, 0x1.cda0bp+0}, {-0x1.54478p-25, 0x1.cdf0b6p+0},
  {0x1.327ac8p-25, 0x1.ce40c8p+0}, {-0x1.07b4d2p-26, 0x1.ce90eap+0}, {0x1.8d88e2p-25, 0x1.cee118p+0},
  {-0x1.291524p-26, 0x1.cf3156p+0}, {0x1.1abcdep-25, 0x1.cf81ap+0}, {-0x1.5fce5ep-25, 0x1.cfd1fap+0},
  {0x1.4e1148p-34, 0x1.d0226p+0}, {0x1.40f13p-25, 0x1.d072d4p+0}, {-0x1.9a1af2p-25, 0x1.d0c358p+0},
  {-0x1.174f1cp-26, 0x1.d113e8p+0}, {0x1.c487f6p-27, 0x1.d16486p+0}, {0x1.61192ep-25, 0x1.d1b532p+0},
  {-0x1.b6e9bp-25, 0x1.d205eep+0}, {-0x1.a41adep-26, 0x1.d256b6p+0}, {0x1.487ee4p-29, 0x1.d2a78cp+0},
  {0x1.01b13ep-25, 0x1.d2f87p+0}, {0x1.fa4a3p-25, 0x1.d34962p+0}, {-0x1.f9a172p-26, 0x1.d39a64p+0},
  {0x1.09ef22p-28, 0x1.d3eb72p+0}, {0x1.59543ap-25, 0x1.d43c8ep+0}, {-0x1.4faea8p-25, 0x1.d48dbap+0},
  {0x1.58a91ep-28, 0x1.d4def2p+0}, {0x1.ce805ap-25, 0x1.d53038p+0}, {-0x1.822dbcp-27, 0x1.d5818ep+0},
  {0x1.a2d438p-25, 0x1.d5d2fp+0}, {-0x1.13eb42p-28, 0x1.d62462p+0}, {-0x1.ab9c3p-25, 0x1.d675e2p+0},
  {0x1.0c5cdap-25, 0x1.d6c76ep+0}, {0x1.4a7144p-30, 0x1.d7190ap+0}, {-0x1.59a2eap-26, 0x1.d76ab4p+0},
  {-0x1.142a9cp-25, 0x1.d7bc6cp+0}, {-0x1.26cf8ep-25, 0x1.d80e32p+0}, {-0x1.bfae1cp-26, 0x1.d86006p+0},
  {-0x1.d2b864p-28, 0x1.d8b1e8p+0}, {0x1.9d36cap-26, 0x1.d903d8p+0}, {-0x1.c013f2p-25, 0x1.d955d8p+0},
  {0x1.e87912p-29, 0x1.d9a7e4p+0}, {-0x1.90a496p-25, 0x1.d9fap+0}, {0x1.3755eep-25, 0x1.da4c28p+0},
  {0x1.ed9942p-27, 0x1.da9e6p+0}, {0x1.01f27ap-27, 0x1.daf0a6p+0}, {0x1.17138p-26, 0x1.db42fap+0},
  {0x1.617f76p-25, 0x1.db955cp+0}, {-0x1.38af9ep-25, 0x1.dbe7cep+0}, {0x1.83dffap-26, 0x1.dc3a4cp+0},
  {-0x1.535ac6p-26, 0x1.dc8cdap+0}, {-0x1.76928ep-25, 0x1.dcdf76p+0}, {-0x1.9fc974p-25, 0x1.dd322p+0},
  {-0x1.205b2cp-25, 0x1.dd84d8p+0}, {0x1.9601f6p-30, 0x1.ddd79ep+0}, {0x1.ec50e2p-25, 0x1.de2a72p+0},
  {0x1.070196p-26, 0x1.de7d56p+0}, {-0x1.462ed4p-28, 0x1.ded048p+0}, {-0x1.387d4ep-29, 0x1.df2348p+0},
  {0x1.906de2p-26, 0x1.df7656p+0}, {-0x1.908c94p-25, 0x1.dfc974p+0}, {0x1.ce56d6p-26, 0x1.e01c9ep+0},
  {0x1.a2ecep-28, 0x1.e06fd8p+0}, {0x1.70262ep-27, 0x1.e0c32p+0}, {0x1.632fa2p-25, 0x1.e11676p+0},
  {-0x1.625daep-26, 0x1.e169dcp+0}, {-0x1.dc0fbcp-25, 0x1.e1bd5p+0}, {0x1.e78ff8p-25, 0x1.e210dp+0},
  {-0x1.614bdap-25, 0x1.e26462p+0}, {0x1.398638p-27, 0x1.e2b8p+0}, {-0x1.04622ep-25, 0x1.e30baep+0},
  {-0x1.549092p-25, 0x1.e35f6ap+0}, {-0x1.3a447cp-26, 0x1.e3b334p+0}, {0x1.26f108p-25, 0x1.e4070cp+0},
  {-0x1.a6d182p-32, 0x1.e45af4p+0}, {-0x1.6d4448p-29, 0x1.e4aeeap+0}, {0x1.e2cffep-26, 0x1.e502eep+0},
  {-0x1.cb1a3ep-26, 0x1.e55702p+0}, {-0x1.96a702p-25, 0x1.e5ab24p+0}, {-0x1.1cd832p-25, 0x1.e5ff54p+0},
  {0x1.19db5ep-26, 0x1.e65392p+0}, {-0x1.288c4ep-26, 0x1.e6a7ep+0}, {-0x1.ed8e58p-27, 0x1.e6fc3cp+0},
  {0x1.b94cbap-26, 0x1.e750a6p+0}, {-0x1.0e2cep-26, 0x1.e7a52p+0}, {-0x1.430e7ep-26, 0x1.e7f9a8p+0},
  {0x1.24cf2p-26, 0x1.e84e3ep+0}, {-0x1.cc6b08p-26, 0x1.e8a2e4p+0}, {-0x1.064918p-25, 0x1.e8f798p+0},
  {0x1.ba18bcp-28, 0x1.e94c5ap+0}, {-0x1.2879dp-25, 0x1.e9a12cp+0}, {-0x1.2067c8p-25, 0x1.e9f60cp+0},
  {0x1.52486cp-27, 0x1.ea4afap+0}, {-0x1.88e4bcp-26, 0x1.ea9ff8p+0}, {-0x1.996a0ep-27, 0x1.eaf504p+0},
  {0x1.73f53ap-25, 0x1.eb4a1ep+0}, {0x1.9f329cp-26, 0x1.eb9f48p+0}, {0x1.b1af0ep-25, 0x1.ebf48p+0},
  {0x1.f54b28p-29, 0x1.ec49c8p+0}, {0x1.da9584p-29, 0x1.ec9f1ep+0}, {0x1.b1ccfep-25, 0x1.ecf482p+0},
  {0x1.c1c10ep-26, 0x1.ed49f6p+0}, {0x1.b005b8p-25, 0x1.ed9f78p+0}, {0x1.22f9e6p-28, 0x1.edf50ap+0},
  {0x1.0c4288p-27, 0x1.ee4aaap+0}, {-0x1.eec1a6p-25, 0x1.eea05ap+0}, {0x1.940dbap-25, 0x1.eef616p+0},
  {-0x1.2f5b02p-25, 0x1.ef4be4p+0}, {0x1.cc2b44p-25, 0x1.efa1bep+0}, {-0x1.74377p-25, 0x1.eff7aap+0},
  {0x1.14a5ccp-25, 0x1.f04da2p+0}, {0x1.6becc2p-25, 0x1.f0a3aap+0}, {-0x1.a4df6cp-27, 0x1.f0f9c2p+0},
  {-0x1.9671c2p-27, 0x1.f14fe8p+0}, {0x1.7beb7cp-25, 0x1.f1a61cp+0}, {0x1.408d5p-25, 0x1.f1fc6p+0},
  {-0x1.1288aep-25, 0x1.f252b4p+0}, {-0x1.78274ep-25, 0x1.f2a916p+0}, {0x1.4e1844p-29, 0x1.f2ff86p+0},
  {-0x1.98f4f6p-27, 0x1.f35606p+0}, {0x1.1bae4ep-25, 0x1.f3ac94p+0}, {0x1.3fadep-26, 0x1.f40332p+0},
  {-0x1.d48faap-25, 0x1.f459ep+0}, {0x1.c3af14p-25, 0x1.f4b09ap+0}, {-0x1.246ebp-26, 0x1.f50766p+0},
  {-0x1.a21916p-26, 0x1.f55e4p+0}, {0x1.0c66c4p-25, 0x1.f5b528p+0}, {0x1.0b5acap-25, 0x1.f60c2p+0},
  {-0x1.9deec2p-26, 0x1.f66328p+0}, {-0x1.f556ecp-27, 0x1.f6ba3ep+0}, {-0x1.fa855cp-25, 0x1.f71164p+0},
  {-0x1.414a7p-25, 0x1.f76898p+0}, {0x1.b397c2p-25, 0x1.f7bfdap+0}, {-0x1.16a124p-25, 0x1.f8172ep+0},
  {-0x1.9ab698p-25, 0x1.f86e9p+0}, {0x1.64b6dcp-28, 0x1.f8c6p+0}, {0x1.121e44p-27, 0x1.f91d8p+0},
  {-0x1.4da332p-25, 0x1.f9751p+0}, {-0x1.094e78p-26, 0x1.f9ccaep+0}, {-0x1.5b4178p-25, 0x1.fa245cp+0},
  {0x1.9e90d8p-28, 0x1.fa7c18p+0}, {0x1.6ec354p-28, 0x1.fad3e4p+0}, {-0x1.67e8b6p-25, 0x1.fb2bcp+0},
  {-0x1.10550cp-26, 0x1.fb83aap+0}, {-0x1.2da55ep-25, 0x1.fbdba4p+0}, {0x1.59deaep-26, 0x1.fc33acp+0},
  {0x1.0cdd16p-25, 0x1.fc8bc4p+0}, {-0x1.123722p-30, 0x1.fce3ecp+0}, {0x1.71ee3ep-25, 0x1.fd3c22p+0},
  {0x1.81a93ap-25, 0x1.fd9468p+0}, {0x1.5f6314p-28, 0x1.fdecbep+0}, {0x1.7605cep-25, 0x1.fe4522p+0},
  {0x1.65447cp-25, 0x1.fe9d96p+0}, {-0x1.07a9a6p-33, 0x1.fef61ap+0}, {0x1.487236p-25, 0x1.ff4eacp+0},
  {0x1.4703ep-25, 0x1.ffa74ep+0},
};

LIBC_INLINE float expf(float x){
  LIBC_MATH_EXPF_CORE_MATH_FLOAT_CONTRACT
  int ix = float_as_int(x);
  if(__builtin_expect((ix>=0 && ix>0x42b17217) || (ix<0 && (unsigned)ix>0xc2cff1b4), 0)) return as_expf_special(x);
  const float sh = 0x1.715476p+10f, sl = 0x1.4ae0cp-16f;
  float dh = sh*x, dl = __builtin_fmaf(sh,x,-dh) + sl*x;
  float t = round_to_nearest(dh);
  dh -= t;
  dh += dl;
  float p = dh*(0x1.62e43p-11f + dh*0x1.ebfbep-23f);
  int jt = static_cast<int>(t), i0 = jt&0x3ff, ie = jt>>10;
  float th = t1[i0].y, tl = t1[i0].x;
  float fh = th,  fl = tl + p*th;
  float eps = 0x1.4bp-34f*fh;
  if(__builtin_expect((unsigned)ix>=0xc2aeac50, 0)){
    // subnormal case: x <= -0x1.5d58ap+6
    float e;
    fh = fasttwosum(int_as_float((1-ie)<<23), fh, &e);
    fl += e;
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if (__builtin_expect(ub != lb, 0))
      return as_expf_accurate(x);
    else
      fh = as_todenormal(lb);
  } else {
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if(__builtin_expect( ub != lb, 0))
      return as_expf_accurate(x);
    else
      fh = as_ldexp(lb, ie);
  }
  return fh;
}
#endif // !LIBC_MATH_EXPF_CORE_MATH_FLOAT_WITH_BIG_TABLE
// clang-format on

} // namespace float_eval_cr_rn
} // namespace core_math
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_EXPF_CORE_MATH_FLOAT_EVAL_H
