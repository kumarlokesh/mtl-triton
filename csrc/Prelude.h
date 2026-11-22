// MSL written into kernels that need it: helpers for the atomics Metal lacks,
// and the math functions its standard library lacks. Each is emitted only into
// kernels that use it.
#pragma once

namespace mtl {

// Every loop is a 32-bit compare-exchange loop, which is lock-free: a failed
// exchange means another thread's succeeded. The helpers are relaxed; the
// printer writes fences around them for stronger orderings.
inline const char *kAtomicPrelude = R"msl(
template <typename T> struct mtl_op_add { static T apply(T a, T b) { return T(a + b); } };
template <typename T> struct mtl_op_and { static T apply(T a, T b) { return T(a & b); } };
template <typename T> struct mtl_op_or { static T apply(T a, T b) { return T(a | b); } };
template <typename T> struct mtl_op_xor { static T apply(T a, T b) { return T(a ^ b); } };
template <typename T> struct mtl_op_max { static T apply(T a, T b) { return max(a, b); } };
template <typename T> struct mtl_op_min { static T apply(T a, T b) { return min(a, b); } };
template <typename T> struct mtl_op_xchg { static T apply(T, T b) { return b; } };

#define MTL_ATOMIC_HELPERS(AS)                                                 \
/* compare-exchange that fails only when the value differs from cmp */        \
inline int mtl_cas(AS atomic_int* p, int cmp, int val) {                       \
  int old = cmp;                                                               \
  while (!atomic_compare_exchange_weak_explicit(p, &old, val,                 \
             memory_order_relaxed, memory_order_relaxed) && old == cmp) {}    \
  return old;                                                                  \
}                                                                              \
/* a read-modify-write of a 32-bit value through its bits */                   \
template <typename Op, typename T>                                             \
T mtl_rmw32(AS T* p, T v) {                                                    \
  AS atomic_uint* w = (AS atomic_uint*)p;                                      \
  uint old = atomic_load_explicit(w, memory_order_relaxed);                    \
  while (true) {                                                               \
    T cur = as_type<T>(old);                                                   \
    if (atomic_compare_exchange_weak_explicit(w, &old,                         \
            as_type<uint>(Op::apply(cur, v)), memory_order_relaxed,            \
            memory_order_relaxed))                                             \
      return cur;                                                              \
  }                                                                            \
}                                                                              \
/* 16-bit values: the aligned 32-bit word that contains them */                \
template <typename Op, typename T>                                             \
T mtl_rmw16(AS T* p, T v) {                                                    \
  uint shift = uint(ulong(p) & 2) * 8;                                         \
  AS atomic_uint* w = (AS atomic_uint*)((AS uchar*)p - (ulong(p) & 2));        \
  uint old = atomic_load_explicit(w, memory_order_relaxed);                    \
  while (true) {                                                               \
    T cur = as_type<T>(ushort(old >> shift));                                  \
    uint upd = (old & ~(0xffffu << shift)) |                                   \
               (uint(as_type<ushort>(Op::apply(cur, v))) << shift);            \
    if (atomic_compare_exchange_weak_explicit(w, &old, upd,                    \
            memory_order_relaxed, memory_order_relaxed))                       \
      return cur;                                                              \
  }                                                                            \
}                                                                              \
template <typename T>                                                          \
T mtl_cas16(AS T* p, T cmp, T val) {                                           \
  uint shift = uint(ulong(p) & 2) * 8;                                         \
  AS atomic_uint* w = (AS atomic_uint*)((AS uchar*)p - (ulong(p) & 2));        \
  uint old = atomic_load_explicit(w, memory_order_relaxed);                    \
  while (true) {                                                               \
    T cur = as_type<T>(ushort(old >> shift));                                  \
    if (as_type<ushort>(cur) != as_type<ushort>(cmp))                          \
      return cur;                                                              \
    uint upd = (old & ~(0xffffu << shift)) |                                   \
               (uint(as_type<ushort>(val)) << shift);                          \
    if (atomic_compare_exchange_weak_explicit(w, &old, upd,                    \
            memory_order_relaxed, memory_order_relaxed))                       \
      return cur;                                                              \
  }                                                                            \
}                                                                              \
/* 8-bit values, likewise */                                                  \
template <typename Op, typename T>                                             \
T mtl_rmw8(AS T* p, T v) {                                                     \
  uint shift = uint(ulong(p) & 3) * 8;                                         \
  AS atomic_uint* w = (AS atomic_uint*)((AS uchar*)p - (ulong(p) & 3));        \
  uint old = atomic_load_explicit(w, memory_order_relaxed);                    \
  while (true) {                                                               \
    T cur = as_type<T>(uchar(old >> shift));                                   \
    uint upd = (old & ~(0xffu << shift)) |                                     \
               (uint(as_type<uchar>(Op::apply(cur, v))) << shift);             \
    if (atomic_compare_exchange_weak_explicit(w, &old, upd,                    \
            memory_order_relaxed, memory_order_relaxed))                       \
      return cur;                                                              \
  }                                                                            \
}                                                                              \
template <typename T>                                                          \
T mtl_load8(AS T* p) {                                                         \
  uint shift = uint(ulong(p) & 3) * 8;                                         \
  AS atomic_uint* w = (AS atomic_uint*)((AS uchar*)p - (ulong(p) & 3));        \
  return as_type<T>(uchar(atomic_load_explicit(w, memory_order_relaxed) >> shift)); \
}                                                                              \
template <typename T>                                                          \
T mtl_load16(AS T* p) {                                                        \
  uint shift = uint(ulong(p) & 2) * 8;                                         \
  AS atomic_uint* w = (AS atomic_uint*)((AS uchar*)p - (ulong(p) & 2));        \
  return as_type<T>(ushort(atomic_load_explicit(w, memory_order_relaxed) >> shift)); \
}                                                                              \
/* 64-bit add, and, or, xor whose result is unused: one atomic per 32-bit     \
   word, the low word's carry added to the high word. Exact once every        \
   atomic of the launch has finished; a concurrent reader can see a torn      \
   value, which is why the old value is never returned. */                    \
inline void mtl_add64(AS long* p, long v) {                                    \
  AS atomic_uint* w = (AS atomic_uint*)p;                                      \
  uint lo = uint(ulong(v)), hi = uint(ulong(v) >> 32);                         \
  uint old = atomic_fetch_add_explicit(w, lo, memory_order_relaxed);           \
  hi += uint(old + lo < old);                                                  \
  if (hi != 0)                                                                 \
    atomic_fetch_add_explicit(w + 1, hi, memory_order_relaxed);                \
}                                                                              \
inline void mtl_and64(AS long* p, long v) {                                    \
  AS atomic_uint* w = (AS atomic_uint*)p;                                      \
  atomic_fetch_and_explicit(w, uint(ulong(v)), memory_order_relaxed);          \
  atomic_fetch_and_explicit(w + 1, uint(ulong(v) >> 32), memory_order_relaxed); \
}                                                                              \
inline void mtl_or64(AS long* p, long v) {                                     \
  AS atomic_uint* w = (AS atomic_uint*)p;                                      \
  atomic_fetch_or_explicit(w, uint(ulong(v)), memory_order_relaxed);           \
  atomic_fetch_or_explicit(w + 1, uint(ulong(v) >> 32), memory_order_relaxed); \
}                                                                              \
inline void mtl_xor64(AS long* p, long v) {                                    \
  AS atomic_uint* w = (AS atomic_uint*)p;                                      \
  atomic_fetch_xor_explicit(w, uint(ulong(v)), memory_order_relaxed);          \
  atomic_fetch_xor_explicit(w + 1, uint(ulong(v) >> 32), memory_order_relaxed); \
}

MTL_ATOMIC_HELPERS(device)
MTL_ATOMIC_HELPERS(threadgroup)

)msl";

// Float functions Metal's standard library lacks. fp16 and bf16 callers
// compute in float and round once. Each function names the published method
// it follows; none is copied from another math library. Their errors are
// measured by tests/test_math_prelude.py.
inline const char *kMathPrelude = R"msl(
constant float MTL_2_SQRTPI = 1.12837916709551257f;  // 2 / sqrt(pi)
constant float MTL_SQRT1_2 = 0.707106781186547524f;
constant float MTL_EULER = 0.577215664901532861f;    // Euler's constant
constant float MTL_LN_SQRT_2PI = 0.918938533204672742f;

// --- Float-float arithmetic (Dekker 1971; Knuth's TwoSum), for series whose
// terms cancel. A value is hi + lo with |lo| <= ulp(hi) / 2.
struct mtl_ff { float hi; float lo; };
inline mtl_ff mtl_ff_norm(float s, float e) { float h = s + e; return {h, e - (h - s)}; }
inline mtl_ff mtl_ff_add(mtl_ff a, mtl_ff b) {
  float s = a.hi + b.hi, v = s - a.hi;
  float e = (a.hi - (s - v)) + (b.hi - v) + a.lo + b.lo;
  return mtl_ff_norm(s, e);
}
inline mtl_ff mtl_ff_mul(mtl_ff a, mtl_ff b) {
  float p = a.hi * b.hi;
  float e = fma(a.hi, b.hi, -p);
  e = fma(a.hi, b.lo, fma(a.lo, b.hi, e));
  return mtl_ff_norm(p, e);
}
inline mtl_ff mtl_ff_div(mtl_ff a, float d) {
  float q = a.hi / d;
  float p = q * d, pe = fma(q, d, -p);
  float r = ((a.hi - p) - pe) + a.lo;
  return mtl_ff_norm(q, r / d);
}
inline mtl_ff mtl_ff_from(float x) { return {x, 0.0f}; }
// x * x exactly.
inline mtl_ff mtl_ff_sq(float x) { float h = x * x; return {h, fma(x, x, -h)}; }

// --- erf, erfc, erfcx, normcdf
// |x| < 0.5: the Maclaurin series of erf (Abramowitz and Stegun 7.1.5).
inline float mtl_erf_small(float x) {
  float z = x * x;
  float p = -1.492565036e-05f;
  p = fma(p, z, 1.205533298e-04f);
  p = fma(p, z, -8.548327023e-04f);
  p = fma(p, z, 5.223977625e-03f);
  p = fma(p, z, -2.686617065e-02f);
  p = fma(p, z, 1.128379167e-01f);
  p = fma(p, z, -3.761263890e-01f);
  p = fma(p, z, 1.128379167e+00f);
  return x * p;
}
// erfcx(x) = erfc(x) exp(x^2) for x >= 0.5, as t exp(P(t)), t = 1 / (1 + x/2):
// the form of W. J. Cody's approximations (Math. Comp. 23, 1969). P is fitted
// by scripts/fit_erfc.py.
inline float mtl_erfcx_tail(float x) {
  float t = 1.0f / fma(0.5f, x, 1.0f);
  float p = -2.319987747e-01f;
  p = fma(p, t, 9.588049950e-01f);
  p = fma(p, t, -1.431931841e+00f);
  p = fma(p, t, 7.318849567e-01f);
  p = fma(p, t, 1.714559989e-01f);
  p = fma(p, t, -1.307798524e-01f);
  p = fma(p, t, -1.351742363e-02f);
  p = fma(p, t, -1.635097415e-01f);
  p = fma(p, t, -8.305987723e-02f);
  p = fma(p, t, 8.309726014e-02f);
  p = fma(p, t, 3.750097623e-01f);
  p = fma(p, t, 9.999998439e-01f);
  p = fma(p, t, -1.265512123e+00f);
  return t * precise::exp(p);
}
// exp(-x^2) as exp(-h) (1 - l), where x^2 = h + l exactly: the rounding of
// the square would otherwise cost up to x^2 ulps.
inline float mtl_exp_negsq(float x) {
  mtl_ff s = mtl_ff_sq(x);
  return precise::exp(-s.hi) * (1.0f - s.lo);
}
inline float mtl_erfc_tail(float x) {  // x >= 0.5
  if (x > 10.5f) return 0.0f;           // below the smallest float
  return mtl_erfcx_tail(x) * mtl_exp_negsq(x);
}
inline float mtl_erf(float x) {
  float a = fabs(x);
  if (a < 0.5f) return mtl_erf_small(x);
  return copysign(1.0f - mtl_erfc_tail(a), x);
}
inline float mtl_erfc(float x) {
  if (x < 0.5f) {
    if (x > -0.5f) return 1.0f - mtl_erf_small(x);
    return 2.0f - mtl_erfc_tail(-x);
  }
  return mtl_erfc_tail(x);
}
inline float mtl_erfcx(float x) {
  if (x >= 0.5f) return mtl_erfcx_tail(x);
  if (x < -9.4f) return INFINITY;  // 2 exp(x^2) overflows
  mtl_ff s = mtl_ff_sq(x);
  float e = precise::exp(s.hi) * (1.0f + s.lo);  // exp(x^2)
  if (x > -0.5f) return e * (1.0f - mtl_erf_small(x));
  return 2.0f * e - mtl_erfcx_tail(-x);
}
// normcdf(x) = erfc(z) / 2 with z = -x / sqrt(2) = zh + zl. In the tail, the
// rounding of z would cost about 2 z^2 ulps, so the result is corrected to
// first order: erfc(zh + zl) = erfc(zh) (1 - zl 2 / (sqrt(pi) erfcx(zh))).
inline float mtl_normcdf(float x) {
  const float lo = 1.210161710e-08f;  // 1/sqrt(2) - MTL_SQRT1_2
  float zh = -x * MTL_SQRT1_2;
  float zl = fma(-x, MTL_SQRT1_2, -zh) - x * lo;
  float r = mtl_erfc(zh);
  if (zh >= 0.5f && r > 0.0f) r *= 1.0f - zl * MTL_2_SQRTPI / mtl_erfcx_tail(zh);
  return 0.5f * r;
}

// --- erfinv, erfcinv, normcdfinv: S. Winitzki's approximation ("A handy
// approximation for the error function and its inverse", 2008) as the start,
// then Newton's method on erf, or on erfc where the result is large.
inline float mtl_erfinv_start(float log_1_minus_y2) {
  const float a = 0.147f;
  float b = 2.0f / (M_PI_F * a) + 0.5f * log_1_minus_y2;
  return sqrt(sqrt(b * b - log_1_minus_y2 / a) - b);
}
inline float mtl_erfinv_newton(float y) {  // |y| < 0.5
  float x = copysign(mtl_erfinv_start(precise::log((1.0f - y) * (1.0f + y))), y);
  for (int i = 0; i < 3; ++i)
    x -= (mtl_erf(x) - y) / (MTL_2_SQRTPI * mtl_exp_negsq(x));
  return x;
}
// Newton on log erfc(x) = log erfcx(x) - x^2, which does not underflow where
// erfc(x) does: d/dx log erfc(x) = -2 / (sqrt(pi) erfcx(x)).
inline float mtl_erfcinv_newton(float z) {  // 0 < z <= 0.5
  float lz = precise::log(z);
  float x = mtl_erfinv_start(lz + precise::log(2.0f - z));
  for (int i = 0; i < 4; ++i) {
    float e = mtl_erfcx(x);
    mtl_ff s = mtl_ff_sq(x);
    float f = ((precise::log(e) - lz) - s.hi) - s.lo;
    x += f * e / MTL_2_SQRTPI;
  }
  return x;
}
inline float mtl_erfinv(float y) {
  float a = fabs(y);
  if (a < 0.5f) return mtl_erfinv_newton(y);
  if (!(a <= 1.0f)) return NAN;
  if (a == 1.0f) return copysign(INFINITY, y);
  return copysign(mtl_erfcinv_newton(1.0f - a), y);  // 1 - a is exact
}
inline float mtl_erfcinv(float z) {
  if (!(z >= 0.0f && z <= 2.0f)) return NAN;
  if (z == 0.0f) return INFINITY;
  if (z == 2.0f) return -INFINITY;
  if (z <= 0.5f) return mtl_erfcinv_newton(z);
  if (z >= 1.5f) return -mtl_erfcinv_newton(2.0f - z);  // 2 - z is exact
  return mtl_erfinv_newton(1.0f - z);                    // 1 - z is exact
}
inline float mtl_normcdfinv(float p) { return -M_SQRT2_F * mtl_erfcinv(2.0f * p); }

// --- expm1 and log1p: W. Kahan's method (D. Goldberg, "What every computer
// scientist should know about floating-point arithmetic", 1991, Theorem 4),
// which corrects for the rounding of exp(x) and of 1 + x.
inline float mtl_expm1(float x) {
  if (x > 88.0f) return precise::exp(x);
  float u = precise::exp(x);
  if (u == 1.0f) return x;
  float um1 = u - 1.0f;
  if (um1 == -1.0f) return -1.0f;
  return um1 * (x / precise::log(u));  // x / log(u) is near 1: no overflow
}
inline float mtl_log1p(float x) {
  if (x == INFINITY) return x;
  float u = 1.0f + x;
  if (u == 1.0f) return x;
  return precise::log(u) * x / (u - 1.0f);
}

// --- cbrt: exp2(log2(x) / 3), then one Newton step on y^3 = x.
inline float mtl_cbrt(float x) {
  float a = fabs(x);
  if (a == 0.0f || !isfinite(a)) return x;
  float y = precise::exp2(precise::log2(a) * (1.0f / 3.0f));
  y -= (y - a / (y * y)) * (1.0f / 3.0f);
  return copysign(y, x);
}

// --- hypot and norms: scaled by the largest magnitude, so no square
// overflows or underflows; an infinite argument wins over NaN (IEEE 754).
inline float mtl_hypot(float x, float y) {
  float a = fabs(x), b = fabs(y);
  if (isinf(a) || isinf(b)) return INFINITY;
  if (isnan(a) || isnan(b)) return NAN;
  float m = fmax(a, b), n = fmin(a, b);
  if (m == 0.0f) return 0.0f;
  float r = n / m;
  return m * sqrt(fma(r, r, 1.0f));
}
inline float mtl_norm4d(float x, float y, float z, float w) {
  float a = fabs(x), b = fabs(y), c = fabs(z), d = fabs(w);
  if (isinf(a) || isinf(b) || isinf(c) || isinf(d)) return INFINITY;
  if (isnan(a) || isnan(b) || isnan(c) || isnan(d)) return NAN;
  float m = fmax(fmax(a, b), fmax(c, d));
  if (m == 0.0f) return 0.0f;
  a /= m; b /= m; c /= m; d /= m;
  return m * sqrt(fma(a, a, fma(b, b, fma(c, c, d * d))));
}
inline float mtl_norm3d(float x, float y, float z) { return mtl_norm4d(x, y, z, 0.0f); }

// --- remainder: IEEE 754's remainder from fmod, which is exact. The quotient's
// parity, for ties, comes from fmod by 2|y|.
inline float mtl_remainder(float x, float y) {
  if (isnan(x) || isnan(y) || isinf(x) || y == 0.0f) return NAN;
  if (isinf(y)) return x;
  float ax = fabs(x), ay = fabs(y), r;
  bool odd;
  if (ay <= 0x1.fffffep+126f) {
    float r2 = fmod(ax, 2.0f * ay);
    odd = r2 >= ay;
    r = odd ? r2 - ay : r2;
  } else {
    odd = ax >= ay;
    r = odd ? ax - ay : ax;
  }
  float mid = 0.5f * ay;
  if (r > mid || (r == mid && odd)) r -= ay;
  return x < 0.0f ? -r : r;
}

inline float mtl_logb(float x) {
  if (x == 0.0f) return -INFINITY;
  if (!isfinite(x)) return fabs(x);
  return float(ilogb(x));
}

// x^n for an integer n.
inline float mtl_pown(float x, int n) {
  float r = precise::pow(fabs(x), float(n));
  return (x < 0.0f && (n & 1)) ? -r : r;
}

// --- lgamma and tgamma. Near 2: the series of log Gamma(2 + z) (Abramowitz and
// Stegun 6.1.33, with log(1 + z) folded in), |z| <= 0.5. Elsewhere: the
// recurrence Gamma(x + 1) = x Gamma(x), Stirling's series for log Gamma
// (A&S 6.1.41) from 8, and the reflection formula (A&S 6.1.17) below 0.
inline float mtl_lgamma2(float z) {  // log Gamma(2 + z)
  float p = -2.039215754e-06f;
  p = fma(p, z, 4.374866790e-06f);
  p = fma(p, z, -9.439488275e-06f);
  p = fma(p, z, 2.050721278e-05f);
  p = fma(p, z, -4.492623674e-05f);
  p = fma(p, z, 9.945751278e-05f);
  p = fma(p, z, -2.231547585e-04f);
  p = fma(p, z, 5.096695247e-04f);
  p = fma(p, z, -1.192753912e-03f);
  p = fma(p, z, 2.890510331e-03f);
  p = fma(p, z, -7.385551029e-03f);
  p = fma(p, z, 2.058080843e-02f);
  p = fma(p, z, -6.735230105e-02f);
  p = fma(p, z, 3.224670334e-01f);
  p = fma(p, z, 4.227843351e-01f);
  return z * p;
}
inline float mtl_lgamma_pos(float x) {  // x > 0
  if (x >= 8.0f) {
    if (isinf(x)) return x;
    float zi = 1.0f / x, zi2 = zi * zi;
    float s = zi * (1.0f / 12.0f - zi2 * (1.0f / 360.0f - zi2 * (1.0f / 1260.0f - zi2 * (1.0f / 1680.0f))));
    return (x - 0.5f) * (precise::log(x) - 1.0f) + (MTL_LN_SQRT_2PI - 0.5f) + s;
  }
  if (x >= 2.5f) {
    float n = floor(x - 1.5f), p = 1.0f;
    for (float k = n; k >= 1.0f; k -= 1.0f) p *= x - k;  // exact factors
    return mtl_lgamma2(x - n - 2.0f) + precise::log(p);
  }
  if (x >= 1.5f) return mtl_lgamma2(x - 2.0f);
  if (x >= 0.5f) return mtl_lgamma2(x - 1.0f) - mtl_log1p(x - 1.0f);
  return mtl_lgamma2(x) - precise::log(x) - mtl_log1p(x);
}
inline float mtl_lgamma(float x) {
  if (isnan(x)) return x;
  if (x > 0.0f) return mtl_lgamma_pos(x);
  if (isinf(x) || x == floor(x)) return INFINITY;  // poles, and -inf
  // log Gamma(1 - x) = log w + log Gamma(w) with w = -x, which is exact.
  float w = -x;
  return precise::log(M_PI_F / fabs(precise::sinpi(x))) - precise::log(w) - mtl_lgamma_pos(w);
}
inline float mtl_tgamma_pos(float x) {  // 0 < x <= 35.1
  if (x >= 2.5f) {
    float n = floor(x - 1.5f), p = 1.0f;
    for (float k = n; k >= 1.0f; k -= 1.0f) p *= x - k;
    return precise::exp(mtl_lgamma2(x - n - 2.0f)) * p;
  }
  if (x >= 1.5f) return precise::exp(mtl_lgamma2(x - 2.0f));
  if (x >= 0.5f) return precise::exp(mtl_lgamma2(x - 1.0f)) / x;
  return precise::exp(mtl_lgamma2(x)) / (x * (1.0f + x));
}
inline float mtl_tgamma(float x) {
  if (isnan(x)) return x;
  if (x == 0.0f) return copysign(INFINITY, x);
  if (x > 35.1f) return INFINITY;
  if (x > 0.0f) return mtl_tgamma_pos(x);
  if (isinf(x) || x == floor(x)) return NAN;
  if (x < -42.0f) return 0.0f * precise::sinpi(x);  // underflows, with its sign
  // Gamma(x) Gamma(1 - x) = pi / sin(pi x), with Gamma(1 - x) = w Gamma(w) for
  // w = -x, which is exact (1 - x is not).
  float w = -x;
  if (w > 35.1f) return 0.0f * precise::sinpi(x);
  return M_PI_F / (precise::sinpi(x) * w) / mtl_tgamma_pos(w);
}

// --- Bessel functions of the first and second kind, orders 0 and 1 (and n).
// |x| < 8: power series (A&S 9.1.10 and 9.1.11) in float-float arithmetic,
// because their terms cancel. |x| >= 8: Hankel's asymptotic expansions
// (A&S 9.2.5 to 9.2.10), whose error there is below 1e-7 of the amplitude.
// I0, I1: power series (A&S 9.6.10) and the asymptotic expansion (9.7.1).

// sum_k (-x^2/4)^k / (k! (k+n)!) * (x/2)^n, n = 0 or 1, and the same sum with
// each term multiplied by psi(k+1) + psi(k+n+1) (the Y series).
inline void mtl_bessel_series(float x, int n, thread mtl_ff &j, thread mtl_ff &y) {
  mtl_ff q = mtl_ff_sq(x);
  q.hi *= -0.25f; q.lo *= -0.25f;                    // -x^2/4, exact scaling
  mtl_ff t = mtl_ff_from(n == 0 ? 1.0f : 0.5f * x);  // (x/2)^n / n!
  // psi(1) + psi(n + 1) = -2 gamma + (n == 1 ? 1 : 0)
  mtl_ff psi = mtl_ff_from(-2.0f * MTL_EULER);
  psi = mtl_ff_add(psi, mtl_ff_from(n == 1 ? 1.0f : 0.0f));
  j = t;
  y = mtl_ff_mul(t, psi);
  for (int k = 1; k < 40; ++k) {
    t = mtl_ff_div(mtl_ff_mul(t, q), float(k) * float(k + n));
    psi = mtl_ff_add(psi, mtl_ff_div(mtl_ff_from(1.0f), float(k)));
    psi = mtl_ff_add(psi, mtl_ff_div(mtl_ff_from(1.0f), float(k + n)));
    j = mtl_ff_add(j, t);
    y = mtl_ff_add(y, mtl_ff_mul(t, psi));
    if (fabs(t.hi) < 1e-12f * fabs(j.hi) + 1e-30f && k > 4) break;
  }
}
// Hankel's P and Q for order n (0 or 1).
inline void mtl_bessel_pq(float x, int n, thread float &p, thread float &q) {
  float mu = 4.0f * float(n * n), r = 1.0f / (8.0f * x);
  float term = 1.0f;
  p = 1.0f; q = 0.0f;
  for (int k = 1; k < 24; ++k) {
    float m = 2.0f * float(k) - 1.0f;
    float next = term * (mu - m * m) * r / float(k);
    if (fabs(next) > fabs(term)) break;  // the asymptotic series diverges from here
    term = next;
    // terms alternate between Q (odd k) and P (even k), each with sign (-1)^floor(k/2)
    float s = (k / 2) % 2 == 0 ? 1.0f : -1.0f;
    if (k % 2) q += s * term; else p += s * term;
    if (fabs(term) < 1e-9f) break;
  }
}
inline float mtl_bessel_j_large(float x, int n) {  // x >= 8
  float p, q;
  mtl_bessel_pq(x, n, p, q);
  float c = precise::cos(x), s = precise::sin(x);
  // chi = x - (n/2 + 1/4) pi
  float cchi = n == 0 ? (c + s) * MTL_SQRT1_2 : (s - c) * MTL_SQRT1_2;
  float schi = n == 0 ? (s - c) * MTL_SQRT1_2 : -(s + c) * MTL_SQRT1_2;
  return precise::sqrt(2.0f / (M_PI_F * x)) * (p * cchi - q * schi);
}
inline float mtl_bessel_y_large(float x, int n) {  // x >= 8
  float p, q;
  mtl_bessel_pq(x, n, p, q);
  float c = precise::cos(x), s = precise::sin(x);
  float cchi = n == 0 ? (c + s) * MTL_SQRT1_2 : (s - c) * MTL_SQRT1_2;
  float schi = n == 0 ? (s - c) * MTL_SQRT1_2 : -(s + c) * MTL_SQRT1_2;
  return precise::sqrt(2.0f / (M_PI_F * x)) * (p * schi + q * cchi);
}
inline float mtl_j0(float x) {
  float a = fabs(x);
  if (isinf(a)) return 0.0f;
  if (a >= 8.0f) return mtl_bessel_j_large(a, 0);
  mtl_ff j, y;
  mtl_bessel_series(a, 0, j, y);
  return j.hi + j.lo;
}
inline float mtl_j1(float x) {
  float a = fabs(x);
  if (isinf(a)) return 0.0f;
  float r;
  if (a >= 8.0f) {
    r = mtl_bessel_j_large(a, 1);
  } else {
    mtl_ff j, y;
    mtl_bessel_series(a, 1, j, y);
    r = j.hi + j.lo;
  }
  return x < 0.0f ? -r : r;
}
inline float mtl_y0(float x) {
  if (isnan(x) || x < 0.0f) return NAN;
  if (x == 0.0f) return -INFINITY;
  if (isinf(x)) return 0.0f;
  if (x >= 8.0f) return mtl_bessel_y_large(x, 0);
  mtl_ff j, y;
  mtl_bessel_series(x, 0, j, y);
  // Y0 = (2/pi) log(x/2) J0 - (1/pi) sum (psi(k+1) + psi(k+1)) ...
  return M_2_PI_F * precise::log(0.5f * x) * (j.hi + j.lo) - M_1_PI_F * (y.hi + y.lo);
}
inline float mtl_y1(float x) {
  if (isnan(x) || x < 0.0f) return NAN;
  if (x == 0.0f) return -INFINITY;
  if (isinf(x)) return 0.0f;
  if (x >= 8.0f) return mtl_bessel_y_large(x, 1);
  mtl_ff j, y;
  mtl_bessel_series(x, 1, j, y);
  return -M_2_PI_F / x + M_2_PI_F * precise::log(0.5f * x) * (j.hi + j.lo) -
         M_1_PI_F * (y.hi + y.lo);
}
// Integer orders: Y_n by forward recurrence (stable); J_n forward where
// |x| > n, otherwise J. C. P. Miller's backward recurrence, normalised by
// J0 + 2 (J2 + J4 + ...) = 1 (A&S 9.1.27 and 9.1.46).
inline float mtl_jn(int n, float x) {
  float sign = 1.0f;
  if (n < 0) { n = -n; if (n & 1) sign = -1.0f; }
  if (n == 0) return mtl_j0(x);
  if (n == 1) return sign * mtl_j1(x);
  if (isnan(x)) return x;
  float a = fabs(x);
  if (x < 0.0f && (n & 1)) sign = -sign;
  if (a == 0.0f || isinf(a)) return 0.0f;
  float r;
  if (a > float(n)) {
    float j0 = mtl_j0(a), j1 = mtl_j1(a);
    for (int k = 1; k < n; ++k) { float j2 = 2.0f * float(k) / a * j1 - j0; j0 = j1; j1 = j2; }
    r = j1;
  } else {
    int m = 2 * ((max(n, int(a)) + 16 + int(sqrt(40.0f * float(n)))) / 2);
    float jp = 0.0f, jc = 1e-20f, sum = 0.0f, val = 0.0f;
    for (int k = m; k > 0; --k) {
      float jm = 2.0f * float(k) / a * jc - jp;
      jp = jc; jc = jm;
      if (fabs(jc) > 1e15f) { jc *= 1e-15f; jp *= 1e-15f; sum *= 1e-15f; val *= 1e-15f; }
      if (k - 1 == n) val = jc;
      if ((k - 1) % 2 == 0 && k - 1 > 0) sum += 2.0f * jc;
    }
    sum += jc;  // J0's share
    r = val / sum;
  }
  return sign * r;
}
inline float mtl_yn(int n, float x) {
  float sign = 1.0f;
  if (n < 0) { n = -n; if (n & 1) sign = -1.0f; }
  if (n == 0) return mtl_y0(x);
  float y0 = mtl_y0(x), y1 = mtl_y1(x);
  if (n == 1 || !isfinite(y1)) return sign * y1;
  for (int k = 1; k < n && isfinite(y1); ++k) { float y2 = 2.0f * float(k) / x * y1 - y0; y0 = y1; y1 = y2; }
  return sign * y1;
}
inline float mtl_bessel_i(float x, int n) {  // n = 0 or 1, x >= 0
  if (x < 15.0f) {
    float q = 0.25f * x * x, t = n == 0 ? 1.0f : 0.5f * x, s = t;
    for (int k = 1; k < 80; ++k) {
      t *= q / (float(k) * float(k + n));
      s += t;
      if (t < 1e-9f * s) break;
    }
    return s;
  }
  float mu = 4.0f * float(n * n), r = 1.0f / (8.0f * x), term = 1.0f, s = 1.0f;
  for (int k = 1; k < 30; ++k) {
    float m = 2.0f * float(k) - 1.0f;
    float next = -term * (mu - m * m) * r / float(k);
    if (fabs(next) > fabs(term)) break;
    term = next; s += term;
    if (fabs(term) < 1e-9f) break;
  }
  float h = precise::exp(0.5f * x);  // e^x as h * h, so e^x itself cannot overflow early
  return h * (h * s / precise::sqrt(2.0f * M_PI_F * x));
}
inline float mtl_i0(float x) {
  if (isnan(x) || isinf(x)) return fabs(x);
  return mtl_bessel_i(fabs(x), 0);
}
inline float mtl_i1(float x) {
  if (isnan(x) || isinf(x)) return x;
  float r = mtl_bessel_i(fabs(x), 1);
  return x < 0.0f ? -r : r;
}

)msl";

} // namespace mtl
