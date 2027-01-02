/* The kernels of the Metal backend. All physics is in bunch_engine_dev_kern.h; this file is loops over buffers.
 * It is compiled when the library is first used: embed.cmake puts the header in the place of the include below and makes
 * one string of it. bunch_engine_metal.m sets the compile options (safe math, precise functions).
 *
 * Contraction to multiply-add is off, or the results are not those of the Fortran kernels bit for bit. There is no compile
 * option for it. Do not add "#pragma METAL fp math_mode(safe)" after this line: it turns contraction on again.
 */
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
#define REAL float
#define KDEV static inline
#define KSQRT(x) metal::precise::sqrt(x)
#define KCBUF const device float *
#define REAL_EPS 1.1920928955078125e-7f
#include "../bunch_engine_dev_kern.h"

struct TRACK_ARG { /* the same in bunch_engine_metal.m */
  int n, first, k0, k1, seed;
};

/* Slices k0+1 to k1 for the particles from "first" on. A particle lost in slice k gets al = -(k + f), 0 <= f < 1 saying where inside; al > 0 is its weight. */
kernel void k_track(device float *v [[buffer(0)]], device float *al [[buffer(1)]], const device SL *s [[buffer(2)]],
                    const device float *aux [[buffer(3)]], constant TRACK_ARG &a [[buffer(4)]],
                    uint t [[thread_position_in_grid]]) {
  size_t m = a.n;
  uint i = a.first + t;
  P6 o = {v[i], v[m + i], v[2 * m + i], v[3 * m + i], v[4 * m + i], v[5 * m + i], al[i]};
  for (int k = a.k0; k < a.k1; k++) {
    REAL a0 = o.al;
    o = eng_push(o, s[k], aux, i, a.seed);
    if (a0 > F(0.0) && !(o.al > F(0.0)))
      o.al = o.al - (REAL)(k + 1);
    else
      o.al = a0;
  }
  v[i] = o.x;
  v[m + i] = o.px;
  v[2 * m + i] = o.y;
  v[3 * m + i] = o.py;
  v[4 * m + i] = o.z;
  v[5 * m + i] = o.pz;
  al[i] = o.al;
}

struct DEP_ARG { /* the same in bunch_engine_metal.m */
  float zmin, inv;
  int nb, np, pbs;
};
struct MESH_ARG { /* the same in bunch_engine_metal.m */
  float m[3], iv[3], dct, mr2;
  int n[3], n_part;
};
struct KICK_ARG { /* the same in bunch_engine_metal.m */
  float zmin, inv, mr2;
  int nb;
};

/* lo += w with the carry into hi: exact modulo 2^64 in any order of the threads. Metal has no 64-bit atomic add. */
static inline void add64(device atomic_uint *a, size_t i, uint w) {
  uint old = atomic_fetch_add_explicit(&a[2 * i], w, memory_order_relaxed);
  if (old + w < old) atomic_fetch_add_explicit(&a[2 * i + 1], 1u, memory_order_relaxed);
}

/* Charge on bins in z, in units of 2^-24 of the weight 1. The np copies of the bins keep the threads out of each other's way. */
kernel void k_dep(const device float *z [[buffer(0)]], const device float *al [[buffer(1)]], device atomic_uint *acc [[buffer(2)]],
                  constant DEP_ARG &g [[buffer(3)]], uint i [[thread_position_in_grid]], uint ig [[threadgroup_position_in_grid]]) {
  BIN b = eng_bin(z[i], al[i], g.zmin, g.inv, g.nb);
  if (b.i < 0) return;
  REAL q = al[i] * F(16777216.0);
  uint w = (uint)(b.f * q + F(0.5)), wt = (uint)(q + F(0.5));
  device atomic_uint *a = acc + 2 * (size_t)g.nb * (ig % g.np);
  add64(a, b.i, wt - w);
  add64(a, b.i + 1, w);
}

/* The range of z and the bins that follow from it: see engd32_range_dep in bunch_engine_metal.m. */
struct RANGE_ARG { /* the same in bunch_engine_metal.m */
  float f[2], g[2], a[2], inv0; /* f, g and a in two parts */
  int n, nb, np, pbs, mid;
};
struct RANGE_OUT { /* the same in bunch_engine_metal.m */
  DEP_ARG d;
  float lo, hi, z_mid;
  uint n_live;
};
struct RNG {
  float lo, hi;
  uint n, ilo, ihi; /* live particles, and the first ones at lo and at hi */
};
static inline RNG rng_add(RNG a, RNG b) {
  RNG c = a;
  c.n += b.n;
  if (b.lo < a.lo || (b.lo == a.lo && b.ilo < a.ilo)) {
    c.lo = b.lo;
    c.ilo = b.ilo;
  }
  if (b.hi > a.hi || (b.hi == a.hi && b.ihi < a.ihi)) {
    c.hi = b.hi;
    c.ihi = b.ihi;
  }
  return c;
}
/* One group of 256 threads per 1024 particles. The order in which ranges are put together does not matter. */
kernel void k_range(const device float *z [[buffer(0)]], const device float *al [[buffer(1)]],
                    device RNG *part [[buffer(2)]], constant RANGE_ARG &g [[buffer(3)]], uint t [[thread_position_in_threadgroup]],
                    uint ig [[threadgroup_position_in_grid]]) {
  threadgroup RNG r[256];
  RNG c = {FLT_MAX, -FLT_MAX, 0, UINT_MAX, UINT_MAX};
  for (uint i = 1024 * ig + t; i < min((uint)g.n, 1024 * (ig + 1)); i += 256) {
    if (!(al[i] > F(0.0))) continue;
    RNG p = {z[i], z[i], 1, i, i};
    c = rng_add(c, p);
  }
  r[t] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) r[t] = rng_add(r[t], r[t + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) part[ig] = r[0];
}

/* Numbers in two parts, about 46 bits. This needs the safe math mode, which the kernels are compiled with. */
static inline float2 two_sum(float a, float b) {
  float s = a + b, c = s - a;
  return float2(s, (a - (s - c)) + (b - c));
}
static inline float2 ff_add(float2 a, float2 b) {
  float2 s = two_sum(a.x, b.x);
  return two_sum(s.x, s.y + (a.y + b.y));
}
static inline float2 ff_mul(float2 a, float2 b) {
  float p = a.x * b.x;
  return two_sum(p, fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x));
}
static inline float ff_inv(float2 a) {
  float q = F(1.0) / a.x;
  float2 r = ff_add(float2(F(1.0), F(0.0)), -ff_mul(a, float2(q, F(0.0))));
  return q + r.x / a.x;
}
kernel void k_grid(const device RNG *part [[buffer(0)]], device RANGE_OUT &o [[buffer(1)]],
                   constant RANGE_ARG &g [[buffer(2)]], const device float *z [[buffer(3)]],
                   uint t [[thread_position_in_threadgroup]]) {
  threadgroup RNG r[256];
  RNG c = {FLT_MAX, -FLT_MAX, 0, UINT_MAX, UINT_MAX};
  for (uint i = t; i < ((uint)g.n + 1023) / 1024; i += 256)
    c = rng_add(c, part[i]);
  r[t] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) r[t] = rng_add(r[t], r[t + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t != 0) return;
  c = r[0];
  o.z_mid = c.n > 0 ? z[(c.ilo + c.ihi) / 2] : F(0.0);
  float2 w = two_sum(c.hi, -c.lo), a = float2(g.a[0], g.a[1]);
  float2 zm = ff_add(ff_add(ff_mul(w, float2(g.f[0], g.f[1])), float2(g.mid ? o.z_mid : c.lo, F(0.0))), float2(g.g[0], g.g[1]));
  o.d.zmin = zm.x;
  o.d.inv = a.x == F(0.0) ? g.inv0 : ff_inv(ff_mul(w, a));
  o.d.nb = g.nb;
  o.d.np = g.np;
  o.d.pbs = g.pbs;
  o.lo = c.lo;
  o.hi = c.hi;
  o.n_live = c.n;
}

/* As k_dep, with the triangles of Bmad's CSR bins, pbs bins wide. */
kernel void k_dept(const device float *z [[buffer(0)]], const device float *al [[buffer(1)]], device atomic_uint *acc [[buffer(2)]],
                   constant DEP_ARG &g [[buffer(3)]], uint i [[thread_position_in_grid]], uint ig [[threadgroup_position_in_grid]]) {
  REAL h = (REAL)g.pbs, u = (z[i] - g.zmin) * g.inv, t = u - h / F(2.0) + F(0.5);
  if (!(al[i] > F(0.0) && t >= F(1.0) && t < (REAL)(g.nb - g.pbs))) return;
  REAL q = al[i] * F(16777216.0);
  int ix0 = (int)t;
  device atomic_uint *a = acc + 2 * (size_t)g.nb * (ig % g.np);
  for (int j = 0; j <= g.pbs + 1; j++) {
    int ib = ix0 + j;
    add64(a, ib - 1, (uint)(eng_tri(u, h, (REAL)ib) * q + F(0.5)));
  }
}

/* Charge on the 3D mesh. */
kernel void k_dep3(const device float *v [[buffer(0)]], const device float *al [[buffer(1)]], device atomic_uint *acc [[buffer(2)]],
                   constant MESH_ARG &g [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (!(al[i] > F(0.0))) return;
  size_t m = g.n_part, sx = g.n[0], sy = sx * g.n[1];
  NODE a = eng_node((v[i] - g.m[0]) * g.iv[0], g.n[0]), b = eng_node((v[2 * m + i] - g.m[1]) * g.iv[1], g.n[1]);
  NODE c = eng_node((eng_zpos(v[4 * m + i], v[5 * m + i], 2, g.mr2, g.dct) - g.m[2]) * g.iv[2], g.n[2]);
  REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3, T = al[i] * F(16777216.0), H = F(0.5);
  size_t c0 = a.i + sx * b.i + sy * c.i;
  add64(acc, c0, (uint)(g1 * g2 * g3 * T + H));
  add64(acc, c0 + 1, (uint)(f1 * g2 * g3 * T + H));
  add64(acc, c0 + sx, (uint)(g1 * f2 * g3 * T + H));
  add64(acc, c0 + sx + 1, (uint)(f1 * f2 * g3 * T + H));
  add64(acc, c0 + sy, (uint)(g1 * g2 * f3 * T + H));
  add64(acc, c0 + sy + 1, (uint)(f1 * g2 * f3 * T + H));
  add64(acc, c0 + sy + sx, (uint)(g1 * f2 * f3 * T + H));
  add64(acc, c0 + sy + sx + 1, (uint)(f1 * f2 * f3 * T + H));
}

/* Energy kick from a table in z. */
kernel void k_kick(device float *z [[buffer(0)]], device float *pz [[buffer(1)]], const device float *al [[buffer(2)]],
                   const device float *tab [[buffer(3)]], constant KICK_ARG &g [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  BIN b = eng_bin(z[i], al[i], g.zmin, g.inv, g.nb);
  if (b.i < 0) return;
  REAL dk = tab[b.i] + b.f * (tab[b.i + 1] - tab[b.i]);
  z[i] = z[i] + z[i] * eng_dbeta_kick(pz[i], dk, g.mr2);
  pz[i] = pz[i] + dk;
}

/* Kick from the field fl(node, component) on the 3D mesh. g2i = 1 / gamma^2. */
kernel void k_kick3(device float *v [[buffer(0)]], const device float *al [[buffer(1)]], const device float *fl [[buffer(2)]],
                    constant MESH_ARG &g [[buffer(3)]], constant float &g2i [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (!(al[i] > F(0.0))) return;
  size_t m = g.n_part, sx = g.n[0], sy = sx * g.n[1], nc = sy * g.n[2];
  NODE a = eng_node((v[i] - g.m[0]) * g.iv[0], g.n[0]), b = eng_node((v[2 * m + i] - g.m[1]) * g.iv[1], g.n[1]);
  NODE c = eng_node((eng_zpos(v[4 * m + i], v[5 * m + i], 2, g.mr2, g.dct) - g.m[2]) * g.iv[2], g.n[2]);
  REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3;
  size_t c0 = a.i + sx * b.i + sy * c.i;
  REAL w1 = g1 * g2 * g3, w2 = f1 * g2 * g3, w3 = g1 * f2 * g3, w4 = f1 * f2 * g3, w5 = g1 * g2 * f3, w6 = f1 * g2 * f3,
       w7 = g1 * f2 * f3, w8 = f1 * f2 * f3, e[3];
  for (int k = 0; k < 3; k++) {
    const device float *q = fl + k * nc + c0;
    e[k] = q[0] * w1 + q[1] * w2 + q[sx] * w3 + q[sx + 1] * w4 + q[sy] * w5 + q[sy + 1] * w6 + q[sy + sx] * w7 +
           q[sy + sx + 1] * w8;
  }
  P6 o = {v[i], v[m + i], v[2 * m + i], v[3 * m + i], v[4 * m + i], v[5 * m + i], al[i]};
  o = eng_kick3(o, e[0], e[1], e[2], g2i, g.mr2);
  v[m + i] = o.px;
  v[3 * m + i] = o.py;
  v[4 * m + i] = o.z;
  v[5 * m + i] = o.pz;
}

/* The sum of the np copies, which are set to 0 for the next deposit. */
kernel void k_sum(device uint *acc [[buffer(0)]], device ulong *sum [[buffer(1)]], constant int &nb [[buffer(2)]],
                  constant int &np [[buffer(3)]], uint b [[thread_position_in_grid]]) {
  ulong t = 0;
  for (int p = 0; p < np; p++) {
    device uint *a = acc + 2 * ((size_t)nb * p + b);
    t += ((ulong)a[1] << 32) | a[0];
    a[0] = 0;
    a[1] = 0;
  }
  sum[b] = t;
}

/* The mean of eng_zpos in mode 1, the sums for that of pz, and the range of x, y and eng_zpos in mode 2 about the first: see
 * engd32_mean_range in bunch_engine_metal.m. The sums of 256 particles by pairwise halving are those that MOM of bunch_engine_kern.inc takes. */
struct MEAN_ARG { /* the same in bunch_engine_metal.m */
  float mr2;
  int n;
};
kernel void k_mean(const device float *v [[buffer(0)]], const device float *al [[buffer(1)]], device float4 *part [[buffer(2)]],
                   constant MEAN_ARG &g [[buffer(3)]], uint t [[thread_position_in_threadgroup]],
                   uint ig [[threadgroup_position_in_grid]]) {
  threadgroup float4 s1[256]; /* sum, count, sum of pz */
  size_t m = g.n, i = 256 * (size_t)ig + t;
  s1[t] = float4(F(0.0));
  if (i < m && al[i] > F(0.0))
    s1[t] = float4(eng_zpos(v[4 * m + i], v[5 * m + i], 1, g.mr2, F(0.0)), F(1.0), v[5 * m + i], F(0.0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) s1[t] = s1[t] + s1[t + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t == 0) part[ig] = s1[0];
}
/* The mean from these sums, with numbers in two parts. One group of 256 threads. */
kernel void k_mean2(const device float4 *part [[buffer(0)]], device float &mean [[buffer(1)]], constant MEAN_ARG &g [[buffer(2)]],
                    uint t [[thread_position_in_threadgroup]]) {
  threadgroup float2 r[256];
  threadgroup uint n[256];
  float2 a = float2(F(0.0));
  uint c = 0;
  for (uint i = t; i < ((uint)g.n + 255) / 256; i += 256) {
    a = ff_add(a, float2(part[i].x, F(0.0)));
    c += (uint)part[i].y;
  }
  r[t] = a;
  n[t] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) {
      r[t] = ff_add(r[t], r[t + s]);
      n[t] += n[t + s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t != 0) return;
  float2 d = two_sum(float(n[0] & ~4095u), float(n[0] & 4095u));
  float q = r[0].x / d.x;
  float2 e = ff_add(r[0], -ff_mul(d, float2(q, F(0.0))));
  mean = q + e.x / d.x;
}
/* One group of 256 threads per 1024 particles */
struct RNG3 {
  float lo[3], hi[3];
};
kernel void k_range3(const device float *v [[buffer(0)]], const device float *al [[buffer(1)]], device RNG3 *part [[buffer(2)]],
                     constant MEAN_ARG &g [[buffer(3)]], const device float &mean [[buffer(4)]],
                     uint t [[thread_position_in_threadgroup]], uint ig [[threadgroup_position_in_grid]]) {
  threadgroup packed_float3 lo[256], hi[256];
  size_t m = g.n;
  float3 a = float3(FLT_MAX), b = float3(-FLT_MAX);
  for (size_t i = 1024 * (size_t)ig + t; i < min(m, 1024 * ((size_t)ig + 1)); i += 256) {
    if (!(al[i] > F(0.0))) continue;
    float3 q = float3(v[i], v[2 * m + i], eng_zpos(v[4 * m + i], v[5 * m + i], 2, g.mr2, mean));
    a = select(a, q, q < a);
    b = select(b, q, q > b);
  }
  lo[t] = a;
  hi[t] = b;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (t < s) {
      float3 p = lo[t + s], q = lo[t];
      lo[t] = select(q, p, p < q);
      p = hi[t + s], q = hi[t];
      hi[t] = select(q, p, p > q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (t != 0) return;
  for (int k = 0; k < 3; k++) {
    part[ig].lo[k] = lo[0][k];
    part[ig].hi[k] = hi[0][k];
  }
}

/* The 3D space charge field: SOLVE of bunch_engine_sc.inc, with the same passes in the same order, so that the field has the
 * same bits. One thread group transforms one line in its own memory. Arrays:
 *   w   (kx, y or ky, z)        the charge after the x and y transforms, kx = 0..nx
 *   h   (kx, ky, kz)            and after the z transform
 *   v   (kx, ky or y, z, ic)    field component ic on the way back
 *   g   (kx, kz, ky, ic)        the Green functions from GREEN, one octant
 *   fld (x, y, z, ic)           the field, as k_kick3 takes it */
struct PLAN { /* the same in bunch_engine_metal.m. The twiddles are at off (radix r: r - 1 for each butterfly) in tw, */
  int n, nf;  /* and at rot the r roots of 1 for a radix other than 2 and 4 */
  int fac[12], off[12], rot[12];
};
struct SOLVE_ARG { /* the same in bunch_engine_metal.m */
  int nx, ny, nz;
  float q, scale;
};
static inline float2 cmul(float2 a, float2 w) {
  return float2(a.x * w.x - a.y * w.y, a.x * w.y + a.y * w.x);
}
/* sum_j x(j) exp(-2 pi i j k / n), the result is in x again. For the inverse, exchange the real and the imaginary part before and
 * after. Thread t of nt. */
static void fft_line(threadgroup float2 *thread &x, threadgroup float2 *thread &y, constant PLAN &p, const device float2 *tw, int t,
                     int nt) {
  int l = p.n, s = 1;
  for (int f = 0; f < p.nf; f++) {
    int r = p.fac[f], m = l / r, sm = s * m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = t; b < sm; b += nt) {
      int c = b / s, i = b - c * s;
      const device float2 *w = tw + p.off[f] + c * (r - 1);
      const threadgroup float2 *u = x + b;
      threadgroup float2 *o = y + i + s * r * c;
      if (r == 4) {
        float2 x0 = u[0], x1 = u[sm], x2 = u[2 * sm], x3 = u[3 * sm];
        float2 t0 = x0 + x2, t1 = x0 - x2, t2 = x1 + x3, t3 = x1 - x3;
        o[0] = t0 + t2;
        o[s] = cmul(float2(t1.x + t3.y, t1.y - t3.x), w[0]);
        o[2 * s] = cmul(t0 - t2, w[1]);
        o[3 * s] = cmul(float2(t1.x - t3.y, t1.y + t3.x), w[2]);
      } else if (r == 2) {
        float2 x0 = u[0], x1 = u[sm];
        o[0] = x0 + x1;
        o[s] = cmul(x0 - x1, w[0]);
      } else {
        for (int j = 0; j < r; j++) {
          float2 a = u[0];
          for (int k = 1; k < r; k++)
            a = a + cmul(u[k * sm], tw[p.rot[f] + (j * k) % r]);
          o[j * s] = j == 0 ? a : cmul(a, w[j - 1]);
        }
      }
    }
    threadgroup float2 *z = x;
    x = y;
    y = z;
    l = m;
    s *= r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#define LINE_ARGS                                                                                                            \
  constant SOLVE_ARG &a [[buffer(0)]], constant PLAN &p [[buffer(1)]], const device float2 *tw [[buffer(2)]],                \
      threadgroup float2 *x [[threadgroup(0)]], threadgroup float2 *y [[threadgroup(1)]],                                    \
      uint3 ig [[threadgroup_position_in_grid]], uint3 t3 [[thread_position_in_threadgroup]],                               \
      uint3 nt3 [[threads_per_threadgroup]]

/* The charge is real: lines 2j and 2j + 1 go together as real and imaginary part. */
kernel void k_fft_x(LINE_ARGS, const device ulong *cnt [[buffer(3)]], device float2 *w [[buffer(4)]]) {
  int t = t3.x, nt = nt3.x;
  int nx = a.nx, ny = a.ny, j = 2 * ig.x, k = ig.y, mx = nx + 1;
  const device ulong *c = cnt + (size_t)nx * (j + ny * k);
  for (int i = t; i < 2 * nx; i += nt)
    x[i] = i < nx ? float2(float(c[i]) * a.q, j + 1 < ny ? float(c[nx + i]) * a.q : F(0.0)) : float2(F(0.0));
  fft_line(x, y, p, tw, t, nt);
  device float2 *o = w + (size_t)mx * (j + 2 * ny * k);
  for (int i = t; i <= nx; i += nt) {
    float2 z = x[i], c = x[i == 0 ? 0 : 2 * nx - i];
    o[i] = float2((z.x + c.x) * F(0.5), (z.y - c.y) * F(0.5));
    o[mx + i] = float2((z.y + c.y) * F(0.5), (c.x - z.x) * F(0.5));
  }
}
kernel void k_fft_y(LINE_ARGS, device float2 *w [[buffer(3)]]) {
  int t = t3.x, nt = nt3.x;
  int ny = a.ny, mx = a.nx + 1;
  device float2 *o = w + ig.x + (size_t)mx * 2 * ny * ig.y;
  for (int j = t; j < 2 * ny; j += nt)
    x[j] = j < ny ? o[mx * j] : float2(F(0.0));
  fft_line(x, y, p, tw, t, nt);
  for (int j = t; j < 2 * ny; j += nt)
    o[mx * j] = x[j];
}
kernel void k_fft_z(LINE_ARGS, const device float2 *w [[buffer(3)]], device float2 *h [[buffer(4)]]) {
  int t = t3.x, nt = nt3.x;
  int nz = a.nz, c = ig.x + (a.nx + 1) * ig.y, m = (a.nx + 1) * 2 * a.ny;
  for (int k = t; k < 2 * nz; k += nt)
    x[k] = k < nz ? w[c + (size_t)m * k] : float2(F(0.0));
  fft_line(x, y, p, tw, t, nt);
  for (int k = t; k < 2 * nz; k += nt)
    h[c + (size_t)m * k] = x[k];
}
/* Times -i g, which is odd in the direction ic and even in the others. */
kernel void k_ifft_z(LINE_ARGS, const device float2 *h [[buffer(3)]], const device float *g [[buffer(4)]],
                     device float2 *v [[buffer(5)]]) {
  int t = t3.x, nt = nt3.x;
  int nz = a.nz, ny = a.ny, mx = a.nx + 1, ky = ig.y, ic = ig.z, c = ig.x + mx * ky, m = mx * 2 * ny;
  g += ig.x + (size_t)mx * (nz + 1) * (min(ky, 2 * ny - ky) + (ny + 1) * ic);
  for (int k = t; k < 2 * nz; k += nt) {
    float2 q = h[c + (size_t)m * k];
    float e = g[mx * min(k, 2 * nz - k)];
    if ((ic == 1 && ky > ny) || (ic == 2 && k > nz)) e = -e;
    x[k] = float2(-(e * q.x), e * q.y);
  }
  fft_line(x, y, p, tw, t, nt);
  for (int k = t; k < nz; k += nt)
    v[c + (size_t)m * (k + nz * ic)] = x[k].yx;
}
kernel void k_ifft_y(LINE_ARGS, device float2 *v [[buffer(3)]]) {
  int t = t3.x, nt = nt3.x;
  int ny = a.ny, mx = a.nx + 1;
  device float2 *o = v + ig.x + (size_t)mx * 2 * ny * (ig.y + a.nz * ig.z);
  for (int j = t; j < 2 * ny; j += nt)
    x[j] = o[mx * j].yx;
  fft_line(x, y, p, tw, t, nt);
  for (int j = t; j < ny; j += nt)
    o[mx * j] = x[j].yx;
}
/* The spectrum of line 2j plus i times that of line 2j + 1 */
kernel void k_ifft_x(LINE_ARGS, const device float2 *v [[buffer(3)]], device float *fld [[buffer(4)]]) {
  int t = t3.x, nt = nt3.x;
  int nx = a.nx, ny = a.ny, j = 2 * ig.x, mx = nx + 1;
  size_t k = ig.y + a.nz * ig.z;
  const device float2 *o = v + (size_t)mx * (j + 2 * ny * k);
  bool two = j + 1 < ny;
  for (int i = t; i <= nx; i += nt) {
    float2 u = o[i], w = two ? o[mx + i] : float2(F(0.0));
    x[i] = float2(u.y + w.x, u.x - w.y);
    if (i > 0 && i < nx) x[2 * nx - i] = float2(w.x - u.y, u.x + w.y);
  }
  fft_line(x, y, p, tw, t, nt);
  device float *f = fld + (size_t)nx * (j + ny * k);
  for (int i = t; i < nx; i += nt) {
    f[i] = a.scale * x[i].y;
    if (two) f[nx + i] = a.scale * x[i].x;
  }
}
/* The transforms of the Green functions: symmetric of bunch_engine_sc.inc, for the lines in x (d = 0), y and z, in this order.
 * The functions of the separation g(x, y, z, ic) are given at 0..n. They are odd in the direction ic and even in the others. Two
 * lines, e apart, go together as real and imaginary part. The result (for odd ones i times the transform) takes their place, and
 * after z it goes to grn, the g of k_ifft_z. */
kernel void k_green(LINE_ARGS, device float *g [[buffer(3)]], device float *grn [[buffer(4)]],
                    constant int &d [[buffer(5)]]) {
  int t = t3.x, nt = nt3.x;
  int n = p.n / 2, mx = a.nx + 1, my = a.ny + 1, mz = a.nz + 1, i = ig.x, k = ig.y, ic = ig.z;
  int nb = d == 0 ? my : mx, h = (nb + 1) / 2;
  bool odd = ic == d, two = i + h < nb;
  size_t s = d == 0 ? 1 : d == 1 ? mx : (size_t)mx * my; /* to the next point */
  size_t e = d == 0 ? (size_t)mx * h : h;                /* to the other line */
  float sg = odd ? F(-1.0) : F(1.0);
  g += (size_t)mx * my * mz * ic + (d == 0 ? mx * (i + (size_t)my * k) : d == 1 ? i + (size_t)mx * my * k : i + (size_t)mx * k);
  for (int j = t; j <= n; j += nt) {
    float2 z = float2(g[s * j], two ? g[s * j + e] : F(0.0));
    if (odd && (j == 0 || j == n)) z = float2(F(0.0));
    x[j] = z;
    if (j > 0 && j < n) x[2 * n - j] = sg * z;
  }
  fft_line(x, y, p, tw, t, nt);
  device float *o = d == 2 ? grn + (size_t)mx * mz * (k + my * ic) + i : g;
  if (d == 2) s = mx;
  for (int j = t; j <= n; j += nt) {
    float2 z = odd ? float2(-x[j].y, x[j].x) : x[j];
    o[s * j] = z.x;
    if (two) o[s * j + e] = z.y;
  }
}
