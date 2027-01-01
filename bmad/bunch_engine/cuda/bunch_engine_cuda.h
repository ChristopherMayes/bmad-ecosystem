// The CUDA backend: the functions of eng_device_struct in bunch_engine_backend_mod.f90. All physics is in bunch_engine_dev_kern.h;
// this file is buffers and dispatch. bunch_engine_cuda32.cu and bunch_engine_cuda64.cu define REAL and the prefix ENGP and include it.
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>
#define KDEV __device__ __forceinline__
#define KSQRT(x) sqrt(x)
#define KCBUF const REAL *
#define REAL_EPS ((REAL)(sizeof(REAL) == 4 ? 1.1920928955078125e-7 : 2.220446049250313e-16))
#include "../bunch_engine_dev_kern.h"
#define CAT2(a, b) a##_##b
#define CAT(a, b) CAT2(a, b)
#define FN(name) CAT(ENGP, name)

struct host_slice {
  int kind, n_step, ia, ib;
  double c[ENG_NC], lim;
}; // tslice of bunch_engine_struct.f90

namespace {
int N = 0, NB = 0, NP = 64, NS = 0, SEED = 0;
REAL *dv = nullptr, *dal = nullptr, *dtab = nullptr, *daux = nullptr, *dpart = nullptr;
double *dsig = nullptr;
SL *ds = nullptr;
unsigned *dacc = nullptr;
unsigned long long *dsum = nullptr;
// range_dep and mean_range: the range of each block of particles, and what the device made of them.
struct RNG {
  REAL lo, hi;
  int ilo, ihi, n;
};
struct RANGE_OUT {
  double r[6];
  REAL zmin, inv;
};
RNG *drng = nullptr;
RANGE_OUT *dro = nullptr;
double *dmr = nullptr;
// The 3D mesh: fixed-point charge (partials of lo/hi words) and the field the host solved.
int M3[3] = {0, 0, 0};
unsigned *dacc3 = nullptr;
unsigned long long *dsum3 = nullptr;
REAL *dfld = nullptr;
// The device solve: charge on the doubled mesh, its transform, a work array, and one octant of the transformed Green functions.
struct CPX {
  REAL re, im;
};
int S3[3] = {0, 0, 0};
cufftHandle plan3 = 0, plan3i = 0;
REAL *drho = nullptr, *dgrn = nullptr;
CPX *dhat = nullptr, *dwork = nullptr;
double *dgf = nullptr;

__global__ void k_track(int n, REAL *v, REAL *al, const SL *s, const REAL *aux, int k0, int k1, int seed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  size_t m = n;
  P6 o = {v[i], v[m + i], v[2 * m + i], v[3 * m + i], v[4 * m + i], v[5 * m + i], al[i]};
  for (int k = k0; k < k1; k++) { // a particle lost in slice k gets al = -(k + 1 + f), 0 <= f < 1 saying where inside
    REAL a0 = o.al;
    o = eng_push(o, s[k], aux, (unsigned)i, seed);
    if (a0 > F(0.0) && !(o.al > F(0.0)))
      o.al = o.al - (REAL)(k + 1);
    else
      o.al = a0; // al > 0 is the particle's weight
  }
  v[i] = o.x;
  v[m + i] = o.px;
  v[2 * m + i] = o.y;
  v[3 * m + i] = o.py;
  v[4 * m + i] = o.z;
  v[5 * m + i] = o.pz;
  al[i] = o.al;
}
// lo += w with the carry into hi: exact modulo 2^64 in any order of the threads, from 32-bit atomics
// (the only atomics Metal has).
__device__ __forceinline__ void add64(unsigned *a, size_t i, unsigned w) {
  unsigned old = atomicAdd(&a[2 * i], w);
  if (old + w < old) atomicAdd(&a[2 * i + 1], 1u);
}
__device__ __forceinline__ void dep_one(int n, const REAL *z, const REAL *al, REAL zmin, REAL inv, int nb, int np,
                                        unsigned *acc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  BIN b = eng_bin(z[i], al[i], zmin, inv, nb);
  if (b.i < 0) return;
  REAL q = al[i] * F(16777216.0);
  unsigned w = (unsigned)(b.f * q + F(0.5)), wt = (unsigned)(q + F(0.5));
  unsigned *a = acc + 2 * (size_t)nb * (blockIdx.x % np);
  add64(a, b.i, wt - w);
  add64(a, b.i + 1, w);
}
__global__ void k_dep(int n, const REAL *z, const REAL *al, REAL zmin, REAL inv, int nb, int np, unsigned *acc) {
  dep_one(n, z, al, zmin, inv, nb, np, acc);
}
__global__ void k_sum(size_t nb, int np, const unsigned *acc, unsigned long long *sum) {
  size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nb) return;
  unsigned long long t = 0;
  for (int p = 0; p < np; p++) {
    const unsigned *a = acc + 2 * nb * p;
    t += ((unsigned long long)a[2 * b + 1] << 32) | a[2 * b];
  }
  sum[b] = t;
}
__global__ void k_kick(int n, REAL *z, REAL *pz, const REAL *al, REAL zmin, REAL inv, int nb, const REAL *tab, REAL mr2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  BIN b = eng_bin(z[i], al[i], zmin, inv, nb);
  if (b.i < 0) return;
  REAL dk = tab[b.i] + b.f * (tab[b.i + 1] - tab[b.i]);
  z[i] = z[i] + z[i] * eng_dbeta_kick(pz[i], dk, mr2);
  pz[i] = pz[i] + dk;
}
// One block of 256 threads per 256 particles, reduced by pairwise halving: the partial sums bunch_engine_kern.inc's MOM takes.
struct R6 {
  REAL r[6];
};
// Beam moments in double precision whatever REAL is: see SIG in bunch_engine_kern.inc (same order of sums).
__global__ void k_sig(int n, const REAL *v, const REAL *al, const double *ref, double mr2, int nr, double *part) {
  __shared__ double sh[256];
  int t = threadIdx.x;
  size_t m = n;
  double s[30], lo[7], hi[7], cn = 0, b2 = 1.0 / (1.0 + mr2);
  for (int j = 0; j < 30; j++)
    s[j] = 0;
  for (int j = 0; j < 7; j++) {
    lo[j] = DBL_MAX;
    hi[j] = -DBL_MAX;
  }
  for (int r = 0; r < nr; r++) {
    size_t i = ((size_t)blockIdx.x * nr + r) * 256 + t;
    if (i < m && al[i] > F(0.0)) {
      double q[7], d[7];
      for (int j = 0; j < 6; j++) {
        q[j] = (double)v[j * m + i];
        d[j] = q[j] - ref[j];
      }
      double p = 1.0 + q[5];
      q[6] = q[4] * sqrt((p * p + mr2) * b2) / p;
      d[6] = q[6] - ref[6];
      if (ref[7] != 0.0) {
        q[4] = q[4] + ref[7] * (p / sqrt(p * p + mr2));
        d[4] = q[4] - ref[4];
      }
      double w = (double)al[i];
      s[0] += w;
      cn += 1.0;
      int h = 6;
      for (int j = 0; j < 6; j++) {
        double wd = w * d[j];
        s[1 + j] += wd;
        for (int k = j; k < 6; k++) {
          h++;
          s[h] = s[h] + wd * d[k];
        }
      }
      double wd = w * d[6];
      s[28] += wd;
      s[29] = s[29] + wd * d[6];
      for (int j = 0; j < 7; j++) {
        if (q[j] < lo[j]) lo[j] = q[j];
        if (q[j] > hi[j]) hi[j] = q[j];
      }
    }
  }
  double *p = part + 45 * (size_t)blockIdx.x;
  for (int j = 0; j < 45; j++) {
    sh[t] = j < 30 ? s[j] : j < 37 ? lo[j - 30] : j < 44 ? hi[j - 37] : cn;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
      if (t < h) {
        double a = sh[t], b = sh[t + h];
        sh[t] = j < 30 || j == 44 ? a + b : j < 37 ? (b < a ? b : a) : (b > a ? b : a);
      }
      __syncthreads();
    }
    if (t == 0) p[j] = sh[0];
    __syncthreads();
  }
}
__global__ void k_mom(int n, const REAL *v, const REAL *al, R6 rf, int mode, REAL mr2, REAL dct, REAL *part) {
  __shared__ REAL lo[256], hi[256], s1[256], s2[256], cn[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  size_t m = n;
  bool alive = false;
  if (i < n) alive = al[i] > F(0.0);
  REAL big = sizeof(REAL) == 4 ? (REAL)FLT_MAX : (REAL)DBL_MAX;
  REAL *p = part + 25 * (size_t)blockIdx.x;
  for (int j = 0; j < 6; j++) {
    if (alive) {
      REAL q = v[j * m + i];
      if (j == 4) q = eng_zpos(v[4 * m + i], v[5 * m + i], mode, mr2, dct);
      REAL d = q - rf.r[j];
      lo[t] = q;
      hi[t] = q;
      s1[t] = d;
      s2[t] = d * d;
      cn[t] = F(1.0);
    } else {
      lo[t] = big;
      hi[t] = -big;
      s1[t] = F(0.0);
      s2[t] = F(0.0);
      cn[t] = F(0.0);
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (t < s) {
        lo[t] = lo[t + s] < lo[t] ? lo[t + s] : lo[t];
        hi[t] = hi[t + s] > hi[t] ? hi[t + s] : hi[t];
        s1[t] = s1[t] + s1[t + s];
        s2[t] = s2[t] + s2[t + s];
        cn[t] = cn[t] + cn[t + s];
      }
      __syncthreads();
    }
    if (t == 0) {
      p[1 + j] = lo[0];
      p[7 + j] = hi[0];
      p[13 + j] = s1[0];
      p[19 + j] = s2[0];
      if (j == 0) p[0] = cn[0];
    }
    __syncthreads();
  }
}
#include "bunch_engine_cuda_sc.h"
} // namespace

#define CK(x)                                                                       \
  do {                                                                              \
    cudaError_t e_ = (x);                                                           \
    if (e_ != cudaSuccess) {                                                        \
      fprintf(stderr, "CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); \
      return 1;                                                                     \
    }                                                                               \
  } while (0)
static void free_sc3(void) {
  cudaFree(drho);
  cudaFree(dhat);
  cudaFree(dwork);
  cudaFree(dgrn);
  cudaFree(dgf);
  if (S3[0]) {
    cufftDestroy(plan3);
    cufftDestroy(plan3i);
  }
  drho = dgrn = nullptr;
  dhat = dwork = nullptr;
  dgf = nullptr;
  S3[0] = S3[1] = S3[2] = 0;
}
#define GRID(n) ((unsigned)(((n) + 255) / 256)), 256

extern "C" void FN(close)(void);
extern "C" int FN(init)(int n, int nbin, char *reason, int reason_len) {
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count == 0) {
    if (reason) snprintf(reason, reason_len, "no CUDA device: %s", cudaGetErrorString(e));
    return 1;
  }
  FN(close)();
  N = n;
  NB = nbin;
  size_t m = n;
  NP = 64;
  if ((e = cudaMalloc(&dv, 6 * m * sizeof(REAL))) != cudaSuccess) {
    if (reason) snprintf(reason, reason_len, "particle buffer: %s", cudaGetErrorString(e));
    return 1;
  }
  CK(cudaMalloc(&dal, m * sizeof(REAL)));
  CK(cudaMalloc(&dtab, nbin * sizeof(REAL)));
  CK(cudaMalloc(&dacc, 2 * (size_t)nbin * NP * sizeof(unsigned)));
  CK(cudaMalloc(&dsum, nbin * sizeof(unsigned long long)));
  CK(cudaMalloc(&dpart, 25 * ((m + 255) / 256) * sizeof(REAL)));
  CK(cudaMalloc(&drng, ((m + 255) / 256) * sizeof(RNG)));
  CK(cudaMalloc(&dro, sizeof(RANGE_OUT)));
  CK(cudaMalloc(&dmr, 8 * sizeof(double)));
  return 0;
}
// The slice list and its auxiliary constants (Gaussian table, radiation maps), converted to REAL here.
extern "C" int FN(set_line)(int ns, const host_slice *s, int naux, const double *aux, int seed) {
  cudaFree(ds);
  cudaFree(daux);
  NS = ns;
  SEED = seed;
  std::vector<SL> h(ns);
  std::vector<REAL> a(naux > 0 ? naux : 1);
  for (int i = 0; i < ns; i++) {
    h[i].kind = s[i].kind;
    h[i].n_step = s[i].n_step;
    h[i].ia = s[i].ia;
    h[i].ib = s[i].ib;
    for (int j = 0; j < ENG_NC; j++)
      h[i].c[j] = (REAL)s[i].c[j];
    h[i].lim = (REAL)s[i].lim;
  }
  for (int i = 0; i < naux; i++)
    a[i] = (REAL)aux[i];
  CK(cudaMalloc(&ds, (ns > 0 ? ns : 1) * sizeof(SL)));
  CK(cudaMalloc(&daux, a.size() * sizeof(REAL)));
  CK(cudaMemcpy(ds, h.data(), ns * sizeof(SL), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(daux, a.data(), a.size() * sizeof(REAL), cudaMemcpyHostToDevice));
  return 0;
}
extern "C" void FN(close)(void) {
  cudaFree(dv);
  cudaFree(dal);
  cudaFree(ds);
  cudaFree(dtab);
  cudaFree(dacc);
  cudaFree(dsum);
  cudaFree(daux);
  cudaFree(dpart);
  cudaFree(dsig);
  cudaFree(drng);
  cudaFree(dro);
  cudaFree(dmr);
  dsig = dmr = nullptr;
  drng = nullptr;
  dro = nullptr;
  cudaFree(dacc3);
  cudaFree(dsum3);
  cudaFree(dfld);
  free_sc3();
  dv = dal = dtab = daux = dpart = dfld = nullptr;
  ds = nullptr;
  dacc = dacc3 = nullptr;
  dsum = dsum3 = nullptr;
  N = 0;
  M3[0] = M3[1] = M3[2] = 0;
}
extern "C" int FN(upload)(const REAL *v, const REAL *alive) {
  CK(cudaMemcpy(dv, v, 6 * (size_t)N * sizeof(REAL), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dal, alive, N * sizeof(REAL), cudaMemcpyHostToDevice));
  return 0;
}
extern "C" int FN(download)(REAL *v, REAL *alive) {
  CK(cudaMemcpy(v, dv, 6 * (size_t)N * sizeof(REAL), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(alive, dal, N * sizeof(REAL), cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int FN(track)(int k0, int k1) { // slices [k0, k1), one dispatch
  k_track<<<GRID(N)>>>(N, dv, dal, ds, daux, k0, k1, SEED);
  CK(cudaGetLastError());
  return 0;
}
extern "C" int FN(deposit)(double zmin, double inv, int nb, long long *cnt) {
  if (nb > NB) return 2;
  CK(cudaMemset(dacc, 0, 2 * (size_t)nb * NP * sizeof(unsigned)));
  k_dep<<<GRID(N)>>>(N, dv + 4 * (size_t)N, dal, (REAL)zmin, (REAL)inv, nb, NP, dacc);
  CK(cudaGetLastError());
  k_sum<<<GRID(nb)>>>(nb, NP, dacc, dsum);
  CK(cudaGetLastError());
  CK(cudaMemcpy(cnt, dsum, nb * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int FN(kick)(double zmin, double inv, int nb, const double *tab, double mr2) {
  if (nb > NB) return 2;
  std::vector<REAL> t(nb);
  for (int i = 0; i < nb; i++)
    t[i] = (REAL)tab[i];
  CK(cudaMemcpy(dtab, t.data(), nb * sizeof(REAL), cudaMemcpyHostToDevice));
  k_kick<<<GRID(N)>>>(N, dv + 4 * (size_t)N, dv + 5 * (size_t)N, dal, (REAL)zmin, (REAL)inv, nb, dtab, (REAL)mr2);
  CK(cudaGetLastError());
  return 0;
}
extern "C" int FN(moments)(const double *ref, int mode, double mr2, double dct, double *out) {
  R6 rf;
  for (int j = 0; j < 6; j++)
    rf.r[j] = (REAL)ref[j];
  size_t nb = ((size_t)N + 255) / 256;
  k_mom<<<(unsigned)nb, 256>>>(N, dv, dal, rf, mode, (REAL)mr2, (REAL)dct, dpart);
  CK(cudaGetLastError());
  static std::vector<REAL> p;
  p.resize(25 * nb);
  CK(cudaMemcpy(p.data(), dpart, p.size() * sizeof(REAL), cudaMemcpyDeviceToHost));
  out[0] = 0;
  for (int j = 0; j < 6; j++) {
    out[1 + j] = DBL_MAX;
    out[7 + j] = -DBL_MAX;
    out[13 + j] = 0;
    out[19 + j] = 0;
  }
  for (size_t b = 0; b < nb; b++) {
    const REAL *q = &p[25 * b];
    out[0] += q[0];
    for (int j = 0; j < 6; j++) {
      if ((double)q[1 + j] < out[1 + j]) out[1 + j] = q[1 + j];
      if ((double)q[7 + j] > out[7 + j]) out[7 + j] = q[7 + j];
      out[13 + j] += q[13 + j];
      out[19 + j] += q[19 + j];
    }
  }
  return 0;
}
extern "C" int FN(sigma)(const double *ref, double mr2, double *out) {
  static std::vector<double> p;
  int nr = N / 102400;
  nr = 2 * (nr < 1 ? 1 : nr > 8 ? 8 : nr); // sig_rows in bunch_engine_kern.inc
  size_t nb = ((size_t)N + 256 * nr - 1) / (256 * nr);
  if (!dsig) {
    CK(cudaMalloc(&dsig, (45 * nb + 8) * sizeof(double)));
  }
  CK(cudaMemcpy(dsig + 45 * nb, ref, 8 * sizeof(double), cudaMemcpyHostToDevice));
  k_sig<<<(unsigned)nb, 256>>>(N, dv, dal, dsig + 45 * nb, mr2, nr, dsig);
  CK(cudaGetLastError());
  p.resize(45 * nb);
  CK(cudaMemcpy(p.data(), dsig, p.size() * sizeof(double), cudaMemcpyDeviceToHost));
  for (int j = 0; j < 45; j++)
    out[j] = j < 30 || j == 44 ? 0.0 : j < 37 ? DBL_MAX : -DBL_MAX;
  for (size_t b = 0; b < nb; b++)
    for (int j = 0; j < 45; j++) {
      double q = p[45 * b + j];
      if (j < 30 || j == 44)
        out[j] += q;
      else if (j < 37) {
        if (q < out[j]) out[j] = q;
      } else if (q > out[j])
        out[j] = q;
    }
  return 0;
}
extern "C" void FN(sync)(void) {
  cudaDeviceSynchronize();
}
#include "bunch_engine_cuda_sc_api.h"
