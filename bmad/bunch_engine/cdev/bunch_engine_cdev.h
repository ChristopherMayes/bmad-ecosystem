/* The device kernels of bunch_engine_dev_kern.h run on the CPU, in plain C: the functions of eng_device_struct in
 * bunch_engine_backend_mod.f90 without a device behind them.
 *
 * It is here for two things. bunch_engine_test compares it bit for bit with the Fortran kernels, which checks the header
 * on a machine without a GPU. And it is the shortest complete backend, to read before writing another.
 * It is not meant to be fast: one particle at a time, and only the tracking, the kicks and
 * the bunch parameters are threaded.
 *
 * The 3D space charge field is solved by the host: the functions dep3d, sc3_solve, kick3d, sc3_green, sc3_green_r and
 * sc3_green_dev, which a backend may have, are not here.
 *
 * bunch_engine_cdev32.c and bunch_engine_cdev64.c define REAL, KSQRT and the prefix ENGP and include this file.
 * Every sum is taken in the order the CUDA backend takes it, which is the order of bunch_engine_kern.inc.
 */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#define KDEV static inline
#define KCBUF const REAL *
#define REAL_EPS ((REAL)(sizeof(REAL) == 4 ? 1.1920928955078125e-7 : 2.220446049250313e-16))
#include "../bunch_engine_dev_kern.h"
#define CAT2(a, b) a##_##b
#define CAT(a, b) CAT2(a, b)
#define FN(name) CAT(ENGP, name)

typedef struct {
  int kind, n_step, ia, ib;
  double c[ENG_NC], lim;
} host_slice; /* tslice of bunch_engine_struct.f90 */

static int N = 0, NB = 0, NS = 0, SEED = 0;
static REAL *dv = NULL, *dal = NULL, *daux = NULL, *dtab = NULL, *dfld = NULL;
static SL *ds = NULL;
static size_t n_fld = 0;

static void free_all(void) {
  free(dv);
  free(dal);
  free(daux);
  free(dtab);
  free(dfld);
  free(ds);
  dv = dal = daux = dtab = dfld = NULL;
  ds = NULL;
  N = 0;
  n_fld = 0;
}

void FN(close)(void) {
  free_all();
}

int FN(init)(int n, int nbin, char *reason, int reason_len) {
  (void)reason;
  (void)reason_len;
  free_all();
  N = n;
  NB = nbin;
  dv = (REAL *)malloc(6 * (size_t)n * sizeof(REAL));
  dal = (REAL *)malloc((size_t)n * sizeof(REAL));
  dtab = (REAL *)malloc((size_t)(nbin > 0 ? nbin : 1) * sizeof(REAL));
  return dv && dal && dtab ? 0 : 1;
}

/* The slice list and its auxiliary constants (Gaussian table, radiation maps), converted to REAL here. */
int FN(set_line)(int ns, const host_slice *s, int naux, const double *aux, int seed) {
  free(ds);
  free(daux);
  ds = NULL;
  daux = NULL;
  NS = ns;
  SEED = seed;
  ds = (SL *)malloc((size_t)(ns > 0 ? ns : 1) * sizeof(SL));
  daux = (REAL *)malloc((size_t)(naux > 0 ? naux : 1) * sizeof(REAL));
  if (!ds || !daux) return 1;
  for (int i = 0; i < ns; i++) {
    ds[i].kind = s[i].kind;
    ds[i].n_step = s[i].n_step;
    ds[i].ia = s[i].ia;
    ds[i].ib = s[i].ib;
    for (int j = 0; j < ENG_NC; j++)
      ds[i].c[j] = (REAL)s[i].c[j];
    ds[i].lim = (REAL)s[i].lim;
  }
  for (int i = 0; i < naux; i++)
    daux[i] = (REAL)aux[i];
  return 0;
}

int FN(upload)(const REAL *v, const REAL *alive) {
  memcpy(dv, v, 6 * (size_t)N * sizeof(REAL));
  memcpy(dal, alive, (size_t)N * sizeof(REAL));
  return 0;
}

int FN(download)(REAL *v, REAL *alive) {
  memcpy(v, dv, 6 * (size_t)N * sizeof(REAL));
  memcpy(alive, dal, (size_t)N * sizeof(REAL));
  return 0;
}

void FN(sync)(void) {}

/* Slices k0+1 to k1. A particle lost in slice k gets al = -(k + f), 0 <= f < 1 saying where inside; al > 0 is its weight. */
int FN(track)(int k0, int k1) {
  size_t m = (size_t)N;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < N; i++) {
    P6 o = {dv[i], dv[m + i], dv[2 * m + i], dv[3 * m + i], dv[4 * m + i], dv[5 * m + i], dal[i]};
    for (int k = k0; k < k1; k++) {
      REAL a0 = o.al;
      o = eng_push(o, ds[k], daux, (unsigned)i, SEED);
      if (a0 > F(0.0) && !(o.al > F(0.0)))
        o.al = o.al - (REAL)(k + 1);
      else
        o.al = a0;
    }
    dv[i] = o.x;
    dv[m + i] = o.px;
    dv[2 * m + i] = o.y;
    dv[3 * m + i] = o.py;
    dv[4 * m + i] = o.z;
    dv[5 * m + i] = o.pz;
    dal[i] = o.al;
  }
  return 0;
}

/* Charge on bins in z, in units of 2^-24 of the weight 1: whole numbers, so the order of the particles does not matter. */
int FN(deposit)(double zmin, double inv, int nb, long long *cnt) {
  if (nb > NB) return 2;
  const REAL *z = dv + 4 * (size_t)N;
  REAL zm = (REAL)zmin, iv = (REAL)inv;
  unsigned long long *c = (unsigned long long *)cnt;
  for (int b = 0; b < nb; b++)
    c[b] = 0;
  for (int i = 0; i < N; i++) {
    BIN b = eng_bin(z[i], dal[i], zm, iv, nb);
    if (b.i < 0) continue;
    REAL q = dal[i] * F(16777216.0);
    unsigned w = (unsigned)(b.f * q + F(0.5)), wt = (unsigned)(q + F(0.5));
    c[b.i] += wt - w;
    c[b.i + 1] += w;
  }
  return 0;
}

/* The same with the triangles of Bmad's CSR bins, pbs bins wide. */
int FN(dept)(double zmin, double inv, int pbs, int nb, long long *cnt) {
  if (nb > NB) return 2;
  const REAL *z = dv + 4 * (size_t)N;
  REAL zm = (REAL)zmin, iv = (REAL)inv, h = (REAL)pbs;
  unsigned long long *c = (unsigned long long *)cnt;
  for (int b = 0; b < nb; b++)
    c[b] = 0;
  for (int i = 0; i < N; i++) {
    REAL u = (z[i] - zm) * iv, t = u - h / F(2.0) + F(0.5);
    if (!(dal[i] > F(0.0) && t >= F(1.0) && t < (REAL)(nb - pbs))) continue;
    REAL q = dal[i] * F(16777216.0);
    int ix0 = (int)t;
    for (int j = 0; j <= pbs + 1; j++) {
      int ib = ix0 + j;
      c[ib - 1] += (unsigned)(eng_tri(u, h, (REAL)ib) * q + F(0.5));
    }
  }
  return 0;
}

/* The range of z and a deposit on the bins that follow from it: see engd_range_dep_def in bunch_engine_backend_mod.f90. */
int FN(range_dep)(int shape, int mid, const double *b, int pbs, int nb, double *r, long long *cnt) {
  const REAL *z = dv + 4 * (size_t)N;
  double lo = DBL_MAX, hi = -DBL_MAX, n = 0;
  int ilo = 0, ihi = 0;
  for (int i = 0; i < N; i++) {
    if (!(dal[i] > F(0.0))) continue;
    n += 1.0;
    if (z[i] < lo) {
      lo = z[i];
      ilo = i;
    }
    if (z[i] > hi) {
      hi = z[i];
      ihi = i;
    }
  }
  double z_mid = N > 0 ? z[(ilo + ihi) / 2] : 0;
  double w = hi - lo, zmin = (mid ? z_mid : lo) + b[0] * w + b[1], inv = b[2] == 0.0 ? b[3] : 1.0 / (b[2] * w);
  r[0] = n;
  r[1] = lo;
  r[2] = hi;
  r[3] = (REAL)zmin;
  r[4] = (REAL)inv;
  r[5] = z_mid;
  return shape == 1 ? FN(deposit)(zmin, inv, nb, cnt) : FN(dept)(zmin, inv, pbs, nb, cnt);
}

/* Energy kick from a table in z. */
int FN(kick)(double zmin, double inv, int nb, const double *tab, double mr2) {
  if (nb > NB) return 2;
  REAL *z = dv + 4 * (size_t)N, *pz = dv + 5 * (size_t)N;
  REAL zm = (REAL)zmin, iv = (REAL)inv, m2 = (REAL)mr2;
  for (int i = 0; i < nb; i++)
    dtab[i] = (REAL)tab[i];
#pragma omp parallel for schedule(static)
  for (int i = 0; i < N; i++) {
    BIN b = eng_bin(z[i], dal[i], zm, iv, nb);
    if (b.i < 0) continue;
    REAL dk = dtab[b.i] + b.f * (dtab[b.i + 1] - dtab[b.i]);
    z[i] = z[i] + z[i] * eng_dbeta_kick(pz[i], dk, m2);
    pz[i] = pz[i] + dk;
  }
  return 0;
}

/* Count, range, and first and second moments about ref: MOM of bunch_engine_kern.inc. Blocks of 256 particles are reduced
 * in REAL by pairwise halving (element t takes element t + s for s = 128, 64, ..., 1) and the blocks added in double in order. */
int FN(moments)(const double *ref, int mode, double mr2, double dct, double *out) {
  REAL rf[6], lo[256], hi[256], s1[256], s2[256], cn[256];
  REAL big = sizeof(REAL) == 4 ? (REAL)FLT_MAX : (REAL)DBL_MAX, m2 = (REAL)mr2, dc = (REAL)dct;
  size_t m = (size_t)N, nb = (m + 255) / 256;
  for (int j = 0; j < 6; j++)
    rf[j] = (REAL)ref[j];
  out[0] = 0;
  for (int j = 0; j < 6; j++) {
    out[1 + j] = DBL_MAX;
    out[7 + j] = -DBL_MAX;
    out[13 + j] = 0;
    out[19 + j] = 0;
  }
  for (size_t b = 0; b < nb; b++) {
    for (int j = 0; j < 6; j++) {
      for (int t = 0; t < 256; t++) {
        size_t i = 256 * b + t;
        if (i < m && dal[i] > F(0.0)) {
          REAL q = dv[j * m + i];
          if (j == 4) q = eng_zpos(dv[4 * m + i], dv[5 * m + i], mode, m2, dc);
          REAL d = q - rf[j];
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
      }
      for (int s = 128; s > 0; s >>= 1)
        for (int t = 0; t < s; t++) {
          lo[t] = lo[t + s] < lo[t] ? lo[t + s] : lo[t];
          hi[t] = hi[t + s] > hi[t] ? hi[t + s] : hi[t];
          s1[t] = s1[t] + s1[t + s];
          s2[t] = s2[t] + s2[t + s];
          cn[t] = cn[t] + cn[t + s];
        }
      if (j == 0) out[0] += cn[0];
      if ((double)lo[0] < out[1 + j]) out[1 + j] = lo[0];
      if ((double)hi[0] > out[7 + j]) out[7 + j] = hi[0];
      out[13 + j] += s1[0];
      out[19 + j] += s2[0];
    }
  }
  return 0;
}
/* The mean and then the range about it: see engd_mean_range_def in bunch_engine_backend_mod.f90. */
int FN(mean_range)(double mr2, double *out) {
  double ref[6] = {0}, m[25];
  FN(moments)(ref, 1, mr2, 0, m);
  out[0] = m[0];
  out[1] = m[17] / m[0];
  out[8] = m[18] / m[0];
  FN(moments)(ref, 2, mr2, out[1], m);
  for (int k = 0; k < 3; k++) {
    out[2 + k] = m[1 + 2 * k];
    out[5 + k] = m[7 + 2 * k];
  }
  return 0;
}

/* Bunch parameters in double whatever REAL is: SIG of bunch_engine_kern.inc. Lane t of a block takes the particles
 * (block * nr + r) * 256 + t for r = 0 .. nr-1, the 256 lanes are reduced by pairwise halving, and the blocks added in order,
 * so that the result does not depend on the number of threads. This is block blk. A particle that is not alive adds 0. */
static void sigma_block(const REAL *v, const REAL *al, size_t blk, int nr, const double *ref, double mr2, double *part) {
  double s[31][256] = {{0}}, lo[7][256], hi[7][256], b2 = 1.0 / (1.0 + mr2);
  size_t m = (size_t)N;
  for (int j = 0; j < 7; j++)
    for (int t = 0; t < 256; t++) {
      lo[j][t] = DBL_MAX;
      hi[j][t] = -DBL_MAX;
    }
  for (int r = 0; r < nr; r++) {
    size_t i0 = (blk * nr + r) * 256;
    int n = i0 >= m ? 0 : m - i0 < 256 ? (int)(m - i0) : 256;
    double q[7][256], d[7][256], w[256];
    for (int t = 0; t < n; t++)
      w[t] = al[i0 + t] > F(0.0) ? (double)al[i0 + t] : 0.0;
    for (int j = 0; j < 6; j++)
      for (int t = 0; t < n; t++)
        q[j][t] = w[t] > 0.0 ? (double)v[j * m + i0 + t] : 0.0;
    for (int t = 0; t < n; t++) {
      double p = 1.0 + q[5][t];
      q[6][t] = q[4][t] * sqrt((p * p + mr2) * b2) / p;
      if (ref[7] != 0.0) q[4][t] = q[4][t] + ref[7] * (p / sqrt(p * p + mr2));
    }
    for (int j = 0; j < 7; j++)
      for (int t = 0; t < n; t++) {
        d[j][t] = q[j][t] - ref[j];
        lo[j][t] = w[t] > 0.0 && q[j][t] < lo[j][t] ? q[j][t] : lo[j][t];
        hi[j][t] = w[t] > 0.0 && q[j][t] > hi[j][t] ? q[j][t] : hi[j][t];
      }
    for (int t = 0; t < n; t++) {
      s[0][t] += w[t];
      s[30][t] += w[t] > 0.0 ? 1.0 : 0.0;
    }
    int h = 6;
    for (int j = 0; j < 6; j++) {
      double wd[256];
      for (int t = 0; t < n; t++) {
        wd[t] = w[t] * d[j][t];
        s[1 + j][t] += wd[t];
      }
      for (int k = j; k < 6; k++) {
        h++;
        for (int t = 0; t < n; t++)
          s[h][t] = s[h][t] + wd[t] * d[k][t];
      }
    }
    for (int t = 0; t < n; t++) {
      double wd = w[t] * d[6][t];
      s[28][t] += wd;
      s[29][t] = s[29][t] + wd * d[6][t];
    }
  }
  for (int j = 0; j < 31; j++)
    for (int h = 128; h > 0; h >>= 1)
      for (int t = 0; t < h; t++)
        s[j][t] = s[j][t] + s[j][t + h];
  for (int j = 0; j < 30; j++)
    part[j] = s[j][0];
  part[44] = s[30][0];
  for (int j = 0; j < 7; j++) {
    part[30 + j] = DBL_MAX;
    part[37 + j] = -DBL_MAX;
    for (int t = 0; t < 256; t++) {
      if (lo[j][t] < part[30 + j]) part[30 + j] = lo[j][t];
      if (hi[j][t] > part[37 + j]) part[37 + j] = hi[j][t];
    }
  }
}

/* The bunch parameters of the N particles v, al. */
static int sigma_of(const REAL *v, const REAL *al, const double *ref, double mr2, double *out) {
  int nr = N / 102400;
  nr = 2 * (nr < 1 ? 1 : nr > 8 ? 8 : nr); /* sig_rows in bunch_engine_kern.inc */
  int nb = (int)(((size_t)N + 256 * (size_t)nr - 1) / (256 * (size_t)nr));
  double *part = (double *)malloc((size_t)(nb > 0 ? nb : 1) * 45 * sizeof(double));
  if (!part) return 1;
#pragma omp parallel for schedule(guided)
  for (int blk = 0; blk < nb; blk++)
    sigma_block(v, al, (size_t)blk, nr, ref, mr2, part + 45 * (size_t)blk);
  for (int j = 0; j < 45; j++)
    out[j] = j < 30 || j == 44 ? 0.0 : j < 37 ? DBL_MAX : -DBL_MAX;
  for (int blk = 0; blk < nb; blk++)
    for (int j = 0; j < 45; j++) {
      double q = part[45 * (size_t)blk + j];
      if (j < 30 || j == 44)
        out[j] += q;
      else if (j < 37) {
        if (q < out[j]) out[j] = q;
      } else if (q > out[j])
        out[j] = q;
    }
  free(part);
  return 0;
}

int FN(sigma)(const double *ref, double mr2, double *out) {
  return sigma_of(dv, dal, ref, mr2, out);
}

/* Charge on the 3D mesh, in units of 2^-24 of the weight 1. */
int FN(dep3)(const double *mn, const double *inv, const int *nn, double dct, double mr2, long long *cnt) {
  size_t m = (size_t)N, sx = (size_t)nn[0], sy = (size_t)nn[0] * nn[1], nc = sy * nn[2];
  REAL g_m[3], g_iv[3], dc = (REAL)dct, m2 = (REAL)mr2;
  unsigned long long *acc = (unsigned long long *)cnt;
  for (int k = 0; k < 3; k++) {
    g_m[k] = (REAL)mn[k];
    g_iv[k] = (REAL)inv[k];
  }
  for (size_t c = 0; c < nc; c++)
    acc[c] = 0;
  for (size_t i = 0; i < m; i++) {
    if (!(dal[i] > F(0.0))) continue;
    NODE a = eng_node((dv[i] - g_m[0]) * g_iv[0], nn[0]), b = eng_node((dv[2 * m + i] - g_m[1]) * g_iv[1], nn[1]);
    NODE c = eng_node((eng_zpos(dv[4 * m + i], dv[5 * m + i], 2, m2, dc) - g_m[2]) * g_iv[2], nn[2]);
    REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3, T = dal[i] * F(16777216.0),
         H = F(0.5);
    size_t c0 = a.i + sx * b.i + sy * c.i;
    acc[c0] += (unsigned)(g1 * g2 * g3 * T + H);
    acc[c0 + 1] += (unsigned)(f1 * g2 * g3 * T + H);
    acc[c0 + sx] += (unsigned)(g1 * f2 * g3 * T + H);
    acc[c0 + sx + 1] += (unsigned)(f1 * f2 * g3 * T + H);
    acc[c0 + sy] += (unsigned)(g1 * g2 * f3 * T + H);
    acc[c0 + sy + 1] += (unsigned)(f1 * g2 * f3 * T + H);
    acc[c0 + sy + sx] += (unsigned)(g1 * f2 * f3 * T + H);
    acc[c0 + sy + sx + 1] += (unsigned)(f1 * f2 * f3 * T + H);
  }
  return 0;
}

/* Kick from the field fld(node, component) that the host solved on that mesh. */
int FN(kick3)(const double *mn, const double *inv, const int *nn, double dct, double mr2, const double *fld, double g2i) {
  size_t m = (size_t)N, sx = (size_t)nn[0], sy = (size_t)nn[0] * nn[1], nc = sy * nn[2];
  REAL g_m[3], g_iv[3], dc = (REAL)dct, m2 = (REAL)mr2, gi = (REAL)g2i;
  for (int k = 0; k < 3; k++) {
    g_m[k] = (REAL)mn[k];
    g_iv[k] = (REAL)inv[k];
  }
  if (3 * nc > n_fld) {
    free(dfld);
    dfld = (REAL *)malloc(3 * nc * sizeof(REAL));
    if (!dfld) return 1;
    n_fld = 3 * nc;
  }
  for (size_t i = 0; i < 3 * nc; i++)
    dfld[i] = (REAL)fld[i];
#pragma omp parallel for schedule(static)
  for (int ii = 0; ii < N; ii++) {
    size_t i = (size_t)ii;
    if (!(dal[i] > F(0.0))) continue;
    NODE a = eng_node((dv[i] - g_m[0]) * g_iv[0], nn[0]), b = eng_node((dv[2 * m + i] - g_m[1]) * g_iv[1], nn[1]);
    NODE c = eng_node((eng_zpos(dv[4 * m + i], dv[5 * m + i], 2, m2, dc) - g_m[2]) * g_iv[2], nn[2]);
    REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3;
    size_t c0 = a.i + sx * b.i + sy * c.i;
    REAL w1 = g1 * g2 * g3, w2 = f1 * g2 * g3, w3 = g1 * f2 * g3, w4 = f1 * f2 * g3, w5 = g1 * g2 * f3, w6 = f1 * g2 * f3,
         w7 = g1 * f2 * f3, w8 = f1 * f2 * f3, e[3];
    for (int k = 0; k < 3; k++) {
      const REAL *q = dfld + k * nc + c0;
      e[k] = q[0] * w1 + q[1] * w2 + q[sx] * w3 + q[sx + 1] * w4 + q[sy] * w5 + q[sy + 1] * w6 + q[sy + sx] * w7 +
             q[sy + sx + 1] * w8;
    }
    P6 o = {dv[i], dv[m + i], dv[2 * m + i], dv[3 * m + i], dv[4 * m + i], dv[5 * m + i], dal[i]};
    o = eng_kick3(o, e[0], e[1], e[2], gi, m2);
    dv[m + i] = o.px;
    dv[3 * m + i] = o.py;
    dv[4 * m + i] = o.z;
    dv[5 * m + i] = o.pz;
  }
  return 0;
}
