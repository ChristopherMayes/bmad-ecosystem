// Collective-effect kernels: Bmad's CSR binning shape, and the 3D mesh deposit and gather.
__device__ __forceinline__ void dept_one(int n, const REAL *z, const REAL *al, REAL zmin, REAL inv, int pbs, int nb, int np,
                                         unsigned *acc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  REAL h = (REAL)pbs, u = (z[i] - zmin) * inv, t = u - h / F(2.0) + F(0.5);
  if (!(al[i] > F(0.0) && t >= F(1.0) && t < (REAL)(nb - pbs))) return;
  REAL q = al[i] * F(16777216.0);
  int ix0 = (int)t;
  unsigned *a = acc + 2 * (size_t)nb * (blockIdx.x % np);
  for (int j = 0; j <= pbs + 1; j++) {
    int ib = ix0 + j;
    add64(a, ib - 1, (unsigned)(eng_tri(u, h, (REAL)ib) * q + F(0.5)));
  }
}
__global__ void k_dept(int n, const REAL *z, const REAL *al, REAL zmin, REAL inv, int pbs, int nb, int np, unsigned *acc) {
  dept_one(n, z, al, zmin, inv, pbs, nb, np, acc);
}

// range_dep: the range of z, the bins that follow from it, and the deposit on them, without the host in between.
// A range is the lowest and the highest z of the live particles and the first particle that has each. Without one, the index is
// INT_MAX and the z infinite, so that any particle takes its place. The order in which ranges are put together does not matter.
struct RANGE_ARG {
  double b[4];
  int mid;
};
__device__ __forceinline__ RNG rng_none(void) {
  RNG c = {(REAL)INFINITY, -(REAL)INFINITY, INT_MAX, INT_MAX, 0};
  return c;
}
__device__ __forceinline__ RNG rng_add(RNG a, RNG b) {
  RNG c = a;
  if (b.lo < a.lo || (b.lo == a.lo && b.ilo < a.ilo)) {
    c.lo = b.lo;
    c.ilo = b.ilo;
  }
  if (b.hi > a.hi || (b.hi == a.hi && b.ihi < a.ihi)) {
    c.hi = b.hi;
    c.ihi = b.ihi;
  }
  c.n = a.n + b.n;
  return c;
}
// One block of 256 threads per 256 particles. The tests on z are those of the reference in cdev/, which starts from DBL_MAX.
__global__ void k_range(int n, const REAL *z, const REAL *al, RNG *part) {
  __shared__ RNG r[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  RNG c = rng_none();
  if (i < n && al[i] > F(0.0)) {
    c.n = 1;
    if ((double)z[i] < DBL_MAX) {
      c.lo = z[i];
      c.ilo = i;
    }
    if ((double)z[i] > -DBL_MAX) {
      c.hi = z[i];
      c.ihi = i;
    }
  }
  r[t] = c;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) r[t] = rng_add(r[t], r[t + s]);
    __syncthreads();
  }
  if (t == 0) part[blockIdx.x] = r[0];
}
// One block of 256 threads puts the blocks together. Its first thread then makes the bins, in double as the host does.
__global__ void k_grid(int n, const REAL *z, const RNG *part, RANGE_ARG g, RANGE_OUT *o) {
  __shared__ RNG r[256];
  int t = threadIdx.x;
  size_t nblk = ((size_t)n + 255) / 256;
  RNG c = rng_none();
  for (size_t i = t; i < nblk; i += 256)
    c = rng_add(c, part[i]);
  r[t] = c;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) r[t] = rng_add(r[t], r[t + s]);
    __syncthreads();
  }
  if (t != 0) return;
  c = r[0];
  double lo = DBL_MAX, hi = -DBL_MAX;
  int ilo = 0, ihi = 0;
  if (c.ilo != INT_MAX) {
    lo = c.lo;
    ilo = c.ilo;
  }
  if (c.ihi != INT_MAX) {
    hi = c.hi;
    ihi = c.ihi;
  }
  double z_mid = n > 0 ? z[(ilo + ihi) / 2] : 0;
  double w = hi - lo, zmin = (g.mid ? z_mid : lo) + g.b[0] * w + g.b[1], inv = g.b[2] == 0.0 ? g.b[3] : 1.0 / (g.b[2] * w);
  o->r[0] = c.n;
  o->r[1] = lo;
  o->r[2] = hi;
  o->r[3] = o->zmin = (REAL)zmin;
  o->r[4] = o->inv = (REAL)inv;
  o->r[5] = z_mid;
}
__global__ void k_dep_r(int n, const REAL *z, const REAL *al, const RANGE_OUT *o, int nb, int np, unsigned *acc) {
  dep_one(n, z, al, o->zmin, o->inv, nb, np, acc);
}
__global__ void k_dept_r(int n, const REAL *z, const REAL *al, const RANGE_OUT *o, int pbs, int nb, int np, unsigned *acc) {
  dept_one(n, z, al, o->zmin, o->inv, pbs, nb, np, acc);
}

// mean_range: the mean of eng_zpos in mode 1 and the range of x, y and eng_zpos in mode 2 about it, without the host in between.
// k_mean: of what k_mom makes in mode 1 about 0, the sum of eng_zpos, the number of particles and the sum of pz of each block.
__global__ void k_mean(int n, const REAL *v, const REAL *al, REAL mr2, REAL *part) {
  __shared__ REAL s1[256], cn[256], sp[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  size_t m = n;
  if (i < n && al[i] > F(0.0)) {
    s1[t] = eng_zpos(v[4 * m + i], v[5 * m + i], 1, mr2, F(0.0));
    cn[t] = F(1.0);
    sp[t] = v[5 * m + i];
  } else {
    s1[t] = F(0.0);
    cn[t] = F(0.0);
    sp[t] = F(0.0);
  }
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) {
      s1[t] = s1[t] + s1[t + s];
      cn[t] = cn[t] + cn[t + s];
      sp[t] = sp[t] + sp[t + s];
    }
    __syncthreads();
  }
  if (t == 0) {
    part[3 * (size_t)blockIdx.x] = s1[0];
    part[3 * (size_t)blockIdx.x + 1] = cn[0];
    part[3 * (size_t)blockIdx.x + 2] = sp[0];
  }
}
// The means depend on the order of the sum, so one thread adds the blocks in double and in order, as the host does. A lone thread
// is slow at reading the memory of the device: the 256 threads of the block bring the numbers in, 2048 blocks at a time.
__global__ void k_mean2(int n, const REAL *part, double *o) {
  __shared__ double sh[2048], sp[2048], cs[256];
  int t = threadIdx.x;
  size_t nblk = ((size_t)n + 255) / 256;
  double sum = 0, sum_pz = 0, cnt = 0;
  for (size_t b0 = 0; b0 < nblk; b0 += 2048) {
    size_t m = nblk - b0 < 2048 ? nblk - b0 : 2048;
    for (size_t j = t; j < m; j += 256) {
      sh[j] = part[3 * (b0 + j)];
      cnt += part[3 * (b0 + j) + 1];
      sp[j] = part[3 * (b0 + j) + 2];
    }
    __syncthreads();
    if (t == 0)
      for (size_t j = 0; j < m; j++) {
        sum += sh[j];
        sum_pz += sp[j];
      }
    __syncthreads();
  }
  cs[t] = cnt;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s) cs[t] = cs[t] + cs[t + s];
    __syncthreads();
  }
  if (t != 0) return;
  o[0] = cs[0];
  o[1] = sum / cs[0];
  o[8] = sum_pz / cs[0];
}
// Of what k_mom makes in mode 2 with the mean that k_mean2 left in o, the range of x, y and eng_zpos of each block.
__global__ void k_range3(int n, const REAL *v, const REAL *al, REAL mr2, const double *o, REAL *part) {
  __shared__ REAL lo[256], hi[256];
  int t = threadIdx.x, i = blockIdx.x * 256 + t;
  size_t m = n;
  bool alive = false;
  if (i < n) alive = al[i] > F(0.0);
  REAL big = sizeof(REAL) == 4 ? (REAL)FLT_MAX : (REAL)DBL_MAX, dct = (REAL)o[1];
  REAL *p = part + 6 * (size_t)blockIdx.x;
  for (int k = 0; k < 3; k++) {
    if (alive) {
      REAL q = v[2 * k * m + i];
      if (k == 2) q = eng_zpos(v[4 * m + i], v[5 * m + i], 2, mr2, dct);
      lo[t] = q;
      hi[t] = q;
    } else {
      lo[t] = big;
      hi[t] = -big;
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (t < s) {
        lo[t] = lo[t + s] < lo[t] ? lo[t + s] : lo[t];
        hi[t] = hi[t + s] > hi[t] ? hi[t + s] : hi[t];
      }
      __syncthreads();
    }
    if (t == 0) {
      p[k] = lo[0];
      p[3 + k] = hi[0];
    }
    __syncthreads();
  }
}
// One block of 256 threads puts the blocks together, from DBL_MAX as the host does. The order does not matter here.
__global__ void k_range3b(int n, const REAL *part, double *o) {
  __shared__ double lo[3][256], hi[3][256];
  int t = threadIdx.x;
  size_t nblk = ((size_t)n + 255) / 256;
  for (int k = 0; k < 3; k++) {
    double l = DBL_MAX, h = -DBL_MAX;
    for (size_t b = t; b < nblk; b += 256) {
      if ((double)part[6 * b + k] < l) l = part[6 * b + k];
      if ((double)part[6 * b + 3 + k] > h) h = part[6 * b + 3 + k];
    }
    lo[k][t] = l;
    hi[k][t] = h;
  }
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (t < s)
      for (int k = 0; k < 3; k++) {
        lo[k][t] = lo[k][t + s] < lo[k][t] ? lo[k][t + s] : lo[k][t];
        hi[k][t] = hi[k][t + s] > hi[k][t] ? hi[k][t + s] : hi[k][t];
      }
    __syncthreads();
  }
  if (t != 0) return;
  for (int k = 0; k < 3; k++) {
    o[2 + k] = lo[k][0];
    o[5 + k] = hi[k][0];
  }
}
struct M3D {
  REAL m[3], iv[3];
  int n[3];
};
__global__ void k_dep3(int n, const REAL *v, const REAL *al, M3D g, REAL dct, REAL mr2, unsigned *acc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!(al[i] > F(0.0))) return;
  size_t m = n;
  NODE a = eng_node((v[i] - g.m[0]) * g.iv[0], g.n[0]), b = eng_node((v[2 * m + i] - g.m[1]) * g.iv[1], g.n[1]);
  NODE c = eng_node((eng_zpos(v[4 * m + i], v[5 * m + i], 2, mr2, dct) - g.m[2]) * g.iv[2], g.n[2]);
  REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3, T = al[i] * F(16777216.0), H = F(0.5);
  size_t sx = g.n[0], sy = (size_t)g.n[0] * g.n[1], c0 = a.i + sx * b.i + sy * c.i;
  add64(acc, c0, (unsigned)(g1 * g2 * g3 * T + H));
  add64(acc, c0 + 1, (unsigned)(f1 * g2 * g3 * T + H));
  add64(acc, c0 + sx, (unsigned)(g1 * f2 * g3 * T + H));
  add64(acc, c0 + sx + 1, (unsigned)(f1 * f2 * g3 * T + H));
  add64(acc, c0 + sy, (unsigned)(g1 * g2 * f3 * T + H));
  add64(acc, c0 + sy + 1, (unsigned)(f1 * g2 * f3 * T + H));
  add64(acc, c0 + sy + sx, (unsigned)(g1 * f2 * f3 * T + H));
  add64(acc, c0 + sy + sx + 1, (unsigned)(f1 * f2 * f3 * T + H));
}
__global__ void k_kick3(int n, REAL *v, const REAL *al, M3D g, REAL dct, REAL mr2, const REAL *fl, REAL g2i) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!(al[i] > F(0.0))) return;
  size_t m = n;
  NODE a = eng_node((v[i] - g.m[0]) * g.iv[0], g.n[0]), b = eng_node((v[2 * m + i] - g.m[1]) * g.iv[1], g.n[1]);
  NODE c = eng_node((eng_zpos(v[4 * m + i], v[5 * m + i], 2, mr2, dct) - g.m[2]) * g.iv[2], g.n[2]);
  REAL f1 = a.f, f2 = b.f, f3 = c.f, g1 = F(1.0) - f1, g2 = F(1.0) - f2, g3 = F(1.0) - f3;
  size_t sx = g.n[0], sy = (size_t)g.n[0] * g.n[1], c0 = a.i + sx * b.i + sy * c.i, nc = sy * g.n[2];
  REAL w1 = g1 * g2 * g3, w2 = f1 * g2 * g3, w3 = g1 * f2 * g3, w4 = f1 * f2 * g3, w5 = g1 * g2 * f3, w6 = f1 * g2 * f3,
       w7 = g1 * f2 * f3, w8 = f1 * f2 * f3, e[3];
  for (int k = 0; k < 3; k++) {
    const REAL *q = fl + k * nc + c0;
    e[k] =
        q[0] * w1 + q[1] * w2 + q[sx] * w3 + q[sx + 1] * w4 + q[sy] * w5 + q[sy + 1] * w6 + q[sy + sx] * w7 + q[sy + sx + 1] * w8;
  }
  P6 o = {v[i], v[m + i], v[2 * m + i], v[3 * m + i], v[4 * m + i], v[5 * m + i], al[i]};
  o = eng_kick3(o, e[0], e[1], e[2], g2i, mr2);
  v[m + i] = o.px;
  v[3 * m + i] = o.py;
  v[4 * m + i] = o.z;
  v[5 * m + i] = o.pz;
}
// The 3D solve on the device (osc_freespace_solver2): charge onto the doubled mesh, FFT, times the transformed Green function of
// each field component, inverse FFT, and the block of the mesh taken out.
__global__ void k_rho(size_t nc, int nx, int ny, const unsigned long long *sum, REAL q, REAL *rho) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nc) return;
  size_t i = c % nx, j = (c / nx) % ny, k = c / ((size_t)nx * ny), d = i + 2 * (size_t)nx * (j + 2 * (size_t)ny * k);
  rho[d] = (REAL)sum[c] * q;
}
// g holds one octant (kx, kz, ky) of a real function; the transform is -i times that, odd in the direction ic and even in the others
// (GREEN in bunch_engine_sc.inc). Only kx = 0..nx is there, as the charge is real.
__global__ void k_cmul(size_t n2, int nx, int ny, int nz, int ic, const CPX *a, const REAL *g, CPX *w) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n2) return;
  size_t mx = nx + 1, i = c % mx;
  int j = (int)((c / mx) % (2 * ny)), k = (int)(c / (mx * 2 * ny));
  int jj = j > ny ? 2 * ny - j : j, kk = k > nz ? 2 * nz - k : k;
  REAL q = g[i + mx * (kk + (size_t)(nz + 1) * jj)];
  if ((ic == 1 && j > ny) || (ic == 2 && k > nz)) q = -q;
  REAL re = q * a[c].im, im = -(q * a[c].re);
  w[c].re = re;
  w[c].im = im;
}
__global__ void k_ext(size_t nc, int nx, int ny, const REAL *w, REAL scale, REAL *fld) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nc) return;
  size_t i = c % nx, j = (c / nx) % ny, k = c / ((size_t)nx * ny);
  fld[c] = scale * w[i + 2 * (size_t)nx * (j + 2 * (size_t)ny * k)];
}
// GREEN of bunch_engine_sc.inc on the device: the antiderivatives at the cell corners (FP64 whatever REAL is: the differences cancel most of
// their digits), the Green functions on one octant, that octant folded out over the doubled mesh, and after the FFT one octant again.
struct GRN {
  double h[3], fac[3];
  int n[3];
};
__global__ void k_gf(size_t ng, GRN g, double *f) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ng) return;
  size_t mx = g.n[0] + 1, my = g.n[1] + 1;
  int i = c % mx, j = (c / mx) % my, k = c / (mx * my);
  double x = (i - 0.5) * g.h[0], y = (j - 0.5) * g.h[1], z = (k - 0.5) * g.h[2], r = sqrt(x * x + y * y + z * z);
  double lx = log(i == 0 ? (y * y + z * z) / (r - x) : r + x), ly = log(j == 0 ? (x * x + z * z) / (r - y) : r + y),
         lz = log(k == 0 ? (x * x + y * y) / (r - z) : r + z);
  double ax = atan(y * z / (r * x)), ay = atan(x * z / (r * y)),
         az = (x * y * z < 0 ? -1.5707963267948966 : 1.5707963267948966) - ax - ay;
  f[c] = x * ax - z * ly - y * lz;
  f[ng + c] = y * ay - x * lz - z * lx;
  f[2 * ng + c] = z * az - y * lx - x * ly;
}
__global__ void k_gs(size_t ng, GRN g, const double *f0, REAL *gs) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ng) return;
  size_t mx = g.n[0] + 1, my = g.n[1] + 1, sy = mx, sz = mx * my;
  int i = c % mx, j = (c / mx) % my, k = c / sz;
  for (int ic = 0; ic < 3; ic++) {
    const double *f = f0 + ic * ng + c;
    double v = 0;
    if (i < g.n[0] && j < g.n[1] && k < g.n[2])
      v = (((f[sz + sy + 1] - f[sz + sy]) - (f[sz + 1] - f[sz])) - ((f[sy + 1] - f[sy]) - (f[1] - f[0]))) * g.fac[ic];
    gs[ic * ng + c] = (REAL)v;
  }
}
__global__ void k_gfold(size_t n2, int nx, int ny, int nz, int ic, const REAL *gs, REAL *a) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n2) return;
  int i = c % (2 * nx), j = (c / (2 * nx)) % (2 * ny), k = c / ((size_t)4 * nx * ny),
      o = ic == 0   ? i
          : ic == 1 ? j
                    : k,
      no = ic == 0   ? nx
           : ic == 1 ? ny
                     : nz;
  int ii = i > nx ? 2 * nx - i : i, jj = j > ny ? 2 * ny - j : j, kk = k > nz ? 2 * nz - k : k;
  REAL v = gs[ii + (size_t)(nx + 1) * (jj + (size_t)(ny + 1) * kk)];
  a[c] = o == 0 ? F(0.0) : o > no ? -v : v;
}
__global__ void k_goct(size_t ng, int nx, int ny, int nz, const CPX *w, REAL *g) {
  size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= ng) return;
  size_t mx = nx + 1, i = c % mx, k = (c / mx) % (nz + 1), j = c / (mx * (nz + 1));
  g[c] = -w[i + mx * (j + 2 * (size_t)ny * k)].im;
}
