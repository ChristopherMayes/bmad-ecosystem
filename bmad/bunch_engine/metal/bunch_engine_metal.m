/* The Metal backend: the functions of eng_device_struct in bunch_engine_backend_mod.f90 for the GPU of a Mac, in single
 * precision (Metal has no other). The kernels are in bunch_engine_metal.metal, the physics in bunch_engine_dev_kern.h.
 *
 * The GPU tracks, takes the moments, deposits the charge, solves for the 3D space charge field and applies the kicks. The host
 * makes the Green functions for that in double precision, and the GPU transforms them. The bunch parameters (sigma) need double
 * precision and are taken by the CPU with the function of cdev/bunch_engine_cdev.h, which is compiled into this library as
 * enghost32_sigma: the GPU and the CPU share their memory, so it works on the buffers of the GPU as they are.
 *
 * Tracking and kicks are handed to the GPU without waiting for them. Every function that touches a buffer calls wait_gpu first.
 * If the GPU fails, that function and all after it return 1 until the device is closed.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdio.h>
#define REAL float
#define KSQRT(x) sqrtf(x)
#define ENGP enghost32
#include "../cdev/bunch_engine_cdev.h"
#include "bunch_engine_metal_source.h"
#define API __attribute__((visibility("default")))

typedef struct { /* the same in bunch_engine_metal.metal */
  int n, first, k0, k1, seed;
} TRACK_ARG;
typedef struct {
  float zmin, inv;
  int nb, np, pbs;
} DEP_ARG;
typedef struct {
  float m[3], iv[3], dct, mr2;
  int n[3], n_part;
} MESH_ARG;
typedef struct {
  float zmin, inv, mr2;
  int nb;
} KICK_ARG;
typedef struct {
  float mr2;
  int n;
} MEAN_ARG;
typedef struct {
  float f[2], g[2], a[2], inv0;
  int n, nb, np, pbs, mid;
} RANGE_ARG;
typedef struct {
  DEP_ARG d;
  float lo, hi, z_mid;
  unsigned n_live;
} RANGE_OUT;
typedef struct {
  int n, nf, fac[12], off[12], rot[12];
} PLAN;
typedef struct {
  int nx, ny, nz;
  float q, scale;
} SOLVE_ARG;

/* Copies of the bins in z. On an M3 Max one copy makes the CSR deposit of a million particles 3.6 times slower than 16; 64 are no
 * faster. */
#ifndef N_COPY
#define N_COPY 16
#endif

/* The most bytes of one copy on the GPU, a multiple of 4. A copy of more than 4 GiB ends without an error but leaves out what is
 * beyond (macOS 27). Small, so that the tests need several. */
#ifndef COPY_MOST
#define COPY_MOST ((size_t)1 << 18)
#endif

/* These stay from one init to the next: making them takes longer than tracking a small bunch. */
static id<MTLDevice> dev = nil;
static id<MTLCommandQueue> queue = nil;
static id<MTLComputePipelineState> p_track = nil, p_dep = nil, p_dept = nil, p_dep3 = nil, p_sum = nil;
static id<MTLComputePipelineState> p_kick = nil, p_kick3 = nil, p_range = nil, p_grid = nil;
static id<MTLComputePipelineState> p_mean = nil, p_mean2 = nil, p_range3 = nil;
static id<MTLComputePipelineState> p_solve[7] = {nil}; /* lines in x, y, z, and back in z, y, x, and of the Green functions */

/* dv, dal, ds and daux of bunch_engine_cdev.h are the contents of these. */
static id<MTLBuffer> bv = nil, bal = nil, bs = nil, baux = nil;
/* Charge as pairs of 32-bit words and its sums, for the bins in z and for the 3D mesh. */
static id<MTLBuffer> bacc = nil, bsum = nil, bacc3 = nil, bsum3 = nil;
/* The table of a kick in z and the field on the 3D mesh. */
static id<MTLBuffer> btab = nil, bfld = nil;
/* The range of z of the blocks, and of all with the bins made from it. */
static id<MTLBuffer> brng = nil, bgrid = nil;
/* For the 3D mesh: the sums of the blocks, the mean, and the ranges of the blocks. */
static id<MTLBuffer> bsum1 = nil, bmean = nil, brng3 = nil;
/* The 3D space charge solve for the mesh S3: the Green functions of the separation and transformed, the arrays w, h and v of the
 * kernels, and for x, y and z the transforms and their twiddles. */
static id<MTLBuffer> bgr = nil, bgrn = nil, bw = nil, bh = nil, bvk = nil, btw[3] = {nil};
static PLAN plan[3];
static int S3[3] = {0};
static id<MTLCommandBuffer> solving = nil; /* the last that uses bgr or bgrn */

static id<MTLCommandBuffer> cur = nil;                    /* being written, between begin and send */
static NSMutableArray<id<MTLCommandBuffer>> *sent = nil;  /* not yet waited for */
static int failed = 0;

/* Wait for what was sent to the GPU. Not 0 if something has failed since the device was opened: a failure that shows while
 * engd32_sync waits, which cannot report it, is reported by the next function. */
static int wait_gpu(void) {
  @autoreleasepool {
    for (id<MTLCommandBuffer> cb in sent) {
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusCompleted) continue;
      if (!failed) fprintf(stderr, "Metal error: %s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
      failed = 1;
    }
    [sent removeAllObjects];
  }
  return failed;
}

/* Bunch parameters without waiting (engd32_sigma_later): the GPU copies the particles and goes on, and a thread sums up the copies
 * in the order of the calls. It is one thread, with its own OpenMP team, because the sums of a copy need the result of an earlier one. */
#define N_JOB 64
typedef struct {
  const double *prev;
  double *out, ref[8], mr2;
  void (*central)(const double *, double *);
} JOB;
static JOB job[N_JOB];
static id<MTLBuffer> job_buf[N_JOB] = {nil}; /* 6 N coordinates and N weights */
static id<MTLCommandBuffer> job_cb[N_JOB] = {nil};
static long job_in = 0, job_done = 0; /* jobs given and finished. Job i has the place i % n_job */
static int n_job = 0, job_failed = 0, job_thread = 0;
static pthread_mutex_t job_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t job_new = PTHREAD_COND_INITIALIZER, job_end = PTHREAD_COND_INITIALIZER;

static void *sum_jobs(void *unused) {
  (void)unused;
  for (;;) {
    pthread_mutex_lock(&job_lock);
    while (job_done == job_in)
      pthread_cond_wait(&job_new, &job_lock);
    int i = (int)(job_done % n_job), bad = job_failed;
    pthread_mutex_unlock(&job_lock);
    @autoreleasepool {
      JOB *b = job + i;
      [job_cb[i] waitUntilCompleted];
      if (job_cb[i].status != MTLCommandBufferStatusCompleted) bad = 1;
      job_cb[i] = nil;
      if (b->prev) {
        memcpy(b->ref, b->prev + 1, 6 * sizeof(double));
        b->ref[6] = b->prev[28];
      }
      const REAL *v = (const REAL *)job_buf[i].contents;
      if (!bad) bad = sigma_of(v, v + 6 * (size_t)N, b->ref, b->mr2, b->out);
      if (!bad) b->central(b->ref, b->out);
    }
    pthread_mutex_lock(&job_lock);
    if (bad) job_failed = 1;
    job_done++;
    pthread_cond_broadcast(&job_end);
    pthread_mutex_unlock(&job_lock);
  }
  return NULL;
}

/* Wait until not more than n jobs are left. Not 0 if one has failed. */
static int wait_jobs(long n) {
  pthread_mutex_lock(&job_lock);
  while (job_in - job_done > n)
    pthread_cond_wait(&job_end, &job_lock);
  int bad = job_failed;
  pthread_mutex_unlock(&job_lock);
  return bad;
}

/* A new command buffer that starts with the pipeline p. */
static id<MTLComputeCommandEncoder> begin(id<MTLComputePipelineState> p) {
  cur = [queue commandBuffer];
  id<MTLComputeCommandEncoder> en = [cur computeCommandEncoder];
  if (en)
    [en setComputePipelineState:p];
  else
    failed = 1;
  return en;
}

static void send(id<MTLComputeCommandEncoder> en) {
  [en endEncoding];
  [cur commit];
  [sent addObject:cur];
  cur = nil;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name, NSError **e) {
  id<MTLFunction> f = [lib newFunctionWithName:name];
  return f ? [dev newComputePipelineStateWithFunction:f error:e] : nil;
}

/* The device and the kernels. */
static int start_gpu(char *reason, int reason_len) {
  NSError *e = nil;
  if (p_track) return 0;
  dev = MTLCreateSystemDefaultDevice();
  if (!dev) {
    snprintf(reason, reason_len, "no Metal device");
    return 1;
  }
  MTLCompileOptions *opt = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15.0, *)) {
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else
#endif
  {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opt.fastMathEnabled = NO; /* both of the above */
#pragma clang diagnostic pop
  }
  id<MTLLibrary> lib = [dev newLibraryWithSource:@((const char *)shader_source) options:opt error:&e];
  p_dep = pipeline(lib, @"k_dep", &e);
  p_dept = pipeline(lib, @"k_dept", &e);
  p_dep3 = pipeline(lib, @"k_dep3", &e);
  p_sum = pipeline(lib, @"k_sum", &e);
  p_mean = pipeline(lib, @"k_mean", &e);
  p_mean2 = pipeline(lib, @"k_mean2", &e);
  p_range3 = pipeline(lib, @"k_range3", &e);
  p_kick = pipeline(lib, @"k_kick", &e);
  p_kick3 = pipeline(lib, @"k_kick3", &e);
  p_range = pipeline(lib, @"k_range", &e);
  p_grid = pipeline(lib, @"k_grid", &e);
  NSString *const solve[7] = {@"k_fft_x", @"k_fft_y", @"k_fft_z", @"k_ifft_z", @"k_ifft_y", @"k_ifft_x", @"k_green"};
  int n_solve = 0;
  while (n_solve < 7 && (p_solve[n_solve] = pipeline(lib, solve[n_solve], &e)))
    n_solve++;
  queue = [dev newCommandQueue];
  sent = [NSMutableArray new];
  if (queue && p_dep && p_dept && p_dep3 && p_sum && p_mean && p_mean2 && p_range3 && p_kick && p_kick3 &&
      p_range && p_grid && n_solve == 7)
    p_track = pipeline(lib, @"k_track", &e);
  if (p_track) return 0;
  snprintf(reason, reason_len, "Metal kernels: %s", e ? e.localizedDescription.UTF8String : "no command queue");
  return 1;
}

static id<MTLBuffer> new_buffer(size_t n_byte) {
  return [dev newBufferWithLength:n_byte > 0 ? n_byte : 4 options:MTLResourceStorageModeShared];
}

/* Copy all n_byte bytes of a to b, from byte at on. */
static void copy_all(id<MTLBlitCommandEncoder> en, id<MTLBuffer> a, id<MTLBuffer> b, size_t at, size_t n_byte) {
  for (size_t k = 0; k < n_byte; k += COPY_MOST)
    [en copyFromBuffer:a sourceOffset:k toBuffer:b destinationOffset:at + k size:n_byte - k < COPY_MOST ? n_byte - k : COPY_MOST];
}

API int engd_version(void) { /* must equal eng_interface_version in bunch_engine_backend_mod.f90 */
  return 4;
}

API void engd32_sync(void) {
  wait_gpu();
}

API void engd32_close(void) {
  wait_jobs(0);
  wait_gpu();
  failed = job_failed = 0;
  for (int i = 0; i < N_JOB; i++)
    job_buf[i] = nil;
  dv = dal = daux = NULL; /* not from malloc: free_all must not see them */
  ds = NULL;
  free_all();
  bv = bal = bs = baux = nil;
  bacc = bsum = bacc3 = bsum3 = nil;
  bsum1 = bmean = brng3 = nil;
  btab = bfld = brng = bgrid = nil;
  bgr = bgrn = bw = bh = bvk = btw[0] = btw[1] = btw[2] = nil;
  solving = nil;
  S3[0] = 0;
}

API int engd32_init(int n, int nbin, char *reason, int reason_len) {
  @autoreleasepool {
    if (start_gpu(reason, reason_len)) return 1;
    engd32_close();
    N = n;
    NB = nbin;
    bv = new_buffer(6 * (size_t)n * sizeof(REAL));
    bal = new_buffer((size_t)n * sizeof(REAL));
    btab = new_buffer((size_t)nbin * sizeof(REAL));
    bacc = new_buffer(2 * (size_t)nbin * N_COPY * sizeof(unsigned)); /* new buffers are 0 */
    bsum = new_buffer((size_t)nbin * sizeof(long long));
    bsum1 = new_buffer(4 * (((size_t)n + 255) / 256) * sizeof(REAL));
    bmean = new_buffer(sizeof(REAL));
    brng3 = new_buffer(6 * (((size_t)n + 1023) / 1024) * sizeof(REAL));
    brng = new_buffer(5 * (((size_t)n + 1023) / 1024) * sizeof(unsigned));
    bgrid = new_buffer(sizeof(RANGE_OUT));
    if (!bv || !bal || !btab || !bacc || !bsum || !bsum1 || !bmean || !brng3 || !brng || !bgrid) {
      snprintf(reason, reason_len, "no memory for the particles");
      return 1;
    }
    dv = (REAL *)bv.contents;
    dal = (REAL *)bal.contents;
  }
  return 0;
}

API int engd32_set_line(int ns, const host_slice *s, int naux, const double *aux, int seed) {
  @autoreleasepool {
    if (wait_gpu()) return 1;
    ds = NULL;
    daux = NULL;
    if (enghost32_set_line(ns, s, naux, aux, seed)) return 1;
    bs = new_buffer((size_t)ns * sizeof(SL));
    baux = new_buffer((size_t)naux * sizeof(REAL));
    if (bs) memcpy(bs.contents, ds, (size_t)ns * sizeof(SL));
    if (baux) memcpy(baux.contents, daux, (size_t)naux * sizeof(REAL));
    free(ds);
    free(daux);
    ds = bs ? (SL *)bs.contents : NULL;
    daux = baux ? (REAL *)baux.contents : NULL;
  }
  return ds && daux ? 0 : 1;
}

API int engd32_upload(const REAL *v, const REAL *alive) {
  return wait_gpu() ? 1 : enghost32_upload(v, alive);
}

API int engd32_download(REAL *v, REAL *alive) {
  return wait_gpu() ? 1 : enghost32_download(v, alive);
}

/* Slices k0+1 to k1 for the particles first to first + n - 1, as one command buffer. */
static int send_track(int first, int n, int k0, int k1) {
  TRACK_ARG a = {N, first, k0, k1, SEED};
  id<MTLComputeCommandEncoder> en = begin(p_track);
  if (!en) return 1;
  [en setBuffer:bv offset:0 atIndex:0];
  [en setBuffer:bal offset:0 atIndex:1];
  [en setBuffer:bs offset:0 atIndex:2];
  [en setBuffer:baux offset:0 atIndex:3];
  [en setBytes:&a length:sizeof a atIndex:4];
  [en dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(p_track.maxTotalThreadsPerThreadgroup, 1, 1)];
  send(en);
  return 0;
}

/* The GPU also draws the screen and the system may stop a command buffer that runs for long, so the work is cut into pieces of
 * a quarter of a second at most, by an estimate on the high side. The time per particle and slice is that of an M3 Max, where
 * the slowest Runge-Kutta slices (generalized gradients) take 2 us. A piece has 65536 particles or more, which fill the GPU:
 * fewer take as long. The particles do not depend on each other, so the results do not depend on the pieces. */
API int engd32_track(int k0, int k1) {
  const double limit = 0.25e9, t_rk = 2500, t_other = 0.5; /* ns */
  const int kind_rk = 60, n_min = 65536;
  int ierr = failed;
  if (N < 1) return ierr;
  @autoreleasepool {
    for (int ka = k0, kb; ka < k1 && !ierr; ka = kb) {
      double t = 0;
      for (kb = ka; kb < k1; kb++) {
        double dt = (ds[kb].kind == kind_rk ? t_rk : t_other) * (ds[kb].n_step > 1 ? ds[kb].n_step : 1);
        if (kb > ka && (t + dt) * n_min > limit) break;
        t += dt;
      }
      double most = limit / t;
      int m = most < n_min ? n_min : most < N ? (int)most : N;
      for (int first = 0; first < N && !ierr; first += m) {
        int n = N - first < m ? N - first : m;
        ierr = send_track(first, n, ka, kb);
      }
    }
  }
  return ierr;
}

/* Deposit with the pipeline p into np copies of nb bins in acc, add the copies, and hand the sums to the host. The first argument
 * is z or all coordinates (offset off in bv). With ra, the range of z is taken first and arg is not used: the bins are those that
 * k_grid makes from it. Without cnt the sums stay on the GPU and nothing waits. */
static int deposit(id<MTLComputePipelineState> p, size_t off, const void *arg, size_t n_arg, id<MTLBuffer> acc, id<MTLBuffer> sum,
                   int nb, int np, long long *cnt, const RANGE_ARG *ra) {
  if (N > 0) {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> en = begin(ra ? p_range : p);
      if (!en) return 1;
      [en setBuffer:bv offset:off atIndex:0];
      [en setBuffer:bal offset:0 atIndex:1];
      if (ra) {
        [en setBuffer:brng offset:0 atIndex:2];
        [en setBytes:ra length:sizeof *ra atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(((size_t)N + 1023) / 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en setComputePipelineState:p_grid];
        [en setBuffer:brng offset:0 atIndex:0];
        [en setBuffer:bgrid offset:0 atIndex:1];
        [en setBytes:ra length:sizeof *ra atIndex:2];
        [en setBuffer:bv offset:off atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en setComputePipelineState:p];
        [en setBuffer:bv offset:off atIndex:0];
        [en setBuffer:bal offset:0 atIndex:1];
        [en setBuffer:bgrid offset:0 atIndex:3];
      } else {
        [en setBytes:arg length:n_arg atIndex:3];
      }
      [en setBuffer:acc offset:0 atIndex:2];
      [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [en setComputePipelineState:p_sum];
      [en setBuffer:acc offset:0 atIndex:0];
      [en setBuffer:sum offset:0 atIndex:1];
      [en setBytes:&nb length:sizeof nb atIndex:2];
      [en setBytes:&np length:sizeof np atIndex:3];
      [en dispatchThreads:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      send(en);
    }
  }
  if (!cnt) return failed;
  if (wait_gpu()) return 1;
  if (N > 0)
    memcpy(cnt, sum.contents, (size_t)nb * sizeof(long long));
  else
    memset(cnt, 0, (size_t)nb * sizeof(long long));
  return 0;
}

API int engd32_deposit(double zmin, double inv, int nb, long long *cnt) {
  if (nb > NB) return 2;
  DEP_ARG a = {(REAL)zmin, (REAL)inv, nb, N_COPY, 0};
  return deposit(p_dep, 4 * (size_t)N * sizeof(REAL), &a, sizeof a, bacc, bsum, nb, N_COPY, cnt, NULL);
}

API int engd32_dept(double zmin, double inv, int pbs, int nb, long long *cnt) {
  if (nb > NB) return 2;
  DEP_ARG a = {(REAL)zmin, (REAL)inv, nb, N_COPY, pbs};
  return deposit(p_dept, 4 * (size_t)N * sizeof(REAL), &a, sizeof a, bacc, bsum, nb, N_COPY, cnt, NULL);
}

/* The range of z and the deposit on the bins that follow from it, with one wait in the place of two: see engd_range_dep_def in
 * bunch_engine_backend_mod.f90. The GPU has no double precision and makes the bins with numbers in two parts, so that zmin and
 * inv round as those of the host nearly always. The host looks whether they did. */
API int engd32_range_dep(int shape, int mid, const double *b, int pbs, int nb, double *r, long long *cnt) {
  if (nb > NB) return 2;
  RANGE_ARG a = {.inv0 = (REAL)b[3], .n = N, .nb = nb, .np = N_COPY, .pbs = pbs, .mid = mid};
  a.f[0] = (REAL)b[0];
  a.f[1] = (REAL)(b[0] - (double)a.f[0]);
  a.g[0] = (REAL)b[1];
  a.g[1] = (REAL)(b[1] - (double)a.g[0]);
  a.a[0] = (REAL)b[2];
  a.a[1] = (REAL)(b[2] - (double)a.a[0]);
  for (int i = 0; i < 6; i++)
    r[i] = 0;
  if (deposit(shape == 1 ? p_dep : p_dept, 4 * (size_t)N * sizeof(REAL), NULL, 0, bacc, bsum, nb, N_COPY, cnt, &a)) return 1;
  if (N < 1) return 0;
  const RANGE_OUT *o = (const RANGE_OUT *)bgrid.contents;
  r[0] = o->n_live;
  r[1] = o->lo;
  r[2] = o->hi;
  r[3] = o->d.zmin;
  r[4] = o->d.inv;
  r[5] = o->z_mid;
  return 0;
}

static MESH_ARG mesh_arg(const double *mn, const double *inv, const int *nn, double dct, double mr2) {
  MESH_ARG a = {.dct = (REAL)dct, .mr2 = (REAL)mr2, .n_part = N};
  for (int k = 0; k < 3; k++) {
    a.m[k] = (REAL)mn[k];
    a.iv[k] = (REAL)inv[k];
    a.n[k] = nn[k];
  }
  return a;
}

API int engd32_dep3(const double *mn, const double *inv, const int *nn, double dct, double mr2, long long *cnt) {
  size_t nc = (size_t)nn[0] * nn[1] * nn[2];
  MESH_ARG a = mesh_arg(mn, inv, nn, dct, mr2);
  if (!bacc3 || bsum3.length < nc * sizeof(long long)) {
    bacc3 = new_buffer(2 * nc * sizeof(unsigned));
    bsum3 = new_buffer(nc * sizeof(long long));
    if (!bacc3 || !bsum3) return 1;
  }
  return deposit(p_dep3, 0, &a, sizeof a, bacc3, bsum3, (int)nc, 1, cnt, NULL);
}

/* On the CPU: with range_dep and mean_range it is hardly ever needed. */
API int engd32_moments(const double *ref, int mode, double mr2, double dct, double *out) {
  return wait_gpu() ? 1 : enghost32_moments(ref, mode, mr2, dct, out);
}

/* The mean and the range about it, with one wait in the place of two: see engd_mean_range_def in bunch_engine_backend_mod.f90. The
 * GPU adds blocks of 256 particles, which are added here in double, in order. The mean that the GPU itself makes from them for the
 * range is in numbers in two parts, and nearly always rounds as the one here. If not, the range is taken again. */
API int engd32_mean_range(double mr2, double *out) {
  size_t nb = ((size_t)N + 255) / 256, nr = ((size_t)N + 1023) / 1024;
  const MTLSize one = MTLSizeMake(1, 1, 1), group = MTLSizeMake(256, 1, 1);
  MEAN_ARG a = {(REAL)mr2, N};
  double n = 0, sum = 0, sum_pz = 0;
  if (N < 1) return enghost32_mean_range(mr2, out);
  @autoreleasepool {
    id<MTLComputeCommandEncoder> en = begin(p_mean);
    if (!en) return 1;
    [en setBuffer:bv offset:0 atIndex:0];
    [en setBuffer:bal offset:0 atIndex:1];
    [en setBuffer:bsum1 offset:0 atIndex:2];
    [en setBytes:&a length:sizeof a atIndex:3];
    [en dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:group];
    [en setComputePipelineState:p_mean2];
    [en setBuffer:bsum1 offset:0 atIndex:0];
    [en setBuffer:bmean offset:0 atIndex:1];
    [en setBytes:&a length:sizeof a atIndex:2];
    [en dispatchThreadgroups:one threadsPerThreadgroup:group];
    [en setComputePipelineState:p_range3];
    [en setBuffer:bv offset:0 atIndex:0];
    [en setBuffer:bal offset:0 atIndex:1];
    [en setBuffer:brng3 offset:0 atIndex:2];
    [en setBytes:&a length:sizeof a atIndex:3];
    [en setBuffer:bmean offset:0 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(nr, 1, 1) threadsPerThreadgroup:group];
    send(en);
  }
  if (wait_gpu()) return 1;
  const REAL *p = (const REAL *)bsum1.contents, *r = (const REAL *)brng3.contents;
  for (size_t b = 0; b < nb; b++) {
    sum += p[4 * b];
    n += p[4 * b + 1];
    sum_pz += p[4 * b + 2];
  }
  out[0] = n;
  out[1] = sum / n;
  out[8] = sum_pz / n;
  if ((REAL)out[1] != *(const REAL *)bmean.contents) return enghost32_mean_range(mr2, out);
  for (int k = 0; k < 3; k++) {
    out[2 + k] = DBL_MAX;
    out[5 + k] = -DBL_MAX;
  }
  for (size_t b = 0; b < nr; b++, r += 6)
    for (int k = 0; k < 3; k++) {
      if (r[k] < out[2 + k]) out[2 + k] = r[k];
      if (r[3 + k] > out[5 + k]) out[5 + k] = r[3 + k];
    }
  return 0;
}

/* Energy kick from a table in z. */
API int engd32_kick(double zmin, double inv, int nb, const double *tab, double mr2) {
  if (nb > NB) return 2;
  if (wait_gpu()) return 1; /* a kick before this one may still read the table */
  KICK_ARG a = {(REAL)zmin, (REAL)inv, (REAL)mr2, nb};
  REAL *t = (REAL *)btab.contents;
  for (int i = 0; i < nb; i++)
    t[i] = (REAL)tab[i];
  if (N < 1) return 0;
  @autoreleasepool {
    id<MTLComputeCommandEncoder> en = begin(p_kick);
    if (!en) return 1;
    [en setBuffer:bv offset:4 * (size_t)N * sizeof(REAL) atIndex:0];
    [en setBuffer:bv offset:5 * (size_t)N * sizeof(REAL) atIndex:1];
    [en setBuffer:bal offset:0 atIndex:2];
    [en setBuffer:btab offset:0 atIndex:3];
    [en setBytes:&a length:sizeof a atIndex:4];
    [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    send(en);
  }
  return 0;
}

/* Kick from the field in bfld. */
API int engd32_kick3d(const double *mn, const double *inv, const int *nn, double dct, double mr2, double g2i) {
  MESH_ARG a = mesh_arg(mn, inv, nn, dct, mr2);
  REAL g = (REAL)g2i;
  if (N < 1) return failed;
  @autoreleasepool {
    id<MTLComputeCommandEncoder> en = begin(p_kick3);
    if (!en) return 1;
    [en setBuffer:bv offset:0 atIndex:0];
    [en setBuffer:bal offset:0 atIndex:1];
    [en setBuffer:bfld offset:0 atIndex:2];
    [en setBytes:&a length:sizeof a atIndex:3];
    [en setBytes:&g length:sizeof g atIndex:4];
    [en dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    send(en);
  }
  return failed;
}

static int field_buffer(size_t nc) {
  if (!bfld || bfld.length < 3 * nc * sizeof(REAL)) bfld = new_buffer(3 * nc * sizeof(REAL));
  return bfld ? 0 : 1;
}

/* Kick from the field fld(node, component) that the host solved on the mesh. */
API int engd32_kick3(const double *mn, const double *inv, const int *nn, double dct, double mr2, const double *fld, double g2i) {
  size_t nc = (size_t)nn[0] * nn[1] * nn[2];
  if (wait_gpu()) return 1; /* as in engd32_kick */
  if (field_buffer(nc)) return 1;
  REAL *f = (REAL *)bfld.contents;
  for (size_t i = 0; i < 3 * nc; i++)
    f[i] = (REAL)fld[i];
  return engd32_kick3d(mn, inv, nn, dct, mr2, g2i);
}

/* plan_for of bunch_engine_sc.inc: the factors in the same order and the same twiddles. */
static id<MTLBuffer> make_plan(int n, PLAN *p) {
  const double pi = 3.141592653589793238462643383279502884;
  int m = n, two = 0, n4 = 0, nt = 0;
  p->n = n;
  p->nf = 0;
  for (; m % 4 == 0; m /= 4)
    p->fac[p->nf++] = 4;
  n4 = p->nf;
  if (m % 2 == 0) {
    two = 1;
    m /= 2;
  }
  for (int r = 3; m > 1;) {
    if (m % r == 0) {
      p->fac[p->nf++] = r;
      m /= r;
    } else {
      r += 2;
    }
  }
  if (two) p->fac[p->nf++] = 2;
  if (n4 > 1) {
    p->fac[n4 - 1] = p->fac[p->nf - 1];
    p->fac[p->nf - 1] = 4;
  }
  for (int f = 0, l = n; f < p->nf; l /= p->fac[f++]) {
    int r = p->fac[f];
    p->off[f] = nt;
    nt += (l / r) * (r - 1);
    p->rot[f] = nt;
    if (r != 2 && r != 4) nt += r;
  }
  id<MTLBuffer> b = new_buffer(2 * (size_t)nt * sizeof(REAL));
  REAL *w = (REAL *)b.contents;
  if (!b) return nil;
  for (int f = 0, l = n; f < p->nf; l /= p->fac[f++]) {
    int r = p->fac[f];
    REAL *q = w + 2 * p->off[f];
    for (int i = 0; i < l / r; i++)
      for (int j = 1; j < r; j++) {
        *q++ = (REAL)cos(2 * pi * ((j * i) % l) / l);
        *q++ = (REAL)-sin(2 * pi * ((j * i) % l) / l);
      }
    if (r == 2 || r == 4) continue;
    q = w + 2 * p->rot[f];
    for (int j = 0; j < r; j++) {
      *q++ = (REAL)cos(2 * pi * j / r);
      *q++ = (REAL)-sin(2 * pi * j / r);
    }
  }
  return b;
}

/* Everything for a mesh but its Green functions */
static int plan_sc3(const int *nn) {
  size_t mx = (size_t)nn[0] + 1, m2 = mx * 2 * nn[1], nz = nn[2];
  if (nn[0] == S3[0] && nn[1] == S3[1] && nn[2] == S3[2]) return 0;
  if (wait_gpu()) return 1;
  S3[0] = 0;
  for (int k = 0; k < 3; k++)
    if (!(btw[k] = make_plan(2 * nn[k], &plan[k]))) return 1;
  bgr = new_buffer(3 * mx * (nn[1] + 1) * (nz + 1) * sizeof(REAL));
  bgrn = new_buffer(3 * mx * (nn[1] + 1) * (nz + 1) * sizeof(REAL));
  bw = new_buffer(2 * m2 * nz * sizeof(REAL));
  bh = new_buffer(4 * m2 * nz * sizeof(REAL));
  bvk = new_buffer(6 * m2 * nz * sizeof(REAL));
  if (!bgr || !bgrn || !bw || !bh || !bvk) return 1;
  for (int k = 0; k < 3; k++)
    S3[k] = nn[k];
  return 0;
}

/* The charge on the mesh for engd32_sc3_solve. A line of the doubled mesh has to fit twice into the memory of a thread group, so
 * there can be 1024 points in a direction. With more this returns 3, and the host solves. */
API int engd32_dep3d(const double *mn, const double *inv, const int *nn, double dct, double mr2) {
  for (int k = 0; k < 3; k++)
    if (4 * (size_t)nn[k] * 2 * sizeof(REAL) > dev.maxThreadgroupMemoryLength) return 3;
  return engd32_dep3(mn, inv, nn, dct, mr2, NULL);
}

/* Transforms of lines in the direction d, one in each thread group */
static void send_lines(id<MTLComputeCommandEncoder> en, id<MTLComputePipelineState> p, int d, MTLSize lines) {
  size_t nt = plan[d].n <= 128 ? 32 : plan[d].n <= 512 ? 64 : 128;
  if (nt > p.maxTotalThreadsPerThreadgroup) nt = p.maxTotalThreadsPerThreadgroup;
  [en setComputePipelineState:p];
  [en setBytes:&plan[d] length:sizeof plan[d] atIndex:1];
  [en setBuffer:btw[d] offset:0 atIndex:2];
  for (int k = 0; k < 2; k++)
    [en setThreadgroupMemoryLength:((size_t)plan[d].n * 2 * sizeof(REAL) + 15) / 16 * 16 atIndex:k];
  [en dispatchThreadgroups:lines threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
}

/* The Green functions of the separation, from the host, and their transforms */
API int engd32_sc3_green_r(const int *nn, const REAL *grn) {
  if (plan_sc3(nn)) return 1;
  SOLVE_ARG a = {nn[0], nn[1], nn[2], 0, 0};
  size_t mx = (size_t)nn[0] + 1, my = (size_t)nn[1] + 1, mz = (size_t)nn[2] + 1;
  [solving waitUntilCompleted];
  memcpy(bgr.contents, grn, 3 * mx * my * mz * sizeof(REAL));
  @autoreleasepool {
    const MTLSize lines[3] = {MTLSizeMake((my + 1) / 2, mz, 3), MTLSizeMake((mx + 1) / 2, mz, 3), MTLSizeMake((mx + 1) / 2, my, 3)};
    id<MTLComputeCommandEncoder> en = begin(p_solve[6]);
    if (!en) return 1;
    [en setBytes:&a length:sizeof a atIndex:0];
    [en setBuffer:bgr offset:0 atIndex:3];
    [en setBuffer:bgrn offset:0 atIndex:4];
    for (int d = 0; d < 3; d++) {
      [en setBytes:&d length:sizeof d atIndex:5];
      send_lines(en, p_solve[6], d, lines[d]);
    }
    solving = cur;
    send(en);
  }
  return failed;
}

/* The field of the charge from engd32_dep3d for engd32_kick3d: q = charge per deposit tick */
API int engd32_sc3_solve(const int *nn, double q, double scale) {
  if (nn[0] != S3[0] || nn[1] != S3[1] || nn[2] != S3[2]) return 2;
  SOLVE_ARG a = {nn[0], nn[1], nn[2], (REAL)q, (REAL)scale};
  size_t mx = (size_t)nn[0] + 1, m2 = 2 * (size_t)nn[1], nz = nn[2], np = ((size_t)nn[1] + 1) / 2;
  if (field_buffer((size_t)nn[0] * nn[1] * nn[2])) return 1;
  if (N < 1) return failed;
  @autoreleasepool {
    const int dim[6] = {0, 1, 2, 2, 1, 0};
    const MTLSize lines[6] = {MTLSizeMake(np, nz, 1),  MTLSizeMake(mx, nz, 1), MTLSizeMake(mx, m2, 1),
                              MTLSizeMake(mx, m2, 3), MTLSizeMake(mx, nz, 3), MTLSizeMake(np, nz, 3)};
    id<MTLBuffer> const buf[6][3] = {{bsum3, bw, nil},  {bw, nil, nil},  {bw, bh, nil},
                                     {bh, bgrn, bvk}, {bvk, nil, nil}, {bvk, bfld, nil}};
    id<MTLComputeCommandEncoder> en = begin(p_solve[0]);
    if (!en) return 1;
    [en setBytes:&a length:sizeof a atIndex:0];
    for (int i = 0; i < 6; i++) {
      for (int k = 0; k < 3 && buf[i][k]; k++)
        [en setBuffer:buf[i][k] offset:0 atIndex:3 + k];
      send_lines(en, p_solve[i], dim[i], lines[i]);
    }
    solving = cur;
    send(en);
  }
  return failed;
}

/* On the CPU, see above. */
API int engd32_sigma(const double *ref, double mr2, double *out) {
  return wait_gpu() ? 1 : enghost32_sigma(ref, mr2, out);
}

/* The same without waiting, see sum_jobs. If prev is not NULL, ref[0..6] is taken from it, the result of an earlier call. central
 * is called with ref and out when the sums are there. out and prev are good only after engd32_sigma_finish. */
API int engd32_sigma_later(const double *ref, const double *prev, double mr2, double *out, void (*central)(const double *, double *)) {
  size_t nv = 6 * (size_t)N * sizeof(REAL), na = (size_t)N * sizeof(REAL);
  if (failed) return 1;
  if (N < 1) return 1;
  if (!job_thread) {
    pthread_t t;
    if (pthread_create(&t, NULL, sum_jobs, NULL)) return 1;
    pthread_detach(t);
    job_thread = 1;
  }
  if (job_in == job_done) { /* not more than 256 MB for the copies */
    size_t most = ((size_t)256 << 20) / (nv + na);
    n_job = most < 2 ? 2 : most > N_JOB ? N_JOB : (int)most;
  }
  if (wait_jobs(n_job - 1)) return 1;
  int i = (int)(job_in % n_job);
  if (!job_buf[i]) job_buf[i] = new_buffer(nv + na);
  if (!job_buf[i]) return 1;
  @autoreleasepool {
    cur = [queue commandBuffer];
    id<MTLBlitCommandEncoder> en = [cur blitCommandEncoder];
    if (!en) return 1;
    copy_all(en, bv, job_buf[i], 0, nv);
    copy_all(en, bal, job_buf[i], nv, na);
    [en endEncoding];
    [cur commit];
    [sent addObject:cur];
    job_cb[i] = cur;
    cur = nil;
  }
  job[i] = (JOB){prev, out, {0}, mr2, central};
  memcpy(job[i].ref, ref, sizeof job[i].ref);
  pthread_mutex_lock(&job_lock);
  job_in++;
  pthread_cond_signal(&job_new);
  pthread_mutex_unlock(&job_lock);
  return 0;
}

API int engd32_sigma_finish(void) {
  return wait_jobs(0);
}
