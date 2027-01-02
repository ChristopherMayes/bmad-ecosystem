// Entry points for the collective-effect passes.
extern "C" int FN(dept)(double zmin, double inv, int pbs, int nb, long long *cnt) {
  if (nb > NB) return 2;
  CK(cudaMemset(dacc, 0, 2 * (size_t)nb * NP * sizeof(unsigned)));
  k_dept<<<GRID(N)>>>(N, dv + 4 * (size_t)N, dal, (REAL)zmin, (REAL)inv, pbs, nb, NP, dacc);
  CK(cudaGetLastError());
  k_sum<<<GRID(nb)>>>(nb, NP, dacc, dsum);
  CK(cudaGetLastError());
  CK(cudaMemcpy(cnt, dsum, nb * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  return 0;
}
// The range of z and the deposit on the bins that follow from it, with one wait in the place of two: see engd_range_dep_def in
// bunch_engine_backend_mod.f90. The device makes the bins in double, with the expressions of the reference in cdev/.
extern "C" int FN(range_dep)(int shape, int mid, const double *b, int pbs, int nb, double *r, long long *cnt) {
  if (nb > NB) return 2;
  const REAL *z = dv + 4 * (size_t)N;
  RANGE_ARG g = {{b[0], b[1], b[2], b[3]}, mid};
  RANGE_OUT o;
  CK(cudaMemset(dacc, 0, 2 * (size_t)nb * NP * sizeof(unsigned)));
  k_range<<<GRID(N)>>>(N, z, dal, drng);
  CK(cudaGetLastError());
  k_grid<<<1, 256>>>(N, z, drng, g, dro);
  CK(cudaGetLastError());
  if (shape == 1)
    k_dep_r<<<GRID(N)>>>(N, z, dal, dro, nb, NP, dacc);
  else
    k_dept_r<<<GRID(N)>>>(N, z, dal, dro, pbs, nb, NP, dacc);
  CK(cudaGetLastError());
  k_sum<<<GRID(nb)>>>(nb, NP, dacc, dsum);
  CK(cudaGetLastError());
  CK(cudaMemcpy(cnt, dsum, nb * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&o, dro, sizeof o, cudaMemcpyDeviceToHost));
  for (int i = 0; i < 6; i++)
    r[i] = o.r[i];
  return 0;
}
// The mean and the range about it, with one wait in the place of two: see engd_mean_range_def in bunch_engine_backend_mod.f90.
extern "C" int FN(mean_range)(double mr2, double *out) {
  size_t nblk = ((size_t)N + 255) / 256;
  k_mean<<<GRID(N)>>>(N, dv, dal, (REAL)mr2, dpart);
  CK(cudaGetLastError());
  k_mean2<<<1, 256>>>(N, dpart, dmr);
  CK(cudaGetLastError());
  k_range3<<<GRID(N)>>>(N, dv, dal, (REAL)mr2, dmr, dpart + 3 * nblk);
  CK(cudaGetLastError());
  k_range3b<<<1, 256>>>(N, dpart + 3 * nblk, dmr);
  CK(cudaGetLastError());
  CK(cudaMemcpy(out, dmr, 9 * sizeof(double), cudaMemcpyDeviceToHost));
  return 0;
}
static int mesh3(const double *mn, const double *inv, const int *nn, M3D *g) {
  size_t nc = (size_t)nn[0] * nn[1] * nn[2];
  if (nn[0] != M3[0] || nn[1] != M3[1] || nn[2] != M3[2]) {
    cudaFree(dacc3);
    cudaFree(dsum3);
    cudaFree(dfld);
    dacc3 = nullptr;
    dsum3 = nullptr;
    dfld = nullptr;
    CK(cudaMalloc(&dacc3, 2 * nc * sizeof(unsigned)));
    CK(cudaMalloc(&dsum3, nc * sizeof(unsigned long long)));
    CK(cudaMalloc(&dfld, 3 * nc * sizeof(REAL)));
    for (int k = 0; k < 3; k++)
      M3[k] = nn[k];
  }
  for (int k = 0; k < 3; k++) {
    g->m[k] = (REAL)mn[k];
    g->iv[k] = (REAL)inv[k];
    g->n[k] = nn[k];
  }
  return 0;
}
static int dep3_impl(const double *mn, const double *inv, const int *nn, double dct, double mr2, long long *cnt) {
  M3D g;
  if (mesh3(mn, inv, nn, &g)) return 1;
  size_t nc = (size_t)nn[0] * nn[1] * nn[2];
  CK(cudaMemset(dacc3, 0, 2 * nc * sizeof(unsigned)));
  k_dep3<<<GRID(N)>>>(N, dv, dal, g, (REAL)dct, (REAL)mr2, dacc3);
  CK(cudaGetLastError());
  k_sum<<<GRID(nc)>>>(nc, 1, dacc3, dsum3);
  CK(cudaGetLastError());
  if (cnt) CK(cudaMemcpy(cnt, dsum3, nc * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int FN(dep3)(const double *mn, const double *inv, const int *nn, double dct, double mr2, long long *cnt) {
  return dep3_impl(mn, inv, nn, dct, mr2, cnt);
}
extern "C" int FN(dep3d)(const double *mn, const double *inv, const int *nn, double dct, double mr2) {
  return dep3_impl(mn, inv, nn, dct, mr2, nullptr);
} // counts stay on the device
static int kick3_impl(const double *mn, const double *inv, const int *nn, double dct, double mr2, const double *fld, double g2i) {
  M3D g;
  if (mesh3(mn, inv, nn, &g)) return 1;
  size_t nc = (size_t)nn[0] * nn[1] * nn[2];
  if (!fld) {
  } else if (sizeof(REAL) == sizeof(double)) {
    CK(cudaMemcpy(dfld, fld, 3 * nc * sizeof(REAL), cudaMemcpyHostToDevice));
  } else {
    static std::vector<REAL> t;
    t.resize(3 * nc);
    for (size_t i = 0; i < 3 * nc; i++)
      t[i] = (REAL)fld[i];
    CK(cudaMemcpy(dfld, t.data(), 3 * nc * sizeof(REAL), cudaMemcpyHostToDevice));
  }
  k_kick3<<<GRID(N)>>>(N, dv, dal, g, (REAL)dct, (REAL)mr2, dfld, (REAL)g2i);
  CK(cudaGetLastError());
  return 0;
}
extern "C" int FN(kick3)(const double *mn, const double *inv, const int *nn, double dct, double mr2, const double *fld,
                         double g2i) {
  return kick3_impl(mn, inv, nn, dct, mr2, fld, g2i);
}
extern "C" int FN(kick3d)(const double *mn, const double *inv, const int *nn, double dct, double mr2, double g2i) {
  return kick3_impl(mn, inv, nn, dct, mr2, nullptr, g2i);
} // the field of sc3_solve

#define CF(x)                                             \
  do {                                                    \
    if ((x) != CUFFT_SUCCESS) {                           \
      fprintf(stderr, "cuFFT error line %d\n", __LINE__); \
      return 1;                                           \
    }                                                     \
  } while (0)
static int fft3(REAL *a, CPX *b) {
  if (sizeof(REAL) == 4)
    CF(cufftExecR2C(plan3, (cufftReal *)a, (cufftComplex *)b));
  else
    CF(cufftExecD2Z(plan3, (cufftDoubleReal *)a, (cufftDoubleComplex *)b));
  return 0;
}
static int ifft3(CPX *b, REAL *a) {
  if (sizeof(REAL) == 4)
    CF(cufftExecC2R(plan3i, (cufftComplex *)b, (cufftReal *)a));
  else
    CF(cufftExecZ2D(plan3i, (cufftDoubleComplex *)b, (cufftDoubleReal *)a));
  return 0;
}
static int plan_sc3(const int *nn) {
  size_t n2 = 8 * (size_t)nn[0] * nn[1] * nn[2], nh = 4 * (size_t)(nn[0] + 1) * nn[1] * nn[2],
         ng = 3 * (size_t)(nn[0] + 1) * (nn[1] + 1) * (nn[2] + 1);
  if (nn[0] == S3[0] && nn[1] == S3[1] && nn[2] == S3[2]) return 0;
  free_sc3();
  CK(cudaMalloc(&drho, n2 * sizeof(REAL)));
  CK(cudaMalloc(&dhat, nh * sizeof(CPX)));
  CK(cudaMalloc(&dwork, nh * sizeof(CPX)));
  CK(cudaMalloc(&dgrn, ng * sizeof(REAL)));
  CF(cufftPlan3d(&plan3, 2 * nn[2], 2 * nn[1], 2 * nn[0], sizeof(REAL) == 4 ? CUFFT_R2C : CUFFT_D2Z));
  CF(cufftPlan3d(&plan3i, 2 * nn[2], 2 * nn[1], 2 * nn[0], sizeof(REAL) == 4 ? CUFFT_C2R : CUFFT_Z2D));
  for (int k = 0; k < 3; k++)
    S3[k] = nn[k];
  return 0;
}
// The transformed Green functions of the three field components, one octant (kx, kz, ky) each: from the host, or made here for
// the mesh spacing delta. Called when the mesh changes.
extern "C" int FN(sc3_green)(const int *nn, const REAL *grn) {
  if (plan_sc3(nn)) return 1;
  CK(cudaMemcpy(dgrn, grn, 3 * (size_t)(nn[0] + 1) * (nn[1] + 1) * (nn[2] + 1) * sizeof(REAL), cudaMemcpyHostToDevice));
  return 0;
}
extern "C" int FN(sc3_green_dev)(const int *nn, const double *delta, double gamma) {
  if (plan_sc3(nn)) return 1;
  size_t ng = (size_t)(nn[0] + 1) * (nn[1] + 1) * (nn[2] + 1), n2 = 8 * (size_t)nn[0] * nn[1] * nn[2];
  GRN g;
  for (int k = 0; k < 3; k++) {
    g.n[k] = nn[k];
    g.h[k] = delta[k] * (k == 2 ? gamma : 1.0);
  }
  g.fac[2] = 1.0 / (g.h[0] * g.h[1] * g.h[2]);
  g.fac[0] = g.fac[1] = g.fac[2] * gamma;
  if (!dgf) {
    CK(cudaMalloc(&dgf, 3 * ng * sizeof(double)));
  }
  k_gf<<<GRID(ng)>>>(ng, g, dgf);
  k_gs<<<GRID(ng)>>>(ng, g, dgf, (REAL *)dhat);
  CK(cudaGetLastError()); // dhat (4 nc complex) and dwork are free here
  for (int ic = 0; ic < 3; ic++) {
    k_gfold<<<GRID(n2)>>>(n2, nn[0], nn[1], nn[2], ic, (const REAL *)dhat + ic * ng, drho);
    CK(cudaGetLastError());
    if (fft3(drho, dwork)) return 1;
    k_goct<<<GRID(ng)>>>(ng, nn[0], nn[1], nn[2], dwork, dgrn + ic * ng);
    CK(cudaGetLastError());
  }
  return 0;
}
// The field of the charge deposited by the last dep3, times scale, left on the device for kick3d.
// q = charge per deposit tick.
extern "C" int FN(sc3_solve)(const int *nn, double q, double scale) {
  if (nn[0] != S3[0] || nn[1] != S3[1] || nn[2] != S3[2] || nn[0] != M3[0] || nn[1] != M3[1] || nn[2] != M3[2]) return 2;
  size_t nc = (size_t)nn[0] * nn[1] * nn[2], n2 = 8 * nc, nh = 4 * (size_t)(nn[0] + 1) * nn[1] * nn[2],
         ng = (size_t)(nn[0] + 1) * (nn[1] + 1) * (nn[2] + 1);
  CK(cudaMemset(drho, 0, n2 * sizeof(REAL)));
  k_rho<<<GRID(nc)>>>(nc, nn[0], nn[1], dsum3, (REAL)q, drho);
  CK(cudaGetLastError());
  if (fft3(drho, dhat)) return 1;
  for (int k = 0; k < 3; k++) {
    k_cmul<<<GRID(nh)>>>(nh, nn[0], nn[1], nn[2], k, dhat, dgrn + k * ng, dwork);
    CK(cudaGetLastError());
    if (ifft3(dwork, drho)) return 1;
    k_ext<<<GRID(nc)>>>(nc, nn[0], nn[1], drho, (REAL)scale, dfld + k * nc);
    CK(cudaGetLastError());
  }
  return 0;
}
