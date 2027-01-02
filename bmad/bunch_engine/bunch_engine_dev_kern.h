/* The device kernels: bunch_engine_kern.inc expression for expression, in the subset that is at once C++ for
 * CUDA and Metal Shading Language (plain structs by value, one scalar type, no library but sqrt).
 *
 * The backend defines before including this file:
 *   REAL        float or double (Metal: float only)
 *   KDEV        the function qualifier
 *   KSQRT(x)    square root
 *   KCBUF       the type of a read-only device buffer of REAL (CUDA: const REAL*; Metal: const device float*)
 *   REAL_EPS    the spacing of REAL at 1 (2^-23 or 2^-52)
 *
 * Keep every expression in the order bunch_engine_kern.inc has it. With contraction off on both sides
 * (gfortran -ffp-contract=off, nvcc -fmad=false, #pragma METAL fp contract(off)) the two agree bit for bit.
 * bunch_engine_test compares both, and the C build of cdev, with the Fortran kernels bit for bit.
 */
#ifndef BUNCH_ENGINE_DEV_KERN_H
#define BUNCH_ENGINE_DEV_KERN_H
#define F(x) ((REAL)(x))
#define ENG_NC 20
#define ENG_NGT 1024

typedef struct {
  REAL x, px, y, py, z, pz, al;
} P6;
typedef struct {
  int kind, n_step, ia, ib;
  REAL c[ENG_NC], lim;
} SL;
typedef struct {
  int i;
  REAL f;
} BIN; /* i < 0: outside the mesh or lost */

KDEV REAL eng_sqrt_one(REAL x) {
  return x / (F(1.0) + KSQRT(F(1.0) + x));
}
KDEV REAL eng_dbeta_rel(REAL pz, REAL mr2) {
  REAL p = F(1.0) + pz;
  return eng_sqrt_one(mr2 * pz * (F(2.0) + pz) / (p * p + mr2));
}
KDEV REAL eng_csm1(REAL w) {
  return w * (F(1.0) / F(2.0) +
              w * (F(1.0) / F(24.0) +
                   w * (F(1.0) / F(720.0) +
                        w * (F(1.0) / F(40320.0) +
                             w * (F(1.0) / F(3628800.0) +
                                  w * (F(1.0) / F(479001600.0) + w * (F(1.0) / F(87178291200.0) + w / F(20922789888000.0))))))));
}
KDEV REAL eng_cs(REAL w) {
  return F(1.0) + eng_csm1(w);
}
KDEV REAL eng_sn(REAL w) {
  return F(1.0) +
         w * (F(1.0) / F(6.0) +
              w * (F(1.0) / F(120.0) +
                   w * (F(1.0) / F(5040.0) +
                        w * (F(1.0) / F(362880.0) +
                             w * (F(1.0) / F(39916800.0) + w * (F(1.0) / F(6227020800.0) + w * (F(1.0) / F(1307674368000.0) +
                                                                                                w / F(355687428096000.0))))))));
}
KDEV REAL eng_exm1(REAL w) {
  return w * (F(1.0) + w * (F(1.0) / F(2.0) +
                            w * (F(1.0) / F(6.0) +
                                 w * (F(1.0) / F(24.0) +
                                      w * (F(1.0) / F(120.0) +
                                           w * (F(1.0) / F(720.0) +
                                                w * (F(1.0) / F(5040.0) + w * (F(1.0) / F(40320.0) + w / F(362880.0)))))))));
}
KDEV REAL eng_asn(REAL q) {
  return F(1.0) +
         q * (F(1.0) / F(6.0) +
              q * (F(3.0) / F(40.0) +
                   q * (F(15.0) / F(336.0) +
                        q * (F(105.0) / F(3456.0) +
                             q * (F(945.0) / F(42240.0) + q * (F(10395.0) / F(599040.0) + q * (F(135135.0) / F(9676800.0))))))));
}

/* c = cosh(sqrt(w)), s = sinh(sqrt(w)) / sqrt(w), with nd argument quarterings undone by double-angle formulas. */
typedef struct {
  REAL c, s, c1;
} CSN;
KDEV CSN eng_cs_sn(REAL w, int nd) {
  CSN r;
  REAL sc = F(1.0);
  for (int j = 0; j < nd; j++)
    sc = sc * F(0.25);
  REAL c1 = eng_csm1(w * sc);
  r.s = eng_sn(w * sc);
  for (int j = 0; j < nd; j++) {
    r.s = r.s * (F(1.0) + c1);
    c1 = F(2.0) * c1 * (F(2.0) + c1);
  }
  r.c = F(1.0) + c1;
  r.c1 = c1;
  return r;
}

KDEV P6 eng_drift(P6 o, SL s) {
  REAL len = s.c[0], mr2 = s.c[1];
  REAL ip = F(1.0) / (F(1.0) + o.pz), a = o.px * ip, b = o.py * ip, t2 = a * a + b * b;
  int ok = t2 < F(1.0) && o.al > F(0.0);
  if (!ok) t2 = F(0.0);
  REAL ps = KSQRT(F(1.0) - t2), l = len / ps;
  if (ok) {
    o.x = o.x + l * a;
    o.y = o.y + l * b;
    o.z = o.z + len * (eng_dbeta_rel(o.pz, mr2) + eng_sqrt_one(-t2) / ps);
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_quad(P6 o, SL s) {
  REAL step = s.c[0], k1l = s.c[1], mr2 = s.c[2];
  REAL h = step / F(2.0), ds0 = step / F(6.0), ds1 = F(2.0) * step / F(3.0);
  REAL p = F(1.0) + o.pz, ip = F(1.0) / p, k = k1l * ip, w = k * h * h;
  int nd = (int)(s.c[3] + F(0.5));
  CSN qx = eng_cs_sn(-w, nd), qy = eng_cs_sn(w, nd);
  REAL cx = qx.c, sx = qx.s * h, cy = qy.c, sy = qy.s * h;
  REAL zx1 = -k * (h - cx * sx) / F(4.0), zx2 = k * sx * sx * ip / F(2.0), zx3 = -(cx * sx + h) * ip * ip / F(4.0);
  REAL zy1 = k * (h - cy * sy) / F(4.0), zy2 = -k * sy * sy * ip / F(2.0), zy3 = -(cy * sy + h) * ip * ip / F(4.0);
  REAL xx = o.x, pxx = o.px, yy = o.y, pyy = o.py, zz = o.z;
  int ok = 1;
  for (int j = 0; j < 3; j++) {
    REAL ds = (j == 1) ? ds1 : ds0;
    REAL a = pxx * ip, b = pyy * ip, t2 = a * a + b * b;
    int in = t2 < F(1.0);
    if (!in) t2 = F(0.0);
    ok = ok && in;
    REAL ps = KSQRT(F(1.0) - t2), q = F(1.0) + ps, g = t2 / (ps * q);
    xx = xx + ds * a * g;
    yy = yy + ds * b * g;
    zz = zz - ds * t2 * t2 * (F(2.0) + ps) / (F(2.0) * ps * q * q);
    if (j == 2) break;
    REAL x0 = xx, px0 = pxx, y0 = yy, py0 = pyy;
    zz = zz + zx1 * x0 * x0 + zx2 * x0 * px0 + zx3 * px0 * px0 + zy1 * y0 * y0 + zy2 * y0 * py0 + zy3 * py0 * py0;
    xx = cx * x0 + sx * ip * px0;
    pxx = -k * sx * p * x0 + cx * px0;
    yy = cy * y0 + sy * ip * py0;
    pyy = k * sy * p * y0 + cy * py0;
  }
  zz = zz + step * eng_dbeta_rel(o.pz, mr2);
  ok = ok && o.al > F(0.0);
  if (ok) {
    o.x = xx;
    o.px = pxx;
    o.y = yy;
    o.py = pyy;
    o.z = zz;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_sol(P6 o, SL s) {
  REAL len = s.c[0], kss0 = s.c[1], mr2 = s.c[2];
  int nd = (int)(s.c[3] + F(0.5));
  REAL p = F(1.0) + o.pz, xp = o.px + kss0 * o.y, yp = o.py - kss0 * o.x, ff = p * p - xp * xp - yp * yp;
  int ok = o.al > F(0.0) && ff > F(0.0);
  if (!(ff > F(0.0))) ff = F(1.0);
  REAL ps = KSQRT(ff), kl = kss0 * len / ps;
  CSN q = eng_cs_sn(-(kl * kl), nd);
  REAL cc = q.c, ss = q.s * kl, sl = q.s * len / ps;
  REAL s2 = ss * ss, cs2 = cc * ss;
  REAL x0 = o.x, px0 = o.px, y0 = o.y, py0 = o.py;
  REAL zn = o.z + len * (eng_dbeta_rel(o.pz, mr2) - (xp * xp + yp * yp) / (ps * (ps + p)));
  if (ok) {
    o.x = x0 + (cc * sl * px0 + cs2 * y0 + ss * sl * py0 - s2 * x0);
    o.px = px0 + (cs2 * py0 - kss0 * cs2 * x0 - kss0 * s2 * y0 - s2 * px0);
    o.y = y0 + (cc * sl * py0 - cs2 * x0 - ss * sl * px0 - s2 * y0);
    o.py = py0 + (kss0 * s2 * x0 - cs2 * px0 - kss0 * cs2 * y0 - s2 * py0);
    o.z = zn;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_hedge(P6 o, SL s) {
  REAL c0 = s.c[0], cn = s.c[2];
  int nn = (int)(s.c[1] + F(0.5));
  REAL ip = F(1.0) / (F(1.0) + o.pz), cab = c0 * ip;
  REAL pr1 = o.x, pi1 = o.y;
  for (int j = 2; j <= nn; j++) {
    REAL t = pr1 * o.x - pi1 * o.y;
    pi1 = pr1 * o.y + pi1 * o.x;
    pr1 = t;
  }
  REAL pr = pr1 * o.x - pi1 * o.y, pim = pr1 * o.y + pi1 * o.x;
  REAL dr = (REAL)(nn + 1) * pr1, di = (REAL)(nn + 1) * pi1;
  REAL fx = cab * (pr * o.x + cn * pim * o.y);
  REAL fxx = cab * (dr * o.x + cn * di * o.y + pr);
  REAL fxy = cab * (cn * dr * o.y - di * o.x + cn * pim);
  REAL fy = cab * (pr * o.y - cn * pim * o.x);
  REAL fyx = cab * (dr * o.y - cn * di * o.x - cn * pim);
  REAL fyy = cab * (pr - di * o.y - cn * dr * o.x);
  REAL den = (F(1.0) - fxx) * (F(1.0) - fyy) - fxy * fyx;
  REAL pxn = o.px + (((F(1.0) - fyy) * fxx + fxy * fyx) * o.px + fyx * o.py) / den;
  REAL pyn = o.py + (fxy * o.px + ((F(1.0) - fxx) * fyy + fxy * fyx) * o.py) / den;
  if (o.al > F(0.0)) {
    o.x = o.x - fx;
    o.y = o.y - fy;
    o.z = o.z + (pxn * fx + pyn * fy) * ip;
    o.px = pxn;
    o.py = pyn;
  }
  return o;
}

KDEV P6 eng_sedge(P6 o, SL s) {
  REAL ip = F(1.0) / (F(1.0) + o.pz), f1 = s.c[0] * ip, f2 = s.c[1] * ip;
  REAL ep = eng_exm1(f1), em = eng_exm1(-f1);
  REAL vx = o.px * ip, vy = o.py * ip;
  REAL zn = o.z - (f1 * o.x + f2 * (F(1.0) + f1 / F(2.0)) * vx * (F(1.0) + em)) * vx +
            (f1 * o.y + f2 * (F(1.0) - f1 / F(2.0)) * vy * (F(1.0) + ep)) * vy;
  if (o.al > F(0.0)) {
    o.x = o.x + (o.x * ep + vx * f2);
    o.px = o.px + o.px * em;
    o.y = o.y + (o.y * em - vy * f2);
    o.py = o.py + o.py * ep;
    o.z = zn;
  }
  return o;
}

KDEV P6 eng_rfkick(P6 o, SL s) {
  REAL kz = s.c[0], cphi = s.c[1], sphi = s.c[2], vn = s.c[3], mr2 = s.c[4], smr = s.c[5];
  REAL p = F(1.0) + o.pz, e = KSQRT(p * p + mr2), ib = e / p;
  REAL d = kz * o.z * ib, q = -d * d;
  REAL dsn = sphi * eng_csm1(q) + cphi * (eng_sn(q) * d);
  REAL de = vn * (sphi + dsn);
  int ok = o.al > F(0.0) && e + de > smr;
  REAL a = (F(2.0) * e * de + de * de) / (p * p);
  REAL pz1 = o.pz + p * eng_sqrt_one(ok ? a : F(0.0));
  if (ok) {
    o.z = o.z * ib * ((F(1.0) + pz1) / (e + de));
    o.pz = pz1;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_bend(P6 o, SL s) {
  REAL step = s.c[0], g_tot = s.c[1], dgr = s.c[2], cos_a = s.c[3], sin_a = s.c[4], cl = s.c[5], cc = s.c[6], lgr = s.c[7],
       mr2 = s.c[8];
  REAL p = F(1.0) + o.pz, pt2 = p * p - o.py * o.py, e2 = o.pz * (F(2.0) + o.pz) - o.py * o.py;
  int ok = pt2 > F(0.0) && o.px * o.px < pt2;
  REAL dps = eng_sqrt_one(ok ? e2 - o.px * o.px : F(0.0));
  REAL dd = dps - dgr - g_tot * o.x;
  REAL pxn = o.px * cos_a + dd * sin_a;
  ok = ok && pxn * pxn < pt2;
  REAL dps2 = eng_sqrt_one(ok ? e2 - pxn * pxn : F(0.0));
  REAL ee = o.px * cc - dd * cl;
  REAL ipt = F(1.0) / KSQRT(ok ? pt2 : F(1.0));
  REAL sf1 = o.px * ipt, sf2 = pxn * ipt, cf1 = (F(1.0) + dps) * ipt, cf2 = (F(1.0) + dps2) * ipt;
  REAL kk = cf2 + sf2 * (sf1 + sf2) / (cf1 + cf2);
  REAL sh = kk * (g_tot * ee * ipt);
  REAL w = eng_asn(sh * sh) * kk * ee * ipt;
  REAL xn = o.x * cos_a + ee * (o.px + pxn) / (F(2.0) + dps + dps2) + (dps - dgr) * cc + o.px * cl;
  REAL yn = o.y + o.py * (lgr + w);
  REAL zn = o.z + step * eng_dbeta_rel(o.pz, mr2) + lgr * (dgr - o.pz) - p * w;
  ok = ok && o.al > F(0.0);
  if (ok) {
    o.x = xn;
    o.px = pxn;
    o.y = yn;
    o.z = zn;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_bendk(P6 o, SL s) {
  REAL len = s.c[0], g = s.c[1], dg = s.c[2], k1 = s.c[3], kx = s.c[4], mr2 = s.c[5];
  int ndx = (int)(s.c[6] + F(0.5)), ndy = (int)(s.c[7] + F(0.5));
  REAL p = F(1.0) + o.pz, ip = F(1.0) / p;
  CSN qx = eng_cs_sn(-(kx * ip * len * len), ndx), qy = eng_cs_sn(k1 * ip * len * len, ndy);
  REAL xc = (g * o.pz - dg) / kx;
  REAL c1x = qx.c1, cx = F(1.0) + c1x, sx = qx.s * len, c1y = qy.c1, cy = F(1.0) + c1y, sy = qy.s * len;
  REAL r1 = o.x - xc, tx = -(kx * ip), ty = k1 * ip;
  REAL zn = o.z - g * xc * len - g * sx * r1 + g * c1x / kx * o.px + tx * (len - cx * sx) / F(4.0) * r1 * r1 -
            tx * sx * sx * ip / F(2.0) * r1 * o.px - (len + cx * sx) * ip * ip / F(4.0) * o.px * o.px +
            ty * (len - cy * sy) / F(4.0) * o.y * o.y - ty * sy * sy * ip / F(2.0) * o.y * o.py -
            (len + cy * sy) * ip * ip / F(4.0) * o.py * o.py;
  zn = zn + len * eng_dbeta_rel(o.pz, mr2);
  REAL xn = o.x + (c1x * r1 + sx * o.px * ip), pxn = o.px + (c1x * o.px - kx * sx * r1);
  REAL yn = o.y + (c1y * o.y + sy * o.py * ip), pyn = o.py + (c1y * o.py + k1 * sy * o.y);
  if (o.al > F(0.0)) {
    o.x = xn;
    o.px = pxn;
    o.y = yn;
    o.py = pyn;
    o.z = zn;
  }
  return o;
}

/* The body of an lcavity: see cavity_blk in bunch_engine_cav.inc. */
KDEV P6 eng_cavity(P6 o, SL s, KCBUF a) {
  REAL kz = s.c[0], cphi = s.c[1], sphi = s.c[2], wo = F(1.0), w = F(1.0), e = s.c[5];
  int ok = o.al > F(0.0);
  REAL p = F(1.0) + o.pz, g = s.c[4] / (p * p), ib = F(1.0) + eng_sqrt_one(g);
  REAL d0 = o.pz * (F(2.0) + o.pz) / (p * ib + e), dd = F(0.0), dx = F(0.0), dy = F(0.0), dz = F(0.0), qx = o.px, qy = o.py;
  for (int j = 0; j < s.ib && ok; j++, a += 8) {
    REAL v = a[0], dv = a[1], mr = a[4], ds = a[5], ca = a[6], cb = a[7];
    w = a[2];
    e = a[3];
    if (ca != F(0.0)) {
      REAL co = ca / p, xx = o.x + dx, yy = o.y + dy;
      qx = qx - co * xx;
      qy = qy - co * yy;
      dz = dz - F(0.5) * co * wo * (xx * xx + yy * yy) / p;
    }
    wo = w;
    REAL t = o.z + dz, d = -kz * t * ib, q = -d * d;
    dd = dd + (v * (cphi * eng_csm1(q) - sphi * (eng_sn(q) * d)) + dv);
    q = (d0 + dd) * w;
    REAL u = q * (F(2.0) * e + q);
    ok = F(1.0) + u > F(0.0) && e + q > F(0.0);
    if (!ok) break;
    p = F(1.0) + eng_sqrt_one(u);
    REAL g1 = mr / (p * p);
    dz = dz + t * eng_sqrt_one((g - g1) / (F(1.0) + g1));
    g = g1;
    ib = F(1.0) + eng_sqrt_one(g1);
    if (cb != F(0.0)) {
      REAL co = cb / p, xx = o.x + dx, yy = o.y + dy;
      qx = qx - co * xx;
      qy = qy - co * yy;
      dz = dz - F(0.5) * co * w * (xx * xx + yy * yy) / p;
    }
    if (ds != F(0.0)) {
      REAL ax = qx * w / p, ay = qy * w / p, t2 = ax * ax + ay * ay;
      ok = t2 < F(1.0);
      if (!ok) break;
      REAL sm = eng_sqrt_one(-t2), l = ds / (F(1.0) + sm);
      dx = dx + l * ax;
      dy = dy + l * ay;
      dz = dz + ds * (eng_sqrt_one(mr * u / (p * p + mr)) + sm / (F(1.0) + sm));
    }
  }
  if (ok) {
    w = s.c[3];
    REAL q = (d0 + dd) * w;
    o.x = o.x + dx;
    o.y = o.y + dy;
    o.z = o.z + dz;
    o.px = qx * w;
    o.py = qy * w;
    o.pz = eng_sqrt_one(q * (F(2.0) * e + q));
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

/* bmad_fringe_dipoler; x, y, py, z, ok in w.  dp = change of ps. */
typedef struct {
  REAL x, y, py, z, dp;
  int ok;
} DFR;
KDEV DFR eng_dip_fringe(DFR o, REAL px, REAL ps, REAL pp, REAL b, REAL kap2) {
  REAL ips = F(1.0) / ps, xp = px * ips, yp = o.py * ips, fac2 = F(1.0) + yp * yp, t = xp / fac2, e = F(2.0) + yp * yp,
       q = F(1.0) + xp * xp * e;
  REAL d = kap2 * q * ps, td = d * d;
  td = d * (F(1.0) + td * (F(1.0) / F(3.0) + td * (F(2.0) / F(15.0) + td * (F(17.0) / F(315.0)))));
  REAL tf = (t - td) / (F(1.0) + t * td);
  REAL co2 = b * (F(1.0) + tf * tf), co1 = co2 / (F(1.0) + t * t);
  REAL f1 = co1 / fac2 - F(2.0) * kap2 * co2 * xp * e * ps;
  REAL f2 = -(F(2.0) * co1 * xp * yp / (fac2 * fac2)) - F(2.0) * kap2 * co2 * xp * xp * yp * ps;
  REAL f3 = -(kap2 * co2 * q);
  REAL sq = F(1.0) - F(2.0) * ((f1 * xp * yp + f2 * fac2) * ips - f3 * yp) * o.y;
  o.ok = o.ok && sq >= F(0.0);
  sq = KSQRT(o.ok ? sq : F(1.0));
  REAL yn = F(2.0) * o.y / (F(1.0) + sq), w = b * tf * yn, pyn = o.py - w;
  w = w * (o.py + pyn);
  o.ok = o.ok && ps * ps + w > F(0.0);
  o.dp = w / (ps + KSQRT(o.ok ? ps * ps + w : F(1.0)));
  w = F(0.5) * yn * yn;
  o.x = o.x + w * ((f1 * (F(1.0) + xp * xp) + f2 * xp * yp) * ips - f3 * xp);
  o.z = o.z + w * (pp * ips * ips * (f3 * ps - f1 * xp - f2 * yp));
  o.y = yn;
  o.py = pyn;
  return o;
}

KDEV P6 eng_xfringe(P6 o, SL s) {
  REAL g = s.c[1], b = s.c[2], kap2 = s.c[3], sa = s.c[4], ca = s.c[5], pf;
  REAL pp = F(1.0) + o.pz;
  DFR u;
  u.x = o.x;
  u.y = o.y;
  u.py = o.py;
  u.z = o.z;
  u.dp = F(0.0);
  REAL e2 = o.pz * (F(2.0) + o.pz) - o.px * o.px - o.py * o.py;
  u.ok = o.al > F(0.0) && F(1.0) + e2 > F(0.0);
  REAL ps = F(1.0) + eng_sqrt_one(u.ok ? e2 : F(0.0));
  if (s.c[0] > F(0.5)) {
    REAL p1 = o.px * ca + ps * sa, sf = ps * ca - o.px * sa;
    u.ok = u.ok && sf > F(0.0);
    if (!u.ok) sf = F(1.0);
    REAL l = u.x * sa / sf;
    u.x = u.x * ps / sf;
    u.y = u.y + u.py * l;
    u.z = u.z - pp * l;
    u = eng_dip_fringe(u, p1, sf, pp, b, kap2);
    REAL pxb = o.px - u.dp * sa, psb = ps + u.dp * ca;
    REAL dl = sa * g * u.x, pxn = pxb + dl, pt2 = pxb * pxb + psb * psb, psn = pt2 - pxn * pxn;
    u.ok = u.ok && psn > F(1e-10) && psb > F(0.0);
    psn = KSQRT(u.ok ? psn : F(1.0));
    REAL tt = (pxb + pxn) / (psn + psb), w = sa * u.x * (psb + pxb * tt) / pt2;
    l = -w * eng_asn(g * w * (g * w));
    u.x = u.x * ca - sa * u.x * tt;
    u.y = u.y + u.py * l;
    u.z = u.z - pp * l;
    pf = pxn;
  } else {
    REAL pxb = o.px * ca - ps * sa, psb = ps * ca + o.px * sa;
    REAL dl = sa * g * u.x, pxn = pxb + dl, pt2 = pxb * pxb + psb * psb, psn = pt2 - pxn * pxn;
    u.ok = u.ok && psn > F(1e-10) && psb > F(0.0);
    psn = KSQRT(u.ok ? psn : F(1.0));
    REAL tt = (pxb + pxn) / (psn + psb), w = sa * u.x * (psb + pxb * tt) / pt2, l = -w * eng_asn(g * w * (g * w));
    u.x = u.x * ca - sa * u.x * tt;
    u.y = u.y + u.py * l;
    u.z = u.z - pp * l;
    u = eng_dip_fringe(u, pxn, psn, pp, b, kap2);
    pf = o.px + (dl * ca + (u.dp - dl * tt) * sa);
    ps = psn + u.dp;
    REAL sf = ps * ca - pxn * sa;
    u.ok = u.ok && sf > F(0.0);
    if (!u.ok) sf = F(1.0);
    l = u.x * sa / sf;
    u.x = u.x * ps / sf;
    u.y = u.y + u.py * l;
    u.z = u.z - pp * l;
  }
  if (u.ok) {
    o.x = u.x;
    o.px = pf;
    o.y = u.y;
    o.py = u.py;
    o.z = u.z;
  }
  o.al = u.ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_bfringe(P6 o, SL s) {
  REAL f = s.c[0], cy2 = s.c[1], cx3 = s.c[2], cxy2 = s.c[3], cb1 = s.c[4], cb2 = s.c[5], cb3 = s.c[6];
  REAL ip = F(1.0) / (F(1.0) + o.pz), xx = o.x, pxx = o.px, yy = o.y, pyy = o.py, zz = o.z;
  int ok = 1;
  for (int j = 0; j < 2; j++) {
    REAL q = cy2 * yy * yy + cx3 * xx * xx * xx + cxy2 * xx * yy * yy;
    REAL qx = F(3.0) * cx3 * xx * xx + cxy2 * yy * yy, qy = F(2.0) * cy2 * yy + F(2.0) * cxy2 * xx * yy;
    pxx = pxx + F(0.5) * (f * xx + qx * ip);
    pyy = pyy + F(0.5) * (qy * ip - f * yy);
    zz = zz + F(0.5) * q * ip * ip;
    if (j == 1) break;
    REAL b = cb1 * ip, u = F(1.0) + b * xx;
    ok = o.al > F(0.0) && u > F(0.0);
    if (!ok) u = F(1.0);
    zz = zz + b * xx * xx * pxx * ip;
    xx = xx / u;
    pxx = pxx * u * u;
    b = cb2 * ip;
    xx = xx - b * yy * yy;
    zz = zz + b * yy * yy * pxx * ip;
    pyy = pyy + F(2.0) * b * yy * pxx;
    b = cb3 * ip;
    REAL w = -b * xx;
    REAL ex = F(1.0) + w * (F(1.0) + w * (F(1.0) / F(2.0) +
                                          w * (F(1.0) / F(6.0) +
                                               w * (F(1.0) / F(24.0) +
                                                    w * (F(1.0) / F(120.0) +
                                                         w * (F(1.0) / F(720.0) + w * (F(1.0) / F(5040.0) + w / F(40320.0))))))));
    zz = zz + b * xx * yy * pyy * ip;
    pxx = pxx + b * yy * pyy;
    yy = yy * ex;
    pyy = pyy / ex;
  }
  if (ok) {
    o.x = xx;
    o.px = pxx;
    o.y = yy;
    o.py = pyy;
    o.z = zz;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_cfringe(P6 o, SL s) {
  REAL kz = s.c[0], cphi = s.c[1], sphi = s.c[2], fz = s.c[3], mr2 = s.c[4], smr = s.c[5];
  REAL p = F(1.0) + o.pz, e = KSQRT(p * p + mr2), ib = e / p;
  REAL d = -kz * o.z * ib, q = -d * d;
  REAL cd = eng_cs(q), sd = eng_sn(q) * d;
  REAL cph = cphi * cd - sphi * sd, sph = sphi * cd + cphi * sd;
  REAL de = F(-0.5) * fz * kz * sph * (o.x * o.x + o.y * o.y);
  int ok = o.al > F(0.0) && e + de > smr;
  REAL d2 = de * de + F(2.0) * e * de;
  REAL pz1 = o.pz + d2 / (KSQRT(p * p + d2) + p);
  if (ok) {
    o.px = o.px - fz * cph * o.x;
    o.py = o.py - fz * cph * o.y;
    o.z = o.z * ib * ((F(1.0) + pz1) / (e + de));
    o.pz = pz1;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_misalign(P6 o, SL s) {
  REAL x1 = s.c[0] * o.x + s.c[1] * o.y + s.c[4], y1 = s.c[2] * o.x + s.c[3] * o.y + s.c[5];
  REAL ds = s.c[6] * o.x + s.c[7] * o.y + s.c[8];
  REAL p = F(1.0) + o.pz, s2 = o.pz * (F(2.0) + o.pz) - o.px * o.px - o.py * o.py;
  int ok = o.al > F(0.0) && s2 > F(-1.0);
  REAL ps = F(1.0) + eng_sqrt_one(ok ? s2 : F(0.0));
  REAL px1 = s.c[9] * o.px + s.c[10] * o.py + s.c[11] * ps, py1 = s.c[12] * o.px + s.c[13] * o.py + s.c[14] * ps;
  REAL ip = F(1.0) / p, a = px1 * ip, b = py1 * ip, t2 = a * a + b * b;
  ok = ok && t2 < F(1.0);
  REAL psr = KSQRT(F(1.0) - (ok ? t2 : F(0.0)));
  if (ok) {
    o.x = x1 + ds * a / psr;
    o.y = y1 + ds * b / psr;
    o.px = px1;
    o.py = py1;
    o.z = o.z - ds / psr;
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_patch(P6 o, SL s) {
  REAL x1 = s.c[0] * o.x + s.c[1] * o.y + s.c[4], y1 = s.c[2] * o.x + s.c[3] * o.y + s.c[5];
  REAL dsr = s.c[6] * o.x + s.c[7] * o.y + s.c[8], ds = dsr + s.c[15];
  REAL p = F(1.0) + o.pz, s2 = o.pz * (F(2.0) + o.pz) - o.px * o.px - o.py * o.py;
  int ok = o.al > F(0.0) && s2 > F(-1.0);
  REAL ps = F(1.0) + eng_sqrt_one(ok ? s2 : F(0.0));
  REAL px1 = s.c[9] * o.px + s.c[10] * o.py + s.c[11] * ps, py1 = s.c[12] * o.px + s.c[13] * o.py + s.c[14] * ps;
  REAL ip = F(1.0) / p, a = px1 * ip, b = py1 * ip, t2 = a * a + b * b;
  ok = ok && t2 < F(1.0);
  if (!ok) t2 = F(0.0);
  REAL psr = KSQRT(F(1.0) - t2), db = eng_dbeta_rel(o.pz, s.c[16]);
  if (ok) {
    o.x = x1 + ds * a / psr;
    o.y = y1 + ds * b / psr;
    o.px = px1;
    o.py = py1;
    o.z = o.z - dsr - ds * t2 / (psr * (F(1.0) + psr)) + s.c[15] * db + s.c[17] * (F(1.0) + db);
  }
  o.al = ok ? F(1.0) : F(0.0);
  return o;
}

KDEV P6 eng_tilt(P6 o, SL s) {
  if (o.al > F(0.0)) {
    REAL x1 = s.c[0] * o.x + s.c[1] * o.y, px1 = s.c[0] * o.px + s.c[1] * o.py;
    o.y = s.c[0] * o.y - s.c[1] * o.x;
    o.py = s.c[0] * o.py - s.c[1] * o.px;
    o.x = x1;
    o.px = px1;
  }
  return o;
}

KDEV P6 eng_mult(P6 o, SL s) {
  REAL kr = s.c[10], ki = s.c[11];
  for (int n = 4; n >= 0; n--) {
    REAL t = kr * o.x - ki * o.y + s.c[2 * n];
    ki = kr * o.y + ki * o.x + s.c[2 * n + 1];
    kr = t;
  }
  REAL f = F(1.0) + s.c[12] * o.x;
  if (o.al > F(0.0)) {
    o.px = o.px - kr * f;
    o.py = o.py + ki * f;
  }
  return o;
}

/* a: b0 a0 b1 a1 ... bn an */
KDEV P6 eng_multn(P6 o, SL s, KCBUF a) {
  int n = s.ib;
  REAL kr = a[2 * n], ki = a[2 * n + 1], xs = o.x * s.c[0], ys = o.y * s.c[0];
  for (int k = n - 1; k >= 0; k--) {
    REAL t = kr * xs - ki * ys + a[2 * k];
    ki = kr * ys + ki * xs + a[2 * k + 1];
    kr = t;
  }
  REAL f = F(1.0) + s.c[1] * o.x;
  if (o.al > F(0.0)) {
    o.px = o.px - kr * f;
    o.py = o.py + ki * f;
  }
  return o;
}

KDEV P6 eng_k0l(P6 o, SL s) {
  if (o.al > F(0.0)) {
    o.px = o.px + s.c[0] * o.pz;
    o.py = o.py + s.c[1] * o.pz;
    o.z = o.z - (s.c[0] * o.x + s.c[1] * o.y);
  }
  return o;
}

KDEV P6 eng_wig(P6 o, SL s) {
  REAL len = s.c[0], k1x = s.c[1], k1y = s.c[2], kz2 = s.c[3], fend = s.c[4], mr2 = s.c[5], hel = s.c[7];
  REAL p = F(1.0) + o.pz, ip = F(1.0) / p, kx = k1x * ip * ip, ky = k1y * ip * ip;
  REAL k3 = len * ky * p * kz2 / F(3.0), h3 = hel * k3;
  REAL px0 = o.px + h3 * o.x * o.x * o.x, py0 = o.py + k3 * o.y * o.y * o.y;
  REAL wx = kx * len * len, wy = ky * len * len;
  int nd = (int)(s.c[6] + F(0.5));
  CSN qx = eng_cs_sn(wx, nd), qy = eng_cs_sn(wy, nd);
  REAL cx = qx.c, sx = qx.s * len, cy = qy.c, sy = qy.s * len;
  REAL zz = o.z + kx * (len - cx * sx) / F(4.0) * o.x * o.x - kx * sx * sx * ip / F(2.0) * o.x * px0 -
            (cx * sx + len) * ip * ip / F(4.0) * px0 * px0 + ky * (len - cy * sy) / F(4.0) * o.y * o.y -
            ky * sy * sy * ip / F(2.0) * o.y * py0 - (cy * sy + len) * ip * ip / F(4.0) * py0 * py0;
  REAL x1 = cx * o.x + sx * ip * px0, px1 = kx * sx * p * o.x + cx * px0;
  REAL y1 = cy * o.y + sy * ip * py0, py1 = ky * sy * p * o.y + cy * py0;
  zz = zz + len * eng_dbeta_rel(o.pz, mr2);
  px1 = px1 + h3 * x1 * x1 * x1;
  py1 = py1 + k3 * y1 * y1 * y1;
  zz = zz + fend * (eng_dbeta_rel(o.pz, mr2) + o.pz * (F(2.0) + o.pz) * ip * ip);
  if (o.al > F(0.0)) {
    o.x = x1;
    o.px = px1;
    o.y = y1;
    o.py = py1;
    o.z = zz;
  }
  return o;
}

KDEV P6 eng_aper(P6 o, SL s) {
  int shp = (int)(s.c[4] + F(0.5));
  if (shp == 0) {
    if (!(o.x >= -s.c[0] && o.x <= s.c[1] && o.y >= -s.c[2] && o.y <= s.c[3])) o.al = F(0.0);
  } else {
    REAL xa = s.c[5] * o.x + s.c[6] * o.y + s.c[7], ya = s.c[8] * o.x + s.c[9] * o.y + s.c[10];
    if (shp == 1) {
      if (!(xa >= -s.c[0] && xa <= s.c[1] && ya >= -s.c[2] && ya <= s.c[3])) o.al = F(0.0);
    } else {
      REAL r = (xa * s.c[11]) * (xa * s.c[11]) + (ya * s.c[12]) * (ya * s.c[12]);
      if (!(r < F(1.0))) o.al = F(0.0);
    }
  }
  return o;
}

KDEV unsigned eng_mix32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

/* a: this kick's 84 constants; gt: the Gaussian table of ENG_NGT + 1 entries; pid: the particle's slot. */
KDEV P6 eng_rad(P6 o, KCBUF a, KCBUF gt, unsigned pid, int kick_id, int seed) {
  unsigned base = eng_mix32((unsigned)seed + eng_mix32((unsigned)kick_id));
  REAL v[6], d[6], g[6];
  v[0] = o.x;
  v[1] = o.px;
  v[2] = o.y;
  v[3] = o.py;
  v[4] = o.z;
  v[5] = o.pz;
  for (int j = 0; j < 6; j++) {
    unsigned h = eng_mix32((eng_mix32(pid) ^ base) + (unsigned)(j + 1));
    int ix = (int)(h >> 22);
    REAL f = (REAL)(h & 4194303u) * (F(1.0) / F(4194304.0));
    g[j] = gt[ix] + f * (gt[ix + 1] - gt[ix]);
  }
  for (int j = 0; j < 6; j++) {
    d[j] = a[42 + j];
    for (int k = 0; k < 6; k++)
      d[j] = d[j] + a[6 * j + k] * (v[k] - a[36 + k]);
    for (int k = 0; k < 6; k++)
      d[j] = d[j] + a[48 + 6 * j + k] * g[k];
  }
  if (o.al > F(0.0)) {
    o.x = v[0] + d[0];
    o.px = v[1] + d[1];
    o.y = v[2] + d[2];
    o.py = v[3] + d[3];
    o.z = v[4] + d[4];
    o.pz = v[5] + d[5];
    if (o.pz < F(-1.0)) o.al = F(0.0);
  }
  return o;
}

/* ---- Runge-Kutta: rk_* of bunch_engine_kern.inc. A field block is addressed 1-based there, a[k-1] here. ---- */
#define ENG_NGMAX 128
#ifndef RKTOL
#define RKTOL 8.0
#endif
#ifndef RKABS
#define RKABS 8.0e-4
#endif
#ifndef RKSTEP
#define RKSTEP 4000.0
#endif
typedef struct {
  REAL v[6];
} V6;
typedef struct {
  REAL d[8];
  int ok, steep;
} KV;
typedef struct {
  REAL w[6];
} W6;
typedef struct {
  REAL wn[6], lon[6], er[7], sc[7];
  int ok, steep;
} RKS;

KDEV V6 eng_gg(KCBUF b, REAL x, REAL y, REAL z, V6 v) {
  REAL g[ENG_NGMAX], xp[13], yq[13], w[4];
  int nt = (int)b[0], ng = (int)b[1], iz0 = (int)b[2], iz1 = (int)b[3], pmax = (int)b[11];
  REAL qz = z / b[4];
  int iz = (int)qz;
  if ((REAL)iz > qz) iz = iz - 1;
  if (iz < iz0) iz = iz + 1;
  if (iz >= iz1) iz = iz - 1;
  if (iz < iz0 || iz >= iz1) return v;
  REAL zr = z - (REAL)iz * b[4];
  int og = 38, ot = og + 2 * ng, op = ot + 2 * nt + (iz - iz0) * (int)b[9];
  for (int ig = 0; ig < ng; ig++) {
    int o = op + (int)b[og + 2 * ig], n = (int)b[og + 2 * ig + 1];
    REAL t = b[o + n] * b[12 + n];
    for (int j = n - 1; j >= 0; j--)
      t = t * zr + b[o + j] * b[12 + j];
    g[ig] = t;
  }
  xp[0] = F(1.0);
  yq[0] = F(1.0);
  for (int j = 1; j <= pmax; j++) {
    xp[j] = xp[j - 1] * x;
    yq[j] = yq[j - 1] * y;
  }
  w[1] = F(0.0);
  w[2] = F(0.0);
  w[3] = F(0.0);
  for (int it = 0; it < nt; it++) {
    int kk = (int)b[ot + 2 * it], cp = kk % 4;
    kk = kk / 4;
    int p = kk % 16;
    kk = kk / 16;
    int q = kk % 16, ig = kk / 16;
    w[cp] = w[cp] + b[ot + 2 * it + 1] * g[ig] * xp[p] * yq[q];
  }
  if (b[8] > F(0.5)) {
    v.v[3] = v.v[3] + w[1];
    v.v[4] = v.v[4] + w[2];
    v.v[5] = v.v[5] + w[3];
  } else {
    v.v[0] = v.v[0] + w[1];
    v.v[1] = v.v[1] + w[2];
    v.v[2] = v.v[2] + w[3];
  }
  return v;
}

/* Sine and cosine at any argument of moderate size: see sincos in bunch_engine_kern.inc. */
typedef struct {
  REAL s, c;
} SC;
KDEV SC eng_sincos(REAL x) {
  SC o;
  int n = (int)(x * F(0.6366197723675814) + (x < F(0.0) ? F(-0.5) : F(0.5)));
  REAL r = (x - (REAL)n * F(1.5703125)) - (REAL)n * F(4.838267948966192e-4);
  REAL q = -(r * r), sr, cr;
  if (sizeof(REAL) == 4) {
    sr = (F(1.0) + q * (F(1.0) / F(6.0) + q * (F(1.0) / F(120.0) + q * (F(1.0) / F(5040.0) + q / F(362880.0))))) * r;
    cr = F(1.0) +
         q * (F(1.0) / F(2.0) + q * (F(1.0) / F(24.0) + q * (F(1.0) / F(720.0) + q * (F(1.0) / F(40320.0) + q / F(3628800.0)))));
  } else {
    sr = eng_sn(q) * r;
    cr = eng_cs(q);
  }
  int m = n & 3;
  if (m == 0) {
    o.s = sr;
    o.c = cr;
  } else if (m == 1) {
    o.s = cr;
    o.c = -sr;
  } else if (m == 2) {
    o.s = -sr;
    o.c = -cr;
  } else {
    o.s = -cr;
    o.c = sr;
  }
  return o;
}

/* The bmad_standard field of a cavity: rf_field in bunch_engine_kern.inc. */
KDEV V6 eng_rf_field(KCBUF p, int mode, REAL x, REAL y, REAL s, REAL zb, V6 v) {
  REAL se = s + p[3], ez, er, bp;
  REAL th = (p[5] + p[6] * s) - p[7] * zb;
  if (mode == 1) {
    SC a = eng_sincos(th - p[0] * se);
    ez = a.c;
    er = F(-0.5) * p[0] * a.s;
    bp = er;
  } else {
    SC a = eng_sincos(th), b = eng_sincos(p[0] * se);
    if (mode == 2) {
      ez = F(2.0) * b.s * a.s;
      er = -(p[0] * b.c * a.s);
      bp = p[0] * b.s * a.c;
    } else {
      ez = F(2.0) * b.c * a.c;
      er = p[0] * b.s * a.c;
      bp = -(p[0] * b.c * a.s);
    }
  }
  v.v[0] = v.v[0] - p[2] * bp * y;
  v.v[1] = v.v[1] + p[2] * bp * x;
  v.v[3] = v.v[3] + p[1] * er * x;
  v.v[4] = v.v[4] + p[1] * er * y;
  v.v[5] = v.v[5] + p[1] * ez;
  return v;
}

/* A grid_field: grid_field in bunch_engine_kern.inc. */
typedef struct {
  V6 v;
  int ok;
} GF;
typedef struct {
  int i;
  REAL f;
  int ok;
} GX;
KDEV GX eng_gidx(REAL u, int lo, int hi) {
  GX q;
  q.i = lo;
  q.f = F(0.0);
  q.ok = 0;
  if (!(u > (REAL)lo - F(0.5) && u < (REAL)hi + F(0.5))) return q;
  int i = (int)u;
  if ((REAL)i > u) i = i - 1;
  if (i < lo) i = lo;
  if (i > hi - 1) i = hi - 1;
  q.i = i;
  q.f = u - (REAL)i;
  q.ok = 1;
  return q;
}
KDEV V6 eng_grid_rot(V6 t, REAL xr, REAL yr) {
  V6 r = t;
  r.v[0] = xr * t.v[0] - yr * t.v[1];
  r.v[1] = yr * t.v[0] + xr * t.v[1];
  r.v[3] = xr * t.v[3] - yr * t.v[4];
  r.v[4] = yr * t.v[3] + xr * t.v[4];
  return r;
}
KDEV GF eng_grid(KCBUF g, REAL x0, REAL y0, REAL s, REAL zb, GF o) {
  int rz = g[0] < F(1.5), na = (int)g[2], j = rz ? 1 : 2, n1 = (int)g[10] - (int)g[9] + 1, n2 = (int)g[12] - (int)g[11] + 1;
  int l3 = (int)g[9 + 2 * j], h3 = (int)g[10 + 2 * j];
  REAL x = x0 - g[3], y = y0 - g[4], w = (s + g[5]) * g[6 + j];
  if (!(w > (REAL)l3 - F(1.0) && w < (REAL)h3 + F(1.0))) return o;
  int k = (int)w;
  if ((REAL)k > w) k = k - 1;
  REAL f = w - (REAL)k, wa = F(1.0) - f, wb = f;
  int ka = k, kb = k + 1;
  if (k < l3) {
    ka = l3;
    kb = l3;
    wa = f;
    wb = F(0.0);
  }
  if (k >= h3) {
    ka = h3;
    kb = h3;
    wb = F(0.0);
  }
  REAL r = F(0.0), u = x;
  if (rz) {
    r = KSQRT(x * x + y * y);
    u = r;
  }
  GX a = eng_gidx(u * g[6], (int)g[9], (int)g[10]), b;
  b.i = 0;
  b.f = F(0.0);
  b.ok = 1;
  if (!rz) b = eng_gidx(y * g[7], (int)g[11], (int)g[12]);
  if (!a.ok || !b.ok) {
    o.ok = 0;
    return o;
  }
  REAL cs = F(1.0), sn = F(0.0);
  if (g[18] > F(0.5)) {
    SC q = eng_sincos((g[15] + g[16] * s) - g[17] * zb);
    cs = q.c;
    sn = q.s;
  }
  V6 t;
  for (int c = 0; c < 6; c++)
    t.v[c] = F(0.0);
  int d1 = na, d2 = na * n1, d3 = rz ? na * n1 : na * n1 * n2;
  int p0 = 32 + na * (a.i - (int)g[9]) + (rz ? 0 : d2 * (b.i - (int)g[11])), pa = p0 + d3 * (ka - l3), pb = p0 + d3 * (kb - l3);
  REAL fr = (F(2.0) * (REAL)a.i * a.f + a.f * a.f) / (F(2.0) * (REAL)a.i + F(1.0));
  for (int c = 0; c < na; c++) {
    int code = (int)g[20 + c], m = code / 2;
    REAL q = (rz && m % 3 == 2) ? fr : a.f;
    REAL v0 = wa * g[pa + c] + wb * g[pb + c], v1 = wa * g[pa + d1 + c] + wb * g[pb + d1 + c], e = v0 + q * (v1 - v0);
    if (!rz) {
      v0 = wa * g[pa + d2 + c] + wb * g[pb + d2 + c];
      v1 = wa * g[pa + d2 + d1 + c] + wb * g[pb + d2 + d1 + c];
      e = e + b.f * ((v0 + q * (v1 - v0)) - e);
    }
    t.v[m] = t.v[m] + e * (code % 2 == 0 ? cs : sn);
  }
  if (rz) {
    REAL ir = r > F(0.0) ? F(1.0) / r : F(0.0);
    t = eng_grid_rot(t, x * ir, y * ir);
  }
  for (int c = 0; c < 6; c++)
    o.v.v[c] = o.v.v[c] + t.v[c];
  return o;
}

/* Outside of an aperture at s: ap_out in bunch_engine_kern.inc. */
KDEV REAL eng_wall_r(KCBUF q, REAL ct, REAL st) {
  if (q[3] == q[4]) return q[3];
  REAL a = q[4] * ct, b = q[3] * st;
  return q[3] * q[4] / KSQRT(a * a + b * b);
}
KDEV int eng_ap_out(KCBUF p, REAL x0, REAL y0, REAL s) {
  int n = (int)p[0], o = 1;
  for (int ia = 0; ia < n; ia++) {
    KCBUF a = p + o;
    o = o + (int)a[1];
    REAL x = a[2] * x0 + a[3] * y0 + a[4], y = a[5] * x0 + a[6] * y0 + a[7];
    if (a[0] < F(1.5)) {
      if (x < -a[8] || x > a[9] || y < -a[10] || y > a[11]) return 1;
    } else if (a[0] < F(2.5)) {
      REAL u = x * a[8], v = y * a[9];
      if (!(u * u + v * v < F(1.0))) return 1;
    } else {
      KCBUF q = a + 9;
      int k1 = 0, k3 = (int)a[8] - 1;
      REAL f = F(0.0);
      if (s <= q[0])
        k3 = 0;
      else if (s >= q[5 * k3])
        k1 = k3;
      else {
        while (k3 > k1 + 1) {
          int k2 = (k1 + k3) / 2;
          if (s < q[5 * k2])
            k3 = k2;
          else
            k1 = k2;
        }
        if (q[5 * k3] > q[5 * k1]) f = (s - q[5 * k1]) / (q[5 * k3] - q[5 * k1]);
      }
      KCBUF q1 = q + 5 * k1;
      KCBUF q2 = q + 5 * k3;
      REAL dx = x - (q1[1] + f * (q2[1] - q1[1])), dy = y - (q1[2] + f * (q2[2] - q1[2])), r = KSQRT(dx * dx + dy * dy);
      REAL ct = F(1.0), st = F(0.0);
      if (r > F(0.0)) {
        ct = dx / r;
        st = dy / r;
      }
      REAL r1 = eng_wall_r(q1, ct, st), r2 = eng_wall_r(q2, ct, st);
      if (r > r1 + f * (r2 - r1)) return 1;
    }
  }
  return 0;
}
KDEV P6 eng_wall(P6 o, SL sl, KCBUF p) {
  if (o.al > F(0.0) && eng_ap_out(p, o.x, o.y, sl.c[0])) o.al = F(0.0);
  return o;
}

KDEV GF eng_rk_field(KCBUF a, REAL x, REAL y, REAL s, REAL zb, REAL on) {
  V6 v;
  REAL kr = a[10], ki = a[11];
  for (int n = 4; n >= 0; n--) {
    REAL t = kr * x - ki * y + a[2 * n];
    ki = kr * y + ki * x + a[2 * n + 1];
    kr = t;
  }
  v.v[0] = ki;
  v.v[1] = kr;
  v.v[2] = a[12];
  v.v[3] = a[14];
  v.v[4] = a[15];
  v.v[5] = a[16];
  int o = 24, nm = (int)a[13];
  for (int im = 0; im < nm; im++) {
    v = eng_gg(a + o, x - a[o + 5], y - a[o + 6], s + a[o + 7], v);
    o = o + (int)a[o + 10];
  }
  if (a[17] > F(0.5) && on > F(0.5)) v = eng_rf_field(a + (int)a[18], (int)a[17], x, y, s, zb, v);
  GF r;
  r.v = v;
  r.ok = 1;
  o = (int)a[20];
  nm = (int)a[19];
  for (int im = 0; im < nm; im++) {
    r = eng_grid(a + o, x, y, s, zb, r);
    o = o + (int)a[o + 1];
  }
  return r;
}

KDEV KV eng_rk_kvec(KCBUF a, SL sl, W6 w, REAL s) {
  KV r;
  for (int k = 0; k < 8; k++)
    r.d[k] = F(0.0);
  REAL rel = F(1.0) + w.w[5], ri = F(1.0) / rel, vx = w.w[1] * ri, vy = w.w[3] * ri, v2 = vx * vx + vy * vy;
  r.steep = 0;
  REAL dbr = eng_dbeta_rel(w.w[5], sl.c[3]), ib = F(1.0) / (F(1.0) + dbr);
  GF gf = eng_rk_field(a, w.w[0], w.w[2], s, w.w[4] * ib, sl.c[18]);
  V6 f6 = gf.v;
  r.ok = gf.ok;
  if (!r.ok) return r;
  r.ok = !(v2 > F(0.99999999));
  r.steep = !r.ok;
  if (!r.ok) return r;
  REAL vz = KSQRT(F(1.0) - v2), vi = F(1.0) / vz, dh = w.w[0] * sl.c[4], f = (F(1.0) + dh) * vi, so = -v2 / (F(1.0) + vz);
  REAL zr = dbr + (so - dh) * vi;
  r.d[0] = vx * f;
  r.d[1] = (f6.v[3] * ib + (vy * f6.v[2] - vz * f6.v[1])) * f + sl.c[4] * (w.w[5] + rel * so - dh);
  r.d[2] = vy * f;
  r.d[3] = (f6.v[4] * ib + (vz * f6.v[0] - vx * f6.v[2])) * f;
  r.d[5] = (f6.v[3] * vx + f6.v[4] * vy + f6.v[5] * vz) * f * ib;
  r.d[4] = zr + sl.c[3] * r.d[5] / (rel * (rel * rel + sl.c[3])) * w.w[4];
  r.d[6] = f * ib;
  r.d[7] = zr * ib;
  return r;
}

KDEV W6 eng_rk_xfer(SL sl, W6 w, KV e, REAL ads, REAL dbr0, REAL ib0) {
  W6 t;
  t.w[0] = w.w[0] + e.d[0];
  t.w[1] = w.w[1] + e.d[1];
  t.w[2] = w.w[2] + e.d[2];
  t.w[3] = w.w[3] + e.d[3];
  t.w[5] = w.w[5] + e.d[5];
  REAL dbrs = eng_dbeta_rel(t.w[5], sl.c[3]);
  t.w[4] = w.w[4] + w.w[4] * (dbrs - dbr0) * ib0 + (F(1.0) + dbrs) * (e.d[7] + sl.c[5] * ads);
  return t;
}

KDEV RKS eng_rk_step(KCBUF a, SL sl, W6 w, W6 lo, REAL s, REAL ds) {
  const REAL a2 = F(0.2), a3 = F(0.3), a4 = F(0.6), a5 = F(1.0), a6 = F(0.875), b21 = F(0.2), b31 = F(3.0) / F(40.0),
             b32 = F(9.0) / F(40.0), b41 = F(0.3), b42 = F(-0.9), b43 = F(1.2), b51 = F(-11.0) / F(54.0), b52 = F(2.5),
             b53 = F(-70.0) / F(27.0), b54 = F(35.0) / F(27.0), b61 = F(1631.0) / F(55296.0), b62 = F(175.0) / F(512.0),
             b63 = F(575.0) / F(13824.0), b64 = F(44275.0) / F(110592.0), b65 = F(253.0) / F(4096.0), c1 = F(37.0) / F(378.0),
             c3 = F(250.0) / F(621.0), c4 = F(125.0) / F(594.0), c6 = F(512.0) / F(1771.0), dc1 = c1 - F(2825.0) / F(27648.0),
             dc3 = c3 - F(18575.0) / F(48384.0), dc4 = c4 - F(13525.0) / F(55296.0), dc5 = F(-277.0) / F(14336.0),
             dc6 = c6 - F(0.25);
  RKS r;
  KV d1, d2, d3, d4, d5, d6, e;
  W6 t;
  for (int k = 0; k < 6; k++) {
    r.wn[k] = w.w[k];
    r.lon[k] = lo.w[k];
  }
  for (int k = 0; k < 7; k++) {
    r.er[k] = F(0.0);
    r.sc[k] = F(0.0);
  }
  REAL dbr0 = eng_dbeta_rel(w.w[5], sl.c[3]), ib0 = F(1.0) / (F(1.0) + dbr0);
  d1 = eng_rk_kvec(a, sl, w, s);
  r.ok = d1.ok;
  r.steep = d1.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = b21 * ds * d1.d[k];
  t = eng_rk_xfer(sl, w, e, a2 * ds, dbr0, ib0);
  d2 = eng_rk_kvec(a, sl, t, s + a2 * ds);
  r.ok = d2.ok;
  r.steep = d2.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = ds * (b31 * d1.d[k] + b32 * d2.d[k]);
  t = eng_rk_xfer(sl, w, e, a3 * ds, dbr0, ib0);
  d3 = eng_rk_kvec(a, sl, t, s + a3 * ds);
  r.ok = d3.ok;
  r.steep = d3.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = ds * (b41 * d1.d[k] + b42 * d2.d[k] + b43 * d3.d[k]);
  t = eng_rk_xfer(sl, w, e, a4 * ds, dbr0, ib0);
  d4 = eng_rk_kvec(a, sl, t, s + a4 * ds);
  r.ok = d4.ok;
  r.steep = d4.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = ds * (b51 * d1.d[k] + b52 * d2.d[k] + b53 * d3.d[k] + b54 * d4.d[k]);
  t = eng_rk_xfer(sl, w, e, a5 * ds, dbr0, ib0);
  d5 = eng_rk_kvec(a, sl, t, s + a5 * ds);
  r.ok = d5.ok;
  r.steep = d5.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = ds * (b61 * d1.d[k] + b62 * d2.d[k] + b63 * d3.d[k] + b64 * d4.d[k] + b65 * d5.d[k]);
  t = eng_rk_xfer(sl, w, e, a6 * ds, dbr0, ib0);
  d6 = eng_rk_kvec(a, sl, t, s + a6 * ds);
  r.ok = d6.ok;
  r.steep = d6.steep;
  if (!r.ok) return r;
  for (int k = 0; k < 8; k++)
    e.d[k] = ds * (c1 * d1.d[k] + c3 * d3.d[k] + c4 * d4.d[k] + c6 * d6.d[k]);
  for (int k = 0; k < 6; k++) { /* rk_xfer_c */
    if (k == 4) continue;
    REAL y = e.d[k] + lo.w[k];
    r.wn[k] = w.w[k] + y;
    REAL bb = r.wn[k] - w.w[k];
    r.lon[k] = (w.w[k] - (r.wn[k] - bb)) + (y - bb);
  }
  REAL dbrs = eng_dbeta_rel(r.wn[5], sl.c[3]);
  REAL y = w.w[4] * (dbrs - dbr0) * ib0 + (F(1.0) + dbrs) * (e.d[7] + sl.c[5] * ds) + lo.w[4];
  r.wn[4] = w.w[4] + y;
  REAL bb = r.wn[4] - w.w[4];
  r.lon[4] = (w.w[4] - (r.wn[4] - bb)) + (y - bb);
  for (int k = 0; k < 7; k++) {
    r.er[k] = ds * (dc1 * d1.d[k] + dc3 * d3.d[k] + dc4 * d4.d[k] + dc5 * d5.d[k] + dc6 * d6.d[k]);
    REAL q = ds * d1.d[k];
    r.sc[k] = q < F(0.0) ? -q : q;
  }
  return r;
}

KDEV REAL eng_abs(REAL x) {
  return x < F(0.0) ? -x : x;
}
KDEV REAL eng_pow_m5(REAL x) {
  REAL r8 = KSQRT(KSQRT(KSQRT(x))), y = F(1.0) / (r8 * KSQRT(r8));
  for (int j = 0; j < 5; j++)
    y = y * (F(6.0) - x * (y * y) * (y * y) * y) * F(0.2);
  return y;
}

KDEV P6 eng_rk(P6 o, SL sl, KCBUF a) {
  const REAL safety = F(0.9), err_con = F(1.89e-4), tiny = F(1.0e-30), tol_floor = F(RKTOL) * REAL_EPS,
             abs_floor = F(RKABS) * REAL_EPS, abs_z = F(1.0e9) * abs_floor * sl.c[16],
             ds_most = F(RKSTEP) * REAL_EPS * sl.c[6], ds_floor = ds_most < F(5.0e-4) ? ds_most : F(5.0e-4); /* see rk_blk */
  if (!(o.al > F(0.0))) return o;
  W6 w;
  w.w[0] = o.x;
  w.w[1] = o.px;
  w.w[2] = o.y;
  w.w[3] = o.py;
  w.w[4] = o.z;
  w.w[5] = o.pz;
  W6 lo;
  for (int k = 0; k < 6; k++)
    lo.w[k] = F(0.0);
  int nstop = (int)a[22], istop = 0;
  KCBUF stop = a + (int)a[23];
  REAL se = sl.c[2];
  REAL s = sl.c[0], dsn = sl.c[1], dsv = F(0.0), em = F(0.0), ds = F(0.0), dst = F(0.0);
  int nmax = (int)sl.c[13], fixed = sl.c[7] < F(0.5), alive = 1, done = 0;
  int apert = a[21] > F(0.5);
  KCBUF ap = a + (int)a[21];
  for (int n = 1; n <= nmax + 1; n++) {
    while (!(s - se < -sl.c[14])) {
      if (istop == nstop) {
        done = 1;
        break;
      }
      s = stop[2 * istop];
      se = stop[2 * istop + 1];
      istop++; /* on to the next stretch */
    }
    if (done || n > nmax) break;
    ds = dsn;
    int hard = 0;
    if (s + ds - se > F(0.0)) {
      hard = 1;
      dsv = ds;
      ds = se - s - F(0.5) * sl.c[14];
    }
    REAL dtry = ds;
    RKS r;
    for (int it = 1; it <= 400; it++) {
      r = eng_rk_step(a, sl, w, lo, s, ds);
      if (!r.ok) {
        if (ds < (r.steep ? sl.c[12] : F(1e-3)) || fixed) {
          alive = 0;
          break;
        }
        dst = ds / F(10.0);
      } else if (fixed) {
        break;
      } else {
        REAL sn = KSQRT(eng_abs(sl.c[10] / ds)), tol = sl.c[8] > tol_floor ? sl.c[8] : tol_floor, rel = tol / sn,
             ab = (sl.c[9] > abs_floor ? sl.c[9] : abs_floor) / sn;
        em = F(0.0);
        for (int k = 0; k < 6; k++) {
          REAL q = eng_abs(r.er[k] / ((eng_abs(w.w[k]) + r.sc[k] + tiny) * rel + ab));
          em = em > q ? em : q;
        }
        REAL q = eng_abs(r.er[6] / ((sl.c[16] + r.sc[6] + tiny) * rel + (sl.c[17] > abs_z ? sl.c[17] : abs_z) / sn));
        em = em > q ? em : q;
        REAL r1 = F(1.0) + r.wn[5];
        if (em <= F(1.0) || (eng_abs(ds) <= ds_floor && em < F(1e30) &&
                             F(2.0) * (r.wn[1] * r.wn[1] + r.wn[3] * r.wn[3]) < r1 * r1))
          break;
        dst = safety * ds / KSQRT(KSQRT(em));
      }
      REAL m1 = eng_abs(dst), m2 = F(0.1) * eng_abs(ds), mm = m1 > m2 ? m1 : m2;
      if (r.ok && eng_abs(ds) > ds_floor && mm < ds_floor) mm = ds_floor;
      ds = ds < F(0.0) ? -mm : mm;
      if (s + ds == s || it == 400) {
        alive = 0;
        break;
      }
    }
    if (!alive) break;
    if (fixed)
      dsn = sl.c[1];
    else if (em > err_con && em <= F(1.0))
      dsn = safety * ds * eng_pow_m5(em);
    else
      dsn = F(5.0) * ds;
    W6 wo = w;
    REAL so = s;
    s = s + ds;
    for (int k = 0; k < 6; k++) {
      w.w[k] = r.wn[k];
      lo.w[k] = r.lon[k];
    }
    if (apert && eng_ap_out(ap, w.w[0], w.w[2], s)) { /* back to where the chord of the step meets the wall */
      REAL t0 = F(0.0), t1 = F(1.0);
      if (!(n == 1 && eng_ap_out(ap, wo.w[0], wo.w[2], so))) {
        for (int j = 0; j < 20; j++) {
          REAL t = F(0.5) * (t0 + t1);
          if (eng_ap_out(ap, wo.w[0] + t * (w.w[0] - wo.w[0]), wo.w[2] + t * (w.w[2] - wo.w[2]), so + t * (s - so)))
            t1 = t;
          else
            t0 = t;
        }
      }
      for (int k = 0; k < 6; k++)
        w.w[k] = wo.w[k] + t1 * (w.w[k] - wo.w[k]);
      s = so + t1 * (s - so);
      alive = 0;
      break;
    }
    REAL rp1 = F(1.0) + w.w[5];
    if (eng_abs(w.w[0]) > sl.c[15] || eng_abs(w.w[2]) > sl.c[15] || rp1 < F(0.0) ||
        w.w[1] * w.w[1] + w.w[3] * w.w[3] - rp1 * rp1 > F(0.0)) {
      alive = 0;
      break;
    }
    if (hard && eng_abs(dsn) >= eng_abs(dtry)) {
      REAL m1 = eng_abs(dsv), m2 = eng_abs(dsn);
      dsn = m1 > m2 ? m1 : m2;
    }
    if (s + dsn - sl.c[6] > F(0.0)) {
      dsn = sl.c[6] - s;
      hard = 1;
    }
    if (eng_abs(dsn) < sl.c[11]) dsn = sl.c[11];
    if (!hard && eng_abs(dtry) < sl.c[12]) break;
  }
  if (!done) alive = 0;
  o.x = w.w[0];
  o.px = w.w[1];
  o.y = w.w[2];
  o.py = w.w[3];
  o.z = w.w[4];
  o.pz = w.w[5];
  if (!alive) { /* how far along the element it got */
    o.al = -(F(0.9) * (s / sl.c[6]));
    if (!(o.al > F(-0.9))) o.al = F(-0.9);
    if (o.al > F(0.0)) o.al = F(0.0);
  }
  return o;
}

KDEV P6 eng_akick(P6 o, SL sl, KCBUF a) {
  if (!(o.al > F(0.0))) return o;
  V6 v = eng_rk_field(a, o.x, o.y, sl.c[1], F(0.0), F(0.0)).v;
  o.px = o.px - sl.c[0] * v.v[0];
  o.py = o.py - sl.c[0] * v.v[1];
  return o;
}

KDEV P6 eng_cavedge(P6 o, SL sl, KCBUF a) {
  if (!(o.al > F(0.0))) return o;
  REAL ib = F(1.0) / (F(1.0) + eng_dbeta_rel(o.pz, sl.c[2]));
  V6 v = eng_rk_field(a, o.x, o.y, sl.c[1], o.z * ib - sl.c[3], F(1.0)).v;
  o.px = o.px - sl.c[0] * v.v[5] * o.x;
  o.py = o.py - sl.c[0] * v.v[5] * o.y;
  return o;
}

KDEV P6 eng_eref(P6 o, SL sl) {
  if (o.al > F(0.0)) {
    o.px = o.px * sl.c[0];
    o.py = o.py * sl.c[0];
    o.pz = o.pz * sl.c[0] + sl.c[1];
  }
  return o;
}

KDEV P6 eng_solf(P6 o, SL sl) {
  if (o.al > F(0.0)) {
    REAL px = o.px + sl.c[0] * o.y;
    o.py = o.py - sl.c[0] * o.x;
    o.px = px;
  }
  return o;
}

KDEV P6 eng_push(P6 o, SL s, KCBUF aux, unsigned pid, int seed) {
  int ns = s.n_step > 1 ? s.n_step : 1;
  for (int j = 0; j < ns; j++) {
    switch (s.kind) {
    case 1:
      o = eng_drift(o, s);
      break;
    case 2:
      o = eng_quad(o, s);
      break;
    case 3:
      o = eng_sol(o, s);
      break;
    case 4:
      o = eng_bend(o, s);
      break;
    case 6:
      o = eng_hedge(o, s);
      break;
    case 7:
      o = eng_sedge(o, s);
      break;
    case 13:
      o = eng_rfkick(o, s);
      break;
    case 5:
      o = eng_bfringe(o, s);
      break;
    case 8:
      o = eng_bendk(o, s);
      break;
    case 11:
      o = eng_cfringe(o, s);
      break;
    case 20:
      o = eng_misalign(o, s);
      break;
    case 21:
      o = eng_tilt(o, s);
      break;
    case 22:
      o = eng_mult(o, s);
      break;
    case 23:
      o = eng_patch(o, s);
      break;
    case 24:
      o = eng_multn(o, s, aux + s.ia);
      break;
    case 25:
      o = eng_k0l(o, s);
      break;
    case 30:
      o = eng_wig(o, s);
      break;
    case 40:
      o = eng_rad(o, aux + s.ia, aux, pid, s.ib, seed);
      break;
    case 41:
      o = eng_aper(o, s);
      break;
    case 42:
      o = eng_wall(o, s, aux + s.ia);
      break;
    case 14:
      o = eng_solf(o, s);
      break;
    case 60:
      o = eng_rk(o, s, aux + s.ia);
      break;
    case 61:
      o = eng_akick(o, s, aux + s.ia);
      break;
    case 62:
      o = eng_cavedge(o, s, aux + s.ia);
      break;
    case 17:
      o = eng_cavity(o, s, aux + s.ia);
      break;
    case 16:
      o = eng_xfringe(o, s);
      break;
    case 15:
      o = eng_eref(o, s);
      break;
    default:
      break;
    }
  }
  if (s.lim > F(0.0) && o.al > F(0.0)) { /* orbit_too_large */
    REAL rel = F(1.0) + o.pz;
    if (!(eng_abs(o.x) <= s.lim && eng_abs(o.y) <= s.lim && o.px * o.px + o.py * o.py <= rel * eng_abs(rel))) o.al = F(0.0);
  }
  return o;
}

/* The bin and the linear weight of one particle, shared by the deposit and the kick. */
KDEV BIN eng_bin(REAL z, REAL al, REAL zmin, REAL inv, int nb) {
  BIN b;
  b.i = -1;
  b.f = F(0.0);
  REAL t = (z - zmin) * inv;
  if (al > F(0.0) && t >= F(0.0) && t < (REAL)(nb - 1)) {
    b.i = (int)t;
    b.f = t - (REAL)b.i;
  }
  return b;
}
/* update_beta_after_pz_kick: the relative change of beta (and of z) when pz changes by dk. */
KDEV REAL eng_dbeta_kick(REAL pz, REAL dk, REAL mr2) {
  REAL p = F(1.0) + pz, eps = dk / p, g = eps * (F(2.0) + eps), e2 = p * p + mr2;
  REAL s = KSQRT(F(1.0) + g * (p * p) / e2);
  return g * (mr2 / e2) / (s * (F(1.0) + eps + s));
}
/* The longitudinal position a host mesh uses: z (mode 0), z / beta (1), z - dct * beta (2). */
KDEV REAL eng_zpos(REAL z, REAL pz, int mode, REAL mr2, REAL dct) {
  REAL p = F(1.0) + pz, e = KSQRT(p * p + mr2), q = z;
  if (mode == 1) q = z * (e / p);
  if (mode == 2) q = z - dct * (p / e);
  return q;
}
/* The part of a unit triangle of full width h centred at u that lies in the bin [b-1, b] (bin units). */
KDEV REAL eng_tri(REAL u, REAL h, REAL b) {
  REAL u0 = u - h / F(2.0), u1 = u + h / F(2.0), ih2 = F(2.0) / (h * h), ov = F(0.0);
  REAL a1 = u0 > b - F(1.0) ? u0 : b - F(1.0), a2 = u < b ? u : b;
  if (a2 > a1) ov = ((a2 - u0) * (a2 - u0) - (a1 - u0) * (a1 - u0)) * ih2;
  a1 = u > b - F(1.0) ? u : b - F(1.0);
  a2 = u1 < b ? u1 : b;
  if (a2 > a1) ov = ov + ((a1 - u1) * (a1 - u1) - (a2 - u1) * (a2 - u1)) * ih2;
  return ov;
}
/* A point on a 3D mesh of n nodes a side: lower node index and the weight of the upper node, clamped
 * to the mesh. */
typedef struct {
  int i;
  REAL f;
} NODE;
KDEV NODE eng_node(REAL t, int n) {
  NODE q;
  int i = (int)t;
  if (i > n - 2) i = n - 2;
  if (i < 0) i = 0;
  REAL f = t - (REAL)i;
  if (f < F(0.0)) f = F(0.0);
  if (f > F(1.0)) f = F(1.0);
  q.i = i;
  q.f = f;
  return q;
}
/* apply_fft_3d_kicks for one particle. e = field at the particle times step / p0c; g2i = 1 / gamma^2. */
KDEV P6 eng_kick3(P6 o, REAL e0, REAL e1, REAL e2, REAL g2i, REAL mr2) {
  REAL p = F(1.0) + o.pz, ib = KSQRT(p * p + mr2) / p;
  REAL pz0 = F(1.0) + eng_sqrt_one(o.pz * (F(2.0) + o.pz) - o.px * o.px - o.py * o.py);
  o.px = o.px + e0 * g2i * ib;
  o.py = o.py + e1 * g2i * ib;
  REAL ef = e2 * ib, a2 = ef * ef + F(2.0) * ef * pz0;
  REAL dk = a2 / (KSQRT(p * p + a2) + p);
  o.z = o.z + o.z * eng_dbeta_kick(o.pz, dk, mr2);
  o.pz = o.pz + dk;
  return o;
}
#endif
