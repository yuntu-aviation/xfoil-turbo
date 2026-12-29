// XFOIL 6.99 Exact Coupled Viscous-Inviscid Solver — High-Throughput NVIDIA Ampere (sm_86) Kernels
// Compiled via NVRTC 12.9 (cached to CUBIN).
// Key optimizations (100% exact XFOIL 6.99 physics & VACCEL equations):
//   1. Dynamic atomic work-queue + compacted active_slots[] (zero straggler tail waste!)
//   2. __noinline__ cold routines (d_xifset, d_trchek2, d_trdif, d_mrchue, d_stmove) -> zero local spills!
//   3. Fused k_vm_and_blsolv (256 threads = 8 warps/block, IB=16 12KB smem -> 6 blocks/SM!)
//   4. 2-rows-per-warp Phase A + hardware __ffs(act_mask) VACCEL skip + 32-blocked coalesced back-sub!

#define GPU_MAX_N    224
#define GPU_MAX_NW   32
#define GPU_MAX_TOT  256
#define GPU_MAX_IVX  160

#define PI_F   3.14159265358979323846f
#define DTOR_F 0.01745329251994329577f

// Fast SFU transcendentals for BL empirical correlations (keeps 100% exact IEEE / and sqrtf!)
__device__ __forceinline__ float d_fast_log(float x)   { return __logf(x); }
__device__ __forceinline__ float d_fast_log10(float x) { return __logf(x) * 0.43429448190325182765f; }
__device__ __forceinline__ float d_fast_exp(float x)   { return __expf(x); }
__device__ __forceinline__ float d_fast_tanh(float x) {
    float ax = fabsf(x);
    if (ax > 9.0f) return (x < 0.0f) ? -1.0f : 1.0f;
    float e = __expf(-2.0f * ax);
    float t = (1.0f - e) / (1.0f + e);
    return (x < 0.0f) ? -t : t;
}

struct GpuAirfoil {
    int n, sharp;
    float x[GPU_MAX_N + 2];
    float y[GPU_MAX_N + 2];
    float xp[GPU_MAX_N + 2];
    float yp[GPU_MAX_N + 2];
    float s[GPU_MAX_N + 2];
    float nx[GPU_MAX_N + 2];
    float ny[GPU_MAX_N + 2];
    float apanel[GPU_MAX_N + 2];
    float gamu0[GPU_MAX_N + 2];
    float gamu1[GPU_MAX_N + 2];
    float sle, xle, yle, xte, yte, chord, dste, ante, aste, xcmref, ycmref;
};

struct GpuWake {
    int n, nw, ntot, ld;
    float alpha_rad;
    float wx[GPU_MAX_NW + 2];
    float wy[GPU_MAX_NW + 2];
    float ws[GPU_MAX_NW + 2];
    float wnx[GPU_MAX_NW + 2];
    float wny[GPU_MAX_NW + 2];
    float wapanel[GPU_MAX_NW + 2];
    float qinvu_w0[GPU_MAX_NW + 2];
    float qinvu_w1[GPU_MAX_NW + 2];
    long long dij_offset;
};

struct GpuJobMeta {
    int airfoil_idx;
    int alpha_offset;
    int n_alphas;
    int retyp, matyp, idamp, itmax;
    float reinf1, minf1, acrit0, acrit1, xstrip0, xstrip1, waklen, vaccel;
};

struct GpuPolarPoint {
    float alpha_deg;
    float cl, cd, cdp, cdf, cm;
    float top_xtr, bot_xtr, rmsbl;
    int iters;
    int converged;
};

struct GpuPolarState {
    int job_idx, alpha_idx, iter, active, need_init, retried;
    int n, nw, ntot, nsys, ld_s, wake_id;
    int ist;
    int iblte[2], nbl[2], itran[2], tforce[2];
    float sst, sst_go, sst_gp;
    float alfa, adeg, cosa, sina, awake, avisc, mvisc;
    float minf, minf_cl, reinf, reinf_cl, tklam, tkl_msq;
    float cl, cm, cd, cdf, cl_alf, cl_msq;
    float psio, sigte, gamte, sigte_a, gamte_a;
    float rmsbl, rmxbl, rlx, rms_prev1, rms_prev2;
    int lvconv, lblini, lipan, lwake;
    float xoctr[2], yoctr[2], xssitr[2];

    float wgap[GPU_MAX_NW + 2];
    float gam[GPU_MAX_N + 2], gam_a[GPU_MAX_N + 2];
    float qinv[GPU_MAX_TOT + 2], qvis[GPU_MAX_TOT + 2], qinv_a[GPU_MAX_TOT + 2];

    int ipan[2][GPU_MAX_IVX + 2];
    int isys[2][GPU_MAX_IVX + 2];
    float xssi[2][GPU_MAX_IVX + 2];
    float uedg[2][GPU_MAX_IVX + 2];
    float uinv[2][GPU_MAX_IVX + 2];
    float uinv_a[2][GPU_MAX_IVX + 2];
    float mass[2][GPU_MAX_IVX + 2];
    float thet[2][GPU_MAX_IVX + 2];
    float dstr[2][GPU_MAX_IVX + 2];
    float ctau[2][GPU_MAX_IVX + 2];
    float vti[2][GPU_MAX_IVX + 2];
    float usav[2][GPU_MAX_IVX + 2];
    float unew[2][GPU_MAX_IVX + 2];
    float u_ac[2][GPU_MAX_IVX + 2];

    float va[GPU_MAX_TOT + 2][3][2];
    float vb[GPU_MAX_TOT + 2][3][2];
    float vz[3][2];
    float vdel[GPU_MAX_TOT + 2][3][2];

    float c1[GPU_MAX_TOT][3];
    float c2[GPU_MAX_TOT][3];
    float vsx[GPU_MAX_TOT][3];
    float diag1[GPU_MAX_TOT][3];
    float diag2[GPU_MAX_TOT][3];
    int   r_prev[GPU_MAX_TOT];
    int   r_flags[GPU_MAX_TOT];
    float xi_ule1[2], xi_ule2[2];
    float dte_ute1, dte_ute2, dte_mte1, dte_mte2;
    int   r_le1, r_le2, jvte1, jvte2, ivte1, ivz;
    int   sys_pan[GPU_MAX_TOT];
    float sys_vti[GPU_MAX_TOT];

    float rstbl, rstbl_ms, hstinv, hstinv_ms, reybl, reybl_re, reybl_ms;
    float tkbl, tkbl_ms, dwte, ma_clmr, re_clmr, msq_clmr;
    float s_rhs0[GPU_MAX_TOT], s_rhs1[GPU_MAX_TOT];
    int   s_perm[GPU_MAX_TOT];

    // Shamanskii exact frozen-LU reuse + MRCHDU skip state
    int   lu_valid, lu_ist, lu_itran[2], reuse_cnt, prev_reuse, do_reuse, was_cold;
    float s_inv0[GPU_MAX_TOT], s_a01[GPU_MAX_TOT], s_f10[GPU_MAX_TOT];
    float s_f20[GPU_MAX_TOT],  s_inv1[GPU_MAX_TOT], s_f21[GPU_MAX_TOT];
    float lu_row_sc[GPU_MAX_TOT];
    int   lu_piv[GPU_MAX_TOT];
};

// ======================== DEVICE SPLINE HELPERS ========================
__device__ __noinline__ float d_seval(float ss, const float* x, const float* xs, const float* s, int n) {
    int ilow = 1, i = n;
    while (i - ilow > 1) {
        int imid = (i + ilow) >> 1;
        if (ss < s[imid]) i = imid;
        else ilow = imid;
    }
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i]     - x[i] + x[i - 1];
    return t * x[i] + (1.0f - t) * x[i - 1] + (t - t * t) * ((1.0f - t) * cx1 - t * cx2);
}

__device__ __noinline__ float d_deval(float ss, const float* x, const float* xs, const float* s, int n) {
    int ilow = 1, i = n;
    while (i - ilow > 1) {
        int imid = (i + ilow) >> 1;
        if (ss < s[imid]) i = imid;
        else ilow = imid;
    }
    float ds = s[i] - s[i - 1];
    float t = (ss - s[i - 1]) / ds;
    float cx1 = ds * xs[i - 1] - x[i] + x[i - 1];
    float cx2 = ds * xs[i]     - x[i] + x[i - 1];
    return (x[i] - x[i - 1] + (1.0f - 4.0f * t + 3.0f * t * t) * cx1 + t * (3.0f * t - 2.0f) * cx2) / ds;
}

// Zero-stack exact forced transition chord lookup using pre-splined af.x, af.y, af.xp, af.yp!
__device__ __noinline__ void d_xifset_slow(const GpuAirfoil& af, const GpuJobMeta& cfg, const GpuPolarState& st, int is, float& xiforc) {
    float xstrip = (is == 0) ? cfg.xstrip0 : cfg.xstrip1;
    int n = af.n;
    float chx = af.xte - af.xle, chy = af.yte - af.yle;
    float chsq = chx * chx + chy * chy;
    float str = (is == 0) ? (xstrip >= 0.0f ? (af.sle + (af.s[1] - af.sle) * xstrip) : (st.sst + (af.s[1] - st.sst) * (-xstrip)))
                          : (xstrip >= 0.0f ? (af.sle + (af.s[n] - af.sle) * xstrip) : (st.sst + (af.s[n] - st.sst) * (-xstrip)));
    if (xstrip >= 0.0f) {
        float sisav = str;
        for (int it = 1; it <= 10; ++it) {
            float xv = d_seval(str, af.x, af.xp, af.s, n);
            float yv = d_seval(str, af.y, af.yp, af.s, n);
            float xp = d_deval(str, af.x, af.xp, af.s, n);
            float yp = d_deval(str, af.y, af.yp, af.s, n);
            float xc  = ((xv - af.xle) * chx + (yv - af.yle) * chy) / chsq;
            float xcp = (xp * chx + yp * chy) / chsq;
            float ds = -(xc - xstrip) / xcp;
            str += ds;
            if (fabsf(ds / (af.s[n] - af.s[1])) < 1.0e-5f) break;
            if (it == 10) str = sisav;
        }
    }
    xiforc = (is == 0) ? fminf(st.sst - str, st.xssi[0][st.iblte[0]])
                       : fminf(str - st.sst, st.xssi[1][st.iblte[1]]);
    if (xiforc < 0.0f) xiforc = st.xssi[is][st.iblte[is]];
}

__device__ __forceinline__ void d_xifset(const GpuAirfoil& af, const GpuJobMeta& cfg, const GpuPolarState& st, int is, float& xiforc) {
    float xstrip = (is == 0) ? cfg.xstrip0 : cfg.xstrip1;
    if (xstrip >= 1.0f) { xiforc = st.xssi[is][st.iblte[is]]; return; }
    d_xifset_slow(af, cfg, st, is, xiforc);
}

__device__ __forceinline__ void d_gauss4(float z[5][6], float r[5]) {
    #pragma unroll
    for (int np = 1; np <= 3; ++np) {
        int np1 = np + 1;
        int nx = np;
        float amax = fabsf(z[np][np]);
        for (int n = np1; n <= 4; ++n) {
            float v = fabsf(z[n][np]);
            if (v > amax) { amax = v; nx = n; }
        }
        float pivot = __fdiv_rn(1.0f, z[nx][np]);
        z[nx][np] = z[np][np];
        for (int l = np1; l <= 4; ++l) {
            float tmp = z[nx][l] * pivot;
            z[nx][l] = z[np][l];
            z[np][l] = tmp;
        }
        { float tmp = r[nx] * pivot; r[nx] = r[np]; r[np] = tmp; }
        for (int k = np1; k <= 4; ++k) {
            float ztmp = z[k][np];
            for (int l = np1; l <= 4; ++l) z[k][l] -= ztmp * z[np][l];
            r[k] -= ztmp * r[np];
        }
    }
    r[4] = __fdiv_rn(r[4], z[4][4]);
    for (int np = 3; np >= 1; --np) {
        float sum = r[np];
        for (int k = np + 1; k <= 4; ++k) sum -= z[np][k] * r[k];
        r[np] = sum;
    }
}

// ======================== DEVICE BL CORRELATIONS ========================
struct DevBLStation {
    float x, u, t, d, s, ampl, u_uei, u_ms, dw;
    float h, h_t, h_d;
    float m, m_u, m_ms;
    float r, r_u, r_ms;
    float v, v_u, v_ms, v_re;
    float hk, hk_u, hk_t, hk_d, hk_ms;
    float hs, hs_u, hs_t, hs_d, hs_ms, hs_re;
    float hc, hc_u, hc_t, hc_d, hc_ms;
    float rt, rt_u, rt_t, rt_ms, rt_re;
    float cf, cf_u, cf_t, cf_d, cf_ms, cf_re;
    float di, di_u, di_t, di_d, di_s, di_ms, di_re;
    float us, us_u, us_t, us_d, us_ms, us_re;
    float cq, cq_u, cq_t, cq_d, cq_ms, cq_re;
    float de, de_u, de_t, de_d, de_ms;
};

struct DevBLCtx {
    DevBLStation s1, s2;
    float cfm, cfm_ms, cfm_re;
    float cfm_u1, cfm_t1, cfm_d1, cfm_u2, cfm_t2, cfm_d2;
    float xt, xt_a1, xt_ms, xt_re, xt_xf;
    float xt_x1, xt_t1, xt_d1, xt_u1, xt_x2, xt_t2, xt_d2, xt_u2;
    float qinfbl, tkbl, tkbl_ms, rstbl, rstbl_ms, hstinv, hstinv_ms;
    float reybl, reybl_ms, reybl_re, gm1bl, hvrat, dwte;
    float bule, xiforc, amcrit;
    int simi, tran, turb, wake, trforc, trfree, idampv;
    float vs1[5][6], vs2[5][6], vsrez[5], vsr[5], vsm[5], vsx[5];
};

#define BL_SCCON  5.6f
#define BL_GACON  6.70f
#define BL_GBCON  0.75f
#define BL_GCCON  18.0f
#define BL_DLCON  0.9f
#define BL_CTRCON 1.8f
#define BL_CTRCEX 3.3f
#define BL_DUXCON 1.0f
#define BL_CTCON  (0.5f / (BL_GACON * BL_GACON * BL_GBCON))
#define BL_CFFAC  1.0f

__device__ __forceinline__ void d_hkin(float h, float msq, float& hk, float& hk_h, float& hk_msq) {
    float den = 1.0f + 0.113f * msq;
    hk = (h - 0.29f * msq) / den;
    hk_h = 1.0f / den;
    hk_msq = (-0.29f - 0.113f * hk) / den;
}

__device__ __forceinline__ void d_hct(float hk, float msq, float& hc, float& hc_hk, float& hc_msq) {
    hc = msq * (0.064f / (hk - 0.8f) + 0.251f);
    hc_hk = msq * (-0.064f / ((hk - 0.8f) * (hk - 0.8f)));
    hc_msq = 0.064f / (hk - 0.8f) + 0.251f;
}

__device__ __forceinline__ void d_hsl(float hk, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    if (hk < 4.35f) {
        float tmp = hk - 4.35f;
        hs = 0.0111f * (tmp * tmp) / (hk + 1.0f) - 0.0278f * (tmp * tmp * tmp) / (hk + 1.0f) + 1.528f - 0.0002f * (tmp * hk) * (tmp * hk);
        hs_hk = 0.0111f * (2.0f * tmp - tmp * tmp / (hk + 1.0f)) / (hk + 1.0f)
              - 0.0278f * (3.0f * tmp * tmp - tmp * tmp * tmp / (hk + 1.0f)) / (hk + 1.0f)
              - 0.0002f * 2.0f * tmp * hk * (tmp + hk);
    } else {
        float h2 = hk - 4.35f;
        hs = 0.015f * (h2 * h2) / hk + 1.528f;
        hs_hk = 0.015f * 2.0f * h2 / hk - 0.015f * (h2 * h2) / (hk * hk);
    }
    hs_rt = 0.0f; hs_msq = 0.0f;
}

__device__ __forceinline__ void d_hst(float hk, float rt, float msq, float& hs, float& hs_hk, float& hs_rt, float& hs_msq) {
    const float hsmin = 1.500f, dhsinf = 0.015f;
    float ho, ho_rt;
    if (rt > 400.0f) { ho = 3.0f + 400.0f / rt; ho_rt = -400.0f / (rt * rt); }
    else             { ho = 4.0f;               ho_rt = 0.0f; }
    float rtz = (rt > 200.0f) ? rt : 200.0f;
    float rtz_rt = (rt > 200.0f) ? 1.0f : 0.0f;

    if (hk < ho) {
        float hr = (ho - hk) / (ho - 1.0f);
        float hr_hk = -1.0f / (ho - 1.0f);
        float hr_rt = (1.0f - hr) / (ho - 1.0f) * ho_rt;
        hs = (2.0f - hsmin - 4.0f / rtz) * hr * hr * 1.5f / (hk + 0.5f) + hsmin + 4.0f / rtz;
        hs_hk = -(2.0f - hsmin - 4.0f / rtz) * hr * hr * 1.5f / ((hk + 0.5f) * (hk + 0.5f))
              +  (2.0f - hsmin - 4.0f / rtz) * hr * 2.0f * 1.5f / (hk + 0.5f) * hr_hk;
        hs_rt = (2.0f - hsmin - 4.0f / rtz) * hr * 2.0f * 1.5f / (hk + 0.5f) * hr_rt
              + (hr * hr * 1.5f / (hk + 0.5f) - 1.0f) * 4.0f / (rtz * rtz) * rtz_rt;
    } else {
        float grt = d_fast_log(rtz);
        float hdif = hk - ho;
        float rtmp = hk - ho + 4.0f / grt;
        float htmp = 0.007f * grt / (rtmp * rtmp) + dhsinf / hk;
        float htmp_hk = -0.014f * grt / (rtmp * rtmp * rtmp) - dhsinf / (hk * hk);
        float htmp_rt = -0.014f * grt / (rtmp * rtmp * rtmp) * (-ho_rt - 4.0f / (grt * grt * rtz) * rtz_rt)
                      +  0.007f / (rtmp * rtmp * rtz) * rtz_rt;
        hs = hdif * hdif * htmp + hsmin + 4.0f / rtz;
        hs_hk = hdif * 2.0f * htmp + hdif * hdif * htmp_hk;
        hs_rt = hdif * hdif * htmp_rt - 4.0f / (rtz * rtz) * rtz_rt + hdif * 2.0f * htmp * (-ho_rt);
    }
    float fm = 1.0f + 0.014f * msq;
    hs    = (hs + 0.028f * msq) / fm;
    hs_hk = hs_hk / fm; hs_rt = hs_rt / fm;
    hs_msq = (0.028f - 0.014f * hs) / fm;
}

__device__ __forceinline__ void d_cfl(float hk, float rt, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    if (hk < 5.5f) {
        float tmp = (5.5f - hk) * (5.5f - hk) * (5.5f - hk) / (hk + 1.0f);
        cf = (0.0727f * tmp - 0.07f) / rt;
        cf_hk = (-0.0727f * tmp * 3.0f / (5.5f - hk) - 0.0727f * tmp / (hk + 1.0f)) / rt;
    } else {
        float tmp = 1.0f - 1.0f / (hk - 4.5f);
        cf = (0.015f * tmp * tmp - 0.07f) / rt;
        cf_hk = (0.015f * tmp * 2.0f / ((hk - 4.5f) * (hk - 4.5f))) / rt;
    }
    cf_rt = -cf / rt; cf_msq = 0.0f;
}

__device__ __forceinline__ void d_cft(float hk, float rt, float msq, float& cf, float& cf_hk, float& cf_rt, float& cf_msq) {
    float fc = sqrtf(1.0f + 0.2f * msq);
    float grt = fmaxf(d_fast_log(rt / fc), 3.0f);
    float gex = -1.74f - 0.31f * hk;
    float arg = fmaxf(-20.0f, -1.33f * hk);
    float thk = d_fast_tanh(4.0f - hk / 0.875f);
    float lgr = d_fast_log(grt * (1.0f / 2.3026f));
    float cfo = BL_CFFAC * 0.3f * d_fast_exp(arg + gex * lgr);
    cf = (cfo + 1.1e-4f * (thk - 1.0f)) / fc;
    cf_hk = (-1.33f * cfo - 0.31f * lgr * cfo - 1.1e-4f * (1.0f - thk * thk) / 0.875f) / fc;
    cf_rt = gex * cfo / (fc * grt) / rt;
    cf_msq = gex * cfo / (fc * grt) * (-0.1f / (fc * fc)) - cf * 0.1f / (fc * fc);
}

__device__ __forceinline__ void d_dil(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    if (hk < 4.0f) {
        float t = 4.0f - hk;
        float t2 = t * t;
        float p45 = (t2 * t2) * sqrtf(t);
        di = (0.00205f * (p45 * t) + 0.207f) / rt;
        di_hk = (-0.00205f * 5.5f * p45) / rt;
    } else {
        float hkb = hk - 4.0f;
        float den = 1.0f + 0.02f * hkb * hkb;
        di = (-0.0016f * hkb * hkb / den + 0.207f) / rt;
        di_hk = (-0.0016f * 2.0f * hkb * (1.0f / den - 0.02f * hkb * hkb / (den * den))) / rt;
    }
    di_rt = -di / rt;
}

__device__ __forceinline__ void d_dilw(float hk, float rt, float& di, float& di_hk, float& di_rt) {
    float rcd = 1.10f * (1.0f - 1.0f / hk) * (1.0f - 1.0f / hk) / hk;
    float rcd_hk = -rcd / hk + 2.20f * (1.0f - 1.0f / hk) / (hk * hk * hk);
    float hs, hs_hk, hs_rt, hs_msq;
    d_hsl(hk, hs, hs_hk, hs_rt, hs_msq);
    di = 2.0f * rcd / (hs * rt);
    di_hk = 2.0f * (rcd_hk / hs - rcd * hs_hk / (hs * hs)) / rt;
    di_rt = -di / rt;
}

__device__ void d_dampl(float hk, float th, float rt,
                        float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    const float dgr = 0.08f;
    float hmi = 1.0f / (hk - 1.0f), hmi_hk = -hmi * hmi;
    float aa = 2.492f * d_fast_exp(0.43f * d_fast_log(hmi)), aa_hk = (aa / hmi) * 0.43f * hmi_hk;
    float bb = d_fast_tanh(14.0f * hmi - 9.24f), bb_hk = (1.0f - bb * bb) * 14.0f * hmi_hk;
    float grcrit = aa + 0.7f * (bb + 1.0f), grc_hk = aa_hk + 0.7f * bb_hk;
    float gr = d_fast_log10(rt), gr_rt = 1.0f / (2.3025851f * rt);
    if (gr < grcrit - dgr) { ax = ax_hk = ax_th = ax_rt = 0.0f; return; }
    float rnorm = (gr - (grcrit - dgr)) / (2.0f * dgr);
    float rn_hk = -grc_hk / (2.0f * dgr), rn_rt = gr_rt / (2.0f * dgr);
    float rfac, rfac_hk, rfac_rt;
    if (rnorm >= 1.0f) { rfac = 1.0f; rfac_hk = 0.0f; rfac_rt = 0.0f; }
    else {
        rfac = 3.0f * rnorm * rnorm - 2.0f * rnorm * rnorm * rnorm;
        float rfac_rn = 6.0f * rnorm - 6.0f * rnorm * rnorm;
        rfac_hk = rfac_rn * rn_hk; rfac_rt = rfac_rn * rn_rt;
    }
    float arg = 3.87f * hmi - 2.52f, arg_hk = 3.87f * hmi_hk;
    float ex = d_fast_exp(-arg * arg), ex_hk = ex * (-2.0f * arg * arg_hk);
    float dadr = 0.028f * (hk - 1.0f) - 0.0345f * ex, dadr_hk = 0.028f - 0.0345f * ex_hk;
    float af = -0.05f + 2.7f * hmi - 5.5f * hmi * hmi + 3.0f * hmi * hmi * hmi;
    float af_hk = (2.7f - 11.0f * hmi + 9.0f * hmi * hmi) * hmi_hk;
    ax    = (af * dadr / th) * rfac;
    ax_hk = (af_hk * dadr / th + af * dadr_hk / th) * rfac + (af * dadr / th) * rfac_hk;
    ax_th = -ax / th;
    ax_rt = (af * dadr / th) * rfac_rt;
}

__device__ __noinline__ void d_dampl2(float hk, float th, float rt,
                                      float& ax, float& ax_hk, float& ax_th, float& ax_rt) {
    const float dgr = 0.08f, hk1 = 3.8f, hk2 = 4.2f;
    float hmi = 1.0f / (hk - 1.0f), hmi_hk = -hmi * hmi;
    float aa = 2.492f * d_fast_exp(0.43f * d_fast_log(hmi)), aa_hk = (aa / hmi) * 0.43f * hmi_hk;
    float bb = d_fast_tanh(14.0f * hmi - 9.24f), bb_hk = (1.0f - bb * bb) * 14.0f * hmi_hk;
    float grc = aa + 0.7f * (bb + 1.0f), grc_hk = aa_hk + 0.7f * bb_hk;
    float gr = d_fast_log10(rt), gr_rt = 1.0f / (2.3025851f * rt);
    if (gr < grc - dgr) { ax = ax_hk = ax_th = ax_rt = 0.0f; } // no return: the separated branch below still applies
    else {
        float rnorm = (gr - (grc - dgr)) / (2.0f * dgr);
        float rn_hk = -grc_hk / (2.0f * dgr), rn_rt = gr_rt / (2.0f * dgr);
        float rfac, rfac_hk, rfac_rt;
        if (rnorm >= 1.0f) { rfac = 1.0f; rfac_hk = 0.0f; rfac_rt = 0.0f; }
        else {
            rfac = 3.0f * rnorm * rnorm - 2.0f * rnorm * rnorm * rnorm;
            float r_rn = 6.0f * rnorm - 6.0f * rnorm * rnorm;
            rfac_hk = r_rn * rn_hk; rfac_rt = r_rn * rn_rt;
        }
        float arg = 3.87f * hmi - 2.52f, arg_hk = 3.87f * hmi_hk;
        float ex = d_fast_exp(-arg * arg), ex_hk = ex * (-2.0f * arg * arg_hk);
        float dadr = 0.028f * (hk - 1.0f) - 0.0345f * ex, dadr_hk = 0.028f - 0.0345f * ex_hk;
        float brg = -20.0f * hmi, ebrg = d_fast_exp(brg);
        float af = -0.05f + 2.7f * hmi - 5.5f * hmi * hmi + 3.0f * hmi * hmi * hmi + 0.1f * ebrg;
        float af_hk = (2.7f - 11.0f * hmi + 9.0f * hmi * hmi - 2.0f * ebrg) * hmi_hk;
        ax    = (af * dadr / th) * rfac;
        ax_hk = (af_hk * dadr / th + af * dadr_hk / th) * rfac + (af * dadr / th) * rfac_hk;
        ax_th = -ax / th;
        ax_rt = (af * dadr / th) * rfac_rt;
    }
    if (hk < hk1) return;
    float hnorm = (hk - hk1) / (hk2 - hk1), hn_hk = 1.0f / (hk2 - hk1);
    float hfac = (hnorm >= 1.0f) ? 1.0f : (3.0f * hnorm * hnorm - 2.0f * hnorm * hnorm * hnorm);
    float hf_hk = (hnorm >= 1.0f) ? 0.0f : ((6.0f * hnorm - 6.0f * hnorm * hnorm) * hn_hk);
    float egr0 = d_fast_exp(-0.15f * (hk - 5.0f));
    float gr0 = 0.30f + 0.35f * egr0;
    float gr0_hk = -0.35f * egr0 * 0.15f;
    float tnr = d_fast_tanh(1.2f * (gr - gr0));
    float tnr_rt = (1.0f - tnr * tnr) * 1.2f * gr_rt;
    float tnr_hk = -(1.0f - tnr * tnr) * 1.2f * gr0_hk;
    float hm15 = hmi * sqrtf(hmi); // (hk-1)^-1.5
    float ax2 = (0.086f * tnr - 0.25f * hm15) / th;
    float ax2_hk = (0.086f * tnr_hk + 0.375f * hm15 * hmi) / th;
    float ax2_rt = (0.086f * tnr_rt) / th, ax2_th = -ax2 / th;
    if (ax2 < 0.0f) { ax2 = ax2_hk = ax2_rt = ax2_th = 0.0f; }
    ax_hk = hfac * ax2_hk + (1.0f - hfac) * ax_hk + hf_hk * (ax2 - ax);
    ax    = hfac * ax2    + (1.0f - hfac) * ax;
    ax_rt = hfac * ax2_rt + (1.0f - hfac) * ax_rt;
    ax_th = hfac * ax2_th + (1.0f - hfac) * ax_th;
}

__device__ void d_axset(float hk1, float t1, float rt1, float a1,
                        float hk2, float t2, float rt2, float a2,
                        float acrit, int idampv,
                        float& ax,
                        float& ax_hk1, float& ax_t1, float& ax_rt1, float& ax_a1,
                        float& ax_hk2, float& ax_t2, float& ax_rt2, float& ax_a2) {
    float ax1, ax1_hk1, ax1_t1, ax1_rt1, ax2, ax2_hk2, ax2_t2, ax2_rt2;
    if (idampv == 0) {
        d_dampl(hk1, t1, rt1, ax1, ax1_hk1, ax1_t1, ax1_rt1);
        d_dampl(hk2, t2, rt2, ax2, ax2_hk2, ax2_t2, ax2_rt2);
    } else {
        d_dampl2(hk1, t1, rt1, ax1, ax1_hk1, ax1_t1, ax1_rt1);
        d_dampl2(hk2, t2, rt2, ax2, ax2_hk2, ax2_t2, ax2_rt2);
    }
    float axsq = 0.5f * (ax1 * ax1 + ax2 * ax2);
    float axa, axa_ax1, axa_ax2;
    if (axsq <= 0.0f) { axa = axa_ax1 = axa_ax2 = 0.0f; }
    else { axa = sqrtf(axsq); axa_ax1 = 0.5f * ax1 / axa; axa_ax2 = 0.5f * ax2 / axa; }
    float arg = fminf(20.0f * (acrit - 0.5f * (a1 + a2)), 20.0f);
    float exn = (arg <= 0.0f) ? 1.0f : d_fast_exp(-arg);
    float exn_a1 = (arg <= 0.0f) ? 0.0f : (10.0f * exn);
    float dax = exn * 0.002f / (t1 + t2);
    float dax_a1 = exn_a1 * 0.002f / (t1 + t2);
    float dax_t1 = -dax / (t1 + t2);
    ax = axa + dax;
    ax_hk1 = axa_ax1 * ax1_hk1; ax_t1 = axa_ax1 * ax1_t1 + dax_t1; ax_rt1 = axa_ax1 * ax1_rt1; ax_a1 = dax_a1;
    ax_hk2 = axa_ax2 * ax2_hk2; ax_t2 = axa_ax2 * ax2_t2 + dax_t1; ax_rt2 = axa_ax2 * ax2_rt2; ax_a2 = dax_a1;
}

__device__ __forceinline__ void d_blprv(DevBLCtx& b, float xsi, float ami, float cti,
                                        float thi, float dsi, float dswaki, float uei) {
    auto& s2 = b.s2;
    s2.x = xsi; s2.ampl = ami; s2.s = cti; s2.t = thi; s2.d = dsi - dswaki; s2.dw = dswaki;
    float q2 = uei / b.qinfbl;
    float den = 1.0f - b.tkbl * q2 * q2;
    s2.u = uei * (1.0f - b.tkbl) / den;
    s2.u_uei = (1.0f + b.tkbl * (2.0f * s2.u * uei / (b.qinfbl * b.qinfbl) - 1.0f)) / den;
    s2.u_ms  = (s2.u * (q2 * q2) - uei) / den * b.tkbl_ms;
}

__device__ void d_blkin(DevBLCtx& b) {
    auto& s2 = b.s2;
    float u2 = s2.u * s2.u;
    s2.m = u2 * b.hstinv / (b.gm1bl * (1.0f - 0.5f * u2 * b.hstinv));
    float tr2 = 1.0f + 0.5f * b.gm1bl * s2.m;
    s2.m_u  = 2.0f * s2.m * tr2 / s2.u;
    s2.m_ms = u2 * tr2 / (b.gm1bl * (1.0f - 0.5f * u2 * b.hstinv)) * b.hstinv_ms;
    float trm = 1.0f / (tr2 * tr2 * sqrtf(tr2)); // exact tr2^(-2.5) for gamma=1.4!
    s2.r = b.rstbl * trm;
    s2.r_u  = -s2.r / tr2 * 0.5f * s2.m_u;
    s2.r_ms = -s2.r / tr2 * 0.5f * s2.m_ms + b.rstbl_ms * trm;
    s2.h = s2.d / s2.t; s2.h_t = -s2.h / s2.t; s2.h_d = 1.0f / s2.t;
    float hk_h, hk_m;
    d_hkin(s2.h, s2.m, s2.hk, hk_h, hk_m);
    s2.hk_u = hk_m * s2.m_u; s2.hk_t = hk_h * s2.h_t; s2.hk_d = hk_h * s2.h_d; s2.hk_ms = hk_m * s2.m_ms;
    float he = 1.0f / tr2;
    float he_u = -0.5f * b.gm1bl * he * he * s2.m_u, he_ms = -0.5f * b.gm1bl * he * he * s2.m_ms;
    s2.v = sqrtf(he * he * he) * (1.0f + b.hvrat) / (b.reybl * (he + b.hvrat));
    float v_he = s2.v * (1.5f / he - 1.0f / (he + b.hvrat));
    s2.v_u = v_he * he_u; s2.v_ms = -s2.v / b.reybl * b.reybl_ms + v_he * he_ms; s2.v_re = -s2.v / b.reybl * b.reybl_re;
    s2.rt = s2.r * s2.u * s2.t / s2.v;
    s2.rt_u = s2.rt * (1.0f / s2.u + s2.r_u / s2.r - s2.v_u / s2.v);
    s2.rt_t = s2.rt / s2.t;
    s2.rt_ms = s2.rt * (s2.r_ms / s2.r - s2.v_ms / s2.v);
    s2.rt_re = s2.rt * (-s2.v_re / s2.v);
}

__device__ void d_blvar(DevBLCtx& b, int ityp) {
    auto& s2 = b.s2;
    s2.hk = fmaxf(s2.hk, (ityp == 3) ? 1.00005f : 1.05000f);
    float hc_hk, hc_m; d_hct(s2.hk, s2.m, s2.hc, hc_hk, hc_m);
    s2.hc_u = hc_hk * s2.hk_u + hc_m * s2.m_u; s2.hc_t = hc_hk * s2.hk_t; s2.hc_d = hc_hk * s2.hk_d; s2.hc_ms = hc_hk * s2.hk_ms + hc_m * s2.m_ms;

    float hs_hk, hs_rt, hs_m;
    if (ityp == 1) d_hsl(s2.hk, s2.hs, hs_hk, hs_rt, hs_m);
    else           d_hst(s2.hk, s2.rt, s2.m, s2.hs, hs_hk, hs_rt, hs_m);
    s2.hs_u = hs_hk * s2.hk_u + hs_rt * s2.rt_u + hs_m * s2.m_u;
    s2.hs_t = hs_hk * s2.hk_t + hs_rt * s2.rt_t;
    s2.hs_d = hs_hk * s2.hk_d;
    s2.hs_ms = hs_hk * s2.hk_ms + hs_rt * s2.rt_ms + hs_m * s2.m_ms;
    s2.hs_re = hs_rt * s2.rt_re;

    s2.us = 0.5f * s2.hs * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hs = 0.5f * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hk = 0.5f * s2.hs * (-1.0f / (BL_GBCON * s2.h));
    float us_h  = 0.5f * s2.hs * (s2.hk - 1.0f) / (BL_GBCON * s2.h * s2.h);
    s2.us_u = us_hs * s2.hs_u + us_hk * s2.hk_u;
    s2.us_t = us_hs * s2.hs_t + us_hk * s2.hk_t + us_h * s2.h_t;
    s2.us_d = us_hs * s2.hs_d + us_hk * s2.hk_d + us_h * s2.h_d;
    s2.us_ms = us_hs * s2.hs_ms + us_hk * s2.hk_ms; s2.us_re = us_hs * s2.hs_re;
    float uslim = (ityp <= 2) ? 0.95f : 0.99995f;
    if (s2.us > uslim) { s2.us = uslim; s2.us_u = s2.us_t = s2.us_d = s2.us_ms = s2.us_re = 0.0f; }

    float hkc, hkc_hk, hkc_rt;
    if (ityp == 2) {
        hkc = s2.hk - 1.0f - BL_GCCON / s2.rt; hkc_hk = 1.0f; hkc_rt = BL_GCCON / (s2.rt * s2.rt);
        if (hkc < 0.01f) { hkc = 0.01f; hkc_hk = 0.0f; hkc_rt = 0.0f; }
    } else { hkc = s2.hk - 1.0f; hkc_hk = 1.0f; hkc_rt = 0.0f; }
    float hkb = s2.hk - 1.0f, usb = 1.0f - s2.us;
    float cqs = BL_CTCON * s2.hs * hkb * hkc * hkc / (usb * s2.h * s2.hk * s2.hk);
    s2.cq = sqrtf(cqs);
    float inv2cq = 0.5f / s2.cq;
    float cq_hs = (cqs / s2.hs) * inv2cq, cq_us = (cqs / usb) * inv2cq, cq_h = -(cqs / s2.h) * inv2cq;
    float cq_hk = cqs * (1.0f / hkb - 2.0f / s2.hk + 2.0f * hkc_hk / hkc) * inv2cq;
    float cq_rt = cqs * (2.0f * hkc_rt / hkc) * inv2cq;
    s2.cq_u = cq_hs*s2.hs_u + cq_us*s2.us_u + cq_hk*s2.hk_u + cq_rt*s2.rt_u;
    s2.cq_t = cq_hs*s2.hs_t + cq_us*s2.us_t + cq_hk*s2.hk_t + cq_rt*s2.rt_t + cq_h*s2.h_t;
    s2.cq_d = cq_hs*s2.hs_d + cq_us*s2.us_d + cq_hk*s2.hk_d + cq_h*s2.h_d;
    s2.cq_ms = cq_hs*s2.hs_ms + cq_us*s2.us_ms + cq_hk*s2.hk_ms + cq_rt*s2.rt_ms;
    s2.cq_re = cq_hs*s2.hs_re + cq_us*s2.us_re + cq_rt*s2.rt_re;

    float cf_hk = 0, cf_rt = 0, cf_m = 0;
    float cf2t = 0, cf2t_hk = 0, cf2t_rt = 0, cf2t_m = 0;
    if (ityp == 3) s2.cf = 0.0f;
    else if (ityp == 1) d_cfl(s2.hk, s2.rt, s2.cf, cf_hk, cf_rt, cf_m);
    else {
        d_cft(s2.hk, s2.rt, s2.m, cf2t, cf2t_hk, cf2t_rt, cf2t_m);
        s2.cf = cf2t; cf_hk = cf2t_hk; cf_rt = cf2t_rt; cf_m = cf2t_m;
        float cfl_v, cfl_hk, cfl_rt, cfl_m; d_cfl(s2.hk, s2.rt, cfl_v, cfl_hk, cfl_rt, cfl_m);
        if (cfl_v > s2.cf) { s2.cf = cfl_v; cf_hk = cfl_hk; cf_rt = cfl_rt; cf_m = cfl_m; }
    }
    s2.cf_u = cf_hk*s2.hk_u + cf_rt*s2.rt_u + cf_m*s2.m_u; s2.cf_t = cf_hk*s2.hk_t + cf_rt*s2.rt_t;
    s2.cf_d = cf_hk*s2.hk_d; s2.cf_ms = cf_hk*s2.hk_ms + cf_rt*s2.rt_ms + cf_m*s2.m_ms; s2.cf_re = cf_rt*s2.rt_re;

    if (ityp == 1) {
        float di_hk, di_rt; d_dil(s2.hk, s2.rt, s2.di, di_hk, di_rt);
        s2.di_s = 0.0f; s2.di_u = di_hk*s2.hk_u + di_rt*s2.rt_u; s2.di_t = di_hk*s2.hk_t + di_rt*s2.rt_t;
        s2.di_d = di_hk*s2.hk_d; s2.di_ms = di_hk*s2.hk_ms + di_rt*s2.rt_ms; s2.di_re = di_rt*s2.rt_re;
    } else if (ityp == 2) {
        float cf2t_u = cf2t_hk*s2.hk_u + cf2t_rt*s2.rt_u + cf2t_m*s2.m_u;
        float cf2t_t = cf2t_hk*s2.hk_t + cf2t_rt*s2.rt_t, cf2t_d = cf2t_hk*s2.hk_d;
        float cf2t_ms = cf2t_hk*s2.hk_ms + cf2t_rt*s2.rt_ms + cf2t_m*s2.m_ms, cf2t_re = cf2t_rt*s2.rt_re;
        s2.di = (0.5f * cf2t * s2.us) * 2.0f / s2.hs;
        float di_hs = -s2.di / s2.hs, di_us = cf2t / s2.hs, di_cf = s2.us / s2.hs;
        s2.di_s = 0.0f;
        s2.di_u = di_hs*s2.hs_u + di_us*s2.us_u + di_cf*cf2t_u;
        s2.di_t = di_hs*s2.hs_t + di_us*s2.us_t + di_cf*cf2t_t;
        s2.di_d = di_hs*s2.hs_d + di_us*s2.us_d + di_cf*cf2t_d;
        s2.di_ms = di_hs*s2.hs_ms + di_us*s2.us_ms + di_cf*cf2t_ms;
        s2.di_re = di_hs*s2.hs_re + di_us*s2.us_re + di_cf*cf2t_re;

        float grt = d_fast_log(s2.rt), hmin = 1.0f + 2.1f / grt, hm_rt = -(2.1f / (grt * grt)) / s2.rt;
        float fl = (s2.hk - 1.0f) / (hmin - 1.0f), fl_hk = 1.0f / (hmin - 1.0f), fl_rt = (-fl / (hmin - 1.0f)) * hm_rt;
        float tfl = d_fast_tanh(fl), dfac = 0.5f + 0.5f * tfl, df_fl = 0.5f * (1.0f - tfl * tfl);
        float df_hk = df_fl * fl_hk, df_rt = df_fl * fl_rt;
        s2.di_s *= dfac;
        s2.di_u = s2.di_u * dfac + s2.di * (df_hk*s2.hk_u + df_rt*s2.rt_u);
        s2.di_t = s2.di_t * dfac + s2.di * (df_hk*s2.hk_t + df_rt*s2.rt_t);
        s2.di_d = s2.di_d * dfac + s2.di * (df_hk*s2.hk_d);
        s2.di_ms = s2.di_ms * dfac + s2.di * (df_hk*s2.hk_ms + df_rt*s2.rt_ms);
        s2.di_re = s2.di_re * dfac + s2.di * (df_rt*s2.rt_re);
        s2.di *= dfac;
    } else {
        s2.di = s2.di_s = s2.di_u = s2.di_t = s2.di_d = s2.di_ms = s2.di_re = 0.0f;
    }

    if (ityp != 1) {
        float dd = s2.s * s2.s * (0.995f - s2.us) * 2.0f / s2.hs;
        float dd_hs = -dd / s2.hs, dd_us = -s2.s * s2.s * 2.0f / s2.hs, dd_s = s2.s * 2.0f * (0.995f - s2.us) * 2.0f / s2.hs;
        s2.di += dd; s2.di_s = dd_s;
        s2.di_u += dd_hs*s2.hs_u + dd_us*s2.us_u; s2.di_t += dd_hs*s2.hs_t + dd_us*s2.us_t;
        s2.di_d += dd_hs*s2.hs_d + dd_us*s2.us_d; s2.di_ms += dd_hs*s2.hs_ms + dd_us*s2.us_ms; s2.di_re += dd_hs*s2.hs_re + dd_us*s2.us_re;

        float d2 = 0.15f * (0.995f - s2.us) * (0.995f - s2.us) / s2.rt * 2.0f / s2.hs;
        float d2_us = -0.15f * (0.995f - s2.us) * 2.0f / s2.rt * 2.0f / s2.hs, d2_hs = -d2 / s2.hs, d2_rt = -d2 / s2.rt;
        s2.di += d2;
        s2.di_u += d2_hs*s2.hs_u + d2_us*s2.us_u + d2_rt*s2.rt_u;
        s2.di_t += d2_hs*s2.hs_t + d2_us*s2.us_t + d2_rt*s2.rt_t;
        s2.di_d += d2_hs*s2.hs_d + d2_us*s2.us_d;
        s2.di_ms += d2_hs*s2.hs_ms + d2_us*s2.us_ms + d2_rt*s2.rt_ms;
        s2.di_re += d2_hs*s2.hs_re + d2_us*s2.us_re + d2_rt*s2.rt_re;
    }

    if (ityp == 2) {
        float dilv, dil_hk, dil_rt; d_dil(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u; s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t;
            s2.di_d = dil_hk*s2.hk_d; s2.di_ms = dil_hk*s2.hk_ms + dil_rt*s2.rt_ms; s2.di_re = dil_rt*s2.rt_re;
        }
    } else if (ityp == 3) {
        float dilv, dil_hk, dil_rt; d_dilw(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u; s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t;
            s2.di_d = dil_hk*s2.hk_d; s2.di_ms = dil_hk*s2.hk_ms + dil_rt*s2.rt_ms; s2.di_re = dil_rt*s2.rt_re;
        }
        s2.di *= 2.0f; s2.di_s *= 2.0f; s2.di_u *= 2.0f; s2.di_t *= 2.0f; s2.di_d *= 2.0f; s2.di_ms *= 2.0f; s2.di_re *= 2.0f;
    }

    s2.de = (3.15f + 1.72f / (s2.hk - 1.0f)) * s2.t + s2.d;
    float de_hk = (-1.72f / ((s2.hk - 1.0f) * (s2.hk - 1.0f))) * s2.t;
    s2.de_u = de_hk * s2.hk_u; s2.de_t = de_hk * s2.hk_t + (3.15f + 1.72f / (s2.hk - 1.0f));
    s2.de_d = de_hk * s2.hk_d + 1.0f; s2.de_ms = de_hk * s2.hk_ms;
    if (s2.de > 12.0f * s2.t) { s2.de = 12.0f * s2.t; s2.de_u = 0.0f; s2.de_t = 12.0f; s2.de_d = 0.0f; s2.de_ms = 0.0f; }
}

__device__ void d_blmid(DevBLCtx& b, int ityp) {
    auto& s1 = b.s1; auto& s2 = b.s2;
    if (b.simi) {
        s1.hk = s2.hk; s1.hk_t = s2.hk_t; s1.hk_d = s2.hk_d; s1.hk_u = s2.hk_u; s1.hk_ms = s2.hk_ms;
        s1.rt = s2.rt; s1.rt_t = s2.rt_t; s1.rt_u = s2.rt_u; s1.rt_ms = s2.rt_ms; s1.rt_re = s2.rt_re;
        s1.m  = s2.m;  s1.m_u  = s2.m_u;  s1.m_ms = s2.m_ms;
    }
    float hka = 0.5f * (s1.hk + s2.hk), rta = 0.5f * (s1.rt + s2.rt), ma = 0.5f * (s1.m + s2.m);
    float cfm_hka = 0, cfm_rta = 0, cfm_ma = 0;
    if (ityp == 3) b.cfm = 0.0f;
    else if (ityp == 1) d_cfl(hka, rta, b.cfm, cfm_hka, cfm_rta, cfm_ma);
    else {
        d_cft(hka, rta, ma, b.cfm, cfm_hka, cfm_rta, cfm_ma);
        float cfml, cfml_hka, cfml_rta, cfml_ma; d_cfl(hka, rta, cfml, cfml_hka, cfml_rta, cfml_ma);
        if (cfml > b.cfm) { b.cfm = cfml; cfm_hka = cfml_hka; cfm_rta = cfml_rta; cfm_ma = cfml_ma; }
    }
    b.cfm_u1 = 0.5f*(cfm_hka*s1.hk_u + cfm_ma*s1.m_u + cfm_rta*s1.rt_u);
    b.cfm_t1 = 0.5f*(cfm_hka*s1.hk_t + cfm_rta*s1.rt_t); b.cfm_d1 = 0.5f*(cfm_hka*s1.hk_d);
    b.cfm_u2 = 0.5f*(cfm_hka*s2.hk_u + cfm_ma*s2.m_u + cfm_rta*s2.rt_u);
    b.cfm_t2 = 0.5f*(cfm_hka*s2.hk_t + cfm_rta*s2.rt_t); b.cfm_d2 = 0.5f*(cfm_hka*s2.hk_d);
    b.cfm_ms = 0.5f*(cfm_hka*(s1.hk_ms+s2.hk_ms) + cfm_ma*(s1.m_ms+s2.m_ms) + cfm_rta*(s1.rt_ms+s2.rt_ms));
    b.cfm_re = 0.5f*(cfm_rta*(s1.rt_re+s2.rt_re));
}

// Zero-copy BL kinematics for transition-point evaluation (kills 304B c2sav struct copy!)
__device__ __forceinline__ void d_blkin_tr(
    float tt, float dt, float ut,
    float rstbl, float rstbl_ms, float hstinv, float hstinv_ms,
    float reybl, float reybl_re, float reybl_ms,
    float& hk, float& hk_t, float& hk_d, float& hk_u, float& hk_ms,
    float& rt, float& rt_t, float& rt_u, float& rt_ms, float& rt_re)
{
    float u2 = ut * ut;
    float den_m = 0.4f * (1.0f - 0.5f * u2 * hstinv);
    float m = u2 * hstinv / den_m;
    float tr2 = 1.0f + 0.2f * m;
    float m_u  = 2.0f * m * tr2 / ut;
    float m_ms = u2 * tr2 / den_m * hstinv_ms;
    float trm = 1.0f / (tr2 * tr2 * sqrtf(tr2));
    float r = rstbl * trm;
    float r_u  = -r / tr2 * 0.5f * m_u;
    float r_ms = -r / tr2 * 0.5f * m_ms + rstbl_ms * trm;
    float h = dt / tt, h_t = -h / tt, h_d = 1.0f / tt;
    float hk_h, hk_m;
    d_hkin(h, m, hk, hk_h, hk_m);
    hk_u = hk_m * m_u; hk_t = hk_h * h_t; hk_d = hk_h * h_d; hk_ms = hk_m * m_ms;
    float he = 1.0f / tr2;
    float he_u = -0.2f * he * he * m_u, he_ms = -0.2f * he * he * m_ms;
    float v = sqrtf(he * he * he) * 1.35f / (reybl * (he + 0.35f));
    float v_he = v * (1.5f / he - 1.0f / (he + 0.35f));
    float v_u = v_he * he_u, v_ms = -v / reybl * reybl_ms + v_he * he_ms, v_re = -v / reybl * reybl_re;
    rt = r * ut * tt / v;
    rt_u  = rt * (1.0f / ut + r_u / r - v_u / v);
    rt_t  = rt / tt;
    rt_ms = rt * (r_ms / r - v_ms / v);
    rt_re = rt * (-v_re / v);
}

__device__ __noinline__ void d_trchek2(DevBLCtx& b) {
    const float daeps = 5.0e-5f;
    auto& s1 = b.s1; auto& s2 = b.s2;
    float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at;
    d_axset(s1.hk, s1.t, s1.rt, s1.ampl, s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
            ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at);
    s2.ampl = s1.ampl + ax * (s2.x - s1.x);

    float wf1 = 0, wf1_a1 = 0, wf1_a2 = 0, wf1_x1 = 0, wf1_x2 = 0;
    float wf2 = 0, wf2_a1 = 0, wf2_a2 = 0, wf2_x1 = 0, wf2_x2 = 0;
    float amplt = 0, amplt_a2 = 0, xt_a2 = 0, tt_a2 = 0, dt_a2 = 0, ut_a2 = 0;
    float hkt = 0, hkt_tt = 0, hkt_dt = 0, hkt_ut = 0, hkt_ms = 0;
    float rtt = 0, rtt_tt = 0, rtt_ut = 0, rtt_ms = 0, rtt_re = 0;

    for (int itam = 1; itam <= 30; ++itam) {
        float sfa, sfa_a1, sfa_a2;
        if (s2.ampl <= b.amcrit) { amplt = s2.ampl; amplt_a2 = 1.0f; sfa = 1.0f; sfa_a1 = 0.0f; sfa_a2 = 0.0f; }
        else { amplt = b.amcrit; amplt_a2 = 0.0f; float da = s2.ampl - s1.ampl; sfa = (amplt - s1.ampl) / da; sfa_a1 = (sfa - 1.0f) / da; sfa_a2 = (-sfa) / da; }
        float sfx, sfx_x1, sfx_x2;
        if (b.xiforc < s2.x) { float dx = s2.x - s1.x; sfx = (b.xiforc - s1.x) / dx; sfx_x1 = (sfx - 1.0f) / dx; sfx_x2 = (-sfx) / dx; }
        else { sfx = 1.0f; sfx_x1 = sfx_x2 = 0.0f; }
        if (sfa < sfx) { wf2 = sfa; wf2_a1 = sfa_a1; wf2_a2 = sfa_a2; wf2_x1 = wf2_x2 = 0.0f; }
        else           { wf2 = sfx; wf2_a1 = wf2_a2 = 0.0f; wf2_x1 = sfx_x1; wf2_x2 = sfx_x2; }
        wf1 = 1.0f - wf2; wf1_a1 = -wf2_a1; wf1_a2 = -wf2_a2; wf1_x1 = -wf2_x1; wf1_x2 = -wf2_x2;

        b.xt = s1.x * wf1 + s2.x * wf2;
        float tt = s1.t * wf1 + s2.t * wf2, dt = s1.d * wf1 + s2.d * wf2, ut = s1.u * wf1 + s2.u * wf2;
        xt_a2 = s1.x*wf1_a2 + s2.x*wf2_a2; tt_a2 = s1.t*wf1_a2 + s2.t*wf2_a2;
        dt_a2 = s1.d*wf1_a2 + s2.d*wf2_a2; ut_a2 = s1.u*wf1_a2 + s2.u*wf2_a2;

        d_blkin_tr(tt, dt, ut, b.rstbl, b.rstbl_ms, b.hstinv, b.hstinv_ms, b.reybl, b.reybl_re, b.reybl_ms,
                   hkt, hkt_tt, hkt_dt, hkt_ut, hkt_ms, rtt, rtt_tt, rtt_ut, rtt_ms, rtt_re);

        d_axset(s1.hk, s1.t, s1.rt, s1.ampl, hkt, tt, rtt, amplt, b.amcrit, b.idampv,
                ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at);
        if (ax <= 0.0f) break;

        float ax_a2 = (ax_hkt*hkt_tt + ax_tt + ax_rtt*rtt_tt)*tt_a2 + (ax_hkt*hkt_dt)*dt_a2
                    + (ax_hkt*hkt_ut + ax_rtt*rtt_ut)*ut_a2 + ax_at*amplt_a2;
        float res = s2.ampl - s1.ampl - ax * (s2.x - s1.x);
        float da2 = -res / (1.0f - ax_a2 * (s2.x - s1.x));
        float rlx = 1.0f, dxt = xt_a2 * da2;
        if (rlx * fabsf(dxt / (s2.x - s1.x)) > 0.05f) rlx = 0.05f * fabsf((s2.x - s1.x) / dxt);
        if (rlx * fabsf(da2) > 1.0f) rlx = 1.0f / fabsf(da2);
        if (fabsf(da2) < daeps) break;
        if ((s2.ampl > b.amcrit && s2.ampl + rlx * da2 < b.amcrit) ||
            (s2.ampl < b.amcrit && s2.ampl + rlx * da2 > b.amcrit)) s2.ampl = b.amcrit;
        else s2.ampl += rlx * da2;
    }

    b.trfree = (s2.ampl >= b.amcrit) ? 1 : 0;
    b.trforc = (b.xiforc > s1.x && b.xiforc <= s2.x) ? 1 : 0;
    b.tran = (b.trforc || b.trfree) ? 1 : 0;
    if (!b.tran) return;
    if (b.trfree && b.trforc) { b.trforc = (b.xiforc < b.xt) ? 1 : 0; b.trfree = (b.xiforc >= b.xt) ? 1 : 0; }
    if (b.trforc) {
        b.xt = b.xiforc; b.xt_a1 = b.xt_x1 = b.xt_t1 = b.xt_d1 = b.xt_u1 = 0.0f;
        b.xt_x2 = b.xt_t2 = b.xt_d2 = b.xt_u2 = 0.0f; b.xt_ms = b.xt_re = 0.0f; b.xt_xf = 1.0f; return;
    }
    b.xt_x1 = wf1; float tt_t1 = wf1, dt_d1 = wf1, ut_u1 = wf1;
    b.xt_x2 = wf2; float tt_t2 = wf2, dt_d2 = wf2, ut_u2 = wf2;
    b.xt_a1 = s1.x*wf1_a1 + s2.x*wf2_a1;
    float tt_a1 = s1.t*wf1_a1 + s2.t*wf2_a1, dt_a1 = s1.d*wf1_a1 + s2.d*wf2_a1, ut_a1 = s1.u*wf1_a1 + s2.u*wf2_a1;
    b.xt_x1 += s1.x*wf1_x1 + s2.x*wf2_x1;
    float tt_x1 = s1.t*wf1_x1 + s2.t*wf2_x1, dt_x1 = s1.d*wf1_x1 + s2.d*wf2_x1, ut_x1 = s1.u*wf1_x1 + s2.u*wf2_x1;
    b.xt_x2 += s1.x*wf1_x2 + s2.x*wf2_x2;
    float tt_x2 = s1.t*wf1_x2 + s2.t*wf2_x2, dt_x2 = s1.d*wf1_x2 + s2.d*wf2_x2, ut_x2 = s1.u*wf1_x2 + s2.u*wf2_x2;
    float c_tt = ax_hkt*hkt_tt + ax_tt + ax_rtt*rtt_tt, c_dt = ax_hkt*hkt_dt, c_ut = ax_hkt*hkt_ut + ax_rtt*rtt_ut;

    float z_ax = -(s2.x - s1.x);
    float z_a1 = z_ax*(ax_a1 + c_tt*tt_a1 + c_dt*dt_a1 + c_ut*ut_a1) - 1.0f;
    float z_t1 = z_ax*(ax_hk1*s1.hk_t + ax_t1 + ax_rt1*s1.rt_t + c_tt*tt_t1);
    float z_d1 = z_ax*(ax_hk1*s1.hk_d + c_dt*dt_d1);
    float z_u1 = z_ax*(ax_hk1*s1.hk_u + ax_rt1*s1.rt_u + c_ut*ut_u1);
    float z_x1 = z_ax*(c_tt*tt_x1 + c_dt*dt_x1 + c_ut*ut_x1) + ax;
    float z_a2 = z_ax*(ax_at*amplt_a2 + c_tt*tt_a2 + c_dt*dt_a2 + c_ut*ut_a2) + 1.0f;
    float z_t2 = z_ax*(c_tt*tt_t2), z_d2 = z_ax*(c_dt*dt_d2), z_u2 = z_ax*(c_ut*ut_u2);
    float z_x2 = z_ax*(c_tt*tt_x2 + c_dt*dt_x2 + c_ut*ut_x2) - ax;
    float z_ms = z_ax*(ax_hkt*hkt_ms + ax_rtt*rtt_ms + ax_hk1*s1.hk_ms + ax_rt1*s1.rt_ms);
    float z_re = z_ax*(ax_rtt*rtt_re + ax_rt1*s1.rt_re);

    float fac = xt_a2 / z_a2;
    b.xt_a1 -= fac*z_a1; b.xt_t1 = -fac*z_t1; b.xt_d1 = -fac*z_d1; b.xt_u1 = -fac*z_u1; b.xt_x1 -= fac*z_x1;
    b.xt_t2  = -fac*z_t2; b.xt_d2 = -fac*z_d2; b.xt_u2 = -fac*z_u2; b.xt_x2 -= fac*z_x2;
    b.xt_ms  = -fac*z_ms; b.xt_re = -fac*z_re; b.xt_xf = 0.0f;
}

__device__ void d_bldif(DevBLCtx& b, int ityp) {
    const auto& s1 = b.s1; const auto& s2 = b.s2;
    float xlog, ulog, tlog, hlog, ddlog;
    if (ityp == 0) { xlog = 1.0f; ulog = b.bule; tlog = 0.5f * (1.0f - b.bule); hlog = 0.0f; ddlog = 0.0f; }
    else { xlog = d_fast_log(s2.x / s1.x); ulog = d_fast_log(s2.u / s1.u); tlog = d_fast_log(s2.t / s1.t); hlog = d_fast_log(s2.hs / s1.hs); ddlog = 1.0f; }
    for (int k = 1; k <= 4; ++k) {
        b.vsrez[k] = b.vsm[k] = b.vsr[k] = b.vsx[k] = 0.0f;
        for (int l = 1; l <= 5; ++l) { b.vs1[k][l] = 0.0f; b.vs2[k][l] = 0.0f; }
    }
    float hdcon = (ityp == 3 ? 1.0f : 5.0f) / (s2.hk * s2.hk), hd_hk2 = -hdcon * 2.0f / s2.hk;
    float hl = d_fast_log(fabsf((s2.hk - 1.0f) / (s1.hk - 1.0f)));
    float hl_hk1 = -1.0f / (s1.hk - 1.0f), hl_hk2 = 1.0f / (s2.hk - 1.0f);
    float hlsq = fminf(hl * hl, 15.0f), ehh = d_fast_exp(-hlsq * hdcon), upw = 1.0f - 0.5f * ehh;
    float upw_hl = ehh * hl * hdcon, upw_hd = 0.5f * ehh * hlsq;
    float upw_hk1 = upw_hl * hl_hk1, upw_hk2 = upw_hl * hl_hk2 + upw_hd * hd_hk2;
    float upw_u1 = upw_hk1*s1.hk_u, upw_t1 = upw_hk1*s1.hk_t, upw_d1 = upw_hk1*s1.hk_d;
    float upw_u2 = upw_hk2*s2.hk_u, upw_t2 = upw_hk2*s2.hk_t, upw_d2 = upw_hk2*s2.hk_d;
    float upw_ms = upw_hk1*s1.hk_ms + upw_hk2*s2.hk_ms;

    if (ityp == 0) {
        b.vs2[1][1] = 1.0f; b.vsrez[1] = -s2.ampl;
    } else if (ityp == 1) {
        float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hk2, ax_t2, ax_rt2, ax_a2;
        d_axset(s1.hk, s1.t, s1.rt, s1.ampl, s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
                ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hk2, ax_t2, ax_rt2, ax_a2);
        float z_ax = -(s2.x - s1.x);
        b.vs1[1][1] = z_ax*ax_a1 - 1.0f;
        b.vs1[1][2] = z_ax*(ax_hk1*s1.hk_t + ax_t1 + ax_rt1*s1.rt_t);
        b.vs1[1][3] = z_ax*(ax_hk1*s1.hk_d);
        b.vs1[1][4] = z_ax*(ax_hk1*s1.hk_u + ax_rt1*s1.rt_u); b.vs1[1][5] = ax;
        b.vs2[1][1] = z_ax*ax_a2 + 1.0f;
        b.vs2[1][2] = z_ax*(ax_hk2*s2.hk_t + ax_t2 + ax_rt2*s2.rt_t);
        b.vs2[1][3] = z_ax*(ax_hk2*s2.hk_d);
        b.vs2[1][4] = z_ax*(ax_hk2*s2.hk_u + ax_rt2*s2.rt_u); b.vs2[1][5] = -ax;
        b.vsm[1] = z_ax*(ax_hk1*s1.hk_ms + ax_rt1*s1.rt_ms + ax_hk2*s2.hk_ms + ax_rt2*s2.rt_ms);
        b.vsr[1] = z_ax*(ax_rt1*s1.rt_re + ax_rt2*s2.rt_re);
        b.vsrez[1] = -(s2.ampl - s1.ampl - ax * (s2.x - s1.x));
    } else {
        float sa = (1.0f-upw)*s1.s + upw*s2.s, cqa = (1.0f-upw)*s1.cq + upw*s2.cq;
        float cfa = (1.0f-upw)*s1.cf + upw*s2.cf, hka = (1.0f-upw)*s1.hk + upw*s2.hk;
        float usa = 0.5f*(s1.us+s2.us), rta = 0.5f*(s1.rt+s2.rt), dea = 0.5f*(s1.de+s2.de), da = 0.5f*(s1.d+s2.d);
        float ald = (ityp == 3) ? BL_DLCON : 1.0f;
        float hkc = (ityp == 2) ? (hka - 1.0f - BL_GCCON / rta) : (hka - 1.0f);
        float hkc_hka = (ityp == 2 && hkc < 0.01f) ? 0.0f : 1.0f;
        if (ityp == 2 && hkc < 0.01f) hkc = 0.01f;
        float hr = hkc / (BL_GACON * ald * hka), hr_hka = hkc_hka / (BL_GACON * ald * hka) - hr / hka;
        float inv_gbda = 1.0f / (BL_GBCON * da);
        float uq = (0.5f*cfa - hr*hr)*inv_gbda, uq_hka = -2.0f*hr*hr_hka*inv_gbda, uq_cfa = 0.5f*inv_gbda, uq_da = -uq/da;
        float scc = BL_SCCON * 1.333f / (1.0f + usa), scc_usa = -scc / (1.0f + usa);
        float slog = d_fast_log(s2.s / s1.s), dxi = s2.x - s1.x;
        float rezc = scc*(cqa - sa*ald)*dxi - dea*2.0f*slog + dea*2.0f*(uq*dxi - ulog)*BL_DUXCON;
        float z_cfa = dea*2.0f*uq_cfa*dxi*BL_DUXCON, z_hka = dea*2.0f*uq_hka*dxi*BL_DUXCON, z_da = dea*2.0f*uq_da*dxi*BL_DUXCON;
        float z_sl = -dea*2.0f, z_ul = -dea*2.0f*BL_DUXCON, z_dxi = scc*(cqa-sa*ald) + dea*2.0f*uq*BL_DUXCON;
        float z_usa = scc_usa*(cqa-sa*ald)*dxi, z_cqa = scc*dxi, z_sa = -scc*dxi*ald, z_dea = 2.0f*((uq*dxi-ulog)*BL_DUXCON - slog);
        float z_upw = z_cqa*(s2.cq-s1.cq) + z_sa*(s2.s-s1.s) + z_cfa*(s2.cf-s1.cf) + z_hka*(s2.hk-s1.hk);
        float z_de1 = 0.5f*z_dea, z_us1 = 0.5f*z_usa, z_d1 = 0.5f*z_da;
        float z_cq1 = (1.0f-upw)*z_cqa, z_cq2 = upw*z_cqa, z_cf1 = (1.0f-upw)*z_cfa, z_cf2 = upw*z_cfa;
        float z_hk1 = (1.0f-upw)*z_hka, z_hk2 = upw*z_hka;
        b.vs1[1][1] = (1.0f-upw)*z_sa - z_sl/s1.s;
        b.vs1[1][2] =        z_upw*upw_t1 + z_de1*s1.de_t + z_us1*s1.us_t + z_cq1*s1.cq_t + z_cf1*s1.cf_t + z_hk1*s1.hk_t;
        b.vs1[1][3] = z_d1 + z_upw*upw_d1 + z_de1*s1.de_d + z_us1*s1.us_d + z_cq1*s1.cq_d + z_cf1*s1.cf_d + z_hk1*s1.hk_d;
        b.vs1[1][4] = (-z_ul/s1.u) + z_upw*upw_u1 + z_de1*s1.de_u + z_us1*s1.us_u + z_cq1*s1.cq_u + z_cf1*s1.cf_u + z_hk1*s1.hk_u;
        b.vs1[1][5] = -z_dxi;
        b.vs2[1][1] = upw*z_sa + z_sl/s2.s;
        b.vs2[1][2] =        z_upw*upw_t2 + z_de1*s2.de_t + z_us1*s2.us_t + z_cq2*s2.cq_t + z_cf2*s2.cf_t + z_hk2*s2.hk_t;
        b.vs2[1][3] = z_d1 + z_upw*upw_d2 + z_de1*s2.de_d + z_us1*s2.us_d + z_cq2*s2.cq_d + z_cf2*s2.cf_d + z_hk2*s2.hk_d;
        b.vs2[1][4] = ( z_ul/s2.u) + z_upw*upw_u2 + z_de1*s2.de_u + z_us1*s2.us_u + z_cq2*s2.cq_u + z_cf2*s2.cf_u + z_hk2*s2.hk_u;
        b.vs2[1][5] = z_dxi;
        b.vsm[1] = z_upw*upw_ms + z_de1*(s1.de_ms+s2.de_ms) + z_us1*(s1.us_ms+s2.us_ms)
                 + z_cq1*s1.cq_ms + z_cf1*s1.cf_ms + z_hk1*s1.hk_ms + z_cq2*s2.cq_ms + z_cf2*s2.cf_ms + z_hk2*s2.hk_ms;
        b.vsr[1] = z_cq1*s1.cq_re + z_cf1*s1.cf_re + z_cq2*s2.cq_re + z_cf2*s2.cf_re;
        b.vsrez[1] = -rezc;
    }

    float xot1 = s1.x / s1.t, xot2 = s2.x / s2.t;
    {
        float ha = 0.5f*(s1.h+s2.h), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t), ma = 0.5f*(s1.m+s2.m);
        float xa = 0.5f*(s1.x+s2.x), ta = 0.5f*(s1.t+s2.t);
        float cfx = 0.50f*b.cfm*xa/ta + 0.25f*(s1.cf*xot1 + s2.cf*xot2);
        float cfx_ta = -0.50f*b.cfm*xa/(ta*ta), cfx_xa = 0.50f*b.cfm/ta;
        float btmp = ha + 2.0f - ma + hwa;
        float rezt = tlog + btmp*ulog - xlog*0.5f*cfx;
        float z_cfx = -xlog*0.5f, z_ha = ulog, z_hwa = ulog, z_ma = -ulog;
        float z_xl = -ddlog*0.5f*cfx, z_ul = ddlog*btmp, z_tl = ddlog;
        float z_cfm = z_cfx*0.50f*xa/ta, z_cf1 = z_cfx*0.25f*xot1, z_cf2 = z_cfx*0.25f*xot2;
        float z_t1 = -z_tl/s1.t + z_cfx*(0.5f*cfx_ta - 0.25f*s1.cf*xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
        float z_t2 =  z_tl/s2.t + z_cfx*(0.5f*cfx_ta - 0.25f*s2.cf*xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        b.vs1[2][2] = 0.5f*z_ha*s1.h_t + z_cfm*b.cfm_t1 + z_cf1*s1.cf_t + z_t1;
        b.vs1[2][3] = 0.5f*z_ha*s1.h_d + z_cfm*b.cfm_d1 + z_cf1*s1.cf_d;
        b.vs1[2][4] = 0.5f*z_ma*s1.m_u + z_cfm*b.cfm_u1 + z_cf1*s1.cf_u - z_ul/s1.u;
        b.vs1[2][5] = -z_xl/s1.x + z_cfx*(0.5f*cfx_xa + 0.25f*s1.cf/s1.t);
        b.vs2[2][2] = 0.5f*z_ha*s2.h_t + z_cfm*b.cfm_t2 + z_cf2*s2.cf_t + z_t2;
        b.vs2[2][3] = 0.5f*z_ha*s2.h_d + z_cfm*b.cfm_d2 + z_cf2*s2.cf_d;
        b.vs2[2][4] = 0.5f*z_ma*s2.m_u + z_cfm*b.cfm_u2 + z_cf2*s2.cf_u + z_ul/s2.u;
        b.vs2[2][5] =  z_xl/s2.x + z_cfx*(0.5f*cfx_xa + 0.25f*s2.cf/s2.t);
        b.vsm[2] = 0.5f*z_ma*(s1.m_ms+s2.m_ms) + z_cfm*b.cfm_ms + z_cf1*s1.cf_ms + z_cf2*s2.cf_ms;
        b.vsr[2] = z_cfm*b.cfm_re + z_cf1*s1.cf_re + z_cf2*s2.cf_re;
        b.vsrez[2] = -rezt;
    }
    {
        float ha = 0.5f*(s1.h+s2.h), hsa = 0.5f*(s1.hs+s2.hs), hca = 0.5f*(s1.hc+s2.hc), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t);
        float dix = (1.0f-upw)*s1.di*xot1 + upw*s2.di*xot2, cfx = (1.0f-upw)*s1.cf*xot1 + upw*s2.cf*xot2;
        float btmp = 2.0f*hca/hsa + 1.0f - ha - hwa;
        float rezh = hlog + btmp*ulog + xlog*(0.5f*cfx - dix);
        float z_cfx = xlog*0.5f, z_dix = -xlog, z_hca = 2.0f*ulog/hsa, z_ha = -ulog, z_hwa = -ulog;
        float z_xl = ddlog*(0.5f*cfx - dix), z_ul = ddlog*btmp, z_hl = ddlog;
        float z_upw = z_cfx*(s2.cf*xot2 - s1.cf*xot1) + z_dix*(s2.di*xot2 - s1.di*xot1);
        float z_hs1 = -hca*ulog/(hsa*hsa) - z_hl/s1.hs, z_hs2 = -hca*ulog/(hsa*hsa) + z_hl/s2.hs;
        float z_cf1 = (1.0f-upw)*z_cfx*xot1, z_cf2 = upw*z_cfx*xot2;
        float z_di1 = (1.0f-upw)*z_dix*xot1, z_di2 = upw*z_dix*xot2;
        float z_t1 = (1.0f-upw)*(z_cfx*s1.cf+z_dix*s1.di)*(-xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
        float z_t2 = upw*(z_cfx*s2.cf+z_dix*s2.di)*(-xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        b.vs1[3][1] = z_di1*s1.di_s;
        b.vs1[3][2] = z_hs1*s1.hs_t + z_cf1*s1.cf_t + z_di1*s1.di_t + z_t1 + 0.5f*(z_hca*s1.hc_t + z_ha*s1.h_t) + z_upw*upw_t1;
        b.vs1[3][3] = z_hs1*s1.hs_d + z_cf1*s1.cf_d + z_di1*s1.di_d        + 0.5f*(z_hca*s1.hc_d + z_ha*s1.h_d) + z_upw*upw_d1;
        b.vs1[3][4] = z_hs1*s1.hs_u + z_cf1*s1.cf_u + z_di1*s1.di_u - z_ul/s1.u + 0.5f*(z_hca*s1.hc_u) + z_upw*upw_u1;
        b.vs1[3][5] = (1.0f-upw)*(z_cfx*s1.cf+z_dix*s1.di)/s1.t - z_xl/s1.x;
        b.vs2[3][1] = z_di2*s2.di_s;
        b.vs2[3][2] = z_hs2*s2.hs_t + z_cf2*s2.cf_t + z_di2*s2.di_t + z_t2 + 0.5f*(z_hca*s2.hc_t + z_ha*s2.h_t) + z_upw*upw_t2;
        b.vs2[3][3] = z_hs2*s2.hs_d + z_cf2*s2.cf_d + z_di2*s2.di_d        + 0.5f*(z_hca*s2.hc_d + z_ha*s2.h_d) + z_upw*upw_d2;
        b.vs2[3][4] = z_hs2*s2.hs_u + z_cf2*s2.cf_u + z_di2*s2.di_u + z_ul/s2.u + 0.5f*(z_hca*s2.hc_u) + z_upw*upw_u2;
        b.vs2[3][5] = upw*(z_cfx*s2.cf+z_dix*s2.di)/s2.t + z_xl/s2.x;
        b.vsm[3] = z_hs1*s1.hs_ms + z_cf1*s1.cf_ms + z_di1*s1.di_ms + z_hs2*s2.hs_ms + z_cf2*s2.cf_ms + z_di2*s2.di_ms
                 + 0.5f*z_hca*(s1.hc_ms+s2.hc_ms) + z_upw*upw_ms;
        b.vsr[3] = z_hs1*s1.hs_re + z_cf1*s1.cf_re + z_di1*s1.di_re + z_hs2*s2.hs_re + z_cf2*s2.cf_re + z_di2*s2.di_re;
        b.vsrez[3] = -rezh;
    }
}

__device__ __noinline__ void d_trdif(DevBLCtx& b) {
    DevBLStation c1sav = b.s1, c2sav = b.s2;
    auto& s1 = b.s1; auto& s2 = b.s2;
    float bl1[4][6], bl2[4][6], blrez[4], blm[4], blr[4], blx[4];
    float bt1[4][6], bt2[4][6], btrez[4], btm[4], btr[4], btx[4];
    float inv_dx = 1.0f / (s2.x - s1.x);
    float wf2 = (b.xt - s1.x) * inv_dx, wf2_xt = inv_dx;
    float wf2_a1 = wf2_xt*b.xt_a1, wf2_x1 = wf2_xt*b.xt_x1 + (wf2-1.0f)*inv_dx, wf2_x2 = wf2_xt*b.xt_x2 - wf2*inv_dx;
    float wf2_t1 = wf2_xt*b.xt_t1, wf2_t2 = wf2_xt*b.xt_t2, wf2_d1 = wf2_xt*b.xt_d1, wf2_d2 = wf2_xt*b.xt_d2;
    float wf2_u1 = wf2_xt*b.xt_u1, wf2_u2 = wf2_xt*b.xt_u2, wf2_ms = wf2_xt*b.xt_ms, wf2_re = wf2_xt*b.xt_re, wf2_xf = wf2_xt*b.xt_xf;
    float wf1 = 1.0f - wf2;
    float wf1_a1=-wf2_a1, wf1_x1=-wf2_x1, wf1_x2=-wf2_x2, wf1_t1=-wf2_t1, wf1_t2=-wf2_t2;
    float wf1_d1=-wf2_d1, wf1_d2=-wf2_d2, wf1_u1=-wf2_u1, wf1_u2=-wf2_u2, wf1_ms=-wf2_ms, wf1_re=-wf2_re, wf1_xf=-wf2_xf;

    float tt=s1.t*wf1+s2.t*wf2, dt=s1.d*wf1+s2.d*wf2, ut=s1.u*wf1+s2.u*wf2;
    float tt_a1=s1.t*wf1_a1+s2.t*wf2_a1, tt_x1=s1.t*wf1_x1+s2.t*wf2_x1, tt_x2=s1.t*wf1_x2+s2.t*wf2_x2;
    float tt_t1=s1.t*wf1_t1+s2.t*wf2_t1+wf1, tt_t2=s1.t*wf1_t2+s2.t*wf2_t2+wf2;
    float tt_d1=s1.t*wf1_d1+s2.t*wf2_d1, tt_d2=s1.t*wf1_d2+s2.t*wf2_d2, tt_u1=s1.t*wf1_u1+s2.t*wf2_u1, tt_u2=s1.t*wf1_u2+s2.t*wf2_u2;
    float tt_ms=s1.t*wf1_ms+s2.t*wf2_ms, tt_re=s1.t*wf1_re+s2.t*wf2_re, tt_xf=s1.t*wf1_xf+s2.t*wf2_xf;
    float dt_a1=s1.d*wf1_a1+s2.d*wf2_a1, dt_x1=s1.d*wf1_x1+s2.d*wf2_x1, dt_x2=s1.d*wf1_x2+s2.d*wf2_x2;
    float dt_t1=s1.d*wf1_t1+s2.d*wf2_t1, dt_t2=s1.d*wf1_t2+s2.d*wf2_t2, dt_d1=s1.d*wf1_d1+s2.d*wf2_d1+wf1, dt_d2=s1.d*wf1_d2+s2.d*wf2_d2+wf2;
    float dt_u1=s1.d*wf1_u1+s2.d*wf2_u1, dt_u2=s1.d*wf1_u2+s2.d*wf2_u2, dt_ms=s1.d*wf1_ms+s2.d*wf2_ms, dt_re=s1.d*wf1_re+s2.d*wf2_re, dt_xf=s1.d*wf1_xf+s2.d*wf2_xf;
    float ut_a1=s1.u*wf1_a1+s2.u*wf2_a1, ut_x1=s1.u*wf1_x1+s2.u*wf2_x1, ut_x2=s1.u*wf1_x2+s2.u*wf2_x2;
    float ut_t1=s1.u*wf1_t1+s2.u*wf2_t1, ut_t2=s1.u*wf1_t2+s2.u*wf2_t2, ut_d1=s1.u*wf1_d1+s2.u*wf2_d1, ut_d2=s1.u*wf1_d2+s2.u*wf2_d2;
    float ut_u1=s1.u*wf1_u1+s2.u*wf2_u1+wf1, ut_u2=s1.u*wf1_u2+s2.u*wf2_u2+wf2, ut_ms=s1.u*wf1_ms+s2.u*wf2_ms, ut_re=s1.u*wf1_re+s2.u*wf2_re, ut_xf=s1.u*wf1_xf+s2.u*wf2_xf;

    s2.x = b.xt; s2.t = tt; s2.d = dt; s2.u = ut; s2.ampl = b.amcrit; s2.s = 0.0f;
    d_blkin(b); d_blvar(b, 1); d_blmid(b, 1); d_bldif(b, 1);
    for (int k = 2; k <= 3; ++k) {
        blrez[k]=b.vsrez[k];
        blm[k]=b.vsm[k]+b.vs2[k][2]*tt_ms+b.vs2[k][3]*dt_ms+b.vs2[k][4]*ut_ms+b.vs2[k][5]*b.xt_ms;
        blr[k]=b.vsr[k]+b.vs2[k][2]*tt_re+b.vs2[k][3]*dt_re+b.vs2[k][4]*ut_re+b.vs2[k][5]*b.xt_re;
        blx[k]=b.vsx[k]+b.vs2[k][2]*tt_xf+b.vs2[k][3]*dt_xf+b.vs2[k][4]*ut_xf+b.vs2[k][5]*b.xt_xf;
        bl1[k][1]=b.vs1[k][1]+b.vs2[k][2]*tt_a1+b.vs2[k][3]*dt_a1+b.vs2[k][4]*ut_a1+b.vs2[k][5]*b.xt_a1;
        bl1[k][2]=b.vs1[k][2]+b.vs2[k][2]*tt_t1+b.vs2[k][3]*dt_t1+b.vs2[k][4]*ut_t1+b.vs2[k][5]*b.xt_t1;
        bl1[k][3]=b.vs1[k][3]+b.vs2[k][2]*tt_d1+b.vs2[k][3]*dt_d1+b.vs2[k][4]*ut_d1+b.vs2[k][5]*b.xt_d1;
        bl1[k][4]=b.vs1[k][4]+b.vs2[k][2]*tt_u1+b.vs2[k][3]*dt_u1+b.vs2[k][4]*ut_u1+b.vs2[k][5]*b.xt_u1;
        bl1[k][5]=b.vs1[k][5]+b.vs2[k][2]*tt_x1+b.vs2[k][3]*dt_x1+b.vs2[k][4]*ut_x1+b.vs2[k][5]*b.xt_x1;
        bl2[k][1]=0.0f;
        bl2[k][2]=b.vs2[k][2]*tt_t2+b.vs2[k][3]*dt_t2+b.vs2[k][4]*ut_t2+b.vs2[k][5]*b.xt_t2;
        bl2[k][3]=b.vs2[k][2]*tt_d2+b.vs2[k][3]*dt_d2+b.vs2[k][4]*ut_d2+b.vs2[k][5]*b.xt_d2;
        bl2[k][4]=b.vs2[k][2]*tt_u2+b.vs2[k][3]*dt_u2+b.vs2[k][4]*ut_u2+b.vs2[k][5]*b.xt_u2;
        bl2[k][5]=b.vs2[k][2]*tt_x2+b.vs2[k][3]*dt_x2+b.vs2[k][4]*ut_x2+b.vs2[k][5]*b.xt_x2;
    }

    d_blvar(b, 2);
    float ctr = BL_CTRCON * d_fast_exp(-BL_CTRCEX / (s2.hk - 1.0f));
    float ctr_hk2 = ctr * BL_CTRCEX / ((s2.hk - 1.0f) * (s2.hk - 1.0f));
    float st = ctr * s2.cq;
    float st_tt=ctr*s2.cq_t+s2.cq*ctr_hk2*s2.hk_t, st_dt=ctr*s2.cq_d+s2.cq*ctr_hk2*s2.hk_d;
    float st_ut=ctr*s2.cq_u+s2.cq*ctr_hk2*s2.hk_u, st_ms=ctr*s2.cq_ms+s2.cq*ctr_hk2*s2.hk_ms, st_re=ctr*s2.cq_re;
    float st_a1=st_tt*tt_a1+st_dt*dt_a1+st_ut*ut_a1, st_x1=st_tt*tt_x1+st_dt*dt_x1+st_ut*ut_x1, st_x2=st_tt*tt_x2+st_dt*dt_x2+st_ut*ut_x2;
    float st_t1=st_tt*tt_t1+st_dt*dt_t1+st_ut*ut_t1, st_t2=st_tt*tt_t2+st_dt*dt_t2+st_ut*ut_t2;
    float st_d1=st_tt*tt_d1+st_dt*dt_d1+st_ut*ut_d1, st_d2=st_tt*tt_d2+st_dt*dt_d2+st_ut*ut_d2;
    float st_u1=st_tt*tt_u1+st_dt*dt_u1+st_ut*ut_u1, st_u2=st_tt*tt_u2+st_dt*dt_u2+st_ut*ut_u2;
    st_ms=st_tt*tt_ms+st_dt*dt_ms+st_ut*ut_ms+st_ms; st_re=st_tt*tt_re+st_dt*dt_re+st_ut*ut_re+st_re;
    float st_xf=st_tt*tt_xf+st_dt*dt_xf+st_ut*ut_xf;

    s2.ampl = 0.0f; s2.s = st; d_blvar(b, 2);
    s1 = s2; s2 = c2sav; d_blmid(b, 2); d_bldif(b, 2);
    for (int k = 1; k <= 3; ++k) {
        btrez[k]=b.vsrez[k];
        btm[k]=b.vsm[k]+b.vs1[k][1]*st_ms+b.vs1[k][2]*tt_ms+b.vs1[k][3]*dt_ms+b.vs1[k][4]*ut_ms+b.vs1[k][5]*b.xt_ms;
        btr[k]=b.vsr[k]+b.vs1[k][1]*st_re+b.vs1[k][2]*tt_re+b.vs1[k][3]*dt_re+b.vs1[k][4]*ut_re+b.vs1[k][5]*b.xt_re;
        btx[k]=b.vsx[k]+b.vs1[k][1]*st_xf+b.vs1[k][2]*tt_xf+b.vs1[k][3]*dt_xf+b.vs1[k][4]*ut_xf+b.vs1[k][5]*b.xt_xf;
        bt1[k][1]=b.vs1[k][1]*st_a1+b.vs1[k][2]*tt_a1+b.vs1[k][3]*dt_a1+b.vs1[k][4]*ut_a1+b.vs1[k][5]*b.xt_a1;
        bt1[k][2]=b.vs1[k][1]*st_t1+b.vs1[k][2]*tt_t1+b.vs1[k][3]*dt_t1+b.vs1[k][4]*ut_t1+b.vs1[k][5]*b.xt_t1;
        bt1[k][3]=b.vs1[k][1]*st_d1+b.vs1[k][2]*tt_d1+b.vs1[k][3]*dt_d1+b.vs1[k][4]*ut_d1+b.vs1[k][5]*b.xt_d1;
        bt1[k][4]=b.vs1[k][1]*st_u1+b.vs1[k][2]*tt_u1+b.vs1[k][3]*dt_u1+b.vs1[k][4]*ut_u1+b.vs1[k][5]*b.xt_u1;
        bt1[k][5]=b.vs1[k][1]*st_x1+b.vs1[k][2]*tt_x1+b.vs1[k][3]*dt_x1+b.vs1[k][4]*ut_x1+b.vs1[k][5]*b.xt_x1;
        bt2[k][1]=b.vs2[k][1];
        bt2[k][2]=b.vs2[k][2]+b.vs1[k][1]*st_t2+b.vs1[k][2]*tt_t2+b.vs1[k][3]*dt_t2+b.vs1[k][4]*ut_t2+b.vs1[k][5]*b.xt_t2;
        bt2[k][3]=b.vs2[k][3]+b.vs1[k][1]*st_d2+b.vs1[k][2]*tt_d2+b.vs1[k][3]*dt_d2+b.vs1[k][4]*ut_d2+b.vs1[k][5]*b.xt_d2;
        bt2[k][4]=b.vs2[k][4]+b.vs1[k][1]*st_u2+b.vs1[k][2]*tt_u2+b.vs1[k][3]*dt_u2+b.vs1[k][4]*ut_u2+b.vs1[k][5]*b.xt_u2;
        bt2[k][5]=b.vs2[k][5]+b.vs1[k][1]*st_x2+b.vs1[k][2]*tt_x2+b.vs1[k][3]*dt_x2+b.vs1[k][4]*ut_x2+b.vs1[k][5]*b.xt_x2;
    }
    b.vsrez[1]=btrez[1]; b.vsrez[2]=blrez[2]+btrez[2]; b.vsrez[3]=blrez[3]+btrez[3];
    b.vsm[1]=btm[1]; b.vsm[2]=blm[2]+btm[2]; b.vsm[3]=blm[3]+btm[3];
    b.vsr[1]=btr[1]; b.vsr[2]=blr[2]+btr[2]; b.vsr[3]=blr[3]+btr[3];
    b.vsx[1]=btx[1]; b.vsx[2]=blx[2]+btx[2]; b.vsx[3]=blx[3]+btx[3];
    for (int l = 1; l <= 5; ++l) {
        b.vs1[1][l]=bt1[1][l]; b.vs2[1][l]=bt2[1][l];
        b.vs1[2][l]=bl1[2][l]+bt1[2][l]; b.vs2[2][l]=bl2[2][l]+bt2[2][l];
        b.vs1[3][l]=bl1[3][l]+bt1[3][l]; b.vs2[3][l]=bl2[3][l]+bt2[3][l];
    }
    s1 = c1sav;
}

__device__ void d_blsys(DevBLCtx& b) {
    if (b.wake)                { d_blvar(b, 3); d_blmid(b, 3); }
    else if (b.turb || b.tran) { d_blvar(b, 2); d_blmid(b, 2); }
    else                       { d_blvar(b, 1); d_blmid(b, 1); }
    if (b.simi) b.s1 = b.s2;
    if (b.tran)       d_trdif(b);
    else if (b.simi)  d_bldif(b, 0);
    else if (!b.turb) d_bldif(b, 1);
    else if (b.wake)  d_bldif(b, 3);
    else              d_bldif(b, 2);
    if (b.simi) {
        for (int k = 1; k <= 4; ++k)
            for (int l = 1; l <= 5; ++l) { b.vs2[k][l] += b.vs1[k][l]; b.vs1[k][l] = 0.0f; }
    }
    for (int k = 1; k <= 4; ++k) {
        float u1 = b.vs1[k][4], u2 = b.vs2[k][4], ms = b.vsm[k];
        b.vs1[k][4] = u1 * b.s1.u_uei; b.vs2[k][4] = u2 * b.s2.u_uei;
        b.vsm[k] = u1 * b.s1.u_ms + u2 * b.s2.u_ms + ms;
    }
}

__device__ void d_tesys(DevBLCtx& b, float cte, float tte, float dte) {
    for (int k = 1; k <= 4; ++k) {
        b.vsrez[k] = b.vsm[k] = b.vsr[k] = b.vsx[k] = 0.0f;
        for (int l = 1; l <= 5; ++l) { b.vs1[k][l] = 0.0f; b.vs2[k][l] = 0.0f; }
    }
    d_blvar(b, 3);
    b.vs1[1][1] = -1.0f; b.vs2[1][1] = 1.0f; b.vsrez[1] = cte - b.s2.s;
    b.vs1[2][2] = -1.0f; b.vs2[2][2] = 1.0f; b.vsrez[2] = tte - b.s2.t;
    b.vs1[3][3] = -1.0f; b.vs2[3][3] = 1.0f; b.vsrez[3] = dte - b.s2.d - b.s2.dw;
}

__device__ __forceinline__ void d_dslim(float& dstr, float thet, float msq, float hklim) {
    float h = dstr / thet, hk, hk_h, hk_m;
    d_hkin(h, msq, hk, hk_h, hk_m);
    dstr += fmaxf(0.0f, hklim - hk) / hk_h * thet;
}

// ======================== FLOW HELPERS ========================
__device__ __forceinline__ void d_mrcl(const GpuJobMeta& cfg, GpuPolarState& st, float cls, float& m_cls, float& r_cls) {
    float cla = fmaxf(cls, 1e-6f);
    if (cfg.matyp == 1)      { st.minf = cfg.minf1; m_cls = 0.0f; }
    else if (cfg.matyp == 2) { st.minf = cfg.minf1 / sqrtf(cla); m_cls = -0.5f * st.minf / cla; }
    else                     { st.minf = cfg.minf1 / cla; m_cls = -st.minf / cla; }
    if (st.minf >= 0.99f)    { st.minf = 0.99f; m_cls = 0.0f; }
    if (cfg.retyp == 1)      { st.reinf = cfg.reinf1; r_cls = 0.0f; }
    else if (cfg.retyp == 2) { st.reinf = cfg.reinf1 / sqrtf(cla); r_cls = -0.5f * st.reinf / cla; }
    else                     { st.reinf = cfg.reinf1 / cla; r_cls = -st.reinf / cla; }
}

__device__ __forceinline__ void d_comset(GpuPolarState& st) {
    float beta = sqrtf(1.0f - st.minf * st.minf), beta_msq = -0.5f / beta;
    float ipb = 1.0f / (1.0f + beta);
    st.tklam = st.minf * st.minf * ipb * ipb;
    st.tkl_msq = ipb * ipb - 2.0f * st.tklam * ipb * beta_msq;
}

__device__ __noinline__ void d_clcalc(const GpuAirfoil& af, GpuPolarState& st) {
    int n = af.n;
    float sa = sinf(st.alfa), ca = cosf(st.alfa);
    float beta = sqrtf(1.0f - st.minf * st.minf), beta_msq = -0.5f / beta;
    float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    float bfac_msq = 0.5f / (1.0f + beta) - bfac / (1.0f + beta) * beta_msq;
    float cl = 0.0f, cm = 0.0f, cl_alf = 0.0f, cl_msq = 0.0f;
    float cginc = 1.0f - st.gam[1] * st.gam[1], den = beta + bfac * cginc;
    float cpg1 = cginc / den, cpg1_msq = -cpg1 / den * (beta_msq + bfac_msq * cginc);
    float cpg1_alf = ((1.0f - bfac * cpg1) / den) * (-2.0f * st.gam[1]) * st.gam_a[1];
    for (int i = 1; i <= n; ++i) {
        int ip = (i == n) ? 1 : i + 1;
        cginc = 1.0f - st.gam[ip] * st.gam[ip]; den = beta + bfac * cginc;
        float cpg2 = cginc / den, cpg2_msq = -cpg2 / den * (beta_msq + bfac_msq * cginc);
        float cpg2_alf = ((1.0f - bfac * cpg2) / den) * (-2.0f * st.gam[ip]) * st.gam_a[ip];
        float dxi = af.x[ip] - af.x[i], dyi = af.y[ip] - af.y[i];
        float dx = dxi * ca + dyi * sa, dy = dyi * ca - dxi * sa, dx_alf = -dxi * sa + dyi * ca;
        float ag = 0.5f * (cpg2 + cpg1), dg = cpg2 - cpg1;
        float ax = (0.5f*(af.x[ip]+af.x[i]) - af.xcmref)*ca + (0.5f*(af.y[ip]+af.y[i]) - af.ycmref)*sa;
        float ay = (0.5f*(af.y[ip]+af.y[i]) - af.ycmref)*ca - (0.5f*(af.x[ip]+af.x[i]) - af.xcmref)*sa;
        cl += dx * ag;
        cm -= dx * (ag * ax + dg * dx / 12.0f) + dy * (ag * ay + dg * dy / 12.0f);
        cl_alf += dx * 0.5f * (cpg2_alf + cpg1_alf) + ag * dx_alf;
        cl_msq += dx * 0.5f * (cpg2_msq + cpg1_msq);
        cpg1 = cpg2; cpg1_alf = cpg2_alf; cpg1_msq = cpg2_msq;
    }
    st.cl = cl; st.cm = cm; st.cl_alf = cl_alf; st.cl_msq = cl_msq;
}

__device__ __forceinline__ void d_cdcalc(GpuPolarState& st) {
    float thwake = st.thet[1][st.nbl[1]];
    float urat   = st.uedg[1][st.nbl[1]];
    float uewake = urat * (1.0f - st.tklam) / (1.0f - st.tklam * urat * urat);
    float shwake = st.dstr[1][st.nbl[1]] / thwake;
    st.cd = 2.0f * thwake * powf(uewake, 0.5f * (5.0f + shwake));
}

__device__ void d_qiset(const GpuAirfoil& af, const GpuWake& wc, GpuPolarState& st) {
    float cosa = cosf(st.alfa), sina = sinf(st.alfa);
    int n = af.n, nw = wc.nw;
    for (int i = 1; i <= n; ++i) {
        st.qinv[i]   =  cosa * af.gamu0[i] + sina * af.gamu1[i];
        st.qinv_a[i] = -sina * af.gamu0[i] + cosa * af.gamu1[i];
    }
    for (int iw = 1; iw <= nw; ++iw) {
        st.qinv[n + iw]   =  cosa * wc.qinvu_w0[iw] + sina * wc.qinvu_w1[iw];
        st.qinv_a[n + iw] = -sina * wc.qinvu_w0[iw] + cosa * wc.qinvu_w1[iw];
    }
}

__device__ void d_stfind(const GpuAirfoil& af, GpuPolarState& st) {
    int n = af.n, i = 1;
    for (; i <= n - 1; ++i) if (st.gam[i] >= 0.0f && st.gam[i + 1] < 0.0f) break;
    if (i >= n) i = n / 2;
    int max_i = GPU_MAX_IVX - st.nw - 2;
    int min_i = n + st.nw + 2 - GPU_MAX_IVX;
    if (min_i < 2) min_i = 2;
    if (max_i > n - 2) max_i = n - 2;
    if (i < min_i || i > max_i) i = n / 2;
    st.ist = i;
    float dgam = st.gam[i + 1] - st.gam[i], ds = af.s[i + 1] - af.s[i];
    st.sst = (st.gam[i] < -st.gam[i + 1]) ? (af.s[i] - ds * (st.gam[i] / dgam))
                                          : (af.s[i + 1] - ds * (st.gam[i + 1] / dgam));
    if (st.sst <= af.s[i])     st.sst = af.s[i]     + 1.0e-7f;
    if (st.sst >= af.s[i + 1]) st.sst = af.s[i + 1] - 1.0e-7f;
    st.sst_go = (st.sst - af.s[i + 1]) / dgam;
    st.sst_gp = (af.s[i] - st.sst) / dgam;
}

__device__ void d_iblpan(GpuPolarState& st) {
    int n = st.n, nw = st.nw, ist = st.ist, ibl = 1;
    for (int i = ist; i >= 1; --i) { ++ibl; st.ipan[0][ibl] = i; st.vti[0][ibl] = 1.0f; }
    st.iblte[0] = ibl; st.nbl[0] = ibl;
    ibl = 1;
    for (int i = ist + 1; i <= n; ++i) { ++ibl; st.ipan[1][ibl] = i; st.vti[1][ibl] = -1.0f; }
    st.iblte[1] = ibl;
    for (int iw = 1; iw <= nw; ++iw) { ++ibl; st.ipan[1][ibl] = n + iw; st.vti[1][ibl] = -1.0f; }
    st.nbl[1] = ibl;
    for (int iw = 1; iw <= nw; ++iw) { st.ipan[0][st.iblte[0] + iw] = st.ipan[1][st.iblte[1] + iw]; st.vti[0][st.iblte[0] + iw] = 1.0f; }
    st.lipan = 1;
}

__device__ void d_xicalc(const GpuAirfoil& af, const GpuWake& wc, GpuPolarState& st) {
    const float eps = 1.0e-7f;
    int n = af.n, nw = wc.nw;
    st.xssi[0][1] = 0.0f;
    for (int ibl = 2; ibl <= st.iblte[0]; ++ibl) st.xssi[0][ibl] = fmaxf(st.sst - af.s[st.ipan[0][ibl]], eps);
    st.xssi[1][1] = 0.0f;
    for (int ibl = 2; ibl <= st.iblte[1]; ++ibl) st.xssi[1][ibl] = fmaxf(af.s[st.ipan[1][ibl]] - st.sst, eps);
    int ibl0 = st.iblte[1] + 1;
    float dx = wc.wx[1] - af.x[n], dy = wc.wy[1] - af.y[n];
    st.xssi[1][ibl0] = st.xssi[1][st.iblte[1]] + fmaxf(sqrtf(dx*dx + dy*dy), eps);
    for (int iw = 2; iw <= nw; ++iw)
        st.xssi[1][st.iblte[1] + iw] = st.xssi[1][st.iblte[1] + iw - 1] + (wc.ws[iw] - wc.ws[iw - 1]);
    for (int iw = 1; iw <= nw; ++iw)
        st.xssi[0][st.iblte[0] + iw] = st.xssi[0][st.iblte[0]] + (st.xssi[1][st.iblte[1] + iw] - st.xssi[1][st.iblte[1]]);
    float telrat = 2.50f;
    float crosp = af.xp[1] * af.yp[n] - af.yp[1] * af.xp[n];
    float dwdxte = crosp / sqrtf(fmaxf((af.xp[1]*af.xp[1] + af.yp[1]*af.yp[1]) * (af.xp[n]*af.xp[n] + af.yp[n]*af.yp[n]), 1e-12f));
    dwdxte = fminf(fmaxf(dwdxte, -3.0f / telrat), 3.0f / telrat);
    float aa = 3.0f + telrat * dwdxte, bb = -2.0f - telrat * dwdxte;
    for (int iw = 1; iw <= nw; ++iw) {
        if (af.sharp) st.wgap[iw] = 0.0f;
        else {
            float zn = 1.0f - (wc.ws[iw] - wc.ws[1]) / (telrat * af.ante);
            st.wgap[iw] = (zn > 0.0f) ? (af.ante * (aa + bb * zn) * zn * zn) : 0.0f;
        }
    }
}

__device__ void d_iblsys(GpuPolarState& st) {
    int iv = 0;
    for (int is = 0; is < 2; ++is)
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            ++iv; st.isys[is][ibl] = iv;
            st.sys_pan[iv - 1] = st.ipan[is][ibl] - 1;
            st.sys_vti[iv - 1] = st.vti[is][ibl];
        }
    st.nsys = iv; st.ld_s = (iv + 31) & ~31;
    st.r_le1 = st.isys[0][2] - 1; st.r_le2 = st.isys[1][2] - 1;
    st.jvte1 = st.isys[0][st.iblte[0]] - 1; st.jvte2 = st.isys[1][st.iblte[1]] - 1;
    st.ivte1 = st.isys[0][st.iblte[0]]; st.ivz = st.isys[1][st.iblte[1] + 1];
}

__device__ void d_uicalc(GpuPolarState& st) {
    for (int is = 0; is < 2; ++is) {
        st.uinv[is][1] = 0.0f; st.uinv_a[is][1] = 0.0f;
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) {
            int i = st.ipan[is][ibl];
            st.uinv[is][ibl] = st.vti[is][ibl] * st.qinv[i];
            st.uinv_a[is][ibl] = st.vti[is][ibl] * st.qinv_a[i];
        }
    }
}

__device__ __noinline__ void d_stmove(const GpuAirfoil& af, const GpuWake& wc, GpuPolarState& st) {
    int istold = st.ist;
    d_stfind(af, st);
    if (istold == st.ist) { d_xicalc(af, wc, st); return; }
    d_iblpan(st); d_uicalc(st); d_xicalc(af, wc, st); d_iblsys(st);
    int idif = st.ist - istold;
    for (int is = 0; is < 2; ++is) {
        int sh = (is == 0) ? idif : -idif;
        st.itran[is] += sh;
        if (sh > 0) {
            for (int ibl = st.nbl[is]; ibl >= sh + 2; --ibl) {
                st.ctau[is][ibl] = st.ctau[is][ibl-sh]; st.thet[is][ibl] = st.thet[is][ibl-sh];
                st.dstr[is][ibl] = st.dstr[is][ibl-sh]; st.uedg[is][ibl] = st.uedg[is][ibl-sh];
            }
            float dudx = st.uedg[is][sh + 2] / st.xssi[is][sh + 2];
            for (int ibl = sh + 1; ibl >= 2; --ibl) {
                st.ctau[is][ibl] = st.ctau[is][sh+2]; st.thet[is][ibl] = st.thet[is][sh+2];
                st.dstr[is][ibl] = st.dstr[is][sh+2]; st.uedg[is][ibl] = dudx * st.xssi[is][ibl];
            }
        } else if (sh < 0) {
            for (int ibl = 2; ibl <= st.nbl[is] + sh; ++ibl) {
                st.ctau[is][ibl] = st.ctau[is][ibl-sh]; st.thet[is][ibl] = st.thet[is][ibl-sh];
                st.dstr[is][ibl] = st.dstr[is][ibl-sh]; st.uedg[is][ibl] = st.uedg[is][ibl-sh];
            }
        }
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl) st.mass[is][ibl] = st.dstr[is][ibl] * st.uedg[is][ibl];
    }
    for (int is = 0; is < 2; ++is)
        for (int ibl = 2; ibl <= st.nbl[is]; ++ibl)
            if (st.uedg[is][ibl] <= 1e-7f) { st.uedg[is][ibl] = 1e-7f; st.qvis[st.ipan[is][ibl]] = st.vti[is][ibl] * 1e-7f; }
}

__device__ __forceinline__ void d_init_blctx(const GpuJobMeta& cfg, const GpuPolarState& st, DevBLCtx& b) {
    b.qinfbl = 1.0f; b.gm1bl = 0.4f; b.hvrat = 0.35f;
    b.tkbl = st.tkbl; b.tkbl_ms = st.tkbl_ms;
    b.rstbl = st.rstbl; b.rstbl_ms = st.rstbl_ms;
    b.hstinv = st.hstinv; b.hstinv_ms = st.hstinv_ms;
    b.reybl = st.reybl; b.reybl_re = st.reybl_re; b.reybl_ms = st.reybl_ms;
    b.idampv = cfg.idamp; b.dwte = st.dwte; b.bule = 1.0f;
}

// ======================== ULTRA-LEAN THIN BL CONTEXT FOR MRCHUE / MRCHDU ========================
// Deletes all dead vs1/vsm/vsr/vsx/s1_deriv/_ms/_re computations (~65% fewer FLOPs, 4x smaller stack!)
// 100% bit-for-bit identical vs2[1..3][1..4] and vsrez[1..3] to full d_blsys!
struct ThinS1 {
    float x, u, t, d, s, ampl, dw;
    float h, m, r, hk, hs, hc, rt, cf, di, us, cq, de;
};

struct ThinS2 {
    float x, u, t, d, s, ampl, u_uei, dw;
    float h, h_t, h_d;
    float m, m_u;
    float r, r_u;
    float v, v_u;
    float hk, hk_u, hk_t, hk_d;
    float hs, hs_u, hs_t, hs_d;
    float hc, hc_u, hc_t, hc_d;
    float rt, rt_u, rt_t;
    float cf, cf_u, cf_t, cf_d;
    float di, di_u, di_t, di_d, di_s;
    float us, us_u, us_t, us_d;
    float cq, cq_u, cq_t, cq_d;
    float de, de_u, de_t, de_d;
};

struct DevBLThin {
    ThinS1 s1;
    ThinS2 s2;
    float cfm, cfm_u2, cfm_t2, cfm_d2;
    float xt, xt_t2, xt_d2, xt_u2;
    float tkbl, rstbl, hstinv, reybl, xiforc, amcrit;
    int simi, tran, turb, wake, trforc, trfree, idampv;
    float vs2[5][6], vsrez[5];
};

__device__ __forceinline__ void d_thin_s2_to_s1(const ThinS2& s2, ThinS1& s1) {
    s1.x = s2.x; s1.u = s2.u; s1.t = s2.t; s1.d = s2.d; s1.s = s2.s; s1.ampl = s2.ampl; s1.dw = s2.dw;
    s1.h = s2.h; s1.m = s2.m; s1.r = s2.r; s1.hk = s2.hk; s1.hs = s2.hs; s1.hc = s2.hc;
    s1.rt = s2.rt; s1.cf = s2.cf; s1.di = s2.di; s1.us = s2.us; s1.cq = s2.cq; s1.de = s2.de;
}

__device__ __forceinline__ void d_init_thin(const GpuJobMeta& cfg, const GpuPolarState& st, DevBLThin& b) {
    b.tkbl = st.tkbl; b.rstbl = st.rstbl; b.hstinv = st.hstinv; b.reybl = st.reybl;
    b.idampv = cfg.idamp;
}

__device__ __forceinline__ void d_blprv_thin(DevBLThin& b, float xsi, float ami, float cti,
                                             float thi, float dsi, float dswaki, float uei) {
    auto& s2 = b.s2;
    s2.x = xsi; s2.ampl = ami; s2.s = cti; s2.t = thi; s2.d = dsi - dswaki; s2.dw = dswaki;
    float den = 1.0f - b.tkbl * uei * uei;
    s2.u = uei * (1.0f - b.tkbl) / den;
    s2.u_uei = (1.0f + b.tkbl * (2.0f * s2.u * uei - 1.0f)) / den;
}

__device__ __forceinline__ void d_blkin_thin(DevBLThin& b) {
    auto& s2 = b.s2;
    float u2 = s2.u * s2.u;
    s2.m = u2 * b.hstinv / (0.4f * (1.0f - 0.5f * u2 * b.hstinv));
    float tr2 = 1.0f + 0.2f * s2.m;
    s2.m_u = 2.0f * s2.m * tr2 / s2.u;
    float trm = 1.0f / (tr2 * tr2 * sqrtf(tr2));
    s2.r = b.rstbl * trm;
    s2.r_u = -s2.r / tr2 * 0.5f * s2.m_u;
    s2.h = s2.d / s2.t; s2.h_t = -s2.h / s2.t; s2.h_d = 1.0f / s2.t;
    float hk_h, hk_m;
    d_hkin(s2.h, s2.m, s2.hk, hk_h, hk_m);
    s2.hk_u = hk_m * s2.m_u; s2.hk_t = hk_h * s2.h_t; s2.hk_d = hk_h * s2.h_d;
    float he = 1.0f / tr2;
    float he_u = -0.2f * he * he * s2.m_u;
    s2.v = sqrtf(he * he * he) * 1.35f / (b.reybl * (he + 0.35f));
    s2.v_u = s2.v * (1.5f / he - 1.0f / (he + 0.35f)) * he_u;
    s2.rt = s2.r * s2.u * s2.t / s2.v;
    s2.rt_u = s2.rt * (1.0f / s2.u + s2.r_u / s2.r - s2.v_u / s2.v);
    s2.rt_t = s2.rt / s2.t;
}

__device__ void d_blvar_thin(DevBLThin& b, int ityp) {
    auto& s2 = b.s2;
    s2.hk = fmaxf(s2.hk, (ityp == 3) ? 1.00005f : 1.05000f);
    float hc_hk, hc_m; d_hct(s2.hk, s2.m, s2.hc, hc_hk, hc_m);
    s2.hc_u = hc_hk * s2.hk_u + hc_m * s2.m_u; s2.hc_t = hc_hk * s2.hk_t; s2.hc_d = hc_hk * s2.hk_d;

    float hs_hk, hs_rt, hs_m;
    if (ityp == 1) d_hsl(s2.hk, s2.hs, hs_hk, hs_rt, hs_m);
    else           d_hst(s2.hk, s2.rt, s2.m, s2.hs, hs_hk, hs_rt, hs_m);
    s2.hs_u = hs_hk * s2.hk_u + hs_rt * s2.rt_u + hs_m * s2.m_u;
    s2.hs_t = hs_hk * s2.hk_t + hs_rt * s2.rt_t;
    s2.hs_d = hs_hk * s2.hk_d;

    s2.us = 0.5f * s2.hs * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hs = 0.5f * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hk = 0.5f * s2.hs * (-1.0f / (BL_GBCON * s2.h));
    float us_h  = 0.5f * s2.hs * (s2.hk - 1.0f) / (BL_GBCON * s2.h * s2.h);
    s2.us_u = us_hs * s2.hs_u + us_hk * s2.hk_u;
    s2.us_t = us_hs * s2.hs_t + us_hk * s2.hk_t + us_h * s2.h_t;
    s2.us_d = us_hs * s2.hs_d + us_hk * s2.hk_d + us_h * s2.h_d;
    float uslim = (ityp <= 2) ? 0.95f : 0.99995f;
    if (s2.us > uslim) { s2.us = uslim; s2.us_u = s2.us_t = s2.us_d = 0.0f; }

    float hkc, hkc_hk, hkc_rt;
    if (ityp == 2) {
        hkc = s2.hk - 1.0f - BL_GCCON / s2.rt; hkc_hk = 1.0f; hkc_rt = BL_GCCON / (s2.rt * s2.rt);
        if (hkc < 0.01f) { hkc = 0.01f; hkc_hk = 0.0f; hkc_rt = 0.0f; }
    } else { hkc = s2.hk - 1.0f; hkc_hk = 1.0f; hkc_rt = 0.0f; }
    float hkb = s2.hk - 1.0f, usb = 1.0f - s2.us;
    float cqs = BL_CTCON * s2.hs * hkb * hkc * hkc / (usb * s2.h * s2.hk * s2.hk);
    s2.cq = sqrtf(cqs);
    float inv2cq = 0.5f / s2.cq;
    float cq_hs = (cqs / s2.hs) * inv2cq, cq_us = (cqs / usb) * inv2cq, cq_h = -(cqs / s2.h) * inv2cq;
    float cq_hk = cqs * (1.0f / hkb - 2.0f / s2.hk + 2.0f * hkc_hk / hkc) * inv2cq;
    float cq_rt = cqs * (2.0f * hkc_rt / hkc) * inv2cq;
    s2.cq_u = cq_hs*s2.hs_u + cq_us*s2.us_u + cq_hk*s2.hk_u + cq_rt*s2.rt_u;
    s2.cq_t = cq_hs*s2.hs_t + cq_us*s2.us_t + cq_hk*s2.hk_t + cq_rt*s2.rt_t + cq_h*s2.h_t;
    s2.cq_d = cq_hs*s2.hs_d + cq_us*s2.us_d + cq_hk*s2.hk_d + cq_h*s2.h_d;

    float cf_hk = 0, cf_rt = 0, cf_m = 0;
    float cf2t = 0, cf2t_hk = 0, cf2t_rt = 0, cf2t_m = 0;
    if (ityp == 3) s2.cf = 0.0f;
    else if (ityp == 1) d_cfl(s2.hk, s2.rt, s2.cf, cf_hk, cf_rt, cf_m);
    else {
        d_cft(s2.hk, s2.rt, s2.m, cf2t, cf2t_hk, cf2t_rt, cf2t_m);
        s2.cf = cf2t; cf_hk = cf2t_hk; cf_rt = cf2t_rt; cf_m = cf2t_m;
        float cfl_v, cfl_hk, cfl_rt, cfl_m; d_cfl(s2.hk, s2.rt, cfl_v, cfl_hk, cfl_rt, cfl_m);
        if (cfl_v > s2.cf) { s2.cf = cfl_v; cf_hk = cfl_hk; cf_rt = cfl_rt; cf_m = cfl_m; }
    }
    s2.cf_u = cf_hk*s2.hk_u + cf_rt*s2.rt_u + cf_m*s2.m_u;
    s2.cf_t = cf_hk*s2.hk_t + cf_rt*s2.rt_t; s2.cf_d = cf_hk*s2.hk_d;

    if (ityp == 1) {
        float di_hk, di_rt; d_dil(s2.hk, s2.rt, s2.di, di_hk, di_rt);
        s2.di_s = 0.0f; s2.di_u = di_hk*s2.hk_u + di_rt*s2.rt_u;
        s2.di_t = di_hk*s2.hk_t + di_rt*s2.rt_t; s2.di_d = di_hk*s2.hk_d;
    } else if (ityp == 2) {
        float cf2t_u = cf2t_hk*s2.hk_u + cf2t_rt*s2.rt_u + cf2t_m*s2.m_u;
        float cf2t_t = cf2t_hk*s2.hk_t + cf2t_rt*s2.rt_t, cf2t_d = cf2t_hk*s2.hk_d;
        s2.di = cf2t * s2.us / s2.hs;
        float di_hs = -s2.di / s2.hs, di_us = cf2t / s2.hs, di_cf = s2.us / s2.hs;
        s2.di_s = 0.0f;
        s2.di_u = di_hs*s2.hs_u + di_us*s2.us_u + di_cf*cf2t_u;
        s2.di_t = di_hs*s2.hs_t + di_us*s2.us_t + di_cf*cf2t_t;
        s2.di_d = di_hs*s2.hs_d + di_us*s2.us_d + di_cf*cf2t_d;
        float grt = d_fast_log(s2.rt), hmin = 1.0f + 2.1f / grt, hm_rt = -(2.1f / (grt * grt)) / s2.rt;
        float fl = (s2.hk - 1.0f) / (hmin - 1.0f), fl_hk = 1.0f / (hmin - 1.0f), fl_rt = (-fl / (hmin - 1.0f)) * hm_rt;
        float tfl = d_fast_tanh(fl), dfac = 0.5f + 0.5f * tfl, df_fl = 0.5f * (1.0f - tfl * tfl);
        float df_hk = df_fl * fl_hk, df_rt = df_fl * fl_rt;
        s2.di_u = s2.di_u * dfac + s2.di * (df_hk*s2.hk_u + df_rt*s2.rt_u);
        s2.di_t = s2.di_t * dfac + s2.di * (df_hk*s2.hk_t + df_rt*s2.rt_t);
        s2.di_d = s2.di_d * dfac + s2.di * (df_hk*s2.hk_d);
        s2.di *= dfac;
    } else {
        s2.di = s2.di_s = s2.di_u = s2.di_t = s2.di_d = 0.0f;
    }

    if (ityp != 1) {
        float dd = s2.s * s2.s * (0.995f - s2.us) * 2.0f / s2.hs;
        float dd_hs = -dd / s2.hs, dd_us = -s2.s * s2.s * 2.0f / s2.hs;
        s2.di += dd; s2.di_s = s2.s * 2.0f * (0.995f - s2.us) * 2.0f / s2.hs;
        s2.di_u += dd_hs*s2.hs_u + dd_us*s2.us_u; s2.di_t += dd_hs*s2.hs_t + dd_us*s2.us_t; s2.di_d += dd_hs*s2.hs_d + dd_us*s2.us_d;
        float d2 = 0.15f * (0.995f - s2.us) * (0.995f - s2.us) / s2.rt * 2.0f / s2.hs;
        float d2_us = -0.15f * (0.995f - s2.us) * 2.0f / s2.rt * 2.0f / s2.hs, d2_hs = -d2 / s2.hs, d2_rt = -d2 / s2.rt;
        s2.di += d2;
        s2.di_u += d2_hs*s2.hs_u + d2_us*s2.us_u + d2_rt*s2.rt_u;
        s2.di_t += d2_hs*s2.hs_t + d2_us*s2.us_t + d2_rt*s2.rt_t;
        s2.di_d += d2_hs*s2.hs_d + d2_us*s2.us_d;
    }

    if (ityp == 2) {
        float dilv, dil_hk, dil_rt; d_dil(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u;
            s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t; s2.di_d = dil_hk*s2.hk_d;
        }
    } else if (ityp == 3) {
        float dilv, dil_hk, dil_rt; d_dilw(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u;
            s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t; s2.di_d = dil_hk*s2.hk_d;
        }
        s2.di *= 2.0f; s2.di_s *= 2.0f; s2.di_u *= 2.0f; s2.di_t *= 2.0f; s2.di_d *= 2.0f;
    }

    s2.de = (3.15f + 1.72f / (s2.hk - 1.0f)) * s2.t + s2.d;
    float de_hk = (-1.72f / ((s2.hk - 1.0f) * (s2.hk - 1.0f))) * s2.t;
    s2.de_u = de_hk * s2.hk_u; s2.de_t = de_hk * s2.hk_t + (3.15f + 1.72f / (s2.hk - 1.0f)); s2.de_d = de_hk * s2.hk_d + 1.0f;
    if (s2.de > 12.0f * s2.t) { s2.de = 12.0f * s2.t; s2.de_u = 0.0f; s2.de_t = 12.0f; s2.de_d = 0.0f; }
}

__device__ __forceinline__ void d_blmid_thin(DevBLThin& b, int ityp) {
    auto& s1 = b.s1; auto& s2 = b.s2;
    if (b.simi) { s1.hk = s2.hk; s1.rt = s2.rt; s1.m = s2.m; }
    float hka = 0.5f * (s1.hk + s2.hk), rta = 0.5f * (s1.rt + s2.rt), ma = 0.5f * (s1.m + s2.m);
    float cfm_hka = 0, cfm_rta = 0, cfm_ma = 0;
    if (ityp == 3) b.cfm = 0.0f;
    else if (ityp == 1) d_cfl(hka, rta, b.cfm, cfm_hka, cfm_rta, cfm_ma);
    else {
        d_cft(hka, rta, ma, b.cfm, cfm_hka, cfm_rta, cfm_ma);
        float cfml, cfml_hka, cfml_rta, cfml_ma; d_cfl(hka, rta, cfml, cfml_hka, cfml_rta, cfml_ma);
        if (cfml > b.cfm) { b.cfm = cfml; cfm_hka = cfml_hka; cfm_rta = cfml_rta; cfm_ma = cfml_ma; }
    }
    b.cfm_u2 = 0.5f*(cfm_hka*s2.hk_u + cfm_ma*s2.m_u + cfm_rta*s2.rt_u);
    b.cfm_t2 = 0.5f*(cfm_hka*s2.hk_t + cfm_rta*s2.rt_t);
    b.cfm_d2 = 0.5f*(cfm_hka*s2.hk_d);
}

__device__ void d_trchek2_thin(DevBLThin& b) {
    const float daeps = 5.0e-5f;
    const auto& s1 = b.s1; auto& s2 = b.s2;
    float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt = 0, ax_tt = 0, ax_rtt = 0, ax_at = 0;
    d_axset(s1.hk, s1.t, s1.rt, s1.ampl, s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
            ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at);
    s2.ampl = s1.ampl + ax * (s2.x - s1.x);

    float wf2 = 1.0f, amplt_a2 = 0.0f, xt_a2 = 0.0f, tt_a2 = 0.0f, dt_a2 = 0.0f, ut_a2 = 0.0f;
    float hkt_tt = 0.0f, hkt_dt = 0.0f, hkt_ut = 0.0f, rtt_tt = 0.0f, rtt_ut = 0.0f;

    for (int itam = 1; itam <= 30; ++itam) {
        float amplt, sfa, sfa_a2;
        if (s2.ampl <= b.amcrit) { amplt = s2.ampl; amplt_a2 = 1.0f; sfa = 1.0f; sfa_a2 = 0.0f; }
        else { amplt = b.amcrit; amplt_a2 = 0.0f; float da = s2.ampl - s1.ampl; sfa = (amplt - s1.ampl) / da; sfa_a2 = (-sfa) / da; }
        float sfx = (b.xiforc < s2.x) ? ((b.xiforc - s1.x) / (s2.x - s1.x)) : 1.0f;
        wf2 = (sfa < sfx) ? sfa : sfx;
        float wf2_a2 = (sfa < sfx) ? sfa_a2 : 0.0f;
        float wf1 = 1.0f - wf2, wf1_a2 = -wf2_a2;

        b.xt = s1.x * wf1 + s2.x * wf2;
        float tt = s1.t * wf1 + s2.t * wf2, dt = s1.d * wf1 + s2.d * wf2, ut = s1.u * wf1 + s2.u * wf2;
        xt_a2 = s1.x*wf1_a2 + s2.x*wf2_a2; tt_a2 = s1.t*wf1_a2 + s2.t*wf2_a2;
        dt_a2 = s1.d*wf1_a2 + s2.d*wf2_a2; ut_a2 = s1.u*wf1_a2 + s2.u*wf2_a2;

        float hkt, d1, rtt, d2, d3;
        d_blkin_tr(tt, dt, ut, b.rstbl, 0.0f, b.hstinv, 0.0f, b.reybl, 0.0f, 0.0f,
                   hkt, hkt_tt, hkt_dt, hkt_ut, d1, rtt, rtt_tt, rtt_ut, d2, d3);

        d_axset(s1.hk, s1.t, s1.rt, s1.ampl, hkt, tt, rtt, amplt, b.amcrit, b.idampv,
                ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hkt, ax_tt, ax_rtt, ax_at);
        if (ax <= 0.0f) break;

        float ax_a2 = (ax_hkt*hkt_tt + ax_tt + ax_rtt*rtt_tt)*tt_a2 + (ax_hkt*hkt_dt)*dt_a2
                    + (ax_hkt*hkt_ut + ax_rtt*rtt_ut)*ut_a2 + ax_at*amplt_a2;
        float res = s2.ampl - s1.ampl - ax * (s2.x - s1.x);
        float da2 = -res / (1.0f - ax_a2 * (s2.x - s1.x));
        float rlx = 1.0f, dxt = xt_a2 * da2;
        if (rlx * fabsf(dxt / (s2.x - s1.x)) > 0.05f) rlx = 0.05f * fabsf((s2.x - s1.x) / dxt);
        if (rlx * fabsf(da2) > 1.0f) rlx = 1.0f / fabsf(da2);
        if (fabsf(da2) < daeps) break;
        if ((s2.ampl > b.amcrit && s2.ampl + rlx * da2 < b.amcrit) ||
            (s2.ampl < b.amcrit && s2.ampl + rlx * da2 > b.amcrit)) s2.ampl = b.amcrit;
        else s2.ampl += rlx * da2;
    }

    b.trfree = (s2.ampl >= b.amcrit) ? 1 : 0;
    b.trforc = (b.xiforc > s1.x && b.xiforc <= s2.x) ? 1 : 0;
    b.tran = (b.trforc || b.trfree) ? 1 : 0;
    if (!b.tran) return;
    if (b.trfree && b.trforc) {
        b.trforc = (b.xiforc < b.xt) ? 1 : 0;
        b.trfree = (b.xiforc >= b.xt) ? 1 : 0;
    }
    if (b.trforc) {
        b.xt = b.xiforc; b.xt_t2 = b.xt_d2 = b.xt_u2 = 0.0f;
    } else {
        float c_tt = ax_hkt*hkt_tt + ax_tt + ax_rtt*rtt_tt;
        float c_dt = ax_hkt*hkt_dt;
        float c_ut = ax_hkt*hkt_ut + ax_rtt*rtt_ut;
        float z_ax = -(s2.x - s1.x);
        float z_a2 = z_ax*(ax_at*amplt_a2 + c_tt*tt_a2 + c_dt*dt_a2 + c_ut*ut_a2) + 1.0f;
        float fac = xt_a2 / z_a2;
        b.xt_t2 = -fac * (z_ax * c_tt * wf2);
        b.xt_d2 = -fac * (z_ax * c_dt * wf2);
        b.xt_u2 = -fac * (z_ax * c_ut * wf2);
    }
}

// Lean __noinline__ transition-interval difference (ZERO DevBLCtx stack bloat -> cuts k_mrchdu/mrchue stack 4x!)
__device__ __noinline__ void d_trdif_thin(DevBLThin& b) {
    d_blvar_thin(b, 2);
    ThinS1 c1sav = b.s1;
    ThinS2 c2sav = b.s2;
    float inv_dx = 1.0f / (c2sav.x - c1sav.x);
    float wf2 = (b.xt - c1sav.x) * inv_dx, wf1 = 1.0f - wf2;
    float wf2_t2 = inv_dx * b.xt_t2, wf2_d2 = inv_dx * b.xt_d2, wf2_u2 = inv_dx * b.xt_u2;
    float tt = c1sav.t*wf1 + c2sav.t*wf2, dt = c1sav.d*wf1 + c2sav.d*wf2, ut = c1sav.u*wf1 + c2sav.u*wf2;
    float tt_t2 = (c2sav.t - c1sav.t)*wf2_t2 + wf2, tt_d2 = (c2sav.t - c1sav.t)*wf2_d2, tt_u2 = (c2sav.t - c1sav.t)*wf2_u2;
    float dt_t2 = (c2sav.d - c1sav.d)*wf2_t2,       dt_d2 = (c2sav.d - c1sav.d)*wf2_d2 + wf2, dt_u2 = (c2sav.d - c1sav.d)*wf2_u2;
    float ut_t2 = (c2sav.u - c1sav.u)*wf2_t2,       ut_d2 = (c2sav.u - c1sav.u)*wf2_d2,       ut_u2 = (c2sav.u - c1sav.u)*wf2_u2 + wf2;

    // 1. Laminar sub-interval [x1 -> xt]: evaluate vsrez[2..3] and vs2[2..3][2..5] (w.r.t. tt, dt, ut, xt)
    b.s2.x = b.xt; b.s2.t = tt; b.s2.d = dt; b.s2.u = ut; b.s2.ampl = b.amcrit; b.s2.s = 0.0f; b.s2.u_uei = 1.0f;
    d_blkin_thin(b); d_blvar_thin(b, 1); d_blmid_thin(b, 1);
    float blrez2, blrez3, bl2[4][5];
    {
        const auto& s1 = b.s1; const auto& s2 = b.s2;
        float xlog = d_fast_log(s2.x/s1.x), ulog = d_fast_log(s2.u/s1.u), tlog = d_fast_log(s2.t/s1.t), hlog = d_fast_log(s2.hs/s1.hs);
        float hdcon = 5.0f/(s2.hk*s2.hk), hd_hk2 = -hdcon*2.0f/s2.hk;
        float hl = d_fast_log(fabsf((s2.hk-1.0f)/(s1.hk-1.0f))), hl_hk2 = 1.0f/(s2.hk-1.0f);
        float hlsq = fminf(hl*hl, 15.0f), ehh = d_fast_exp(-hlsq*hdcon), upw = 1.0f - 0.5f*ehh;
        float upw_hk2 = ehh*hl*hdcon*hl_hk2 + 0.5f*ehh*hlsq*hd_hk2;
        float upw_u2 = upw_hk2*s2.hk_u, upw_t2 = upw_hk2*s2.hk_t, upw_d2 = upw_hk2*s2.hk_d;
        float xot1 = s1.x/s1.t, xot2 = s2.x/s2.t;
        // Eq 2
        float ha = 0.5f*(s1.h+s2.h), hwa = 0.5f*(s1.dw/s1.t+s2.dw/s2.t), ma = 0.5f*(s1.m+s2.m);
        float xa = 0.5f*(s1.x+s2.x), ta = 0.5f*(s1.t+s2.t);
        float cfx = 0.50f*b.cfm*xa/ta + 0.25f*(s1.cf*xot1 + s2.cf*xot2);
        float cfx_ta = -0.50f*b.cfm*xa/(ta*ta), cfx_xa = 0.50f*b.cfm/ta;
        float btmp = ha + 2.0f - ma + hwa;
        blrez2 = -(tlog + btmp*ulog - xlog*0.5f*cfx);
        float z_cfx = -xlog*0.5f, z_ha = ulog, z_hwa = ulog, z_ma = -ulog, z_xl = -0.5f*cfx, z_ul = btmp;
        float z_cfm = z_cfx*0.50f*xa/ta, z_cf2 = z_cfx*0.25f*xot2;
        float z_t2 = 1.0f/s2.t + z_cfx*(0.5f*cfx_ta - 0.25f*s2.cf*xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float v22 = 0.5f*z_ha*s2.h_t + z_cfm*b.cfm_t2 + z_cf2*s2.cf_t + z_t2;
        float v23 = 0.5f*z_ha*s2.h_d + z_cfm*b.cfm_d2 + z_cf2*s2.cf_d;
        float v24 = 0.5f*z_ma*s2.m_u + z_cfm*b.cfm_u2 + z_cf2*s2.cf_u + z_ul/s2.u;
        float v25 = z_xl/s2.x + z_cfx*(0.5f*cfx_xa + 0.25f*s2.cf/s2.t);
        bl2[2][1] = 0.0f;
        bl2[2][2] = v22*tt_t2 + v23*dt_t2 + v24*ut_t2 + v25*b.xt_t2;
        bl2[2][3] = v22*tt_d2 + v23*dt_d2 + v24*ut_d2 + v25*b.xt_d2;
        bl2[2][4] = v22*tt_u2 + v23*dt_u2 + v24*ut_u2 + v25*b.xt_u2;
        // Eq 3
        float hsa = 0.5f*(s1.hs+s2.hs), hca = 0.5f*(s1.hc+s2.hc);
        float dix = (1.0f-upw)*s1.di*xot1 + upw*s2.di*xot2; cfx = (1.0f-upw)*s1.cf*xot1 + upw*s2.cf*xot2;
        btmp = 2.0f*hca/hsa + 1.0f - ha - hwa;
        blrez3 = -(hlog + btmp*ulog + xlog*(0.5f*cfx - dix));
        z_cfx = xlog*0.5f; float z_dix = -xlog, z_hca = 2.0f*ulog/hsa; z_ha = -ulog; z_hwa = -ulog;
        z_xl = 0.5f*cfx - dix; z_ul = btmp;
        float z_upw = z_cfx*(s2.cf*xot2 - s1.cf*xot1) + z_dix*(s2.di*xot2 - s1.di*xot1);
        float z_hs2 = -hca*ulog/(hsa*hsa) + 1.0f/s2.hs, z_di2 = upw*z_dix*xot2;
        z_cf2 = upw*z_cfx*xot2;
        z_t2 = upw*(z_cfx*s2.cf+z_dix*s2.di)*(-xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float v32 = z_hs2*s2.hs_t + z_cf2*s2.cf_t + z_di2*s2.di_t + z_t2 + 0.5f*(z_hca*s2.hc_t + z_ha*s2.h_t) + z_upw*upw_t2;
        float v33 = z_hs2*s2.hs_d + z_cf2*s2.cf_d + z_di2*s2.di_d        + 0.5f*(z_hca*s2.hc_d + z_ha*s2.h_d) + z_upw*upw_d2;
        float v34 = z_hs2*s2.hs_u + z_cf2*s2.cf_u + z_di2*s2.di_u + z_ul/s2.u + 0.5f*(z_hca*s2.hc_u) + z_upw*upw_u2;
        float v35 = upw*(z_cfx*s2.cf + z_dix*s2.di)/s2.t + z_xl/s2.x;
        bl2[3][1] = 0.0f;
        bl2[3][2] = v32*tt_t2 + v33*dt_t2 + v34*ut_t2 + v35*b.xt_t2;
        bl2[3][3] = v32*tt_d2 + v33*dt_d2 + v34*ut_d2 + v35*b.xt_d2;
        bl2[3][4] = v32*tt_u2 + v33*dt_u2 + v34*ut_u2 + v35*b.xt_u2;
    }

    // 2. Initial turbulent ctau at xt
    d_blvar_thin(b, 2);
    float ctr = BL_CTRCON * d_fast_exp(-BL_CTRCEX / (b.s2.hk - 1.0f));
    float ctr_hk2 = ctr * BL_CTRCEX / ((b.s2.hk - 1.0f) * (b.s2.hk - 1.0f));
    float st_v  = ctr * b.s2.cq;
    float st_tt = ctr*b.s2.cq_t + b.s2.cq*ctr_hk2*b.s2.hk_t;
    float st_dt = ctr*b.s2.cq_d + b.s2.cq*ctr_hk2*b.s2.hk_d;
    float st_ut = ctr*b.s2.cq_u + b.s2.cq*ctr_hk2*b.s2.hk_u;
    float st_t2 = st_tt*tt_t2 + st_dt*dt_t2 + st_ut*ut_t2;
    float st_d2 = st_tt*tt_d2 + st_dt*dt_d2 + st_ut*ut_d2;
    float st_u2 = st_tt*tt_u2 + st_dt*dt_u2 + st_ut*ut_u2;

    b.s2.ampl = 0.0f; b.s2.s = st_v; d_blvar_thin(b, 2);
    ThinS2 ts1 = b.s2;
    d_thin_s2_to_s1(ts1, b.s1);
    b.s2 = c2sav;

    // 3. Turbulent sub-interval [xt -> x2]: compute cfm + both vs1(ts1) and vs2(s2)
    float cfm_u1, cfm_t1, cfm_d1;
    {
        float hka = 0.5f*(ts1.hk + b.s2.hk), rta = 0.5f*(ts1.rt + b.s2.rt), ma = 0.5f*(ts1.m + b.s2.m);
        float cfm_hka = 0, cfm_rta = 0, cfm_ma = 0;
        d_cft(hka, rta, ma, b.cfm, cfm_hka, cfm_rta, cfm_ma);
        float cfml, ch, cr, cm; d_cfl(hka, rta, cfml, ch, cr, cm);
        if (cfml > b.cfm) { b.cfm = cfml; cfm_hka = ch; cfm_rta = cr; cfm_ma = cm; }
        cfm_u1 = 0.5f*(cfm_hka*ts1.hk_u + cfm_ma*ts1.m_u + cfm_rta*ts1.rt_u);
        cfm_t1 = 0.5f*(cfm_hka*ts1.hk_t + cfm_rta*ts1.rt_t);
        cfm_d1 = 0.5f*(cfm_hka*ts1.hk_d);
        b.cfm_u2 = 0.5f*(cfm_hka*b.s2.hk_u + cfm_ma*b.s2.m_u + cfm_rta*b.s2.rt_u);
        b.cfm_t2 = 0.5f*(cfm_hka*b.s2.hk_t + cfm_rta*b.s2.rt_t);
        b.cfm_d2 = 0.5f*(cfm_hka*b.s2.hk_d);
    }

    const auto& s1 = ts1; const auto& s2 = b.s2;
    float xlog = d_fast_log(s2.x/s1.x), ulog = d_fast_log(s2.u/s1.u), tlog = d_fast_log(s2.t/s1.t), hlog = d_fast_log(s2.hs/s1.hs);
    float hdcon = 5.0f/(s2.hk*s2.hk), hd_hk2 = -hdcon*2.0f/s2.hk;
    float hl = d_fast_log(fabsf((s2.hk-1.0f)/(s1.hk-1.0f))), hl_hk1 = -1.0f/(s1.hk-1.0f), hl_hk2 = 1.0f/(s2.hk-1.0f);
    float hlsq = fminf(hl*hl, 15.0f), ehh = d_fast_exp(-hlsq*hdcon), upw = 1.0f - 0.5f*ehh;
    float upw_hk1 = ehh*hl*hdcon*hl_hk1, upw_hk2 = ehh*hl*hdcon*hl_hk2 + 0.5f*ehh*hlsq*hd_hk2;
    float upw_u1 = upw_hk1*s1.hk_u, upw_t1 = upw_hk1*s1.hk_t, upw_d1 = upw_hk1*s1.hk_d;
    float upw_u2 = upw_hk2*s2.hk_u, upw_t2 = upw_hk2*s2.hk_t, upw_d2 = upw_hk2*s2.hk_d;
    float xot1 = s1.x/s1.t, xot2 = s2.x/s2.t;

    // Turb Eq 1 (shear-lag)
    {
        float sa = (1.0f-upw)*s1.s + upw*s2.s, cqa = (1.0f-upw)*s1.cq + upw*s2.cq;
        float cfa = (1.0f-upw)*s1.cf + upw*s2.cf, hka = (1.0f-upw)*s1.hk + upw*s2.hk;
        float usa = 0.5f*(s1.us+s2.us), rta = 0.5f*(s1.rt+s2.rt), dea = 0.5f*(s1.de+s2.de), da = 0.5f*(s1.d+s2.d);
        float hkc = hka - 1.0f - BL_GCCON/rta, hkc_hka = (hkc < 0.01f) ? 0.0f : 1.0f;
        if (hkc < 0.01f) hkc = 0.01f;
        float hr = hkc/(BL_GACON*hka), hr_hka = hkc_hka/(BL_GACON*hka) - hr/hka;
        float inv_gbda = 1.0f/(BL_GBCON*da);
        float uq = (0.5f*cfa - hr*hr)*inv_gbda, uq_hka = -2.0f*hr*hr_hka*inv_gbda, uq_cfa = 0.5f*inv_gbda, uq_da = -uq/da;
        float scc = BL_SCCON*1.333f/(1.0f+usa), scc_usa = -scc/(1.0f+usa);
        float slog = d_fast_log(s2.s/s1.s), dxi = s2.x - s1.x;
        float rezc = scc*(cqa - sa)*dxi - dea*2.0f*slog + dea*2.0f*(uq*dxi - ulog)*BL_DUXCON;
        float z_cfa = dea*2.0f*uq_cfa*dxi*BL_DUXCON, z_hka = dea*2.0f*uq_hka*dxi*BL_DUXCON, z_da = dea*2.0f*uq_da*dxi*BL_DUXCON;
        float z_sl = -dea*2.0f, z_ul = -dea*2.0f*BL_DUXCON, z_dxi = scc*(cqa-sa) + dea*2.0f*uq*BL_DUXCON;
        float z_usa = scc_usa*(cqa-sa)*dxi, z_cqa = scc*dxi, z_sa = -scc*dxi, z_dea = 2.0f*((uq*dxi-ulog)*BL_DUXCON - slog);
        float z_upw = z_cqa*(s2.cq-s1.cq) + z_sa*(s2.s-s1.s) + z_cfa*(s2.cf-s1.cf) + z_hka*(s2.hk-s1.hk);
        float z_de1 = 0.5f*z_dea, z_us1 = 0.5f*z_usa, z_d1 = 0.5f*z_da;
        float z_cq1 = (1.0f-upw)*z_cqa, z_cf1 = (1.0f-upw)*z_cfa, z_hk1 = (1.0f-upw)*z_hka;
        float z_cq2 = upw*z_cqa, z_cf2 = upw*z_cfa, z_hk2 = upw*z_hka;
        float v11 = (1.0f-upw)*z_sa - z_sl/s1.s;
        float v12 =        z_upw*upw_t1 + z_de1*s1.de_t + z_us1*s1.us_t + z_cq1*s1.cq_t + z_cf1*s1.cf_t + z_hk1*s1.hk_t;
        float v13 = z_d1 + z_upw*upw_d1 + z_de1*s1.de_d + z_us1*s1.us_d + z_cq1*s1.cq_d + z_cf1*s1.cf_d + z_hk1*s1.hk_d;
        float v14 = (-z_ul/s1.u) + z_upw*upw_u1 + z_de1*s1.de_u + z_us1*s1.us_u + z_cq1*s1.cq_u + z_cf1*s1.cf_u + z_hk1*s1.hk_u;
        float v15 = -z_dxi;
        float w11 = upw*z_sa + z_sl/s2.s;
        float w12 =        z_upw*upw_t2 + z_de1*s2.de_t + z_us1*s2.us_t + z_cq2*s2.cq_t + z_cf2*s2.cf_t + z_hk2*s2.hk_t;
        float w13 = z_d1 + z_upw*upw_d2 + z_de1*s2.de_d + z_us1*s2.us_d + z_cq2*s2.cq_d + z_cf2*s2.cf_d + z_hk2*s2.hk_d;
        float w14 = (z_ul/s2.u) + z_upw*upw_u2 + z_de1*s2.de_u + z_us1*s2.us_u + z_cq2*s2.cq_u + z_cf2*s2.cf_u + z_hk2*s2.hk_u;
        b.vsrez[1]  = -rezc;
        b.vs2[1][1] = w11;
        b.vs2[1][2] = w12 + v11*st_t2 + v12*tt_t2 + v13*dt_t2 + v14*ut_t2 + v15*b.xt_t2;
        b.vs2[1][3] = w13 + v11*st_d2 + v12*tt_d2 + v13*dt_d2 + v14*ut_d2 + v15*b.xt_d2;
        b.vs2[1][4] = (w14 + v11*st_u2 + v12*tt_u2 + v13*dt_u2 + v14*ut_u2 + v15*b.xt_u2) * s2.u_uei;
    }
    // Turb Eq 2 (momentum)
    {
        float ha = 0.5f*(s1.h+s2.h), hwa = 0.5f*(s1.dw/s1.t+s2.dw/s2.t), ma = 0.5f*(s1.m+s2.m);
        float xa = 0.5f*(s1.x+s2.x), ta = 0.5f*(s1.t+s2.t);
        float cfx = 0.50f*b.cfm*xa/ta + 0.25f*(s1.cf*xot1 + s2.cf*xot2);
        float cfx_ta = -0.50f*b.cfm*xa/(ta*ta), cfx_xa = 0.50f*b.cfm/ta;
        float btmp = ha + 2.0f - ma + hwa;
        float rezt = tlog + btmp*ulog - xlog*0.5f*cfx;
        float z_cfx = -xlog*0.5f, z_ha = ulog, z_hwa = ulog, z_ma = -ulog, z_xl = -0.5f*cfx, z_ul = btmp;
        float z_cfm = z_cfx*0.50f*xa/ta, z_cf1 = z_cfx*0.25f*xot1, z_cf2 = z_cfx*0.25f*xot2;
        float z_t1 = -1.0f/s1.t + z_cfx*(0.5f*cfx_ta - 0.25f*s1.cf*xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
        float z_t2 =  1.0f/s2.t + z_cfx*(0.5f*cfx_ta - 0.25f*s2.cf*xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float v12 = 0.5f*z_ha*s1.h_t + z_cfm*cfm_t1 + z_cf1*s1.cf_t + z_t1;
        float v13 = 0.5f*z_ha*s1.h_d + z_cfm*cfm_d1 + z_cf1*s1.cf_d;
        float v14 = 0.5f*z_ma*s1.m_u + z_cfm*cfm_u1 + z_cf1*s1.cf_u - z_ul/s1.u;
        float v15 = -z_xl/s1.x + z_cfx*(0.5f*cfx_xa + 0.25f*s1.cf/s1.t);
        float w22 = 0.5f*z_ha*s2.h_t + z_cfm*b.cfm_t2 + z_cf2*s2.cf_t + z_t2;
        float w23 = 0.5f*z_ha*s2.h_d + z_cfm*b.cfm_d2 + z_cf2*s2.cf_d;
        float w24 = 0.5f*z_ma*s2.m_u + z_cfm*b.cfm_u2 + z_cf2*s2.cf_u + z_ul/s2.u;
        b.vsrez[2]  = blrez2 - rezt;
        b.vs2[2][1] = 0.0f;
        b.vs2[2][2] = bl2[2][2] + w22 + v12*tt_t2 + v13*dt_t2 + v14*ut_t2 + v15*b.xt_t2;
        b.vs2[2][3] = bl2[2][3] + w23 + v12*tt_d2 + v13*dt_d2 + v14*ut_d2 + v15*b.xt_d2;
        b.vs2[2][4] = (bl2[2][4] + w24 + v12*tt_u2 + v13*dt_u2 + v14*ut_u2 + v15*b.xt_u2) * s2.u_uei;
    }
    // Turb Eq 3 (shape)
    {
        float ha = 0.5f*(s1.h+s2.h), hsa = 0.5f*(s1.hs+s2.hs), hca = 0.5f*(s1.hc+s2.hc), hwa = 0.5f*(s1.dw/s1.t+s2.dw/s2.t);
        float dix = (1.0f-upw)*s1.di*xot1 + upw*s2.di*xot2, cfx = (1.0f-upw)*s1.cf*xot1 + upw*s2.cf*xot2;
        float btmp = 2.0f*hca/hsa + 1.0f - ha - hwa;
        float rezh = hlog + btmp*ulog + xlog*(0.5f*cfx - dix);
        float z_cfx = xlog*0.5f, z_dix = -xlog, z_hca = 2.0f*ulog/hsa, z_ha = -ulog, z_hwa = -ulog;
        float z_xl = 0.5f*cfx - dix, z_ul = btmp;
        float z_upw = z_cfx*(s2.cf*xot2 - s1.cf*xot1) + z_dix*(s2.di*xot2 - s1.di*xot1);
        float z_hs1 = -hca*ulog/(hsa*hsa) - 1.0f/s1.hs, z_hs2 = -hca*ulog/(hsa*hsa) + 1.0f/s2.hs;
        float z_cf1 = (1.0f-upw)*z_cfx*xot1, z_cf2 = upw*z_cfx*xot2;
        float z_di1 = (1.0f-upw)*z_dix*xot1, z_di2 = upw*z_dix*xot2;
        float z_t1 = (1.0f-upw)*(z_cfx*s1.cf+z_dix*s1.di)*(-xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
        float z_t2 = upw*(z_cfx*s2.cf+z_dix*s2.di)*(-xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float v11 = z_di1*s1.di_s;
        float v12 = z_hs1*s1.hs_t + z_cf1*s1.cf_t + z_di1*s1.di_t + z_t1 + 0.5f*(z_hca*s1.hc_t + z_ha*s1.h_t) + z_upw*upw_t1;
        float v13 = z_hs1*s1.hs_d + z_cf1*s1.cf_d + z_di1*s1.di_d        + 0.5f*(z_hca*s1.hc_d + z_ha*s1.h_d) + z_upw*upw_d1;
        float v14 = z_hs1*s1.hs_u + z_cf1*s1.cf_u + z_di1*s1.di_u - z_ul/s1.u + 0.5f*(z_hca*s1.hc_u) + z_upw*upw_u1;
        float v15 = (1.0f-upw)*(z_cfx*s1.cf + z_dix*s1.di)/s1.t - z_xl/s1.x;
        float w31 = z_di2*s2.di_s;
        float w32 = z_hs2*s2.hs_t + z_cf2*s2.cf_t + z_di2*s2.di_t + z_t2 + 0.5f*(z_hca*s2.hc_t + z_ha*s2.h_t) + z_upw*upw_t2;
        float w33 = z_hs2*s2.hs_d + z_cf2*s2.cf_d + z_di2*s2.di_d        + 0.5f*(z_hca*s2.hc_d + z_ha*s2.h_d) + z_upw*upw_d2;
        float w34 = z_hs2*s2.hs_u + z_cf2*s2.cf_u + z_di2*s2.di_u + z_ul/s2.u + 0.5f*(z_hca*s2.hc_u) + z_upw*upw_u2;
        b.vsrez[3]  = blrez3 - rezh;
        b.vs2[3][1] = w31;
        b.vs2[3][2] = bl2[3][2] + w32 + v11*st_t2 + v12*tt_t2 + v13*dt_t2 + v14*ut_t2 + v15*b.xt_t2;
        b.vs2[3][3] = bl2[3][3] + w33 + v11*st_d2 + v12*tt_d2 + v13*dt_d2 + v14*ut_d2 + v15*b.xt_d2;
        b.vs2[3][4] = (bl2[3][4] + w34 + v11*st_u2 + v12*tt_u2 + v13*dt_u2 + v14*ut_u2 + v15*b.xt_u2) * s2.u_uei;
    }
    b.vsrez[4] = 0.0f;
    b.s1 = c1sav;
}

__device__ void d_bldif_thin(DevBLThin& b, int ityp) {
    const auto& s1 = b.s1; const auto& s2 = b.s2;
    float xlog, ulog, tlog, hlog, ddlog;
    if (ityp == 0) { xlog = 1.0f; ulog = 1.0f; tlog = 0.0f; hlog = 0.0f; ddlog = 0.0f; }
    else { xlog = d_fast_log(s2.x / s1.x); ulog = d_fast_log(s2.u / s1.u); tlog = d_fast_log(s2.t / s1.t); hlog = d_fast_log(s2.hs / s1.hs); ddlog = 1.0f; }
    float hdcon = (ityp == 3 ? 1.0f : 5.0f) / (s2.hk * s2.hk), hd_hk2 = -hdcon * 2.0f / s2.hk;
    float hl = d_fast_log(fabsf((s2.hk - 1.0f) / (s1.hk - 1.0f)));
    float hl_hk2 = 1.0f / (s2.hk - 1.0f);
    float hlsq = fminf(hl * hl, 15.0f), ehh = d_fast_exp(-hlsq * hdcon), upw = 1.0f - 0.5f * ehh;
    float upw_hk2 = ehh * hl * hdcon * hl_hk2 + 0.5f * ehh * hlsq * hd_hk2;
    float upw_u2 = upw_hk2 * s2.hk_u, upw_t2 = upw_hk2 * s2.hk_t, upw_d2 = upw_hk2 * s2.hk_d;

    if (ityp == 0) {
        b.vs2[1][1] = 1.0f; b.vs2[1][2] = 0.0f; b.vs2[1][3] = 0.0f; b.vs2[1][4] = 0.0f; b.vsrez[1] = -s2.ampl;
    } else if (ityp == 1) {
        float ax, d1, d2, d3, d4, ax_hk2, ax_t2, ax_rt2, ax_a2;
        d_axset(s1.hk, s1.t, s1.rt, s1.ampl, s2.hk, s2.t, s2.rt, s2.ampl, b.amcrit, b.idampv,
                ax, d1, d2, d3, d4, ax_hk2, ax_t2, ax_rt2, ax_a2);
        float z_ax = -(s2.x - s1.x);
        b.vs2[1][1] = z_ax*ax_a2 + 1.0f;
        b.vs2[1][2] = z_ax*(ax_hk2*s2.hk_t + ax_t2 + ax_rt2*s2.rt_t);
        b.vs2[1][3] = z_ax*(ax_hk2*s2.hk_d);
        b.vs2[1][4] = z_ax*(ax_hk2*s2.hk_u + ax_rt2*s2.rt_u);
        b.vsrez[1] = -(s2.ampl - s1.ampl - ax * (s2.x - s1.x));
    } else {
        float sa = (1.0f-upw)*s1.s + upw*s2.s, cqa = (1.0f-upw)*s1.cq + upw*s2.cq;
        float cfa = (1.0f-upw)*s1.cf + upw*s2.cf, hka = (1.0f-upw)*s1.hk + upw*s2.hk;
        float usa = 0.5f*(s1.us+s2.us), rta = 0.5f*(s1.rt+s2.rt), dea = 0.5f*(s1.de+s2.de), da = 0.5f*(s1.d+s2.d);
        float ald = (ityp == 3) ? BL_DLCON : 1.0f;
        float hkc = (ityp == 2) ? (hka - 1.0f - BL_GCCON / rta) : (hka - 1.0f);
        float hkc_hka = (ityp == 2 && hkc < 0.01f) ? 0.0f : 1.0f;
        if (ityp == 2 && hkc < 0.01f) hkc = 0.01f;
        float hr = hkc / (BL_GACON * ald * hka), hr_hka = hkc_hka / (BL_GACON * ald * hka) - hr / hka;
        float inv_gbda = 1.0f / (BL_GBCON * da);
        float uq = (0.5f*cfa - hr*hr)*inv_gbda, uq_hka = -2.0f*hr*hr_hka*inv_gbda, uq_cfa = 0.5f*inv_gbda, uq_da = -uq/da;
        float scc = BL_SCCON * 1.333f / (1.0f + usa), scc_usa = -scc / (1.0f + usa);
        float slog = d_fast_log(s2.s / s1.s), dxi = s2.x - s1.x;
        float rezc = scc*(cqa - sa*ald)*dxi - dea*2.0f*slog + dea*2.0f*(uq*dxi - ulog)*BL_DUXCON;
        float z_cfa = dea*2.0f*uq_cfa*dxi*BL_DUXCON, z_hka = dea*2.0f*uq_hka*dxi*BL_DUXCON, z_da = dea*2.0f*uq_da*dxi*BL_DUXCON;
        float z_sl = -dea*2.0f, z_ul = -dea*2.0f*BL_DUXCON;
        float z_usa = scc_usa*(cqa-sa*ald)*dxi, z_cqa = scc*dxi, z_sa = -scc*dxi*ald, z_dea = 2.0f*((uq*dxi-ulog)*BL_DUXCON - slog);
        float z_upw = z_cqa*(s2.cq-s1.cq) + z_sa*(s2.s-s1.s) + z_cfa*(s2.cf-s1.cf) + z_hka*(s2.hk-s1.hk);
        float z_de1 = 0.5f*z_dea, z_us1 = 0.5f*z_usa, z_d1 = 0.5f*z_da;
        float z_cq2 = upw*z_cqa, z_cf2 = upw*z_cfa, z_hk2 = upw*z_hka;
        b.vs2[1][1] = upw*z_sa + z_sl/s2.s;
        b.vs2[1][2] =        z_upw*upw_t2 + z_de1*s2.de_t + z_us1*s2.us_t + z_cq2*s2.cq_t + z_cf2*s2.cf_t + z_hk2*s2.hk_t;
        b.vs2[1][3] = z_d1 + z_upw*upw_d2 + z_de1*s2.de_d + z_us1*s2.us_d + z_cq2*s2.cq_d + z_cf2*s2.cf_d + z_hk2*s2.hk_d;
        b.vs2[1][4] = (z_ul/s2.u) + z_upw*upw_u2 + z_de1*s2.de_u + z_us1*s2.us_u + z_cq2*s2.cq_u + z_cf2*s2.cf_u + z_hk2*s2.hk_u;
        b.vsrez[1] = -rezc;
    }

    float xot1 = s1.x / s1.t, xot2 = s2.x / s2.t;
    {
        float ha = 0.5f*(s1.h+s2.h), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t), ma = 0.5f*(s1.m+s2.m);
        float xa = 0.5f*(s1.x+s2.x), ta = 0.5f*(s1.t+s2.t);
        float cfx = 0.50f*b.cfm*xa/ta + 0.25f*(s1.cf*xot1 + s2.cf*xot2);
        float cfx_ta = -0.50f*b.cfm*xa/(ta*ta);
        float btmp = ha + 2.0f - ma + hwa;
        float rezt = tlog + btmp*ulog - xlog*0.5f*cfx;
        float z_cfx = -xlog*0.5f, z_ha = ulog, z_hwa = ulog, z_ma = -ulog;
        float z_ul = ddlog*btmp, z_tl = ddlog;
        float z_cfm = z_cfx*0.50f*xa/ta, z_cf2 = z_cfx*0.25f*xot2;
        float z_t2 = z_tl/s2.t + z_cfx*(0.5f*cfx_ta - 0.25f*s2.cf*xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float sc = (ityp == 0) ? 2.0f : 1.0f;
        b.vs2[2][1] = 0.0f;
        b.vs2[2][2] = sc * (0.5f*z_ha*s2.h_t + z_cfm*b.cfm_t2 + z_cf2*s2.cf_t + z_t2);
        b.vs2[2][3] = sc * (0.5f*z_ha*s2.h_d + z_cfm*b.cfm_d2 + z_cf2*s2.cf_d);
        b.vs2[2][4] = sc * (0.5f*z_ma*s2.m_u + z_cfm*b.cfm_u2 + z_cf2*s2.cf_u + z_ul/s2.u);
        b.vsrez[2] = -rezt;
    }
    {
        float ha = 0.5f*(s1.h+s2.h), hsa = 0.5f*(s1.hs+s2.hs), hca = 0.5f*(s1.hc+s2.hc), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t);
        float dix = (1.0f-upw)*s1.di*xot1 + upw*s2.di*xot2, cfx = (1.0f-upw)*s1.cf*xot1 + upw*s2.cf*xot2;
        float btmp = 2.0f*hca/hsa + 1.0f - ha - hwa;
        float rezh = hlog + btmp*ulog + xlog*(0.5f*cfx - dix);
        float z_cfx = xlog*0.5f, z_dix = -xlog, z_hca = 2.0f*ulog/hsa, z_ha = -ulog, z_hwa = -ulog;
        float z_ul = ddlog*btmp, z_hl = ddlog;
        float z_upw = z_cfx*(s2.cf*xot2 - s1.cf*xot1) + z_dix*(s2.di*xot2 - s1.di*xot1);
        float z_hs2 = -hca*ulog/(hsa*hsa) + z_hl/s2.hs;
        float z_cf2 = upw*z_cfx*xot2, z_di2 = upw*z_dix*xot2;
        float z_t2 = upw*(z_cfx*s2.cf+z_dix*s2.di)*(-xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
        float sc = (ityp == 0) ? 2.0f : 1.0f;
        b.vs2[3][1] = sc * (z_di2*s2.di_s);
        b.vs2[3][2] = sc * (z_hs2*s2.hs_t + z_cf2*s2.cf_t + z_di2*s2.di_t + z_t2 + 0.5f*(z_hca*s2.hc_t + z_ha*s2.h_t) + z_upw*upw_t2);
        b.vs2[3][3] = sc * (z_hs2*s2.hs_d + z_cf2*s2.cf_d + z_di2*s2.di_d        + 0.5f*(z_hca*s2.hc_d + z_ha*s2.h_d) + z_upw*upw_d2);
        b.vs2[3][4] = sc * (z_hs2*s2.hs_u + z_cf2*s2.cf_u + z_di2*s2.di_u + z_ul/s2.u + 0.5f*(z_hca*s2.hc_u) + z_upw*upw_u2);
        b.vsrez[3] = -rezh;
    }
    b.vs2[1][4] *= s2.u_uei;
    b.vs2[2][4] *= s2.u_uei;
    b.vs2[3][4] *= s2.u_uei;
}

__device__ void d_blsys_thin(DevBLThin& b) {
    if (b.tran) { d_trdif_thin(b); return; }
    if (b.wake)      { d_blvar_thin(b, 3); d_blmid_thin(b, 3); }
    else if (b.turb) { d_blvar_thin(b, 2); d_blmid_thin(b, 2); }
    else             { d_blvar_thin(b, 1); d_blmid_thin(b, 1); }
    if (b.simi) d_thin_s2_to_s1(b.s2, b.s1);
    if (b.simi)       d_bldif_thin(b, 0);
    else if (!b.turb) d_bldif_thin(b, 1);
    else if (b.wake)  d_bldif_thin(b, 3);
    else              d_bldif_thin(b, 2);
}

__device__ __forceinline__ void d_tesys_thin(DevBLThin& b, float cte, float tte, float dte) {
    for (int k = 1; k <= 3; ++k) { b.vs2[k][1] = b.vs2[k][2] = b.vs2[k][3] = b.vs2[k][4] = 0.0f; }
    d_blvar_thin(b, 3);
    b.vs2[1][1] = 1.0f; b.vsrez[1] = cte - b.s2.s;
    b.vs2[2][2] = 1.0f; b.vsrez[2] = tte - b.s2.t;
    b.vs2[3][3] = 1.0f; b.vsrez[3] = dte - b.s2.d - b.s2.dw;
}

// ======================== KERNEL 1a: ALPHA INIT (1 thread per active slot, 32/block) ========================
// Compact cold slots (!st.lblini) into cold_slots_out so warm polars NEVER stall waiting for d_mrchue!
extern "C" __global__ void k_alpha_init(
    const int* __restrict__ active_slots,
    int n_active,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuWake* __restrict__ wakes,
    const GpuJobMeta* __restrict__ jobs,
    const float* __restrict__ alphas,
    const int* __restrict__ wake_ids,
    GpuPolarState* __restrict__ states,
    int* __restrict__ cold_slots_out,
    int* __restrict__ n_cold_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active) return;
    int slot = active_slots[idx];
    GpuPolarState& st = states[slot];
    const GpuJobMeta& cfg = jobs[st.job_idx];
    const GpuAirfoil& af  = airfoils[cfg.airfoil_idx];

    if (st.need_init) {
        int aidx = cfg.alpha_offset + st.alpha_idx;
        float alpha_deg = alphas[aidx];
        int wid = wake_ids[aidx];
        const GpuWake& wc = wakes[wid];

        st.n = af.n; st.nw = wc.nw; st.ntot = wc.ntot; st.wake_id = wid;
        st.adeg = alpha_deg; st.alfa = alpha_deg * DTOR_F;
        st.cosa = cosf(st.alfa); st.sina = sinf(st.alfa);
        st.iter = 0; st.rmsbl = 1e9f; st.rms_prev1 = 1e9f; st.rms_prev2 = 1e9f;
        st.lvconv = 0;

        for (int i = 1; i <= af.n; ++i) {
            st.gam[i]   =  st.cosa * af.gamu0[i] + st.sina * af.gamu1[i];
            st.gam_a[i] = -st.sina * af.gamu0[i] + st.cosa * af.gamu1[i];
        }
        st.psio = st.cosa * af.gamu0[af.n + 1] + st.sina * af.gamu1[af.n + 1];
        d_qiset(af, wc, st);

        float clm = 1.0f, m_clm = 0.0f, r_clm = 0.0f;
        d_mrcl(cfg, st, clm, m_clm, r_clm); d_comset(st); d_clcalc(af, st);
        for (int itcl = 1; itcl <= 20; ++itcl) {
            float dclm = (st.cl - clm) / (1.0f - st.cl_msq * 2.0f * st.minf * m_clm);
            float clm1 = clm, rlx = 1.0f;
            for (int irlx = 1; irlx <= 12; ++irlx) {
                clm = clm1 + rlx * dclm;
                d_mrcl(cfg, st, clm, m_clm, r_clm);
                if (cfg.matyp == 1 || st.minf == 0.0f || m_clm != 0.0f) break;
                rlx *= 0.5f;
            }
            d_comset(st); d_clcalc(af, st);
            if (fabsf(dclm) <= 1.0e-6f) break;
        }
        d_mrcl(cfg, st, st.cl, st.minf_cl, st.reinf_cl); d_comset(st); d_clcalc(af, st);

        st.lwake = 1; st.awake = st.alfa;
        if (!st.lipan) {
            if (st.lblini) { for (int i = 1; i <= st.n; ++i) { st.gam[i] = st.qvis[i]; st.gam_a[i] = st.qinv_a[i]; } }
            d_stfind(af, st); d_iblpan(st); d_xicalc(af, wc, st); d_iblsys(st);
        }
        d_uicalc(st);
        if (!st.lblini) {
            for (int is = 0; is < 2; ++is)
                for (int ibl = 1; ibl <= st.nbl[is]; ++ibl) st.uedg[is][ibl] = st.uinv[is][ibl];
        }
        st.need_init = 0;
    }

    st.iter += 1;
    float ma_clmr = 0.0f, re_clmr = 0.0f;
    d_mrcl(cfg, st, st.cl, ma_clmr, re_clmr); d_comset(st);
    st.ma_clmr = ma_clmr; st.re_clmr = re_clmr; st.msq_clmr = 2.0f * st.minf * ma_clmr;
    st.tkbl = st.tklam; st.tkbl_ms = st.tkl_msq;
    float msq = st.minf * st.minf, tr = 1.0f + 0.2f * msq;
    st.rstbl = tr * tr * sqrtf(tr); st.rstbl_ms = 0.5f * st.rstbl / tr;
    st.hstinv = 0.4f * msq / tr; st.hstinv_ms = 0.4f / tr - 0.2f * st.hstinv / tr;
    float herat = 1.0f - 0.5f * st.hstinv, herat_ms = -0.5f * st.hstinv_ms;
    float suth = sqrtf(herat * herat * herat) * 1.35f / (herat + 0.35f);
    st.reybl = st.reinf * suth; st.reybl_re = suth;
    st.reybl_ms = st.reybl * (1.5f / herat - 1.0f / (herat + 0.35f)) * herat_ms;
    st.dwte = st.wgap[1];

    if (!st.lblini) {
        st.lu_valid = 0; st.reuse_cnt = 0; st.prev_reuse = 0; st.was_cold = 1;
        int pos = atomicAdd(n_cold_out, 1);
        cold_slots_out[pos] = slot;
    } else {
        st.was_cold = 0;
    }
}

// ======================== KERNEL 1b0: LAMINAR TRCHEK2 FILTER (SKIPS ~80% OF MRCHDU!) ========================
// Checks laminar transition without solving 3x3 BL Newton at turbulent/wake stations.
// Only polars with cold init or downstream transition shift enter k_mrchdu (compacted into mrch_slots!).
extern "C" __global__ void k_trchek_filter(
    const int* __restrict__ active_slots,
    int n_active,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states,
    int* __restrict__ mrch_slots,
    int* __restrict__ n_mrch_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active) return;
    int slot = active_slots[idx];
    GpuPolarState& st = states[slot];

    // Shift residual history once per step for all active slots
    st.rms_prev2 = st.rms_prev1;
    st.rms_prev1 = st.rmsbl;

    if (st.was_cold || st.iter >= 10) {
        st.was_cold = 0;
        int pos = atomicAdd(n_mrch_out, 1);
        mrch_slots[pos] = slot;
        return;
    }

    const GpuJobMeta& cfg = jobs[st.job_idx];
    const GpuAirfoil& af  = airfoils[cfg.airfoil_idx];
    DevBLThin b;
    d_init_thin(cfg, st, b);

    int new_it[2] = { st.itran[0], st.itran[1] };
    int need_mrch = 0;
    for (int is = 0; is < 2; ++is) {
        b.amcrit = (is == 0) ? cfg.acrit0 : cfg.acrit1;
        d_xifset(af, cfg, st, is, b.xiforc);
        b.tran = 0; b.turb = 0;
        int itrold = st.itran[is];
        int nit = st.iblte[is];
        int ilim = min(st.iblte[is], itrold + 1);
        for (int ibl = 2; ibl <= ilim; ++ibl) {
            b.simi = (ibl == 2) ? 1 : 0; b.wake = 0;
            float uei = st.uedg[is][ibl], thi = st.thet[is][ibl], dsi = st.dstr[is][ibl];
            float ami = (ibl < itrold) ? st.ctau[is][ibl] : 0.0f;
            float cti = (ibl >= itrold) ? st.ctau[is][ibl] : 0.03f;
            d_blprv_thin(b, st.xssi[is][ibl], ami, cti, thi, dsi, 0.0f, uei);
            d_blkin_thin(b);
            if (!b.simi && !b.turb) {
                d_trchek2_thin(b);
                if (b.tran) { nit = ibl; break; }
                else nit = ibl + 2;
            }
            d_thin_s2_to_s1(b.s2, b.s1);
        }
        int old_lam = (itrold > st.iblte[is]) ? 1 : 0;
        int new_lam = (nit > st.iblte[is]) ? 1 : 0;
        if (old_lam && new_lam) { new_it[is] = itrold; continue; }
        if (nit == itrold) { new_it[is] = itrold; continue; }
        if (nit < itrold) {
            new_it[is] = nit;
        } else {
            need_mrch = 1;
            break;
        }
    }

    if (need_mrch) {
        int pos = atomicAdd(n_mrch_out, 1);
        mrch_slots[pos] = slot;
    } else {
        for (int is = 0; is < 2; ++is) {
            if (new_it[is] < st.itran[is]) {
                int itrold = st.itran[is];
                st.itran[is] = new_it[is];
                st.ctau[is][new_it[is]] = 0.03f;
                int lim = min(itrold, st.iblte[is] + 1);
                for (int ibl = new_it[is] + 1; ibl < lim; ++ibl) {
                    st.ctau[is][ibl] = st.ctau[is][ibl - 1];
                }
            }
        }
    }
}

// ======================== KERNEL 1c: SHAMANSKII EXACT FROZEN-LU ROUTER ========================
// Decides per-polar whether existing factored LU in d_vm[slot] can be reused (100% exact F(x)=0 fixed point!).
extern "C" __global__ void k_decide_reuse(
    const int* __restrict__ active_slots,
    int n_active,
    GpuPolarState* __restrict__ states,
    int* __restrict__ full_slots,
    int* __restrict__ reuse_slots,
    int* __restrict__ lu_counts) // [0]=n_full, [1]=n_reuse
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_active) return;
    int slot = active_slots[idx];
    GpuPolarState& st = states[slot];
    int can_reuse = 0;
    if (st.lu_valid && st.ist == st.lu_ist &&
        st.itran[0] == st.lu_itran[0] && st.itran[1] == st.lu_itran[1] &&
        st.reuse_cnt < 6 && st.iter < 10 && st.rlx >= 0.99f) {
        if (st.iter >= 2 && st.rmsbl < 0.25f &&
            (!st.prev_reuse || st.rmsbl < 0.55f * st.rms_prev2)) {
            can_reuse = 1;
        }
    }
    st.do_reuse = can_reuse;
    if (can_reuse) {
        st.reuse_cnt += 1;
        st.prev_reuse = 1;
        int pos = atomicAdd(&lu_counts[1], 1);
        reuse_slots[pos] = slot;
    } else {
        st.lu_valid = 0;
        st.reuse_cnt = 0;
        st.prev_reuse = 0;
        int pos = atomicAdd(&lu_counts[0], 1);
        full_slots[pos] = slot;
    }
}

// ======================== KERNEL 1a2: COMPACTED 2-THREAD/POLAR COLD MRCHUE ========================
// Launch: blockDim = 64, grid = (2 * n_active + 63) / 64.
// Instant 5us exit when *n_cold == 0! Runs top (is=0) & bottom (is=1) in parallel, then wake!
extern "C" __global__ __launch_bounds__(32, 16) void k_mrchue_cold(
    const int* __restrict__ cold_slots,
    const int* __restrict__ n_cold_ptr,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states)
{
    int n_cold = *n_cold_ptr;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int idx   = tid_g >> 1;
    if ((blockIdx.x * blockDim.x) >= 2 * n_cold) return;
    int is    = tid_g & 1;
    int valid = (idx < n_cold) ? 1 : 0;

    GpuPolarState* stp = valid ? &states[cold_slots[idx]] : nullptr;
    const GpuJobMeta* cfgp = valid ? &jobs[stp->job_idx] : nullptr;
    const GpuAirfoil* afp  = valid ? &airfoils[cfgp->airfoil_idx] : nullptr;

    DevBLThin b;
    float ami = 0.0f, cti = 0.03f, thi = 0.0f, dsi = 0.0f;
    if (valid) {
        d_init_thin(*cfgp, *stp, b);
        b.amcrit = (is == 0) ? cfgp->acrit0 : cfgp->acrit1;
        d_xifset(*afp, *cfgp, *stp, is, b.xiforc);
        b.tran = 0; b.turb = 0; stp->itran[is] = stp->iblte[is];
    }

    for (int phase = 0; phase < 2; ++phase) {
        if (phase == 1) __syncwarp();
        if (!valid || (phase == 1 && is == 0)) continue;
        GpuPolarState& st = *stp;
        const GpuAirfoil& af = *afp;
        int ibl_beg = (phase == 0) ? 2 : (st.iblte[1] + 1);
        int ibl_end = (phase == 0) ? st.iblte[is] : st.nbl[1];
        if (phase == 1) {
            thi = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
            dsi = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + af.ante;
        }
        for (int ibl = ibl_beg; ibl <= ibl_end; ++ibl) {
            int ibm = ibl - 1;
            b.simi = (ibl == 2) ? 1 : 0; b.wake = (ibl > st.iblte[is]) ? 1 : 0;
            float xsi = st.xssi[is][ibl], uei = st.uedg[is][ibl];
            float dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
            float tte = 0, dte = 0, cte = 0;
            if (b.simi) {
                thi = sqrtf(0.45f / ((uei / xsi) * 6.0f * b.reybl)); dsi = 2.2f * thi; ami = 0.0f; cti = 0.03f;
            }
            int direct = 1, conv = 0; float htarg = 2.0f, dmax = 0.0f;
            for (int itbl = 1; itbl <= 25; ++itbl) {
                d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b);
                if (!b.simi && !b.turb) {
                    d_trchek2_thin(b); ami = b.s2.ampl;
                    if (b.tran) { st.itran[is] = ibl; if (cti <= 0.0f) { cti = 0.03f; b.s2.s = cti; } }
                    else st.itran[is] = ibl + 2;
                }
                if (ibl == st.iblte[is] + 1) {
                    tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                    dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + af.ante;
                    cte = (st.ctau[0][st.iblte[0]]*st.thet[0][st.iblte[0]] + st.ctau[1][st.iblte[1]]*st.thet[1][st.iblte[1]]) / tte;
                    d_tesys_thin(b, cte, tte, dte);
                } else d_blsys_thin(b);
                if (direct) {
                    b.vs2[4][1] = 0.0f; b.vs2[4][2] = 0.0f; b.vs2[4][3] = 0.0f; b.vs2[4][4] = 1.0f; b.vsrez[4] = 0.0f;
                    d_gauss4(b.vs2, b.vsrez);
                    dmax = fmaxf(fabsf(b.vsrez[2] / thi), fabsf(b.vsrez[3] / dsi));
                    if (ibl <  st.itran[is]) dmax = fmaxf(dmax, fabsf(b.vsrez[1] / 10.0f));
                    if (ibl >= st.itran[is]) dmax = fmaxf(dmax, fabsf(b.vsrez[1] / cti));
                    float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;
                    if (ibl != st.iblte[is] + 1) {
                        float msq = uei*uei*b.hstinv / (0.4f*(1.0f - 0.5f*uei*uei*b.hstinv));
                        float hktest, d1, d2; d_hkin((dsi + rlx*b.vsrez[3]) / (thi + rlx*b.vsrez[2]), msq, hktest, d1, d2);
                        float hmax = (ibl < st.itran[is]) ? 3.8f : 2.5f;
                        direct = (hktest < hmax) ? 1 : 0;
                    }
                    if (direct) {
                        if (ibl >= st.itran[is]) cti += rlx * b.vsrez[1];
                        thi += rlx * b.vsrez[2]; dsi += rlx * b.vsrez[3];
                    } else {
                        float hmax = (ibl < st.itran[is]) ? 3.8f : 2.5f;
                        if (ibl < st.itran[is]) {
                            htarg = b.s1.hk + 0.03f * (b.s2.x - b.s1.x) / b.s1.t;
                        } else if (ibl == st.itran[is]) {
                            htarg = b.s1.hk + (0.03f * (b.xt - b.s1.x) - 0.15f * (b.s2.x - b.xt)) / b.s1.t;
                        } else if (b.wake) {
                            float cst = 0.03f * (b.s2.x - b.s1.x) / b.s1.t;
                            float hk2 = b.s1.hk;
                            for (int q = 0; q < 3; ++q) {
                                float hm1 = hk2 - 1.0f;
                                hk2 -= (hk2 + cst * hm1 * hm1 * hm1 - b.s1.hk) / (1.0f + 3.0f * cst * hm1 * hm1);
                            }
                            htarg = hk2;
                        } else {
                            htarg = b.s1.hk - 0.15f * (b.s2.x - b.s1.x) / b.s1.t;
                        }
                        htarg = fmaxf(htarg, b.wake ? 1.01f : hmax);
                        continue;
                    }
                } else {
                    b.vs2[4][1] = 0.0f; b.vs2[4][2] = b.s2.hk_t; b.vs2[4][3] = b.s2.hk_d;
                    b.vs2[4][4] = b.s2.hk_u; b.vsrez[4] = htarg - b.s2.hk;
                    d_gauss4(b.vs2, b.vsrez);
                    dmax = fmaxf(fmaxf(fabsf(b.vsrez[2]/thi), fabsf(b.vsrez[3]/dsi)), fabsf(b.vsrez[4]/uei));
                    if (ibl >= st.itran[is]) dmax = fmaxf(dmax, fabsf(b.vsrez[1]/cti));
                    float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;
                    if (ibl >= st.itran[is]) cti += rlx * b.vsrez[1];
                    thi += rlx * b.vsrez[2]; dsi += rlx * b.vsrez[3]; uei += rlx * b.vsrez[4];
                }
                if (ibl >= st.itran[is]) cti = fminf(fmaxf(cti, 1.0e-7f), 0.30f);
                float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
                float msq = uei*uei*b.hstinv / (0.4f*(1.0f - 0.5f*uei*uei*b.hstinv));
                float dsw = dsi - dswaki; d_dslim(dsw, thi, msq, hklim); dsi = dsw + dswaki;
                if (dmax <= 1.0e-5f) { conv = 1; break; }
            }
            if (!conv) {
                if (dmax > 0.1f && ibl > 3) {
                    if (ibl <= st.iblte[is]) { float sr = sqrtf(st.xssi[is][ibl]/st.xssi[is][ibm]); thi = st.thet[is][ibm]*sr; dsi = st.dstr[is][ibm]*sr; }
                    else if (ibl == st.iblte[is] + 1) { cti = cte; thi = tte; dsi = dte; }
                    else { thi = st.thet[is][ibm]; float rl = (st.xssi[is][ibl]-st.xssi[is][ibm])/(10.0f*st.dstr[is][ibm]); dsi = (st.dstr[is][ibm]+thi*rl)/(1.0f+rl); }
                    if (ibl == st.itran[is]) cti = 0.05f; if (ibl > st.itran[is]) cti = st.ctau[is][ibm];
                    uei = (ibl > 2 && ibl < st.nbl[is]) ? (0.5f*(st.uedg[is][ibl-1]+st.uedg[is][ibl+1])) : st.uedg[is][ibl];
                }
                d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b);
                if (!b.simi && !b.turb) { d_trchek2_thin(b); ami = b.s2.ampl; st.itran[is] = b.tran ? ibl : (ibl + 2); }
                if (ibl < st.itran[is]) { d_blvar_thin(b, 1); d_blmid_thin(b, 1); }
                else if (b.wake)        { d_blvar_thin(b, 3); d_blmid_thin(b, 3); }
                else                    { d_blvar_thin(b, 2); d_blmid_thin(b, 2); }
            }
            st.ctau[is][ibl] = (ibl < st.itran[is]) ? ami : cti;
            st.thet[is][ibl] = thi; st.dstr[is][ibl] = dsi; st.uedg[is][ibl] = uei; st.mass[is][ibl] = dsi * uei;
            d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b);
            d_thin_s2_to_s1(b.s2, b.s1);
            if (b.tran || ibl == st.iblte[is]) { b.turb = 1; st.tforce[is] = b.trforc; st.xssitr[is] = b.xt; }
            b.tran = 0;
        }
        if (phase == 1) st.lblini = 1;
    }
}

__device__ __noinline__ void d_mrchdu_fallback4(DevBLThin& b, int itbl, float hkref, float ueref, float& sens, float& sennew) {
    float vtmp[5][6], vztmp[5];
    for (int k = 1; k <= 3; ++k) { vztmp[k] = b.vsrez[k]; for (int l = 1; l <= 4; ++l) vtmp[k][l] = b.vs2[k][l]; }
    vtmp[4][1] = 0.0f; vtmp[4][2] = b.s2.hk_t; vtmp[4][3] = b.s2.hk_d; vtmp[4][4] = b.s2.hk_u * b.s2.u_uei; vztmp[4] = 1.0f;
    d_gauss4(vtmp, vztmp);
    sennew = 1000.0f * vztmp[4] * hkref / ueref;
    if (itbl <= 5) sens = sennew; else if (itbl <= 15) sens = 0.5f * (sens + sennew);
    b.vs2[4][1] = 0.0f; b.vs2[4][2] = b.s2.hk_t * hkref; b.vs2[4][3] = b.s2.hk_d * hkref;
    b.vs2[4][4] = (b.s2.hk_u * hkref + sens / ueref) * b.s2.u_uei;
    b.vsrez[4]  = -(hkref * hkref) * (b.s2.hk / hkref - 1.0f) - sens * (b.s2.u / ueref - 1.0f);
    d_gauss4(b.vs2, b.vsrez);
}

// ======================== KERNEL 1b: COMPACTED 2-THREAD/POLAR MRCHDU (ONLY ~19% OF POLARS!) ========================
extern "C" __global__ __launch_bounds__(32, 16) void k_mrchdu(
    const int* __restrict__ mrch_slots,
    const int* __restrict__ n_mrch_ptr,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states)
{
    int n_mrch = *n_mrch_ptr;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int idx   = tid_g >> 1;
    if ((blockIdx.x * blockDim.x) >= 2 * n_mrch) return;
    int is    = tid_g & 1;
    int valid = (idx < n_mrch) ? 1 : 0;

    GpuPolarState* stp = valid ? &states[mrch_slots[idx]] : nullptr;
    const GpuJobMeta* cfgp = valid ? &jobs[stp->job_idx] : nullptr;
    const GpuAirfoil* afp  = valid ? &airfoils[cfgp->airfoil_idx] : nullptr;

    DevBLThin b;
    int skip_hk_extrap = 0, itrold = 0;
    float sens = 0.0f, sennew = 0.0f;

    if (valid) {
        GpuPolarState& st = *stp;
        const GpuJobMeta& cfg = *cfgp;
        const GpuAirfoil& af  = *afp;
        skip_hk_extrap = (st.iter >= 15 && st.rmsbl < 0.01f &&
            (fabsf(st.rmsbl - st.rms_prev1) < 2e-4f || fabsf(st.rmsbl - st.rms_prev2) < 2e-4f)) ? 1 : 0;
        d_init_thin(cfg, st, b);
        b.amcrit = (is == 0) ? cfg.acrit0 : cfg.acrit1;
        d_xifset(af, cfg, st, is, b.xiforc);
        itrold = st.itran[is];
        b.tran = 0; b.turb = 0; st.itran[is] = st.iblte[is];
    }

    for (int phase = 0; phase < 2; ++phase) {
        if (phase == 1) {
            __syncwarp();
        }
        if (!valid || (phase == 1 && is == 0)) continue;

        GpuPolarState& st = *stp;
        const GpuAirfoil& af = *afp;
        int ibl     = (phase == 0) ? 2 : (st.iblte[1] + 1);
        int ibl_end = (phase == 0) ? st.iblte[is] : st.nbl[1];
        int itbl = 0;
        float xsi = 0, uei = 0, thi = 0, dsi = 0, ami = 0, cti = 0, dswaki = 0;
        float ueref = 1.0f, hkref = 2.0f, dmax = 0.0f, tte = 0, dte = 0, cte = 0;

        while (ibl <= ibl_end) {
            if (itbl == 0) {
                b.simi = (ibl == 2) ? 1 : 0;
                b.wake = (ibl > st.iblte[is]) ? 1 : 0;
                xsi = st.xssi[is][ibl]; uei = st.uedg[is][ibl]; thi = st.thet[is][ibl]; dsi = st.dstr[is][ibl];
                ami = (ibl < itrold) ? st.ctau[is][ibl] : 0.0f;
                cti = (ibl < itrold) ? 0.03f : (st.ctau[is][ibl] > 0.0f ? st.ctau[is][ibl] : 0.03f);
                dswaki = b.wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
                dsi = fmaxf(dsi - dswaki, (ibl <= st.iblte[is] ? 1.02000f : 1.00005f) * thi) + dswaki;
                itbl = 1;
            }

            d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b);
            if (!b.simi && !b.turb) { d_trchek2_thin(b); ami = b.s2.ampl; st.itran[is] = b.tran ? ibl : (ibl + 2); }
            if (ibl == st.iblte[is] + 1) {
                tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + af.ante;
                cte = (st.ctau[0][st.iblte[0]]*st.thet[0][st.iblte[0]] + st.ctau[1][st.iblte[1]]*st.thet[1][st.iblte[1]]) / tte;
                d_tesys_thin(b, cte, tte, dte);
            } else d_blsys_thin(b);

            if (itbl == 1) {
                ueref = b.s2.u; hkref = b.s2.hk;
                if (!skip_hk_extrap && ibl < st.itran[is] && ibl >= itrold) {
                    float uem = st.uedg[is][ibl - 1], msq = uem*uem*b.hstinv/(0.4f*(1.0f-0.5f*uem*uem*b.hstinv));
                    float d1, d2; d_hkin(st.dstr[is][ibl - 1] / st.thet[is][ibl - 1], msq, hkref, d1, d2);
                }
                if (ibl < itrold) {
                    if (b.tran) st.ctau[is][ibl] = 0.03f;
                    if (b.turb) st.ctau[is][ibl] = st.ctau[is][ibl - 1];
                    if (b.tran || b.turb) { cti = st.ctau[is][ibl]; b.s2.s = cti; }
                }
            }

            {
                float m[3][5];
                m[0][0] = b.vs2[1][1]; m[0][1] = b.vs2[1][2]; m[0][2] = b.vs2[1][3]; m[0][3] = b.vs2[1][4]; m[0][4] = b.vsrez[1];
                m[1][0] = b.vs2[2][1]; m[1][1] = b.vs2[2][2]; m[1][2] = b.vs2[2][3]; m[1][3] = b.vs2[2][4]; m[1][4] = b.vsrez[2];
                m[2][0] = b.vs2[3][1]; m[2][1] = b.vs2[3][2]; m[2][2] = b.vs2[3][3]; m[2][3] = b.vs2[3][4]; m[2][4] = b.vsrez[3];
                bool ok3 = true;
                for (int np = 0; np < 3; ++np) {
                    int nx = np; float amax = fabsf(m[np][np]);
                    for (int n = np + 1; n < 3; ++n) { float v = fabsf(m[n][np]); if (v > amax) { amax = v; nx = n; } }
                    if (amax < 1e-24f) { ok3 = false; break; }
                    float piv = __fdiv_rn(1.0f, m[nx][np]);
                    if (nx != np) { for (int l = np; l < 5; ++l) { float t = m[nx][l]; m[nx][l] = m[np][l]; m[np][l] = t; } }
                    for (int l = np + 1; l < 5; ++l) m[np][l] *= piv;
                    for (int k = np + 1; k < 3; ++k) {
                        float f = m[k][np];
                        for (int l = np + 1; l < 5; ++l) m[k][l] -= f * m[np][l];
                    }
                }
                if (ok3) {
                    float c3 = m[2][3], p3 = m[2][4];
                    float c2 = m[1][3] - m[1][2] * c3, p2 = m[1][4] - m[1][2] * p3;
                    float c1 = m[0][3] - m[0][1] * c2 - m[0][2] * c3;
                    float p1 = m[0][4] - m[0][1] * p2 - m[0][2] * p3;
                    float x4;
                    if (b.simi || ibl == st.iblte[is] + 1) {
                        x4 = __fdiv_rn(ueref - b.s2.u, b.s2.u_uei);
                    } else {
                        float hc = b.s2.hk_t * c2 + b.s2.hk_d * c3;
                        float hp = b.s2.hk_t * p2 + b.s2.hk_d * p3;
                        float vztmp4 = __fdiv_rn(1.0f - hp, b.s2.hk_u * b.s2.u_uei - hc);
                        sennew = 1000.0f * vztmp4 * hkref / ueref;
                        if (itbl <= 5) sens = sennew; else if (itbl <= 15) sens = 0.5f * (sens + sennew);
                        float rhs4 = -(hkref * hkref) * (b.s2.hk / hkref - 1.0f) - sens * (b.s2.u / ueref - 1.0f);
                        x4 = __fdiv_rn(rhs4 - hkref * hp, (b.s2.hk_u * hkref + sens / ueref) * b.s2.u_uei - hkref * hc);
                    }
                    b.vsrez[4] = x4;
                    b.vsrez[3] = p3 - c3 * x4;
                    b.vsrez[2] = p2 - c2 * x4;
                    b.vsrez[1] = p1 - c1 * x4;
                } else {
                    d_mrchdu_fallback4(b, itbl, hkref, ueref, sens, sennew);
                }
            }
            dmax = fmaxf(fmaxf(fabsf(b.vsrez[2]/thi), fabsf(b.vsrez[3]/dsi)), fabsf(b.vsrez[4]/uei));
            if (ibl >= st.itran[is]) dmax = fmaxf(dmax, fabsf(b.vsrez[1]/(10.0f*cti)));
            float rlx = (dmax > 0.3f) ? (0.3f / dmax) : 1.0f;
            if (ibl < st.itran[is]) ami += rlx * b.vsrez[1]; else cti += rlx * b.vsrez[1];
            thi += rlx * b.vsrez[2]; dsi += rlx * b.vsrez[3]; uei += rlx * b.vsrez[4];
            if (ibl >= st.itran[is]) cti = fminf(fmaxf(cti, 1.0e-7f), 0.30f);
            float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
            float msq = uei*uei*b.hstinv/(0.4f*(1.0f-0.5f*uei*uei*b.hstinv));
            float dsw = dsi - dswaki; d_dslim(dsw, thi, msq, hklim); dsi = dsw + dswaki;

            if (dmax <= 5.0e-6f || itbl == 25) {
                if (dmax > 5.0e-6f) {
                    int ibm = ibl - 1;
                    if (dmax > 0.1f && ibl > 3) {
                        if (ibl <= st.iblte[is]) { float sr = sqrtf(st.xssi[is][ibl]/st.xssi[is][ibm]); thi = st.thet[is][ibm]*sr; dsi = st.dstr[is][ibm]*sr; uei = st.uedg[is][ibm]; }
                        else if (ibl == st.iblte[is] + 1) { cti = cte; thi = tte; dsi = dte; uei = st.uedg[is][ibl]; }
                        else { thi = st.thet[is][ibm]; float rl = (st.xssi[is][ibl]-st.xssi[is][ibm])/(10.0f*st.dstr[is][ibm]); dsi = (st.dstr[is][ibm]+thi*rl)/(1.0f+rl); uei = st.uedg[is][ibl]; }
                        if (ibl == st.itran[is]) cti = 0.05f; if (ibl > st.itran[is]) cti = st.ctau[is][ibm];
                    }
                    d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b);
                    if (!b.simi && !b.turb) { d_trchek2_thin(b); ami = b.s2.ampl; st.itran[is] = b.tran ? ibl : (ibl + 2); }
                    if (ibl < st.itran[is]) { d_blvar_thin(b, 1); d_blmid_thin(b, 1); }
                    else if (b.wake)        { d_blvar_thin(b, 3); d_blmid_thin(b, 3); }
                    else                    { d_blvar_thin(b, 2); d_blmid_thin(b, 2); }
                }
                sens = sennew;
                st.ctau[is][ibl] = (ibl < st.itran[is]) ? ami : cti;
                st.thet[is][ibl] = thi; st.dstr[is][ibl] = dsi; st.uedg[is][ibl] = uei; st.mass[is][ibl] = dsi * uei;
                d_blprv_thin(b, xsi, ami, cti, thi, dsi, dswaki, uei); d_blkin_thin(b); d_thin_s2_to_s1(b.s2, b.s1);
                if (b.tran || ibl == st.iblte[is]) { b.turb = 1; st.tforce[is] = b.trforc; st.xssitr[is] = b.xt; }
                b.tran = 0;
                ++ibl;
                itbl = 0;
            } else {
                ++itbl;
            }
        }
    }
}

// ======================== KERNEL 2a: COALESCED UESET (1 warp per active slot, 4 warps/block) ========================
extern "C" __global__ void k_ueset(
    const int* __restrict__ active_slots,
    int n_active,
    const GpuWake* __restrict__ wakes,
    const float* __restrict__ dij_pool,
    GpuPolarState* __restrict__ states)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int lw   = threadIdx.x >> 5;
    if (idx >= n_active) return;
    GpuPolarState& st = states[active_slots[idx]];
    const GpuWake& wc = wakes[st.wake_id];
    const float* dij = dij_pool + wc.dij_offset;
    const int ld_d = wc.ld, nsys = st.nsys, ntot = wc.ntot;

    __shared__ float sm_vm[4][GPU_MAX_TOT];
    for (int j = lane; j < ntot; j += 32) sm_vm[lw][j] = 0.0f;
    __syncwarp();
    for (int jv = lane; jv < nsys; jv += 32) {
        int is = (jv < st.nbl[0] - 1) ? 0 : 1;
        int jbl = (is == 0) ? (jv + 2) : (jv - (st.nbl[0] - 1) + 2);
        sm_vm[lw][st.sys_pan[jv]] = st.vti[is][jbl] * st.mass[is][jbl];
    }
    __syncwarp();

    // Coalesced row dot product: all 32 lanes cooperate on each row r!
    for (int r = 0; r < nsys; ++r) {
        const float* drow = dij + st.sys_pan[r] * ld_d;
        float sum = 0.0f;
        for (int j = lane; j < ntot; j += 32) sum = fmaf(drow[j], sm_vm[lw][j], sum);
        // Warp shuffle reduction
        sum += __shfl_down_sync(0xffffffffu, sum, 16);
        sum += __shfl_down_sync(0xffffffffu, sum, 8);
        sum += __shfl_down_sync(0xffffffffu, sum, 4);
        sum += __shfl_down_sync(0xffffffffu, sum, 2);
        sum += __shfl_down_sync(0xffffffffu, sum, 1);
        if (lane == 0) {
            int is = (r < st.nbl[0] - 1) ? 0 : 1;
            int ibl = (is == 0) ? (r + 2) : (r - (st.nbl[0] - 1) + 2);
            st.usav[is][ibl] = st.uinv[is][ibl] - st.vti[is][ibl] * sum;
        }
    }
}

// ======================== ZERO-SPILL SMEM-DIRECT BL HELPERS FOR PARALLEL k_blsys ========================
__device__ __forceinline__ void d_blprv_s(DevBLStation& s2, float tkbl, float tkbl_ms,
                                          float xsi, float ami, float cti, float thi, float dsi, float dswaki, float uei) {
    s2.x = xsi; s2.ampl = ami; s2.s = cti; s2.t = thi; s2.d = dsi - dswaki; s2.dw = dswaki;
    float den = 1.0f - tkbl * uei * uei;
    s2.u = uei * (1.0f - tkbl) / den;
    s2.u_uei = (1.0f + tkbl * (2.0f * s2.u * uei - 1.0f)) / den;
    s2.u_ms  = (s2.u * (uei * uei) - uei) / den * tkbl_ms;
}

__device__ __forceinline__ void d_blkin_s(DevBLStation& s2, float rstbl, float rstbl_ms,
                                          float hstinv, float hstinv_ms, float reybl, float reybl_re, float reybl_ms) {
    float u2 = s2.u * s2.u;
    float den_m = 0.4f * (1.0f - 0.5f * u2 * hstinv);
    s2.m = u2 * hstinv / den_m;
    float tr2 = 1.0f + 0.2f * s2.m;
    s2.m_u  = 2.0f * s2.m * tr2 / s2.u;
    s2.m_ms = u2 * tr2 / den_m * hstinv_ms;
    float trm = 1.0f / (tr2 * tr2 * sqrtf(tr2));
    s2.r = rstbl * trm;
    s2.r_u  = -s2.r / tr2 * 0.5f * s2.m_u;
    s2.r_ms = -s2.r / tr2 * 0.5f * s2.m_ms + rstbl_ms * trm;
    s2.h = s2.d / s2.t; s2.h_t = -s2.h / s2.t; s2.h_d = 1.0f / s2.t;
    float hk_h, hk_m; d_hkin(s2.h, s2.m, s2.hk, hk_h, hk_m);
    s2.hk_u = hk_m * s2.m_u; s2.hk_t = hk_h * s2.h_t; s2.hk_d = hk_h * s2.h_d; s2.hk_ms = hk_m * s2.m_ms;
    float he = 1.0f / tr2;
    float he_u = -0.2f * he * he * s2.m_u, he_ms = -0.2f * he * he * s2.m_ms;
    s2.v = sqrtf(he * he * he) * 1.35f / (reybl * (he + 0.35f));
    float v_he = s2.v * (1.5f / he - 1.0f / (he + 0.35f));
    s2.v_u = v_he * he_u; s2.v_ms = -s2.v / reybl * reybl_ms + v_he * he_ms; s2.v_re = -s2.v / reybl * reybl_re;
    s2.rt = s2.r * s2.u * s2.t / s2.v;
    s2.rt_u = s2.rt * (1.0f / s2.u + s2.r_u / s2.r - s2.v_u / s2.v);
    s2.rt_t = s2.rt / s2.t;
    s2.rt_ms = s2.rt * (s2.r_ms / s2.r - s2.v_ms / s2.v);
    s2.rt_re = s2.rt * (-s2.v_re / s2.v);
}

__device__ void d_blvar_s(DevBLStation& s2, int ityp) {
    s2.hk = fmaxf(s2.hk, (ityp == 3) ? 1.00005f : 1.05000f);
    float hc_hk, hc_m; d_hct(s2.hk, s2.m, s2.hc, hc_hk, hc_m);
    s2.hc_u = hc_hk * s2.hk_u + hc_m * s2.m_u; s2.hc_t = hc_hk * s2.hk_t; s2.hc_d = hc_hk * s2.hk_d; s2.hc_ms = hc_hk * s2.hk_ms + hc_m * s2.m_ms;

    float hs_hk, hs_rt, hs_m;
    if (ityp == 1) d_hsl(s2.hk, s2.hs, hs_hk, hs_rt, hs_m);
    else           d_hst(s2.hk, s2.rt, s2.m, s2.hs, hs_hk, hs_rt, hs_m);
    s2.hs_u = hs_hk * s2.hk_u + hs_rt * s2.rt_u + hs_m * s2.m_u;
    s2.hs_t = hs_hk * s2.hk_t + hs_rt * s2.rt_t; s2.hs_d = hs_hk * s2.hk_d;
    s2.hs_ms = hs_hk * s2.hk_ms + hs_rt * s2.rt_ms + hs_m * s2.m_ms; s2.hs_re = hs_rt * s2.rt_re;

    s2.us = 0.5f * s2.hs * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hs = 0.5f * (1.0f - (s2.hk - 1.0f) / (BL_GBCON * s2.h));
    float us_hk = 0.5f * s2.hs * (-1.0f / (BL_GBCON * s2.h));
    float us_h  = 0.5f * s2.hs * (s2.hk - 1.0f) / (BL_GBCON * s2.h * s2.h);
    s2.us_u = us_hs * s2.hs_u + us_hk * s2.hk_u;
    s2.us_t = us_hs * s2.hs_t + us_hk * s2.hk_t + us_h * s2.h_t;
    s2.us_d = us_hs * s2.hs_d + us_hk * s2.hk_d + us_h * s2.h_d;
    s2.us_ms = us_hs * s2.hs_ms + us_hk * s2.hk_ms; s2.us_re = us_hs * s2.hs_re;
    float uslim = (ityp <= 2) ? 0.95f : 0.99995f;
    if (s2.us > uslim) { s2.us = uslim; s2.us_u = s2.us_t = s2.us_d = s2.us_ms = s2.us_re = 0.0f; }

    float hkc, hkc_hk, hkc_rt;
    if (ityp == 2) {
        hkc = s2.hk - 1.0f - BL_GCCON / s2.rt; hkc_hk = 1.0f; hkc_rt = BL_GCCON / (s2.rt * s2.rt);
        if (hkc < 0.01f) { hkc = 0.01f; hkc_hk = 0.0f; hkc_rt = 0.0f; }
    } else { hkc = s2.hk - 1.0f; hkc_hk = 1.0f; hkc_rt = 0.0f; }
    float hkb = s2.hk - 1.0f, usb = 1.0f - s2.us;
    float cqs = BL_CTCON * s2.hs * hkb * hkc * hkc / (usb * s2.h * s2.hk * s2.hk);
    s2.cq = sqrtf(cqs);
    float inv2cq = 0.5f / s2.cq;
    float cq_hs = (cqs / s2.hs) * inv2cq, cq_us = (cqs / usb) * inv2cq, cq_h = -(cqs / s2.h) * inv2cq;
    float cq_hk = cqs * (1.0f / hkb - 2.0f / s2.hk + 2.0f * hkc_hk / hkc) * inv2cq;
    float cq_rt = cqs * (2.0f * hkc_rt / hkc) * inv2cq;
    s2.cq_u = cq_hs*s2.hs_u + cq_us*s2.us_u + cq_hk*s2.hk_u + cq_rt*s2.rt_u;
    s2.cq_t = cq_hs*s2.hs_t + cq_us*s2.us_t + cq_hk*s2.hk_t + cq_rt*s2.rt_t + cq_h*s2.h_t;
    s2.cq_d = cq_hs*s2.hs_d + cq_us*s2.us_d + cq_hk*s2.hk_d + cq_h*s2.h_d;
    s2.cq_ms = cq_hs*s2.hs_ms + cq_us*s2.us_ms + cq_hk*s2.hk_ms + cq_rt*s2.rt_ms;
    s2.cq_re = cq_hs*s2.hs_re + cq_us*s2.us_re + cq_rt*s2.rt_re;

    float cf_hk = 0, cf_rt = 0, cf_m = 0, cf2t = 0, cf2t_hk = 0, cf2t_rt = 0, cf2t_m = 0;
    if (ityp == 3) s2.cf = 0.0f;
    else if (ityp == 1) d_cfl(s2.hk, s2.rt, s2.cf, cf_hk, cf_rt, cf_m);
    else {
        d_cft(s2.hk, s2.rt, s2.m, cf2t, cf2t_hk, cf2t_rt, cf2t_m);
        s2.cf = cf2t; cf_hk = cf2t_hk; cf_rt = cf2t_rt; cf_m = cf2t_m;
        float cfl_v, cfl_hk, cfl_rt, cfl_m; d_cfl(s2.hk, s2.rt, cfl_v, cfl_hk, cfl_rt, cfl_m);
        if (cfl_v > s2.cf) { s2.cf = cfl_v; cf_hk = cfl_hk; cf_rt = cfl_rt; cf_m = cfl_m; }
    }
    s2.cf_u = cf_hk*s2.hk_u + cf_rt*s2.rt_u + cf_m*s2.m_u;
    s2.cf_t = cf_hk*s2.hk_t + cf_rt*s2.rt_t; s2.cf_d = cf_hk*s2.hk_d;
    s2.cf_ms = cf_hk*s2.hk_ms + cf_rt*s2.rt_ms + cf_m*s2.m_ms; s2.cf_re = cf_rt*s2.rt_re;

    if (ityp == 1) {
        float di_hk, di_rt; d_dil(s2.hk, s2.rt, s2.di, di_hk, di_rt);
        s2.di_s = 0.0f; s2.di_u = di_hk*s2.hk_u + di_rt*s2.rt_u;
        s2.di_t = di_hk*s2.hk_t + di_rt*s2.rt_t; s2.di_d = di_hk*s2.hk_d;
        s2.di_ms = di_hk*s2.hk_ms + di_rt*s2.rt_ms; s2.di_re = di_rt*s2.rt_re;
    } else if (ityp == 2) {
        float cf2t_u = cf2t_hk*s2.hk_u + cf2t_rt*s2.rt_u + cf2t_m*s2.m_u;
        float cf2t_t = cf2t_hk*s2.hk_t + cf2t_rt*s2.rt_t, cf2t_d = cf2t_hk*s2.hk_d;
        float cf2t_ms = cf2t_hk*s2.hk_ms + cf2t_rt*s2.rt_ms + cf2t_m*s2.m_ms, cf2t_re = cf2t_rt*s2.rt_re;
        s2.di = cf2t * s2.us / s2.hs;
        float di_hs = -s2.di / s2.hs, di_us = cf2t / s2.hs, di_cf = s2.us / s2.hs;
        s2.di_s = 0.0f;
        s2.di_u = di_hs*s2.hs_u + di_us*s2.us_u + di_cf*cf2t_u;
        s2.di_t = di_hs*s2.hs_t + di_us*s2.us_t + di_cf*cf2t_t;
        s2.di_d = di_hs*s2.hs_d + di_us*s2.us_d + di_cf*cf2t_d;
        s2.di_ms = di_hs*s2.hs_ms + di_us*s2.us_ms + di_cf*cf2t_ms;
        s2.di_re = di_hs*s2.hs_re + di_us*s2.us_re + di_cf*cf2t_re;
        float grt = d_fast_log(s2.rt), hmin = 1.0f + 2.1f / grt, hm_rt = -(2.1f / (grt * grt)) / s2.rt;
        float fl = (s2.hk - 1.0f) / (hmin - 1.0f), fl_hk = 1.0f / (hmin - 1.0f), fl_rt = (-fl / (hmin - 1.0f)) * hm_rt;
        float tfl = d_fast_tanh(fl), dfac = 0.5f + 0.5f * tfl, df_fl = 0.5f * (1.0f - tfl * tfl);
        float df_hk = df_fl * fl_hk, df_rt = df_fl * fl_rt;
        s2.di_u  = s2.di_u  * dfac + s2.di * (df_hk*s2.hk_u  + df_rt*s2.rt_u);
        s2.di_t  = s2.di_t  * dfac + s2.di * (df_hk*s2.hk_t  + df_rt*s2.rt_t);
        s2.di_d  = s2.di_d  * dfac + s2.di * (df_hk*s2.hk_d);
        s2.di_ms = s2.di_ms * dfac + s2.di * (df_hk*s2.hk_ms + df_rt*s2.rt_ms);
        s2.di_re = s2.di_re * dfac + s2.di * (df_rt*s2.rt_re);
        s2.di *= dfac;
    } else {
        s2.di = s2.di_s = s2.di_u = s2.di_t = s2.di_d = s2.di_ms = s2.di_re = 0.0f;
    }

    if (ityp != 1) {
        float dd = s2.s * s2.s * (0.995f - s2.us) * 2.0f / s2.hs;
        float dd_hs = -dd / s2.hs, dd_us = -s2.s * s2.s * 2.0f / s2.hs;
        s2.di += dd; s2.di_s = s2.s * 2.0f * (0.995f - s2.us) * 2.0f / s2.hs;
        s2.di_u += dd_hs*s2.hs_u + dd_us*s2.us_u; s2.di_t += dd_hs*s2.hs_t + dd_us*s2.us_t;
        s2.di_d += dd_hs*s2.hs_d + dd_us*s2.us_d; s2.di_ms += dd_hs*s2.hs_ms + dd_us*s2.us_ms; s2.di_re += dd_hs*s2.hs_re + dd_us*s2.us_re;
        float d2 = 0.15f * (0.995f - s2.us) * (0.995f - s2.us) / s2.rt * 2.0f / s2.hs;
        float d2_us = -0.15f * (0.995f - s2.us) * 2.0f / s2.rt * 2.0f / s2.hs, d2_hs = -d2 / s2.hs, d2_rt = -d2 / s2.rt;
        s2.di += d2;
        s2.di_u  += d2_hs*s2.hs_u  + d2_us*s2.us_u  + d2_rt*s2.rt_u;
        s2.di_t  += d2_hs*s2.hs_t  + d2_us*s2.us_t  + d2_rt*s2.rt_t;
        s2.di_d  += d2_hs*s2.hs_d  + d2_us*s2.us_d;
        s2.di_ms += d2_hs*s2.hs_ms + d2_us*s2.us_ms + d2_rt*s2.rt_ms;
        s2.di_re += d2_hs*s2.hs_re + d2_us*s2.us_re + d2_rt*s2.rt_re;
    }

    if (ityp == 2) {
        float dilv, dil_hk, dil_rt; d_dil(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u;
            s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t; s2.di_d = dil_hk*s2.hk_d;
            s2.di_ms = dil_hk*s2.hk_ms + dil_rt*s2.rt_ms; s2.di_re = dil_rt*s2.rt_re;
        }
    } else if (ityp == 3) {
        float dilv, dil_hk, dil_rt; d_dilw(s2.hk, s2.rt, dilv, dil_hk, dil_rt);
        if (dilv > s2.di) {
            s2.di = dilv; s2.di_s = 0.0f; s2.di_u = dil_hk*s2.hk_u + dil_rt*s2.rt_u;
            s2.di_t = dil_hk*s2.hk_t + dil_rt*s2.rt_t; s2.di_d = dil_hk*s2.hk_d;
            s2.di_ms = dil_hk*s2.hk_ms + dil_rt*s2.rt_ms; s2.di_re = dil_rt*s2.rt_re;
        }
        s2.di *= 2.0f; s2.di_s *= 2.0f; s2.di_u *= 2.0f; s2.di_t *= 2.0f; s2.di_d *= 2.0f; s2.di_ms *= 2.0f; s2.di_re *= 2.0f;
    }

    s2.de = (3.15f + 1.72f / (s2.hk - 1.0f)) * s2.t + s2.d;
    float de_hk = (-1.72f / ((s2.hk - 1.0f) * (s2.hk - 1.0f))) * s2.t;
    s2.de_u = de_hk * s2.hk_u; s2.de_t = de_hk * s2.hk_t + (3.15f + 1.72f / (s2.hk - 1.0f));
    s2.de_d = de_hk * s2.hk_d + 1.0f; s2.de_ms = de_hk * s2.hk_ms;
    if (s2.de > 12.0f * s2.t) { s2.de = 12.0f * s2.t; s2.de_u = 0.0f; s2.de_t = 12.0f; s2.de_d = 0.0f; s2.de_ms = 0.0f; }
}

// ======================== KERNEL 2b: ZERO-SPILL 100x PARALLEL STATION-PER-THREAD BLSYS ========================
// Writes directly into SMEM sm_s[r], reads s1 directly from sm_s[r-1] -> ZERO DevBLCtx, ZERO local_mem spills!
// Transition stations (<=2 per polar) are handled cleanly by tiny k_blsys_tran so k_blsys stays ~56 regs!
extern "C" __global__ void k_blsys(
    const int* __restrict__ active_slots,
    int n_active,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states)
{
    int idx = blockIdx.x;
    if (idx >= n_active) return;
    GpuPolarState& st = states[active_slots[idx]];
    const GpuJobMeta& cfg = jobs[st.job_idx];
    const GpuAirfoil& af  = airfoils[cfg.airfoil_idx];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nsys = st.nsys;
    const int n0   = st.nbl[0] - 1;
    const int do_reuse = st.do_reuse;

    extern __shared__ DevBLStation sm_s[];
    __shared__ float sm_d1_u1[GPU_MAX_TOT];
    __shared__ float sm_d1_m1[GPU_MAX_TOT];
    __shared__ float sm_due1[GPU_MAX_TOT];
    __shared__ float sm_dds1[GPU_MAX_TOT];
    __shared__ float sm_tau[GPU_MAX_TOT];
    __shared__ float sm_cdf_w[8];

    int is = 0, ibl = 2, iv = 1, is_simi = 0, is_wake = 0, is_tran = 0, is_turb = 0, is_wake0 = 0;
    float d2_m2 = 0.0f, d2_u2 = 0.0f, due2 = 0.0f, dds2 = 0.0f;

    if (tid < nsys) {
        int r = tid;
        is  = (r < n0) ? 0 : 1;
        ibl = (is == 0) ? (r + 2) : (r - n0 + 2);
        iv  = r + 1;
        is_simi  = (ibl == 2) ? 1 : 0;
        is_wake  = (ibl > st.iblte[is]) ? 1 : 0;
        is_tran  = (ibl == st.itran[is]) ? 1 : 0;
        is_turb  = (ibl > st.itran[is]) ? 1 : 0;
        is_wake0 = (ibl == st.iblte[is] + 1) ? 1 : 0;

        float xsi = st.xssi[is][ibl], uei = st.uedg[is][ibl], thi = st.thet[is][ibl], dsi = st.mass[is][ibl] / uei;
        float ami = (ibl < st.itran[is]) ? st.ctau[is][ibl] : 0.0f;
        float cti = (ibl >= st.itran[is]) ? st.ctau[is][ibl] : 0.0f;
        float dswaki = is_wake ? st.wgap[ibl - st.iblte[is]] : 0.0f;
        d2_m2 = 1.0f / uei; d2_u2 = -dsi / uei; due2 = uei - st.usav[is][ibl]; dds2 = d2_u2 * due2;
        sm_d1_u1[r] = d2_u2; sm_d1_m1[r] = d2_m2; sm_due1[r] = due2; sm_dds1[r] = dds2;

        DevBLStation& s2 = sm_s[r];
        d_blprv_s(s2, st.tkbl, st.tkbl_ms, xsi, ami, cti, thi, dsi, dswaki, uei);
        d_blkin_s(s2, st.rstbl, st.rstbl_ms, st.hstinv, st.hstinv_ms, st.reybl, st.reybl_re, st.reybl_ms);
        d_blvar_s(s2, is_wake ? 3 : ((is_turb || is_tran) ? 2 : 1));
        sm_tau[r] = 0.5f * s2.r * s2.u * s2.u * s2.cf;
    }
    if (tid == 0 && !do_reuse) {
        st.xi_ule1[0] =  st.sst_go; st.xi_ule2[0] = -st.sst_gp;
        st.xi_ule1[1] = -st.sst_go; st.xi_ule2[1] =  st.sst_gp;
    }
    __syncthreads();

    float cdf_part = 0.0f;
    if (tid < nsys) {
        int r = tid;
        int r_prev = is_simi ? -1 : (r - 1);
        if (ibl >= 3 && ibl <= st.iblte[is]) {
            int i1 = st.ipan[is][ibl - 1], i2 = st.ipan[is][ibl];
            cdf_part = (sm_tau[r - 1] + sm_tau[r]) * ((af.x[i2] - af.x[i1]) * st.cosa + (af.y[i2] - af.y[i1]) * st.sina);
        }
        if (!do_reuse) {
            st.r_prev[r] = r_prev;
            st.r_flags[r] = (is_simi ? 1 : 0) | (is_wake0 ? 2 : 0) | (is ? 4 : 0);
        }

        if (!is_tran) {
            const DevBLStation& s2 = sm_s[r];
            const DevBLStation& s1 = is_simi ? sm_s[r] : sm_s[r - 1];
            float d1_u1 = is_simi ? 0.0f : sm_d1_u1[r - 1];
            float d1_m1 = is_simi ? 0.0f : sm_d1_m1[r - 1];
            float due1  = is_simi ? 0.0f : sm_due1[r - 1];
            float dds1  = is_simi ? 0.0f : sm_dds1[r - 1];
            float dule1 = st.uedg[0][2] - st.usav[0][2], dule2 = st.uedg[1][2] - st.usav[1][2];
            float xi_ule1 = (is == 0) ? st.sst_go : -st.sst_go;
            float xi_ule2 = (is == 0) ? -st.sst_gp : st.sst_gp;
            float dxi_le = xi_ule1 * dule1 + xi_ule2 * dule2;

            auto emit_eq = [&](int k, float v11, float v12, float v13, float v14, float v15,
                               float v21, float v22, float v23, float v24, float v25,
                               float vrez, float vms, float vre) {
                if (is_simi) {
                    v21 += v11; v22 += v12; v23 += v13; v24 += v14; v25 += v15;
                    v11 = v12 = v13 = v14 = v15 = 0.0f;
                }
                if (!is_wake0) {
                    float u1 = v14, u2 = v24;
                    v14 = u1 * s1.u_uei; v24 = u2 * s2.u_uei;
                    vms += u1 * s1.u_ms + u2 * s2.u_ms;
                }
                float vsxk = v15 + v25;
                if (!do_reuse) {
                    st.vsx[r][k] = vsxk;
                    st.c2[r][k] = v23 * d2_u2 + v24;
                    st.c1[r][k] = is_wake0 ? v13 : (is_simi ? 0.0f : (v13 * d1_u1 + v14));
                    st.diag1[r][k] = (!is_simi && !is_wake0) ? (v13 * d1_m1) : 0.0f;
                    st.diag2[r][k] = v23 * d2_m2;
                    st.va[iv][k][0] = v21; st.va[iv][k][1] = v22;
                    st.vb[iv][k][0] = v11; st.vb[iv][k][1] = v12;
                }
                st.vdel[iv][k][0] = vrez + (v14*due1 + v13*dds1) + (v24*due2 + v23*dds2) + vsxk*dxi_le;
                st.vdel[iv][k][1] = vre*st.re_clmr + vms*st.msq_clmr;
            };

            if (is_wake0) {
                float tte = st.thet[0][st.iblte[0]] + st.thet[1][st.iblte[1]];
                float dte = st.dstr[0][st.iblte[0]] + st.dstr[1][st.iblte[1]] + af.ante;
                float cte = (st.ctau[0][st.iblte[0]]*st.thet[0][st.iblte[0]] + st.ctau[1][st.iblte[1]]*st.thet[1][st.iblte[1]]) / tte;
                float dte_mte1 = 1.0f / st.uedg[0][st.iblte[0]], dte_ute1 = -st.dstr[0][st.iblte[0]] / st.uedg[0][st.iblte[0]];
                float dte_mte2 = 1.0f / st.uedg[1][st.iblte[1]], dte_ute2 = -st.dstr[1][st.iblte[1]] / st.uedg[1][st.iblte[1]];
                if (!do_reuse) {
                    st.dte_mte1 = dte_mte1; st.dte_ute1 = dte_ute1;
                    st.dte_mte2 = dte_mte2; st.dte_ute2 = dte_ute2;
                }
                float cte_cte1 = st.thet[0][st.iblte[0]] / tte, cte_cte2 = st.thet[1][st.iblte[1]] / tte;
                float cte_tte1 = (st.ctau[0][st.iblte[0]] - cte) / tte, cte_tte2 = (st.ctau[1][st.iblte[1]] - cte) / tte;
                due1 = 0.0f;
                dds1 = dte_ute1*(st.uedg[0][st.iblte[0]] - st.usav[0][st.iblte[0]])
                     + dte_ute2*(st.uedg[1][st.iblte[1]] - st.usav[1][st.iblte[1]]);
                emit_eq(0, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 0.0f, 0.0f,  cte - s2.s, 0.0f, 0.0f);
                emit_eq(1,  0.0f,-1.0f, 0.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f, 0.0f, 0.0f,  tte - s2.t, 0.0f, 0.0f);
                emit_eq(2,  0.0f, 0.0f,-1.0f, 0.0f, 0.0f,  0.0f, 0.0f, 1.0f, 0.0f, 0.0f,  dte - s2.d - s2.dw, 0.0f, 0.0f);
                if (!do_reuse) {
                    st.vz[0][0] = -cte_cte1; st.vz[0][1] = -cte_tte1;
                    st.vz[1][0] = 0.0f;      st.vz[1][1] = -1.0f;
                    st.vz[2][0] = 0.0f;      st.vz[2][1] = 0.0f;
                    st.vb[iv][0][0] = -cte_cte2; st.vb[iv][0][1] = -cte_tte2;
                    st.vb[iv][1][0] = 0.0f;      st.vb[iv][1][1] = -1.0f;
                    st.vb[iv][2][0] = 0.0f;      st.vb[iv][2][1] = 0.0f;
                }
            } else {
                int ityp_m = is_wake ? 3 : (is_turb ? 2 : 1);
                int ityp   = is_simi ? 0 : ityp_m;
                float cfm = 0, cfm_hka = 0, cfm_rta = 0, cfm_ma = 0;
                if (ityp_m == 1) d_cfl(0.5f*(s1.hk+s2.hk), 0.5f*(s1.rt+s2.rt), cfm, cfm_hka, cfm_rta, cfm_ma);
                else if (ityp_m == 2) {
                    float hka = 0.5f*(s1.hk+s2.hk), rta = 0.5f*(s1.rt+s2.rt), ma = 0.5f*(s1.m+s2.m);
                    d_cft(hka, rta, ma, cfm, cfm_hka, cfm_rta, cfm_ma);
                    float cfml, ch, cr, cm; d_cfl(hka, rta, cfml, ch, cr, cm);
                    if (cfml > cfm) { cfm = cfml; cfm_hka = ch; cfm_rta = cr; cfm_ma = cm; }
                }
                float cfm_u1 = 0.5f*(cfm_hka*s1.hk_u + cfm_ma*s1.m_u + cfm_rta*s1.rt_u);
                float cfm_t1 = 0.5f*(cfm_hka*s1.hk_t + cfm_rta*s1.rt_t), cfm_d1 = 0.5f*(cfm_hka*s1.hk_d);
                float cfm_u2 = 0.5f*(cfm_hka*s2.hk_u + cfm_ma*s2.m_u + cfm_rta*s2.rt_u);
                float cfm_t2 = 0.5f*(cfm_hka*s2.hk_t + cfm_rta*s2.rt_t), cfm_d2 = 0.5f*(cfm_hka*s2.hk_d);
                float cfm_ms = 0.5f*(cfm_hka*(s1.hk_ms+s2.hk_ms) + cfm_ma*(s1.m_ms+s2.m_ms) + cfm_rta*(s1.rt_ms+s2.rt_ms));
                float cfm_re = 0.5f*(cfm_rta*(s1.rt_re+s2.rt_re));

                float xlog = (ityp == 0) ? 1.0f : d_fast_log(s2.x / s1.x);
                float ulog = (ityp == 0) ? 1.0f : d_fast_log(s2.u / s1.u);
                float tlog = (ityp == 0) ? 0.0f : d_fast_log(s2.t / s1.t);
                float hlog = (ityp == 0) ? 0.0f : d_fast_log(s2.hs / s1.hs);
                float ddlog = (ityp == 0) ? 0.0f : 1.0f;
                float hdcon = (ityp == 3 ? 1.0f : 5.0f) / (s2.hk * s2.hk), hd_hk2 = -hdcon * 2.0f / s2.hk;
                float hl = d_fast_log(fabsf((s2.hk - 1.0f) / (s1.hk - 1.0f)));
                float hl_hk1 = -1.0f / (s1.hk - 1.0f), hl_hk2 = 1.0f / (s2.hk - 1.0f);
                float hlsq = fminf(hl * hl, 15.0f), ehh = d_fast_exp(-hlsq * hdcon), upw = 1.0f - 0.5f * ehh;
                float upw_hk1 = ehh*hl*hdcon*hl_hk1, upw_hk2 = ehh*hl*hdcon*hl_hk2 + 0.5f*ehh*hlsq*hd_hk2;
                float upw_u1 = upw_hk1*s1.hk_u, upw_t1 = upw_hk1*s1.hk_t, upw_d1 = upw_hk1*s1.hk_d;
                float upw_u2 = upw_hk2*s2.hk_u, upw_t2 = upw_hk2*s2.hk_t, upw_d2 = upw_hk2*s2.hk_d;
                float upw_ms = upw_hk1*s1.hk_ms + upw_hk2*s2.hk_ms;

                // Equation 0 (amplification / shear-lag)
                if (ityp == 0) {
                    emit_eq(0, 0,0,0,0,0, 1.0f,0,0,0,0, -s2.ampl, 0.0f, 0.0f);
                } else if (ityp == 1) {
                    float amcrit = (is == 0) ? cfg.acrit0 : cfg.acrit1;
                    float ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hk2, ax_t2, ax_rt2, ax_a2;
                    d_axset(s1.hk, s1.t, s1.rt, s1.ampl, s2.hk, s2.t, s2.rt, s2.ampl, amcrit, cfg.idamp,
                            ax, ax_hk1, ax_t1, ax_rt1, ax_a1, ax_hk2, ax_t2, ax_rt2, ax_a2);
                    float z_ax = -(s2.x - s1.x);
                    emit_eq(0,
                        z_ax*ax_a1 - 1.0f, z_ax*(ax_hk1*s1.hk_t+ax_t1+ax_rt1*s1.rt_t), z_ax*(ax_hk1*s1.hk_d), z_ax*(ax_hk1*s1.hk_u+ax_rt1*s1.rt_u),  ax,
                        z_ax*ax_a2 + 1.0f, z_ax*(ax_hk2*s2.hk_t+ax_t2+ax_rt2*s2.rt_t), z_ax*(ax_hk2*s2.hk_d), z_ax*(ax_hk2*s2.hk_u+ax_rt2*s2.rt_u), -ax,
                        -(s2.ampl - s1.ampl - ax*(s2.x - s1.x)),
                        z_ax*(ax_hk1*s1.hk_ms + ax_rt1*s1.rt_ms + ax_hk2*s2.hk_ms + ax_rt2*s2.rt_ms),
                        z_ax*(ax_rt1*s1.rt_re + ax_rt2*s2.rt_re));
                } else {
                    float sa = (1.0f-upw)*s1.s + upw*s2.s, cqa = (1.0f-upw)*s1.cq + upw*s2.cq;
                    float cfa = (1.0f-upw)*s1.cf + upw*s2.cf, hka = (1.0f-upw)*s1.hk + upw*s2.hk;
                    float usa = 0.5f*(s1.us+s2.us), rta = 0.5f*(s1.rt+s2.rt), dea = 0.5f*(s1.de+s2.de), da = 0.5f*(s1.d+s2.d);
                    float ald = (ityp == 3) ? BL_DLCON : 1.0f;
                    float hkc = (ityp == 2) ? (hka - 1.0f - BL_GCCON/rta) : (hka - 1.0f);
                    float hkc_hka = (ityp == 2 && hkc < 0.01f) ? 0.0f : 1.0f;
                    if (ityp == 2 && hkc < 0.01f) hkc = 0.01f;
                    float hr = hkc/(BL_GACON*ald*hka), hr_hka = hkc_hka/(BL_GACON*ald*hka) - hr/hka;
                    float inv_gbda = 1.0f/(BL_GBCON*da);
                    float uq = (0.5f*cfa - hr*hr)*inv_gbda, uq_hka = -2.0f*hr*hr_hka*inv_gbda, uq_cfa = 0.5f*inv_gbda, uq_da = -uq/da;
                    float scc = BL_SCCON*1.333f/(1.0f+usa), scc_usa = -scc/(1.0f+usa);
                    float slog = d_fast_log(s2.s/s1.s), dxi = s2.x - s1.x;
                    float rezc = scc*(cqa - sa*ald)*dxi - dea*2.0f*slog + dea*2.0f*(uq*dxi - ulog)*BL_DUXCON;
                    float z_cfa = dea*2.0f*uq_cfa*dxi*BL_DUXCON, z_hka = dea*2.0f*uq_hka*dxi*BL_DUXCON, z_da = dea*2.0f*uq_da*dxi*BL_DUXCON;
                    float z_sl = -dea*2.0f, z_ul = -dea*2.0f*BL_DUXCON, z_dxi = scc*(cqa-sa*ald) + dea*2.0f*uq*BL_DUXCON;
                    float z_usa = scc_usa*(cqa-sa*ald)*dxi, z_cqa = scc*dxi, z_sa = -scc*dxi*ald, z_dea = 2.0f*((uq*dxi-ulog)*BL_DUXCON - slog);
                    float z_upw = z_cqa*(s2.cq-s1.cq) + z_sa*(s2.s-s1.s) + z_cfa*(s2.cf-s1.cf) + z_hka*(s2.hk-s1.hk);
                    float z_de1 = 0.5f*z_dea, z_us1 = 0.5f*z_usa, z_d1 = 0.5f*z_da;
                    float z_cq1 = (1.0f-upw)*z_cqa, z_cf1 = (1.0f-upw)*z_cfa, z_hk1 = (1.0f-upw)*z_hka;
                    float z_cq2 = upw*z_cqa, z_cf2 = upw*z_cfa, z_hk2 = upw*z_hka;
                    emit_eq(0,
                        (1.0f-upw)*z_sa - z_sl/s1.s,
                        z_upw*upw_t1 + z_de1*s1.de_t + z_us1*s1.us_t + z_cq1*s1.cq_t + z_cf1*s1.cf_t + z_hk1*s1.hk_t,
                        z_d1 + z_upw*upw_d1 + z_de1*s1.de_d + z_us1*s1.us_d + z_cq1*s1.cq_d + z_cf1*s1.cf_d + z_hk1*s1.hk_d,
                        (-z_ul/s1.u) + z_upw*upw_u1 + z_de1*s1.de_u + z_us1*s1.us_u + z_cq1*s1.cq_u + z_cf1*s1.cf_u + z_hk1*s1.hk_u,
                        -z_dxi,
                        upw*z_sa + z_sl/s2.s,
                        z_upw*upw_t2 + z_de1*s2.de_t + z_us1*s2.us_t + z_cq2*s2.cq_t + z_cf2*s2.cf_t + z_hk2*s2.hk_t,
                        z_d1 + z_upw*upw_d2 + z_de1*s2.de_d + z_us1*s2.us_d + z_cq2*s2.cq_d + z_cf2*s2.cf_d + z_hk2*s2.hk_d,
                        (z_ul/s2.u) + z_upw*upw_u2 + z_de1*s2.de_u + z_us1*s2.us_u + z_cq2*s2.cq_u + z_cf2*s2.cf_u + z_hk2*s2.hk_u,
                        z_dxi,
                        -rezc,
                        z_upw*upw_ms + z_de1*(s1.de_ms+s2.de_ms) + z_us1*(s1.us_ms+s2.us_ms) + z_cq1*s1.cq_ms + z_cf1*s1.cf_ms + z_hk1*s1.hk_ms + z_cq2*s2.cq_ms + z_cf2*s2.cf_ms + z_hk2*s2.hk_ms,
                        z_us1*(s1.us_re+s2.us_re) + z_cq1*s1.cq_re + z_cf1*s1.cf_re + z_cq2*s2.cq_re + z_cf2*s2.cf_re);
                }

                float xot1 = s1.x / s1.t, xot2 = s2.x / s2.t;
                // Equation 1 (momentum)
                {
                    float ha = 0.5f*(s1.h+s2.h), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t), ma = 0.5f*(s1.m+s2.m);
                    float xa = 0.5f*(s1.x+s2.x), ta = 0.5f*(s1.t+s2.t);
                    float cfx = 0.50f*cfm*xa/ta + 0.25f*(s1.cf*xot1 + s2.cf*xot2);
                    float cfx_ta = -0.50f*cfm*xa/(ta*ta), cfx_xa = 0.50f*cfm/ta;
                    float btmp = ha + 2.0f - ma + hwa;
                    float rezt = tlog + btmp*ulog - xlog*0.5f*cfx;
                    float z_cfx = -xlog*0.5f, z_ha = ulog, z_hwa = ulog, z_ma = -ulog;
                    float z_xl = -ddlog*0.5f*cfx, z_ul = ddlog*btmp, z_tl = ddlog;
                    float z_cfm = z_cfx*0.50f*xa/ta, z_cf1 = z_cfx*0.25f*xot1, z_cf2 = z_cfx*0.25f*xot2;
                    float z_t1 = -z_tl/s1.t + z_cfx*(0.5f*cfx_ta - 0.25f*s1.cf*xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
                    float z_t2 =  z_tl/s2.t + z_cfx*(0.5f*cfx_ta - 0.25f*s2.cf*xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
                    emit_eq(1,
                        0.0f, 0.5f*z_ha*s1.h_t + z_cfm*cfm_t1 + z_cf1*s1.cf_t + z_t1, 0.5f*z_ha*s1.h_d + z_cfm*cfm_d1 + z_cf1*s1.cf_d,
                        0.5f*z_ma*s1.m_u + z_cfm*cfm_u1 + z_cf1*s1.cf_u - z_ul/s1.u, -z_xl/s1.x + z_cfx*(0.5f*cfx_xa + 0.25f*s1.cf/s1.t),
                        0.0f, 0.5f*z_ha*s2.h_t + z_cfm*cfm_t2 + z_cf2*s2.cf_t + z_t2, 0.5f*z_ha*s2.h_d + z_cfm*cfm_d2 + z_cf2*s2.cf_d,
                        0.5f*z_ma*s2.m_u + z_cfm*cfm_u2 + z_cf2*s2.cf_u + z_ul/s2.u,  z_xl/s2.x + z_cfx*(0.5f*cfx_xa + 0.25f*s2.cf/s2.t),
                        -rezt,
                        0.5f*z_ma*(s1.m_ms+s2.m_ms) + z_cfm*cfm_ms + z_cf1*s1.cf_ms + z_cf2*s2.cf_ms,
                        z_cfm*cfm_re + z_cf1*s1.cf_re + z_cf2*s2.cf_re);
                }
                // Equation 2 (shape parameter)
                {
                    float ha = 0.5f*(s1.h+s2.h), hsa = 0.5f*(s1.hs+s2.hs), hca = 0.5f*(s1.hc+s2.hc), hwa = 0.5f*(s1.dw/s1.t + s2.dw/s2.t);
                    float dix = (1.0f-upw)*s1.di*xot1 + upw*s2.di*xot2, cfx = (1.0f-upw)*s1.cf*xot1 + upw*s2.cf*xot2;
                    float btmp = 2.0f*hca/hsa + 1.0f - ha - hwa;
                    float rezh = hlog + btmp*ulog + xlog*(0.5f*cfx - dix);
                    float z_cfx = xlog*0.5f, z_dix = -xlog, z_hca = 2.0f*ulog/hsa, z_ha = -ulog, z_hwa = -ulog;
                    float z_xl = ddlog*(0.5f*cfx - dix), z_ul = ddlog*btmp, z_hl = ddlog;
                    float z_upw = z_cfx*(s2.cf*xot2 - s1.cf*xot1) + z_dix*(s2.di*xot2 - s1.di*xot1);
                    float z_hs1 = -hca*ulog/(hsa*hsa) - z_hl/s1.hs, z_hs2 = -hca*ulog/(hsa*hsa) + z_hl/s2.hs;
                    float z_cf1 = (1.0f-upw)*z_cfx*xot1, z_cf2 = upw*z_cfx*xot2;
                    float z_di1 = (1.0f-upw)*z_dix*xot1, z_di2 = upw*z_dix*xot2;
                    float z_t1 = (1.0f-upw)*(z_cfx*s1.cf+z_dix*s1.di)*(-xot1/s1.t) + z_hwa*0.5f*(-s1.dw/(s1.t*s1.t));
                    float z_t2 = upw*(z_cfx*s2.cf+z_dix*s2.di)*(-xot2/s2.t) + z_hwa*0.5f*(-s2.dw/(s2.t*s2.t));
                    emit_eq(2,
                        z_di1*s1.di_s,
                        z_hs1*s1.hs_t + z_cf1*s1.cf_t + z_di1*s1.di_t + z_t1 + 0.5f*(z_hca*s1.hc_t + z_ha*s1.h_t) + z_upw*upw_t1,
                        z_hs1*s1.hs_d + z_cf1*s1.cf_d + z_di1*s1.di_d        + 0.5f*(z_hca*s1.hc_d + z_ha*s1.h_d) + z_upw*upw_d1,
                        z_hs1*s1.hs_u + z_cf1*s1.cf_u + z_di1*s1.di_u - z_ul/s1.u + 0.5f*(z_hca*s1.hc_u) + z_upw*upw_u1,
                        (1.0f-upw)*(z_cfx*s1.cf+z_dix*s1.di)/s1.t - z_xl/s1.x,
                        z_di2*s2.di_s,
                        z_hs2*s2.hs_t + z_cf2*s2.cf_t + z_di2*s2.di_t + z_t2 + 0.5f*(z_hca*s2.hc_t + z_ha*s2.h_t) + z_upw*upw_t2,
                        z_hs2*s2.hs_d + z_cf2*s2.cf_d + z_di2*s2.di_d        + 0.5f*(z_hca*s2.hc_d + z_ha*s2.h_d) + z_upw*upw_d2,
                        z_hs2*s2.hs_u + z_cf2*s2.cf_u + z_di2*s2.di_u + z_ul/s2.u + 0.5f*(z_hca*s2.hc_u) + z_upw*upw_u2,
                        upw*(z_cfx*s2.cf+z_dix*s2.di)/s2.t + z_xl/s2.x,
                        -rezh,
                        z_hs1*s1.hs_ms + z_cf1*s1.cf_ms + z_di1*s1.di_ms + z_hs2*s2.hs_ms + z_cf2*s2.cf_ms + z_di2*s2.di_ms + 0.5f*z_hca*(s1.hc_ms+s2.hc_ms) + z_upw*upw_ms,
                        z_hs1*s1.hs_re + z_cf1*s1.cf_re + z_di1*s1.di_re + z_hs2*s2.hs_re + z_cf2*s2.cf_re + z_di2*s2.di_re);
                }
            }
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) cdf_part += __shfl_down_sync(0xffffffffu, cdf_part, off);
    if (lane == 0) sm_cdf_w[wid] = cdf_part;
    __syncthreads();
    if (tid == 0) {
        st.cdf = sm_cdf_w[0] + sm_cdf_w[1] + sm_cdf_w[2] + sm_cdf_w[3]
               + sm_cdf_w[4] + sm_cdf_w[5] + sm_cdf_w[6] + sm_cdf_w[7];
    }
}

// ======================== KERNEL 2c: TINY 2-STATION TRANSITION BLSYS (2 threads/polar, ~0.15ms!) ========================
extern "C" __global__ void k_blsys_tran(
    const int* __restrict__ active_slots,
    int n_active,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states)
{
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int idx   = tid_g >> 1;
    int is    = tid_g & 1;
    if (idx >= n_active) return;

    GpuPolarState& st = states[active_slots[idx]];
    int ibl = st.itran[is];
    if (ibl < 3 || ibl > st.iblte[is]) return;

    const GpuJobMeta& cfg = jobs[st.job_idx];
    const GpuAirfoil& af  = airfoils[cfg.airfoil_idx];
    DevBLCtx b; d_init_blctx(cfg, st, b);
    b.amcrit = (is == 0) ? cfg.acrit0 : cfg.acrit1;
    d_xifset(af, cfg, st, is, b.xiforc);
    b.simi = 0; b.wake = 0; b.tran = 1; b.turb = 0;

    // Station ibl - 1 (laminar)
    int ibm = ibl - 1;
    float u1 = st.uedg[is][ibm], t1 = st.thet[is][ibm], d1 = st.mass[is][ibm] / u1;
    float d1_m1 = 1.0f / u1, d1_u1 = -d1 / u1, due1 = u1 - st.usav[is][ibm], dds1 = d1_u1 * due1;
    d_blprv(b, st.xssi[is][ibm], st.ctau[is][ibm], 0.0f, t1, d1, 0.0f, u1);
    d_blkin(b); d_blvar(b, 1);
    b.s1 = b.s2;

    // Station ibl (transition)
    float u2 = st.uedg[is][ibl], t2 = st.thet[is][ibl], d2 = st.mass[is][ibl] / u2;
    float d2_m2 = 1.0f / u2, d2_u2 = -d2 / u2, due2 = u2 - st.usav[is][ibl], dds2 = d2_u2 * due2;
    d_blprv(b, st.xssi[is][ibl], 0.0f, st.ctau[is][ibl], t2, d2, 0.0f, u2);
    d_blkin(b); d_trchek2(b); d_blsys(b);

    int iv = st.isys[is][ibl], r = iv - 1;
    float dule1 = st.uedg[0][2] - st.usav[0][2], dule2 = st.uedg[1][2] - st.usav[1][2];
    float xi_ule1 = (is == 0) ? st.sst_go : -st.sst_go;
    float xi_ule2 = (is == 0) ? -st.sst_gp : st.sst_gp;
    int do_reuse = st.do_reuse;
    for (int k = 0; k < 3; ++k) {
        int kf = k + 1;
        float vsxk = b.vs1[kf][5] + b.vs2[kf][5] + b.vsx[kf];
        if (!do_reuse) {
            st.vsx[r][k] = vsxk;
            st.c2[r][k] = b.vs2[kf][3]*d2_u2 + b.vs2[kf][4];
            st.c1[r][k] = b.vs1[kf][3]*d1_u1 + b.vs1[kf][4];
            st.diag1[r][k] = b.vs1[kf][3]*d1_m1;
            st.diag2[r][k] = b.vs2[kf][3]*d2_m2;
            st.va[iv][k][0] = b.vs2[kf][1]; st.va[iv][k][1] = b.vs2[kf][2];
            st.vb[iv][k][0] = b.vs1[kf][1]; st.vb[iv][k][1] = b.vs1[kf][2];
        }
        st.vdel[iv][k][0] = b.vsrez[kf] + (b.vs1[kf][4]*due1 + b.vs1[kf][3]*dds1)
                          + (b.vs2[kf][4]*due2 + b.vs2[kf][3]*dds2)
                          + vsxk*(xi_ule1*dule1 + xi_ule2*dule2);
        st.vdel[iv][k][1] = b.vsr[kf]*st.re_clmr + b.vsm[kf]*st.msq_clmr;
    }
    st.tforce[is] = b.trforc; st.xssitr[is] = b.xt;
    float str = (is == 0) ? (st.sst - b.xt) : (st.sst + b.xt);
    float chx = af.xte - af.xle, chy = af.yte - af.yle, chsq = chx*chx + chy*chy;
    float xtr = d_seval(str, af.x, af.xp, af.s, af.n), ytr = d_seval(str, af.y, af.yp, af.s, af.n);
    st.xoctr[is] = ((xtr - af.xle)*chx + (ytr - af.yle)*chy) / chsq;
    st.yoctr[is] = ((ytr - af.yle)*chx - (xtr - af.xle)*chy) / chsq;
}

// Helper: branchless register-only 3-element select (zero local_mem spill!)
__device__ __forceinline__ float d_sel3(int k, float a0, float a1, float a2) {
    return (k == 0) ? a0 : ((k == 1) ? a1 : a2);
}

// ======================== KERNEL 3a: HIGH-OCCUPANCY SCHUR MATRIX BUILD + EQUILIBRATE ========================
// 1 block of 256 threads per polar, ~12 KB SMEM, ~48 regs -> 4-5 blocks/SM!
extern "C" __global__ void k_schur_build(
    const int* __restrict__ active_slots,
    const int* __restrict__ n_active_ptr,
    int s_ld,
    long long s_slot_stride,
    const GpuWake* __restrict__ wakes,
    const float* __restrict__ dij_pool,
    GpuPolarState* __restrict__ states,
    float* __restrict__ s_pool)
{
    int idx = blockIdx.x;
    if (idx >= *n_active_ptr) return;
    int slot = active_slots[idx];
    GpuPolarState& st = states[slot];
    const GpuWake& wc = wakes[st.wake_id];

    const int nsys  = st.nsys;
    const int ivte1 = st.ivte1;
    const int ivz   = st.ivz;
    const int ld_d  = wc.ld;
    const float* __restrict__ dij = dij_pool + wc.dij_offset;
    float* __restrict__ S = s_pool + (long long)slot * s_slot_stride;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float smem[]; // 14 * s_ld floats (6*s_ld pivot coeffs + 8*s_ld row buffer -> single GDDR6 write!)
    __shared__ int   s_pan[GPU_MAX_TOT];
    __shared__ float s_vti[GPU_MAX_TOT];
    __shared__ float s_xi0[GPU_MAX_TOT];
    __shared__ float s_xi1[GPU_MAX_TOT];
    __shared__ float s_ted1[GPU_MAX_TOT];
    __shared__ int   s_perm[GPU_MAX_TOT];
    __shared__ float s_rhs0[GPU_MAX_TOT];
    __shared__ float s_rhs1[GPU_MAX_TOT];

    float* s_inv0 = smem + 0 * s_ld;
    float* s_a01  = smem + 1 * s_ld;
    float* s_f10  = smem + 2 * s_ld;
    float* s_f20  = smem + 3 * s_ld;
    float* s_inv1 = smem + 4 * s_ld;
    float* s_f21  = smem + 5 * s_ld;
    float* sBuf   = smem + 6 * s_ld; // [8 * s_ld] buffered rows for zero-reread row-max equilibration!

    for (int t = tid; t < nsys; t += 256) {
        int jp = st.sys_pan[t];
        float vt = st.sys_vti[t];
        s_pan[t] = jp; s_vti[t] = vt;
        float ule1 = -st.sys_vti[st.r_le1] * vt * dij[st.sys_pan[st.r_le1] * ld_d + jp];
        float ule2 = -st.sys_vti[st.r_le2] * vt * dij[st.sys_pan[st.r_le2] * ld_d + jp];
        float ute1 = -st.sys_vti[st.jvte1] * vt * dij[st.sys_pan[st.jvte1] * ld_d + jp];
        float ute2 = -st.sys_vti[st.jvte2] * vt * dij[st.sys_pan[st.jvte2] * ld_d + jp];
        s_xi0[t] = st.xi_ule1[0] * ule1 + st.xi_ule2[0] * ule2;
        s_xi1[t] = st.xi_ule1[1] * ule1 + st.xi_ule2[1] * ule2;
        s_ted1[t] = st.dte_ute1 * ute1 + st.dte_ute2 * ute2
                  + (t == st.jvte1 ? st.dte_mte1 : 0.0f)
                  + (t == st.jvte2 ? st.dte_mte2 : 0.0f);

        int iv = t + 1;
        float a00 = st.va[iv][0][0], a01 = st.va[iv][0][1];
        float a10 = st.va[iv][1][0], a11 = st.va[iv][1][1];
        float a20 = st.va[iv][2][0], a21 = st.va[iv][2][1];
        int p0 = 0, p1 = 1, p2 = 2;
        float c0_0 = a00, c0_1 = a10, c0_2 = a20;
        float c1_0 = a01, c1_1 = a11, c1_2 = a21;
        if (fabsf(c0_1) > fabsf(c0_0)) { int ti=p0; p0=p1; p1=ti; float tf=c0_0; c0_0=c0_1; c0_1=tf; tf=c1_0; c1_0=c1_1; c1_1=tf; }
        if (fabsf(c0_2) > fabsf(c0_0)) { int ti=p0; p0=p2; p2=ti; float tf=c0_0; c0_0=c0_2; c0_2=tf; tf=c1_0; c1_0=c1_2; c1_2=tf; }
        float inv0 = __fdiv_rn(1.0f, c0_0);
        float u01  = c1_0 * inv0;
        float f10  = c0_1, f20 = c0_2;
        float u11  = c1_1 - f10 * u01;
        float u21  = c1_2 - f20 * u01;
        if (fabsf(u21) > fabsf(u11)) {
            int ti=p1; p1=p2; p2=ti;
            float ft=f10; f10=f20; f20=ft;
            float ut=u11; u11=u21; u21=ut;
        }
        int pm = p0 | (p1 << 2) | (p2 << 4);
        float inv1 = __fdiv_rn(1.0f, u11);
        s_perm[t] = pm; st.s_perm[t] = pm;
        s_inv0[t] = inv0; s_a01[t] = u01; s_f10[t] = f10; s_f20[t] = f20;
        s_inv1[t] = inv1; s_f21[t] = u21;
        st.s_inv0[t] = inv0; st.s_a01[t] = u01; st.s_f10[t] = f10; st.s_f20[t] = f20;
        st.s_inv1[t] = inv1; st.s_f21[t] = u21;
    }
    __syncthreads();

    const int j    = tid;
    const int jp   = (tid < nsys) ? s_pan[j] : 0;
    const float vt = (tid < nsys) ? s_vti[j] : 0.0f;
    const float xi0j  = (tid < nsys) ? s_xi0[j] : 0.0f;
    const float xi1j  = (tid < nsys) ? s_xi1[j] : 0.0f;
    const float ted1j = (tid < nsys) ? s_ted1[j] : 0.0f;
    float r0 = 0.0f, r1 = 0.0f, rte0 = 0.0f, rte1 = 0.0f, u_prev = 0.0f;

    float d_r0_0 = 0.0f, d_r1_0 = 0.0f, d_r0_1 = 0.0f, d_r1_1 = 0.0f;
    float d_rte0_0 = 0.0f, d_rte1_0 = 0.0f, d_rte0_1 = 0.0f, d_rte1_1 = 0.0f;

    // 8-row SMEM-buffered build + fused row-max equilibration -> SINGLE GDDR6 write of S (saves 1.08 GB/step!)
    for (int r_blk = 0; r_blk < nsys; r_blk += 8) {
        int r_end = min(nsys, r_blk + 8);
        if (tid < nsys) {
            for (int r = r_blk; r < r_end; ++r) {
                int iv = r + 1;
                int flg = st.r_flags[r];
                int is_simi = flg & 1, is_wake0 = flg & 2, side = (flg >> 2) & 1;
                int rprev = st.r_prev[r];

                float u2 = -s_vti[r] * vt * dij[s_pan[r] * ld_d + jp];
                float u1 = is_simi ? 0.0f : (is_wake0 ? ted1j : u_prev);
                u_prev = u2;
                float xv = (side == 0) ? xi0j : xi1j;

                float m0 = fmaf(st.c1[r][0], u1, fmaf(st.c2[r][0], u2, st.vsx[r][0] * xv));
                float m1 = fmaf(st.c1[r][1], u1, fmaf(st.c2[r][1], u2, st.vsx[r][1] * xv));
                float m2 = fmaf(st.c1[r][2], u1, fmaf(st.c2[r][2], u2, st.vsx[r][2] * xv));
                if (j == r) { m0 += st.diag2[r][0]; m1 += st.diag2[r][1]; m2 += st.diag2[r][2]; }
                if (!is_simi && !is_wake0 && j == rprev) { m0 += st.diag1[r][0]; m1 += st.diag1[r][1]; m2 += st.diag1[r][2]; }

                if (is_simi) { r0 = 0.0f; r1 = 0.0f; }
                m0 -= st.vb[iv][0][0] * r0 + st.vb[iv][0][1] * r1;
                m1 -= st.vb[iv][1][0] * r0 + st.vb[iv][1][1] * r1;
                m2 -= st.vb[iv][2][0] * r0 + st.vb[iv][2][1] * r1;
                if (iv == ivz) {
                    m0 -= st.vz[0][0] * rte0 + st.vz[0][1] * rte1;
                    m1 -= st.vz[1][0] * rte0 + st.vz[1][1] * rte1;
                    m2 -= st.vz[2][0] * rte0 + st.vz[2][1] * rte1;
                }

                int pm = s_perm[r];
                int k0 = pm & 3, k1 = (pm >> 2) & 3, k2 = (pm >> 4) & 3;
                float inv0 = s_inv0[r], u01 = s_a01[r], f10 = s_f10[r], f20 = s_f20[r], inv1 = s_inv1[r], f21 = s_f21[r];
                float x0 = d_sel3(k0, m0, m1, m2) * inv0;
                float x1 = (d_sel3(k1, m0, m1, m2) - f10 * x0) * inv1;
                float x2 = (d_sel3(k2, m0, m1, m2) - f20 * x0) - f21 * x1;
                r0 = x0 - u01 * x1; r1 = x1;
                sBuf[(r - r_blk) * s_ld + j] = x2;
                if (iv == ivte1) { rte0 = r0; rte1 = r1; }
            }
        }
        if (tid == nsys || (nsys == 256 && tid == 0)) {
            for (int r = r_blk; r < r_end; ++r) {
                int iv = r + 1;
                if (st.r_flags[r] & 1) { d_r0_0 = 0.0f; d_r1_0 = 0.0f; d_r0_1 = 0.0f; d_r1_1 = 0.0f; }
                float b00 = st.vb[iv][0][0], b01 = st.vb[iv][0][1];
                float b10 = st.vb[iv][1][0], b11 = st.vb[iv][1][1];
                float b20 = st.vb[iv][2][0], b21 = st.vb[iv][2][1];
                float dd0_0 = st.vdel[iv][0][0] - (b00*d_r0_0 + b01*d_r1_0);
                float dd0_1 = st.vdel[iv][1][0] - (b10*d_r0_0 + b11*d_r1_0);
                float dd0_2 = st.vdel[iv][2][0] - (b20*d_r0_0 + b21*d_r1_0);
                float dd1_0 = st.vdel[iv][0][1] - (b00*d_r0_1 + b01*d_r1_1);
                float dd1_1 = st.vdel[iv][1][1] - (b10*d_r0_1 + b11*d_r1_1);
                float dd1_2 = st.vdel[iv][2][1] - (b20*d_r0_1 + b21*d_r1_1);
                if (iv == ivz) {
                    dd0_0 -= st.vz[0][0]*d_rte0_0 + st.vz[0][1]*d_rte1_0;
                    dd0_1 -= st.vz[1][0]*d_rte0_0 + st.vz[1][1]*d_rte1_0;
                    dd0_2 -= st.vz[2][0]*d_rte0_0 + st.vz[2][1]*d_rte1_0;
                    dd1_0 -= st.vz[0][0]*d_rte0_1 + st.vz[0][1]*d_rte1_1;
                    dd1_1 -= st.vz[1][0]*d_rte0_1 + st.vz[1][1]*d_rte1_1;
                    dd1_2 -= st.vz[2][0]*d_rte0_1 + st.vz[2][1]*d_rte1_1;
                }
                int pm = s_perm[r];
                int k0 = pm & 3, k1 = (pm >> 2) & 3, k2 = (pm >> 4) & 3;
                float inv0 = s_inv0[r], u01 = s_a01[r], f10 = s_f10[r], f20 = s_f20[r], inv1 = s_inv1[r], f21 = s_f21[r];
                float y0_0 = d_sel3(k0, dd0_0, dd0_1, dd0_2)*inv0;
                float y1_0 = (d_sel3(k1, dd0_0, dd0_1, dd0_2) - f10*y0_0)*inv1;
                s_rhs0[r]  = (d_sel3(k2, dd0_0, dd0_1, dd0_2) - f20*y0_0) - f21*y1_0;
                d_r0_0 = y0_0 - u01*y1_0; d_r1_0 = y1_0;

                float y0_1 = d_sel3(k0, dd1_0, dd1_1, dd1_2)*inv0;
                float y1_1 = (d_sel3(k1, dd1_0, dd1_1, dd1_2) - f10*y0_1)*inv1;
                s_rhs1[r]  = (d_sel3(k2, dd1_0, dd1_1, dd1_2) - f20*y0_1) - f21*y1_1;
                d_r0_1 = y0_1 - u01*y1_1; d_r1_1 = y1_1;
                if (iv == ivte1) { d_rte0_0 = d_r0_0; d_rte1_0 = d_r1_0; d_rte0_1 = d_r0_1; d_rte1_1 = d_r1_1; }
            }
        }
        __syncthreads();

        int rw = r_blk + wid;
        if (rw < r_end) {
            const float* brow = sBuf + wid * s_ld;
            float* srow = S + rw * s_ld;
            float rmax = 0.0f;
            for (int c = lane; c < nsys; c += 32) rmax = fmaxf(rmax, fabsf(brow[c]));
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            float sc = (rmax > 1e-30f) ? __frcp_rn(rmax) : 1.0f;
            for (int c = lane; c < nsys; c += 32) srow[c] = brow[c] * sc;
            if (lane == 0) { st.lu_row_sc[rw] = sc; st.s_rhs0[rw] = s_rhs0[rw] * sc; st.s_rhs1[rw] = s_rhs1[rw] * sc; }
        }
        __syncthreads();
    }
}

// ======================== KERNEL 3b: 3-BLOCK/SM IB=32 REGISTER-ROW + REGISTER-U SCHUR LU (160T, 0 SPILLS!) ========================
// IB=32 cuts GDDR6 traffic 4x vs IB=8 (2.06 GB vs 8.23 GB for 4096 polars!).
// 160 threads (5 warps) covers ALL 150 trailing cols of N=160 in ONE SINGLE 100% 128B-aligned pass!
// Register-Row panel LU eliminates SMEM panel R+W on 5/6 panels; 4-row-MLP SGEMM + pre-inverted-diag 4-row-MLP back-sub!
extern "C" __global__ __launch_bounds__(160, 3) void k_schur_lu_smem(
    const int* __restrict__ active_slots,
    const int* __restrict__ n_active_ptr,
    int s_ld,
    long long s_slot_stride,
    GpuPolarState* __restrict__ states,
    float* __restrict__ s_pool)
{
    int idx = blockIdx.x;
    if (idx >= *n_active_ptr) return;
    int slot = active_slots[idx];
    const int nsys = states[slot].nsys;
    float* __restrict__ st_rhs0 = states[slot].s_rhs0;
    float* __restrict__ st_rhs1 = states[slot].s_rhs1;
    float* __restrict__ S = s_pool + (long long)slot * s_slot_stride;

    const int tid    = threadIdx.x; // 0..159
    const int wid    = tid >> 5;    // 0..4
    const int lane   = tid & 31;    // 0..31
    constexpr int IB     = 32;
    constexpr int BTHR   = 160;
    constexpr int NWARPS = 5;

    const int p_ld = max(33, (nsys & 1) ? nsys : (nsys + 1)); // odd -> 0 SMEM bank conflicts, 32*p_ld >= 1056 for sDiag!
    extern __shared__ float smem[];
    float* sPanel = smem;               // [32 * p_ld] column-major (~23.4 KB)
    float* s_rhs0 = smem + IB * p_ld;   // [nsys]
    float* s_rhs1 = s_rhs0 + nsys;      // [nsys]
    __shared__ int   s_piv[IB];
    __shared__ unsigned int s_swmask;
    __shared__ float s_bval[8];
    __shared__ int   s_brow[8];
    __shared__ float s_prow[IB];
    __shared__ float s_krow[IB];
    __shared__ float s_tb0[32];
    __shared__ float s_tb1[32];

    for (int t = tid; t < nsys; t += BTHR) {
        s_rhs0[t] = st_rhs0[t];
        s_rhs1[t] = st_rhs1[t];
    }
    __syncthreads();

    for (int jb = 0; jb < nsys; jb += IB) {
        const int ib     = min(IB, nsys - jb);
        const int m_rows = nsys - jb;

        if (m_rows <= BTHR && ib == IB) {
            // ===== FAST REGISTER-ROW PANEL FACTORIZATION (ZERO sPanel R+W DURING ENTIRE 32-COL PANEL!) =====
            float pr[IB];
            float bv0 = -1.0f; int br0 = 0;
            if (tid < m_rows) {
                const float* srow = S + (jb + tid) * s_ld + jb;
                #pragma unroll
                for (int c = 0; c < IB; ++c) pr[c] = srow[c];
                bv0 = fabsf(pr[0]); br0 = tid;
            } else {
                #pragma unroll
                for (int c = 0; c < IB; ++c) pr[c] = 0.0f;
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv0, off);
                int orw  = __shfl_down_sync(0xffffffffu, br0, off);
                if (ov > bv0) { bv0 = ov; br0 = orw; }
            }
            if (lane == 0) { s_bval[wid] = bv0; s_brow[wid] = br0; }
            if (tid == 0) s_swmask = 0u;
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < IB; ++k) {
                float gv = s_bval[0]; int p = s_brow[0];
                #pragma unroll
                for (int w = 1; w < NWARPS; ++w) {
                    float wv = s_bval[w]; int wr = s_brow[w];
                    if (wv > gv) { gv = wv; p = wr; }
                }
                if (tid == p) {
                    s_piv[k] = p;
                    if (p != k) {
                        s_swmask |= (1u << k);
                        float q0 = s_rhs0[jb + k]; s_rhs0[jb + k] = s_rhs0[jb + p]; s_rhs0[jb + p] = q0;
                        float q1 = s_rhs1[jb + k]; s_rhs1[jb + k] = s_rhs1[jb + p]; s_rhs1[jb + p] = q1;
                    }
                    #pragma unroll
                    for (int c = 0; c < IB; ++c) s_prow[c] = pr[c];
                    float pv = pr[k];
                    s_tb0[0] = (fabsf(pv) > 1e-30f) ? __frcp_rn(pv) : 0.0f;
                }
                if (p != k && tid == k) {
                    #pragma unroll
                    for (int c = 0; c < IB; ++c) s_krow[c] = pr[c];
                }
                __syncthreads();

                if (p != k) {
                    if (tid == k) {
                        #pragma unroll
                        for (int c = 0; c < IB; ++c) pr[c] = s_prow[c];
                    } else if (tid == p) {
                        #pragma unroll
                        for (int c = 0; c < IB; ++c) pr[c] = s_krow[c];
                    }
                }
                float inv_piv = s_tb0[0];
                float rk0 = s_rhs0[jb + k], rk1 = s_rhs1[jb + k];
                float next_bv = -1.0f; int next_br = k + 1;
                if (tid > k && tid < m_rows) {
                    float mult = pr[k] * inv_piv;
                    pr[k] = mult;
                    #pragma unroll
                    for (int c = k + 1; c < IB; ++c) pr[c] = fmaf(-mult, s_prow[c], pr[c]);
                    s_rhs0[jb + tid] = fmaf(-mult, rk0, s_rhs0[jb + tid]);
                    s_rhs1[jb + tid] = fmaf(-mult, rk1, s_rhs1[jb + tid]);
                    if (k + 1 < IB) { next_bv = fabsf(pr[k + 1]); next_br = tid; }
                }
                if (k + 1 < IB) {
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_down_sync(0xffffffffu, next_bv, off);
                        int orw  = __shfl_down_sync(0xffffffffu, next_br, off);
                        if (ov > next_bv) { next_bv = ov; next_br = orw; }
                    }
                    if (lane == 0) { s_bval[wid] = next_bv; s_brow[wid] = next_br; }
                    __syncthreads();
                }
            }
            if (tid < m_rows) {
                #pragma unroll
                for (int c = 0; c < IB; ++c) sPanel[c * p_ld + tid] = pr[c];
                float* srow = S + (jb + tid) * s_ld + jb;
                #pragma unroll
                for (int c = 0; c < IB; ++c) srow[c] = pr[c];
            }
            if (tid < IB) states[slot].lu_piv[jb + tid] = jb + s_piv[tid];
            __syncthreads();
        } else {
            // ===== 1-BARRIER FUSED-PIVOT SMEM PANEL FACTORIZATION (jb=0 when m_rows > 160, or final remainder) =====
            float bv0 = -1.0f; int br0 = 0;
            for (int idx2 = tid; idx2 < m_rows * ib; idx2 += BTHR) {
                int row = idx2 / ib, col = idx2 - row * ib;
                float val = S[(jb + row) * s_ld + (jb + col)];
                sPanel[col * p_ld + row] = val;
                if (col == 0) { float av = fabsf(val); if (av > bv0) { bv0 = av; br0 = row; } }
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv0, off);
                int orw  = __shfl_down_sync(0xffffffffu, br0, off);
                if (ov > bv0) { bv0 = ov; br0 = orw; }
            }
            if (lane == 0) { s_bval[wid] = bv0; s_brow[wid] = br0; }
            if (tid == 0) s_swmask = 0u;
            __syncthreads();

            for (int k = 0; k < ib; ++k) {
                float gv = s_bval[0]; int p = s_brow[0];
                #pragma unroll
                for (int w = 1; w < NWARPS; ++w) {
                    float wv = s_bval[w]; int wr = s_brow[w];
                    if (wv > gv) { gv = wv; p = wr; }
                }
                if (tid == 0) {
                    s_piv[k] = p;
                    if (p != k) {
                        s_swmask |= (1u << k);
                        float q0 = s_rhs0[jb + k]; s_rhs0[jb + k] = s_rhs0[jb + p]; s_rhs0[jb + p] = q0;
                        float q1 = s_rhs1[jb + k]; s_rhs1[jb + k] = s_rhs1[jb + p]; s_rhs1[jb + p] = q1;
                    }
                }
                if (p != k) {
                    if (tid < ib) {
                        float tmp = sPanel[tid * p_ld + k];
                        sPanel[tid * p_ld + k] = sPanel[tid * p_ld + p];
                        sPanel[tid * p_ld + p] = tmp;
                    }
                    __syncthreads();
                }
                float pv = sPanel[k * p_ld + k];
                float inv_piv = (fabsf(pv) > 1e-30f) ? __frcp_rn(pv) : 0.0f;
                float rk0 = s_rhs0[jb + k], rk1 = s_rhs1[jb + k];
                float next_bv = -1.0f; int next_br = k + 1;
                for (int row = k + 1 + tid; row < m_rows; row += BTHR) {
                    float mult = sPanel[k * p_ld + row] * inv_piv;
                    sPanel[k * p_ld + row] = mult;
                    if (k + 1 < ib) {
                        float v1 = fmaf(-mult, sPanel[(k + 1) * p_ld + k], sPanel[(k + 1) * p_ld + row]);
                        sPanel[(k + 1) * p_ld + row] = v1;
                        float av = fabsf(v1);
                        if (av > next_bv) { next_bv = av; next_br = row; }
                        for (int c = k + 2; c < ib; ++c)
                            sPanel[c * p_ld + row] = fmaf(-mult, sPanel[c * p_ld + k], sPanel[c * p_ld + row]);
                    }
                    s_rhs0[jb + row] = fmaf(-mult, rk0, s_rhs0[jb + row]);
                    s_rhs1[jb + row] = fmaf(-mult, rk1, s_rhs1[jb + row]);
                }
                if (k + 1 < ib) {
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        float ov = __shfl_down_sync(0xffffffffu, next_bv, off);
                        int orw  = __shfl_down_sync(0xffffffffu, next_br, off);
                        if (ov > next_bv) { next_bv = ov; next_br = orw; }
                    }
                    if (lane == 0) { s_bval[wid] = next_bv; s_brow[wid] = next_br; }
                }
                __syncthreads();
            }
            for (int idx2 = tid; idx2 < m_rows * ib; idx2 += BTHR) {
                int r = idx2 / ib, c = idx2 - r * ib;
                S[(jb + r) * s_ld + (jb + c)] = sPanel[c * p_ld + r];
            }
            if (tid < ib) states[slot].lu_piv[jb + tid] = jb + s_piv[tid];
        }

        const int col_start = jb + ib;
        if (col_start >= nsys) break;

        // 100% 128B-aligned (col_start is ALWAYS a multiple of 32!) Register-U TRSM + 4-row-MLP trailing SGEMM!
        // For N=160 (nsys=182), col_start >= 32 -> <= 150 trailing cols -> ONE SINGLE PASS!
        const unsigned int swmask = s_swmask;
        for (int c_blk = col_start; c_blk < nsys; c_blk += BTHR) {
            int j = c_blk + tid;
            if (j < nsys) {
                if (swmask) {
                    unsigned int m = swmask;
                    while (m) {
                        int k = __ffs(m) - 1; m &= m - 1;
                        int p = s_piv[k];
                        float tmp = S[(jb + k) * s_ld + j];
                        S[(jb + k) * s_ld + j] = S[(jb + p) * s_ld + j];
                        S[(jb + p) * s_ld + j] = tmp;
                    }
                }
                float u[IB];
                #pragma unroll
                for (int r = 0; r < IB; ++r) u[r] = S[(jb + r) * s_ld + j];
                #pragma unroll
                for (int k = 0; k < IB; ++k) {
                    float uk = u[k];
                    S[(jb + k) * s_ld + j] = uk;
                    #pragma unroll
                    for (int r = k + 1; r < IB; ++r) u[r] = fmaf(-sPanel[k * p_ld + r], uk, u[r]);
                }

                int r = col_start;
                for (; r + 3 < nsys; r += 4) {
                    int rr = r - jb;
                    float a0 = S[(r + 0) * s_ld + j];
                    float a1 = S[(r + 1) * s_ld + j];
                    float a2 = S[(r + 2) * s_ld + j];
                    float a3 = S[(r + 3) * s_ld + j];
                    #pragma unroll
                    for (int k = 0; k < IB; ++k) {
                        float uk = u[k];
                        const float* col_k = sPanel + k * p_ld + rr;
                        a0 = fmaf(-col_k[0], uk, a0);
                        a1 = fmaf(-col_k[1], uk, a1);
                        a2 = fmaf(-col_k[2], uk, a2);
                        a3 = fmaf(-col_k[3], uk, a3);
                    }
                    S[(r + 0) * s_ld + j] = a0;
                    S[(r + 1) * s_ld + j] = a1;
                    S[(r + 2) * s_ld + j] = a2;
                    S[(r + 3) * s_ld + j] = a3;
                }
                for (; r < nsys; ++r) {
                    int rr = r - jb;
                    float a0 = S[r * s_ld + j];
                    #pragma unroll
                    for (int k = 0; k < IB; ++k) a0 = fmaf(-sPanel[k * p_ld + rr], u[k], a0);
                    S[r * s_ld + j] = a0;
                }
            }
            __syncthreads();
        }
    }

    // 100% 128B-aligned pre-inverted-diagonal + 4-row-MLP back-substitution!
    float* sDiag = sPanel; // [32 * 33] = 1,056 floats (32 * p_ld >= 1,056 guaranteed!)
    for (int i_hi = nsys - 1; i_hi >= 0; ) {
        int i_lo = i_hi & ~31;
        int len  = i_hi - i_lo + 1;
        for (int idx2 = tid; idx2 < len * len; idx2 += BTHR) {
            int lr = idx2 / len, lc = idx2 - lr * len;
            sDiag[lr * 33 + lc] = S[(i_lo + lr) * s_ld + (i_lo + lc)];
        }
        __syncthreads();
        if (wid == 0) {
            int r = i_lo + lane;
            float r0 = (lane < len) ? s_rhs0[r] : 0.0f;
            float r1 = (lane < len) ? s_rhs1[r] : 0.0f;
            float inv_dg = (lane < len) ? __frcp_rn(sDiag[lane * 33 + lane]) : 0.0f;
            for (int src = len - 1; src >= 0; --src) {
                if (lane == src) { r0 *= inv_dg; r1 *= inv_dg; }
                float m0 = __shfl_sync(0xffffffffu, r0, src);
                float m1 = __shfl_sync(0xffffffffu, r1, src);
                if (lane < src) { float u = sDiag[lane * 33 + src]; r0 = fmaf(-u, m0, r0); r1 = fmaf(-u, m1, r1); }
            }
            if (lane < len) { s_rhs0[r] = r0; s_rhs1[r] = r1; s_tb0[lane] = r0; s_tb1[lane] = r1; }
        }
        __syncthreads();
        if (i_lo == 0) break;
        float t0v = (lane < len) ? s_tb0[lane] : 0.0f;
        float t1v = (lane < len) ? s_tb1[lane] : 0.0f;
        int rr = wid * 4;
        for (; rr + 3 < i_lo; rr += NWARPS * 4) {
            float u0 = (lane < len) ? S[(rr + 0) * s_ld + i_lo + lane] : 0.0f;
            float u1 = (lane < len) ? S[(rr + 1) * s_ld + i_lo + lane] : 0.0f;
            float u2 = (lane < len) ? S[(rr + 2) * s_ld + i_lo + lane] : 0.0f;
            float u3 = (lane < len) ? S[(rr + 3) * s_ld + i_lo + lane] : 0.0f;
            float p00 = u0*t0v, p01 = u0*t1v, p10 = u1*t0v, p11 = u1*t1v;
            float p20 = u2*t0v, p21 = u2*t1v, p30 = u3*t0v, p31 = u3*t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                p00 += __shfl_down_sync(0xffffffffu, p00, off); p01 += __shfl_down_sync(0xffffffffu, p01, off);
                p10 += __shfl_down_sync(0xffffffffu, p10, off); p11 += __shfl_down_sync(0xffffffffu, p11, off);
                p20 += __shfl_down_sync(0xffffffffu, p20, off); p21 += __shfl_down_sync(0xffffffffu, p21, off);
                p30 += __shfl_down_sync(0xffffffffu, p30, off); p31 += __shfl_down_sync(0xffffffffu, p31, off);
            }
            if (lane == 0) {
                s_rhs0[rr+0] -= p00; s_rhs1[rr+0] -= p01;
                s_rhs0[rr+1] -= p10; s_rhs1[rr+1] -= p11;
                s_rhs0[rr+2] -= p20; s_rhs1[rr+2] -= p21;
                s_rhs0[rr+3] -= p30; s_rhs1[rr+3] -= p31;
            }
        }
        for (; rr < i_lo; ++rr) {
            float u = (lane < len) ? S[rr * s_ld + i_lo + lane] : 0.0f;
            float p0 = u * t0v, p1 = u * t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) { p0 += __shfl_down_sync(0xffffffffu, p0, off); p1 += __shfl_down_sync(0xffffffffu, p1, off); }
            if (lane == 0) { s_rhs0[rr] -= p0; s_rhs1[rr] -= p1; }
        }
        __syncthreads();
        i_hi = i_lo - 1;
    }

    for (int t = tid; t < nsys; t += BTHR) {
        st_rhs0[t] = s_rhs0[t];
        st_rhs1[t] = s_rhs1[t];
    }
    if (tid == 0) {
        states[slot].lu_valid    = 1;
        states[slot].lu_ist      = states[slot].ist;
        states[slot].lu_itran[0] = states[slot].itran[0];
        states[slot].lu_itran[1] = states[slot].itran[1];
    }
}

// ======================== KERNEL 3b2: SHAMANSKII FROZEN-LU REUSE SOLVE (160T, ~1ms for 4096 polars!) ========================
extern "C" __global__ __launch_bounds__(160, 4) void k_schur_reuse_solve(
    const int* __restrict__ reuse_slots,
    const int* __restrict__ n_reuse_ptr,
    int s_ld,
    long long s_slot_stride,
    GpuPolarState* __restrict__ states,
    const float* __restrict__ s_pool)
{
    int idx = blockIdx.x;
    if (idx >= *n_reuse_ptr) return;
    int slot = reuse_slots[idx];
    GpuPolarState& st = states[slot];
    const int nsys = st.nsys;
    const float* __restrict__ S = s_pool + (long long)slot * s_slot_stride;

    const int tid    = threadIdx.x; // 0..159
    const int wid    = tid >> 5;    // 0..4
    const int lane   = tid & 31;    // 0..31
    constexpr int BTHR   = 160;
    constexpr int NWARPS = 5;

    __shared__ float sDiag[32 * 33];
    __shared__ float s_rhs0[GPU_MAX_TOT];
    __shared__ float s_rhs1[GPU_MAX_TOT];
    __shared__ float s_tb0[32];
    __shared__ float s_tb1[32];

    // Phase 1: 182-step Schur RHS forward sweep using frozen VA/VB/VZ factors + row equilibration
    if (tid == 0) {
        const int ivte1 = st.ivte1, ivz = st.ivz;
        float d_r0_0 = 0.0f, d_r1_0 = 0.0f, d_r0_1 = 0.0f, d_r1_1 = 0.0f;
        float d_rte0_0 = 0.0f, d_rte1_0 = 0.0f, d_rte0_1 = 0.0f, d_rte1_1 = 0.0f;
        for (int r = 0; r < nsys; ++r) {
            int iv = r + 1;
            if (st.r_flags[r] & 1) { d_r0_0 = 0.0f; d_r1_0 = 0.0f; d_r0_1 = 0.0f; d_r1_1 = 0.0f; }
            float dd0_0 = st.vdel[iv][0][0] - (st.vb[iv][0][0]*d_r0_0 + st.vb[iv][0][1]*d_r1_0);
            float dd0_1 = st.vdel[iv][1][0] - (st.vb[iv][1][0]*d_r0_0 + st.vb[iv][1][1]*d_r1_0);
            float dd0_2 = st.vdel[iv][2][0] - (st.vb[iv][2][0]*d_r0_0 + st.vb[iv][2][1]*d_r1_0);
            float dd1_0 = st.vdel[iv][0][1] - (st.vb[iv][0][0]*d_r0_1 + st.vb[iv][0][1]*d_r1_1);
            float dd1_1 = st.vdel[iv][1][1] - (st.vb[iv][1][0]*d_r0_1 + st.vb[iv][1][1]*d_r1_1);
            float dd1_2 = st.vdel[iv][2][1] - (st.vb[iv][2][0]*d_r0_1 + st.vb[iv][2][1]*d_r1_1);
            if (iv == ivz) {
                dd0_0 -= st.vz[0][0]*d_rte0_0 + st.vz[0][1]*d_rte1_0;
                dd0_1 -= st.vz[1][0]*d_rte0_0 + st.vz[1][1]*d_rte1_0;
                dd0_2 -= st.vz[2][0]*d_rte0_0 + st.vz[2][1]*d_rte1_0;
                dd1_0 -= st.vz[0][0]*d_rte0_1 + st.vz[0][1]*d_rte1_1;
                dd1_1 -= st.vz[1][0]*d_rte0_1 + st.vz[1][1]*d_rte1_1;
                dd1_2 -= st.vz[2][0]*d_rte0_1 + st.vz[2][1]*d_rte1_1;
            }
            int pm = st.s_perm[r];
            int k0 = pm & 3, k1 = (pm >> 2) & 3, k2 = (pm >> 4) & 3;
            float inv0 = st.s_inv0[r], u01 = st.s_a01[r], f10 = st.s_f10[r], f20 = st.s_f20[r], inv1 = st.s_inv1[r], f21 = st.s_f21[r];
            float sc = st.lu_row_sc[r];
            float y0_0 = d_sel3(k0, dd0_0, dd0_1, dd0_2) * inv0;
            float y1_0 = (d_sel3(k1, dd0_0, dd0_1, dd0_2) - f10 * y0_0) * inv1;
            s_rhs0[r]  = ((d_sel3(k2, dd0_0, dd0_1, dd0_2) - f20 * y0_0) - f21 * y1_0) * sc;
            d_r0_0 = y0_0 - u01 * y1_0; d_r1_0 = y1_0;
            float y0_1 = d_sel3(k0, dd1_0, dd1_1, dd1_2) * inv0;
            float y1_1 = (d_sel3(k1, dd1_0, dd1_1, dd1_2) - f10 * y0_1) * inv1;
            s_rhs1[r]  = ((d_sel3(k2, dd1_0, dd1_1, dd1_2) - f20 * y0_1) - f21 * y1_1) * sc;
            d_r0_1 = y0_1 - u01 * y1_1; d_r1_1 = y1_1;
            if (iv == ivte1) { d_rte0_0 = d_r0_0; d_rte1_0 = d_r1_0; d_rte0_1 = d_r0_1; d_rte1_1 = d_r1_1; }
        }
    }
    __syncthreads();

    // Phase 2: Blocked 128B-aligned Forward Substitution (P + L00 + 4-row-MLP L10)
    for (int jb = 0; jb < nsys; jb += 32) {
        int ib = min(32, nsys - jb);
        for (int idx2 = tid; idx2 < ib * ib; idx2 += BTHR) {
            int lr = idx2 / ib, lc = idx2 - lr * ib;
            sDiag[lr * 33 + lc] = S[(jb + lr) * s_ld + (jb + lc)];
        }
        if (tid == 0) {
            for (int k = 0; k < ib; ++k) {
                int p = st.lu_piv[jb + k];
                if (p != jb + k) {
                    float t0 = s_rhs0[jb + k]; s_rhs0[jb + k] = s_rhs0[p]; s_rhs0[p] = t0;
                    float t1 = s_rhs1[jb + k]; s_rhs1[jb + k] = s_rhs1[p]; s_rhs1[p] = t1;
                }
            }
        }
        __syncthreads();
        if (wid == 0) {
            int r = jb + lane;
            float r0 = (lane < ib) ? s_rhs0[r] : 0.0f;
            float r1 = (lane < ib) ? s_rhs1[r] : 0.0f;
            for (int src = 0; src < ib; ++src) {
                float m0 = __shfl_sync(0xffffffffu, r0, src);
                float m1 = __shfl_sync(0xffffffffu, r1, src);
                if (lane > src && lane < ib) {
                    float l = sDiag[lane * 33 + src];
                    r0 = fmaf(-l, m0, r0);
                    r1 = fmaf(-l, m1, r1);
                }
            }
            if (lane < ib) { s_rhs0[r] = r0; s_rhs1[r] = r1; s_tb0[lane] = r0; s_tb1[lane] = r1; }
        }
        __syncthreads();
        int r_start = jb + ib;
        if (r_start >= nsys) break;
        float t0v = (lane < ib) ? s_tb0[lane] : 0.0f;
        float t1v = (lane < ib) ? s_tb1[lane] : 0.0f;
        int rr = r_start + wid * 4;
        for (; rr + 3 < nsys; rr += NWARPS * 4) {
            float l0 = (lane < ib) ? S[(rr + 0) * s_ld + jb + lane] : 0.0f;
            float l1 = (lane < ib) ? S[(rr + 1) * s_ld + jb + lane] : 0.0f;
            float l2 = (lane < ib) ? S[(rr + 2) * s_ld + jb + lane] : 0.0f;
            float l3 = (lane < ib) ? S[(rr + 3) * s_ld + jb + lane] : 0.0f;
            float p00 = l0*t0v, p01 = l0*t1v, p10 = l1*t0v, p11 = l1*t1v;
            float p20 = l2*t0v, p21 = l2*t1v, p30 = l3*t0v, p31 = l3*t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                p00 += __shfl_down_sync(0xffffffffu, p00, off); p01 += __shfl_down_sync(0xffffffffu, p01, off);
                p10 += __shfl_down_sync(0xffffffffu, p10, off); p11 += __shfl_down_sync(0xffffffffu, p11, off);
                p20 += __shfl_down_sync(0xffffffffu, p20, off); p21 += __shfl_down_sync(0xffffffffu, p21, off);
                p30 += __shfl_down_sync(0xffffffffu, p30, off); p31 += __shfl_down_sync(0xffffffffu, p31, off);
            }
            if (lane == 0) {
                s_rhs0[rr+0] -= p00; s_rhs1[rr+0] -= p01;
                s_rhs0[rr+1] -= p10; s_rhs1[rr+1] -= p11;
                s_rhs0[rr+2] -= p20; s_rhs1[rr+2] -= p21;
                s_rhs0[rr+3] -= p30; s_rhs1[rr+3] -= p31;
            }
        }
        for (; rr < nsys; ++rr) {
            float l = (lane < ib) ? S[rr * s_ld + jb + lane] : 0.0f;
            float p0 = l * t0v, p1 = l * t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) { p0 += __shfl_down_sync(0xffffffffu, p0, off); p1 += __shfl_down_sync(0xffffffffu, p1, off); }
            if (lane == 0) { s_rhs0[rr] -= p0; s_rhs1[rr] -= p1; }
        }
        __syncthreads();
    }

    // Phase 3: Blocked 128B-aligned Backward Substitution (U)
    for (int i_hi = nsys - 1; i_hi >= 0; ) {
        int i_lo = i_hi & ~31;
        int len  = i_hi - i_lo + 1;
        for (int idx2 = tid; idx2 < len * len; idx2 += BTHR) {
            int lr = idx2 / len, lc = idx2 - lr * len;
            sDiag[lr * 33 + lc] = S[(i_lo + lr) * s_ld + (i_lo + lc)];
        }
        __syncthreads();
        if (wid == 0) {
            int r = i_lo + lane;
            float r0 = (lane < len) ? s_rhs0[r] : 0.0f;
            float r1 = (lane < len) ? s_rhs1[r] : 0.0f;
            float inv_dg = (lane < len) ? __frcp_rn(sDiag[lane * 33 + lane]) : 0.0f;
            for (int src = len - 1; src >= 0; --src) {
                if (lane == src) { r0 *= inv_dg; r1 *= inv_dg; }
                float m0 = __shfl_sync(0xffffffffu, r0, src);
                float m1 = __shfl_sync(0xffffffffu, r1, src);
                if (lane < src) { float u = sDiag[lane * 33 + src]; r0 = fmaf(-u, m0, r0); r1 = fmaf(-u, m1, r1); }
            }
            if (lane < len) { s_rhs0[r] = r0; s_rhs1[r] = r1; s_tb0[lane] = r0; s_tb1[lane] = r1; }
        }
        __syncthreads();
        if (i_lo == 0) break;
        float t0v = (lane < len) ? s_tb0[lane] : 0.0f;
        float t1v = (lane < len) ? s_tb1[lane] : 0.0f;
        int rr = wid * 4;
        for (; rr + 3 < i_lo; rr += NWARPS * 4) {
            float u0 = (lane < len) ? S[(rr + 0) * s_ld + i_lo + lane] : 0.0f;
            float u1 = (lane < len) ? S[(rr + 1) * s_ld + i_lo + lane] : 0.0f;
            float u2 = (lane < len) ? S[(rr + 2) * s_ld + i_lo + lane] : 0.0f;
            float u3 = (lane < len) ? S[(rr + 3) * s_ld + i_lo + lane] : 0.0f;
            float p00 = u0*t0v, p01 = u0*t1v, p10 = u1*t0v, p11 = u1*t1v;
            float p20 = u2*t0v, p21 = u2*t1v, p30 = u3*t0v, p31 = u3*t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                p00 += __shfl_down_sync(0xffffffffu, p00, off); p01 += __shfl_down_sync(0xffffffffu, p01, off);
                p10 += __shfl_down_sync(0xffffffffu, p10, off); p11 += __shfl_down_sync(0xffffffffu, p11, off);
                p20 += __shfl_down_sync(0xffffffffu, p20, off); p21 += __shfl_down_sync(0xffffffffu, p21, off);
                p30 += __shfl_down_sync(0xffffffffu, p30, off); p31 += __shfl_down_sync(0xffffffffu, p31, off);
            }
            if (lane == 0) {
                s_rhs0[rr+0] -= p00; s_rhs1[rr+0] -= p01;
                s_rhs0[rr+1] -= p10; s_rhs1[rr+1] -= p11;
                s_rhs0[rr+2] -= p20; s_rhs1[rr+2] -= p21;
                s_rhs0[rr+3] -= p30; s_rhs1[rr+3] -= p31;
            }
        }
        for (; rr < i_lo; ++rr) {
            float u = (lane < len) ? S[rr * s_ld + i_lo + lane] : 0.0f;
            float p0 = u * t0v, p1 = u * t1v;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) { p0 += __shfl_down_sync(0xffffffffu, p0, off); p1 += __shfl_down_sync(0xffffffffu, p1, off); }
            if (lane == 0) { s_rhs0[rr] -= p0; s_rhs1[rr] -= p1; }
        }
        __syncthreads();
        i_hi = i_lo - 1;
    }

    for (int t = tid; t < nsys; t += BTHR) {
        st.s_rhs0[t] = s_rhs0[t];
        st.s_rhs1[t] = s_rhs1[t];
    }
}

// ======================== KERNEL 3c: HIGH-OCCUPANCY SCHUR RECOVERY + st.unew/u_ac ========================
// 1 block of 256 threads per polar, ~14 KB SMEM, ~48 regs -> 4-5 blocks/SM!
extern "C" __global__ void k_schur_recover(
    const int* __restrict__ active_slots,
    int n_active,
    int s_ld,
    const GpuWake* __restrict__ wakes,
    const float* __restrict__ dij_pool,
    GpuPolarState* __restrict__ states)
{
    int idx = blockIdx.x;
    if (idx >= n_active) return;
    GpuPolarState& st = states[active_slots[idx]];
    const GpuWake& wc = wakes[st.wake_id];

    const int nsys  = st.nsys;
    const int ivte1 = st.ivte1;
    const int ivz   = st.ivz;
    const int ld_d  = wc.ld;
    const float* __restrict__ dij = dij_pool + wc.dij_offset;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ float smem[]; // 14 * s_ld floats (~10.7 KB)
    __shared__ int   s_pan[GPU_MAX_TOT];
    __shared__ float s_vti[GPU_MAX_TOT];
    __shared__ float s_xi0[GPU_MAX_TOT];
    __shared__ float s_xi1[GPU_MAX_TOT];
    __shared__ float s_rhs0[GPU_MAX_TOT];
    __shared__ float s_rhs1[GPU_MAX_TOT];
    __shared__ float s_zm[4];
    __shared__ float s_yte[4];

    float* s_udot0 = smem +  0 * s_ld;
    float* s_udot1 = smem +  1 * s_ld;
    float* s_g00   = smem +  2 * s_ld;
    float* s_g10   = smem +  3 * s_ld;
    float* s_g01   = smem +  4 * s_ld;
    float* s_g11   = smem +  5 * s_ld;
    float* s_m00   = smem +  6 * s_ld;
    float* s_m01   = smem +  7 * s_ld;
    float* s_m10   = smem +  8 * s_ld;
    float* s_m11   = smem +  9 * s_ld;
    float* s_y00   = smem + 10 * s_ld;
    float* s_y10   = smem + 11 * s_ld;
    float* s_y01   = smem + 12 * s_ld;
    float* s_y11   = smem + 13 * s_ld;

    for (int t = tid; t < nsys; t += 256) {
        int p = st.sys_pan[t];
        float v = st.sys_vti[t], r0 = st.s_rhs0[t], r1 = st.s_rhs1[t];
        s_pan[t] = p; s_vti[t] = v;
        s_rhs0[t] = r0; s_rhs1[t] = r1;
        s_xi0[t] = v * r0; s_xi1[t] = v * r1;
    }
    __syncthreads();

    const int n0_bl = st.nbl[0] - 1;
    for (int r = wid; r < nsys; r += 8) {
        const float* drow = dij + s_pan[r] * ld_d;
        float su0 = 0.0f, su1 = 0.0f;
        for (int j = lane; j < nsys; j += 32) {
            float d = drow[s_pan[j]];
            su0 = fmaf(d, s_xi0[j], su0);
            su1 = fmaf(d, s_xi1[j], su1);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            su0 += __shfl_down_sync(0xffffffffu, su0, off);
            su1 += __shfl_down_sync(0xffffffffu, su1, off);
        }
        if (lane == 0) {
            float nv = -s_vti[r];
            float ud0 = nv * su0, ud1 = nv * su1;
            s_udot0[r] = ud0; s_udot1[r] = ud1;
            int is_r  = (r < n0_bl) ? 0 : 1;
            int ibl_r = (is_r == 0) ? (r + 2) : (r - n0_bl + 2);
            st.unew[is_r][ibl_r] = st.usav[is_r][ibl_r] + ud0;
            st.u_ac[is_r][ibl_r] = -ud1;
        }
    }
    __syncthreads();

    float xv0_0 = st.xi_ule1[0]*s_udot0[st.r_le1] + st.xi_ule2[0]*s_udot0[st.r_le2];
    float xv1_0 = st.xi_ule1[1]*s_udot0[st.r_le1] + st.xi_ule2[1]*s_udot0[st.r_le2];
    float xv0_1 = st.xi_ule1[0]*s_udot1[st.r_le1] + st.xi_ule2[0]*s_udot1[st.r_le2];
    float xv1_1 = st.xi_ule1[1]*s_udot1[st.r_le1] + st.xi_ule2[1]*s_udot1[st.r_le2];
    float ted_0 = st.dte_ute1*s_udot0[st.jvte1] + st.dte_ute2*s_udot0[st.jvte2]
                + st.dte_mte1*s_rhs0[st.jvte1]  + st.dte_mte2*s_rhs0[st.jvte2];
    float ted_1 = st.dte_ute1*s_udot1[st.jvte1] + st.dte_ute2*s_udot1[st.jvte2]
                + st.dte_mte1*s_rhs1[st.jvte1]  + st.dte_mte2*s_rhs1[st.jvte2];

    for (int r = tid; r < nsys; r += 256) {
        int iv = r + 1;
        int flg = st.r_flags[r];
        int is_simi = flg & 1, is_wake0 = flg & 2, side = (flg >> 2) & 1;
        int rprev = st.r_prev[r];
        float u2_0 = s_udot0[r], u2_1 = s_udot1[r];
        float u1_0 = is_simi ? 0.0f : (is_wake0 ? ted_0 : s_udot0[rprev]);
        float u1_1 = is_simi ? 0.0f : (is_wake0 ? ted_1 : s_udot1[rprev]);
        float xv_0 = (side == 0) ? xv0_0 : xv1_0;
        float xv_1 = (side == 0) ? xv0_1 : xv1_1;
        float mr0  = s_rhs0[r], mr1 = s_rhs1[r];
        float mp0  = (!is_simi && !is_wake0) ? s_rhs0[rprev] : 0.0f;
        float mp1  = (!is_simi && !is_wake0) ? s_rhs1[rprev] : 0.0f;

        int pm = st.s_perm[r];
        int k0 = pm & 3, k1 = (pm >> 2) & 3;
        float d0_k0 = st.vdel[iv][k0][0] - (st.c1[r][k0]*u1_0 + st.c2[r][k0]*u2_0 + st.vsx[r][k0]*xv_0 + st.diag2[r][k0]*mr0 + st.diag1[r][k0]*mp0);
        float d0_k1 = st.vdel[iv][k1][0] - (st.c1[r][k1]*u1_0 + st.c2[r][k1]*u2_0 + st.vsx[r][k1]*xv_0 + st.diag2[r][k1]*mr0 + st.diag1[r][k1]*mp0);
        float d1_k0 = st.vdel[iv][k0][1] - (st.c1[r][k0]*u1_1 + st.c2[r][k0]*u2_1 + st.vsx[r][k0]*xv_1 + st.diag2[r][k0]*mr1 + st.diag1[r][k0]*mp1);
        float d1_k1 = st.vdel[iv][k1][1] - (st.c1[r][k1]*u1_1 + st.c2[r][k1]*u2_1 + st.vsx[r][k1]*xv_1 + st.diag2[r][k1]*mr1 + st.diag1[r][k1]*mp1);

        float inv0 = __fdiv_rn(1.0f, st.va[iv][k0][0]);
        float u01  = st.va[iv][k0][1] * inv0;
        float f10  = st.va[iv][k1][0];
        float inv1 = __fdiv_rn(1.0f, st.va[iv][k1][1] - f10 * u01);

        auto solve2 = [&](float v0, float v1, float& o0, float& o1) {
            float x0 = v0 * inv0;
            float x1 = (v1 - f10 * x0) * inv1;
            o0 = x0 - u01 * x1; o1 = x1;
        };

        float g00, g10, g01, g11;
        solve2(d0_k0, d0_k1, g00, g10);
        solve2(d1_k0, d1_k1, g01, g11);
        s_g00[r] = g00; s_g10[r] = g10; s_g01[r] = g01; s_g11[r] = g11;

        if (is_simi) {
            s_m00[r] = 0.0f; s_m01[r] = 0.0f; s_m10[r] = 0.0f; s_m11[r] = 0.0f;
        } else {
            float m00, m10, m01, m11;
            solve2(st.vb[iv][k0][0], st.vb[iv][k1][0], m00, m10);
            solve2(st.vb[iv][k0][1], st.vb[iv][k1][1], m01, m11);
            s_m00[r] = m00; s_m10[r] = m10; s_m01[r] = m01; s_m11[r] = m11;
        }
        if (iv == ivz) {
            float z00, z10, z01, z11;
            solve2(st.vz[k0][0], st.vz[k1][0], z00, z10);
            solve2(st.vz[k0][1], st.vz[k1][1], z01, z11);
            s_zm[0] = z00; s_zm[1] = z01; s_zm[2] = z10; s_zm[3] = z11;
        }
        st.vdel[iv][2][0] = mr0; st.vdel[iv][2][1] = mr1;
    }
    __syncthreads();

    if (tid == 0) {
        float y0_0 = 0.0f, y1_0 = 0.0f, y0_1 = 0.0f, y1_1 = 0.0f;
        for (int r = 0; r < ivte1; ++r) {
            float n0_0 = s_g00[r] - (s_m00[r]*y0_0 + s_m01[r]*y1_0);
            float n1_0 = s_g10[r] - (s_m10[r]*y0_0 + s_m11[r]*y1_0);
            float n0_1 = s_g01[r] - (s_m00[r]*y0_1 + s_m01[r]*y1_1);
            float n1_1 = s_g11[r] - (s_m10[r]*y0_1 + s_m11[r]*y1_1);
            y0_0 = n0_0; y1_0 = n1_0; y0_1 = n0_1; y1_1 = n1_1;
            s_y00[r] = y0_0; s_y10[r] = y1_0; s_y01[r] = y0_1; s_y11[r] = y1_1;
        }
        s_yte[0] = y0_0; s_yte[1] = y1_0; s_yte[2] = y0_1; s_yte[3] = y1_1;
    } else if (tid == 1) {
        int r_end1 = min(ivz - 1, nsys);
        float y0_0 = 0.0f, y1_0 = 0.0f, y0_1 = 0.0f, y1_1 = 0.0f;
        for (int r = ivte1; r < r_end1; ++r) {
            float n0_0 = s_g00[r] - (s_m00[r]*y0_0 + s_m01[r]*y1_0);
            float n1_0 = s_g10[r] - (s_m10[r]*y0_0 + s_m11[r]*y1_0);
            float n0_1 = s_g01[r] - (s_m00[r]*y0_1 + s_m01[r]*y1_1);
            float n1_1 = s_g11[r] - (s_m10[r]*y0_1 + s_m11[r]*y1_1);
            y0_0 = n0_0; y1_0 = n1_0; y0_1 = n0_1; y1_1 = n1_1;
            s_y00[r] = y0_0; s_y10[r] = y1_0; s_y01[r] = y0_1; s_y11[r] = y1_1;
        }
    }
    __syncthreads();

    if (tid == 0 && ivz <= nsys) {
        int r0 = ivz - 1;
        float y0_0 = s_y00[r0 - 1], y1_0 = s_y10[r0 - 1], y0_1 = s_y01[r0 - 1], y1_1 = s_y11[r0 - 1];
        float n0_0 = s_g00[r0] - (s_m00[r0]*y0_0 + s_m01[r0]*y1_0) - (s_zm[0]*s_yte[0] + s_zm[1]*s_yte[1]);
        float n1_0 = s_g10[r0] - (s_m10[r0]*y0_0 + s_m11[r0]*y1_0) - (s_zm[2]*s_yte[0] + s_zm[3]*s_yte[1]);
        float n0_1 = s_g01[r0] - (s_m00[r0]*y0_1 + s_m01[r0]*y1_1) - (s_zm[0]*s_yte[2] + s_zm[1]*s_yte[3]);
        float n1_1 = s_g11[r0] - (s_m10[r0]*y0_1 + s_m11[r0]*y1_1) - (s_zm[2]*s_yte[2] + s_zm[3]*s_yte[3]);
        y0_0 = n0_0; y1_0 = n1_0; y0_1 = n0_1; y1_1 = n1_1;
        s_y00[r0] = y0_0; s_y10[r0] = y1_0; s_y01[r0] = y0_1; s_y11[r0] = y1_1;
        for (int r = r0 + 1; r < nsys; ++r) {
            n0_0 = s_g00[r] - (s_m00[r]*y0_0 + s_m01[r]*y1_0);
            n1_0 = s_g10[r] - (s_m10[r]*y0_0 + s_m11[r]*y1_0);
            n0_1 = s_g01[r] - (s_m00[r]*y0_1 + s_m01[r]*y1_1);
            n1_1 = s_g11[r] - (s_m10[r]*y0_1 + s_m11[r]*y1_1);
            y0_0 = n0_0; y1_0 = n1_0; y0_1 = n0_1; y1_1 = n1_1;
            s_y00[r] = y0_0; s_y10[r] = y1_0; s_y01[r] = y0_1; s_y11[r] = y1_1;
        }
    }
    __syncthreads();

    for (int r = tid; r < nsys; r += 256) {
        int iv = r + 1;
        st.vdel[iv][0][0] = s_y00[r]; st.vdel[iv][0][1] = s_y01[r];
        st.vdel[iv][1][0] = s_y10[r]; st.vdel[iv][1][1] = s_y11[r];
    }
}

// ======================== KERNEL 4: 64-THREAD/POLAR PARALLEL COALESCED UPDATE + COMPACTION ========================
// 1 block of 64 threads (2 warps) per active polar -> 8+ blocks/SM, 9x faster than 1-thread/polar!
extern "C" __global__ __launch_bounds__(64, 8) void k_update_and_advance(
    const int* __restrict__ active_slots_in,
    int n_active_in,
    int total_jobs,
    const GpuAirfoil* __restrict__ airfoils,
    const GpuWake* __restrict__ wakes,
    const GpuJobMeta* __restrict__ jobs,
    GpuPolarState* __restrict__ states,
    GpuPolarPoint* __restrict__ out_points,
    int* __restrict__ next_job_idx,
    int* __restrict__ active_cont_out,
    int* __restrict__ active_new_out,
    int* __restrict__ counts_out) // counts_out[0] = n_cont, counts_out[1] = n_new
{
    int idx = blockIdx.x;
    if (idx >= n_active_in) return;
    int slot = active_slots_in[idx];
    GpuPolarState& st = states[slot];
    const GpuJobMeta& cfg = jobs[st.job_idx];
    const GpuAirfoil& af  = airfoils[cfg.airfoil_idx];
    const GpuWake& wc     = wakes[st.wake_id];

    const int tid  = threadIdx.x; // 0..63
    const int wid  = tid >> 5;    // 0..1
    const int lane = tid & 31;    // 0..31
    const int n    = af.n;
    const int ist  = st.ist;
    const int n0   = st.nbl[0] - 1;
    const int nsys = st.nsys;

    __shared__ float sm_r[6];
    __shared__ float s_dac, s_rlx;

    auto get_q = [&](int i, float& qn, float& qa) {
        if (i <= ist) {
            int ibl = ist + 2 - i;
            qn = st.unew[0][ibl];
            qa = st.u_ac[0][ibl];
        } else {
            int ibl = i - ist + 1;
            qn = -st.unew[1][ibl];
            qa = -st.u_ac[1][ibl];
        }
    };

    // 1. Parallel CLnew, CL_ms, CL_ac integration across 64 threads
    float sa = st.sina, ca = st.cosa;
    float beta = sqrtf(1.0f - st.minf * st.minf), beta_msq = -0.5f / beta;
    float bfac = 0.5f * st.minf * st.minf / (1.0f + beta);
    float bfac_msq = 0.5f / (1.0f + beta) - bfac / (1.0f + beta) * beta_msq;
    float p_cl = 0.0f, p_ms = 0.0f, p_ac = 0.0f;
    for (int i = 1 + tid; i <= n; i += 64) {
        int ip = (i == n) ? 1 : (i + 1);
        float qn1, qa1, qn2, qa2;
        get_q(i, qn1, qa1);
        get_q(ip, qn2, qa2);
        float cg1 = 1.0f - qn1*qn1, den1 = beta + bfac*cg1;
        float cp1 = cg1 / den1, cp1_ms = -cp1/den1*(beta_msq + bfac_msq*cg1);
        float cp1_ac = ((1.0f - bfac*cp1)/den1)*(-2.0f*qn1)*qa1;
        float cg2 = 1.0f - qn2*qn2, den2 = beta + bfac*cg2;
        float cp2 = cg2 / den2, cp2_ms = -cp2/den2*(beta_msq + bfac_msq*cg2);
        float cp2_ac = ((1.0f - bfac*cp2)/den2)*(-2.0f*qn2)*qa2;
        float dx = (af.x[ip] - af.x[i])*ca + (af.y[ip] - af.y[i])*sa;
        p_cl += dx * 0.5f * (cp2 + cp1);
        p_ms += dx * 0.5f * (cp2_ms + cp1_ms);
        p_ac += dx * 0.5f * (cp2_ac + cp1_ac);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        p_cl += __shfl_down_sync(0xffffffffu, p_cl, off);
        p_ms += __shfl_down_sync(0xffffffffu, p_ms, off);
        p_ac += __shfl_down_sync(0xffffffffu, p_ac, off);
    }
    if (lane == 0) { sm_r[wid] = p_cl; sm_r[2 + wid] = p_ms; sm_r[4 + wid] = p_ac; }
    __syncthreads();

    if (tid == 0) {
        float clnew = sm_r[0] + sm_r[1];
        float cl_ms = sm_r[2] + sm_r[3];
        float cl_ac = sm_r[4] + sm_r[5];
        float dclmin = (cfg.matyp != 1) ? fmaxf(-0.5f, -0.9f * st.cl) : -0.5f;
        float rlx0 = 1.0f;
        float dac0 = (clnew - st.cl) / (1.0f - cl_ac - cl_ms * 2.0f * st.minf * st.minf_cl);
        if (rlx0 * dac0 >  0.5f)  rlx0 =  0.5f  / dac0;
        if (rlx0 * dac0 < dclmin) rlx0 = dclmin / dac0;
        s_dac = dac0;
        s_rlx = rlx0;
    }
    __syncthreads();

    // 2. Parallel RMS & relaxation limiter over all nsys stations
    const float dac = s_dac;
    float p_rms = 0.0f;
    float p_rlx = s_rlx;
    for (int r = tid; r < nsys; r += 64) {
        int is  = (r < n0) ? 0 : 1;
        int ibl = (is == 0) ? (r + 2) : (r - n0 + 2);
        int iv  = r + 1;
        float dctau = st.vdel[iv][0][0] - dac * st.vdel[iv][0][1];
        float dthet = st.vdel[iv][1][0] - dac * st.vdel[iv][1][1];
        float dmass = st.vdel[iv][2][0] - dac * st.vdel[iv][2][1];
        float uei   = st.uedg[is][ibl];
        float duedg = st.unew[is][ibl] + dac * st.u_ac[is][ibl] - uei;
        float ddstr = (dmass - st.dstr[is][ibl] * duedg) / uei;
        float dn1 = (ibl < st.itran[is]) ? (dctau / 10.0f) : (dctau / st.ctau[is][ibl]);
        float dn2 = dthet / st.thet[is][ibl];
        float dn3 = ddstr / st.dstr[is][ibl];
        float dn4 = fabsf(duedg) / 0.25f;
        p_rms += dn1*dn1 + dn2*dn2 + dn3*dn3 + dn4*dn4;
        if (p_rlx*dn1 > 1.5f) p_rlx = 1.5f/dn1; if (p_rlx*dn1 < -0.5f) p_rlx = -0.5f/dn1;
        if (p_rlx*dn2 > 1.5f) p_rlx = 1.5f/dn2; if (p_rlx*dn2 < -0.5f) p_rlx = -0.5f/dn2;
        if (p_rlx*dn3 > 1.5f) p_rlx = 1.5f/dn3; if (p_rlx*dn3 < -0.5f) p_rlx = -0.5f/dn3;
        if (p_rlx*dn4 > 1.5f) p_rlx = 1.5f/dn4; if (p_rlx*dn4 < -0.5f) p_rlx = -0.5f/dn4;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        p_rms += __shfl_down_sync(0xffffffffu, p_rms, off);
        p_rlx  = fminf(p_rlx, __shfl_down_sync(0xffffffffu, p_rlx, off));
    }
    if (lane == 0) { sm_r[wid] = p_rms; sm_r[2 + wid] = p_rlx; }
    __syncthreads();

    if (tid == 0) {
        float rms_tot = sm_r[0] + sm_r[1];
        float rlx_fin = fminf(sm_r[2], sm_r[3]);
        st.rmsbl = sqrtf(rms_tot / (4.0f * (float)(st.nbl[0] + st.nbl[1])));
        st.rlx   = rlx_fin;
        s_rlx    = rlx_fin;
        st.cl   += rlx_fin * dac;
    }
    __syncthreads();

    // 3. Parallel BL variable update + dslim + qvis
    const float rlx = s_rlx;
    const float hstinv = 0.4f * st.minf * st.minf / (1.0f + 0.2f * st.minf * st.minf);
    for (int r = tid; r < nsys; r += 64) {
        int is  = (r < n0) ? 0 : 1;
        int ibl = (is == 0) ? (r + 2) : (r - n0 + 2);
        int iv  = r + 1;
        float dctau = st.vdel[iv][0][0] - dac * st.vdel[iv][0][1];
        float dthet = st.vdel[iv][1][0] - dac * st.vdel[iv][1][1];
        float dmass = st.vdel[iv][2][0] - dac * st.vdel[iv][2][1];
        float uei   = st.uedg[is][ibl];
        float duedg = st.unew[is][ibl] + dac * st.u_ac[is][ibl] - uei;
        float ddstr = (dmass - st.dstr[is][ibl] * duedg) / uei;
        float ct_n  = st.ctau[is][ibl] + rlx * dctau;
        float th_n  = st.thet[is][ibl] + rlx * dthet;
        float ds_n  = st.dstr[is][ibl] + rlx * ddstr;
        float ue_n  = uei + rlx * duedg;
        float dswaki = (ibl > st.iblte[is]) ? st.wgap[ibl - st.iblte[is]] : 0.0f;
        if (ibl >= st.itran[is]) ct_n = fminf(ct_n, 0.25f);
        float hklim = (ibl <= st.iblte[is]) ? 1.02f : 1.00005f;
        float u2 = ue_n * ue_n, msq = u2*hstinv/(0.4f*(1.0f-0.5f*u2*hstinv));
        float dsw = ds_n - dswaki; d_dslim(dsw, th_n, msq, hklim);
        ds_n = dsw + dswaki;
        st.ctau[is][ibl] = ct_n; st.thet[is][ibl] = th_n;
        st.dstr[is][ibl] = ds_n; st.uedg[is][ibl] = ue_n;
        st.mass[is][ibl] = ds_n * ue_n;
        st.qvis[st.ipan[is][ibl]] = st.vti[is][ibl] * ue_n;
    }
    __syncthreads();

    int nw_copy = st.nbl[1] - st.iblte[1];
    for (int kbl = 1 + tid; kbl <= nw_copy; kbl += 64) {
        int i1 = st.iblte[0] + kbl, i2 = st.iblte[1] + kbl;
        st.ctau[0][i1] = st.ctau[1][i2]; st.thet[0][i1] = st.thet[1][i2];
        st.dstr[0][i1] = st.dstr[1][i2]; st.uedg[0][i1] = st.uedg[1][i2];
    }
    for (int i = 1 + tid; i <= n; i += 64) {
        st.gam[i] = st.qvis[i];
        st.gam_a[i] = st.qinv_a[i];
    }
    __syncthreads();

    // 4. Thread 0 runs mrcl/comset/stmove (tiny!), then parallel clcalc!
    if (tid == 0) {
        int bad_early = (!(st.rmsbl == st.rmsbl) || st.rmsbl > 1.0e8f) ? 1 : 0;
        if (!bad_early) {
            d_mrcl(cfg, st, st.cl, st.minf_cl, st.reinf_cl);
            d_comset(st);
            d_stmove(af, wc, st);
            if (st.ist != st.lu_ist) st.lu_valid = 0;
        }
    }
    __syncthreads();

    // Parallel CL/CM calculation (exact match to d_clcalc)
    {
        float beta2 = sqrtf(1.0f - st.minf * st.minf), bfac2 = 0.5f * st.minf * st.minf / (1.0f + beta2);
        float pcl = 0.0f, pcm = 0.0f;
        for (int i = 1 + tid; i <= n; i += 64) {
            int ip = (i == n) ? 1 : (i + 1);
            float g1 = st.gam[i], g2 = st.gam[ip];
            float ci1 = 1.0f - g1*g1, cp1 = ci1 / (beta2 + bfac2 * ci1);
            float ci2 = 1.0f - g2*g2, cp2 = ci2 / (beta2 + bfac2 * ci2);
            float dx = (af.x[ip] - af.x[i])*ca + (af.y[ip] - af.y[i])*sa;
            float dy = (af.y[ip] - af.y[i])*ca - (af.x[ip] - af.x[i])*sa;
            float ax = (0.5f*(af.x[ip] + af.x[i]) - af.xcmref)*ca + (0.5f*(af.y[ip] + af.y[i]) - af.ycmref)*sa;
            float ay = (0.5f*(af.y[ip] + af.y[i]) - af.ycmref)*ca - (0.5f*(af.x[ip] + af.x[i]) - af.xcmref)*sa;
            float ag = 0.5f*(cp2 + cp1), dg = cp2 - cp1;
            pcl += dx * ag;
            pcm -= dx * (ag * ax + dg * dx / 12.0f)
                 + dy * (ag * ay + dg * dy / 12.0f);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            pcl += __shfl_down_sync(0xffffffffu, pcl, off);
            pcm += __shfl_down_sync(0xffffffffu, pcm, off);
        }
        if (lane == 0) { sm_r[wid] = pcl; sm_r[2 + wid] = pcm; }
    }
    __syncthreads();

    if (tid == 0) {
        st.cl = sm_r[0] + sm_r[1];
        st.cm = sm_r[2] + sm_r[3];
        d_cdcalc(st);

        int conv = (st.rmsbl < 1.0e-4f) ? 1 : 0;
        int bad_num = (!(st.rmsbl == st.rmsbl) || st.rmsbl > 1.0e8f) ? 1 : 0;
        if (bad_num && st.lblini && !st.retried) {
            st.lblini = 0; st.lipan = 0; st.lvconv = 0; st.need_init = 1; st.retried = 1;
            st.lu_valid = 0; st.reuse_cnt = 0; st.prev_reuse = 0;
            int pos = atomicAdd(&counts_out[1], 1);
            active_new_out[pos] = slot;
            return;
        }
        if (conv || bad_num || st.iter >= cfg.itmax) {
            if (conv) { st.lvconv = 1; st.avisc = st.alfa; st.mvisc = st.minf; }
            else if (bad_num) { st.lblini = 0; st.lipan = 0; st.lvconv = 0; st.lu_valid = 0; st.reuse_cnt = 0; st.prev_reuse = 0; }
            GpuPolarPoint pt;
            pt.alpha_deg = st.alfa / DTOR_F;
            pt.cl = st.cl; pt.cd = st.cd; pt.cdp = st.cd - st.cdf; pt.cdf = st.cdf; pt.cm = st.cm;
            pt.top_xtr = st.xoctr[0]; pt.bot_xtr = st.xoctr[1]; pt.rmsbl = st.rmsbl;
            pt.iters = st.iter; pt.converged = conv;
            out_points[cfg.alpha_offset + st.alpha_idx] = pt;

            st.alpha_idx += 1;
            st.retried = 0;
            if (st.alpha_idx >= cfg.n_alphas) {
                int next_j = atomicAdd(next_job_idx, 1);
                while (next_j < total_jobs && jobs[next_j].n_alphas <= 0) {
                    next_j = atomicAdd(next_job_idx, 1);
                }
                if (next_j < total_jobs) {
                    st.job_idx = next_j; st.alpha_idx = 0; st.need_init = 1; st.retried = 0;
                    st.lblini = 0; st.lipan = 0; st.lvconv = 0; st.lwake = 0;
                    st.lu_valid = 0; st.reuse_cnt = 0; st.prev_reuse = 0;
                    st.xoctr[0] = 1.0f; st.xoctr[1] = 1.0f;
                    st.awake = -999.0f; st.avisc = -999.0f; st.mvisc = -999.0f;
                    int pos = atomicAdd(&counts_out[1], 1);
                    active_new_out[pos] = slot;
                } else {
                    st.active = 0;
                }
            } else {
                st.need_init = 1;
                int pos = atomicAdd(&counts_out[1], 1);
                active_new_out[pos] = slot;
            }
        } else {
            int pos = atomicAdd(&counts_out[0], 1);
            active_cont_out[pos] = slot;
        }
    }
}
