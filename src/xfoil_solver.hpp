#pragma once
#include "xfoil_blsolv.hpp"
#include <vector>
#include <memory>
#include <map>
#include <cmath>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace xfoil {
#ifdef XFOIL_COMPUTE_NS
namespace XFOIL_COMPUTE_NS {
#endif

inline void init_solver_state(SolverState& st, const AirfoilData& af, const PolarConfig& cfg) {
    st.n = af.n;
    st.nw = 0;
    std::memcpy(st.x + 1,      af.x + 1,      af.n * sizeof(float));
    std::memcpy(st.y + 1,      af.y + 1,      af.n * sizeof(float));
    std::memcpy(st.xp + 1,     af.xp + 1,     af.n * sizeof(float));
    std::memcpy(st.yp + 1,     af.yp + 1,     af.n * sizeof(float));
    std::memcpy(st.s + 1,      af.s + 1,      af.n * sizeof(float));
    std::memcpy(st.nx + 1,     af.nx + 1,     af.n * sizeof(float));
    std::memcpy(st.ny + 1,     af.ny + 1,     af.n * sizeof(float));
    std::memcpy(st.apanel + 1, af.apanel + 1, af.n * sizeof(float));

    for (int i = 1; i <= af.n + 1; ++i) {
        st.gamu[i][0] = af.gamu[i][0];
        st.gamu[i][1] = af.gamu[i][1];
    }
    for (int i = 1; i <= af.n; ++i) {
        st.qinvu[i][0] = af.qinvu_air[i][0];
        st.qinvu[i][1] = af.qinvu_air[i][1];
    }

    st.sle = af.sle; st.xle = af.xle; st.yle = af.yle;
    st.xte = af.xte; st.yte = af.yte; st.chord = af.chord;
    st.dste = af.dste; st.ante = af.ante; st.aste = af.aste;
    st.sharp = af.sharp;
    st.xcmref = af.xcmref; st.ycmref = af.ycmref;

    st.qinf = 1.0f;
    st.gamma = 1.4f; st.gamm1 = 0.4f;
    st.reinf1 = cfg.reinf1; st.minf1 = cfg.minf1;
    st.retyp  = cfg.retyp;  st.matyp = cfg.matyp;
    st.acrit[0] = cfg.acrit[0]; st.acrit[1] = cfg.acrit[1];
    st.xstrip[0] = cfg.xstrip[0]; st.xstrip[1] = cfg.xstrip[1];
    st.waklen = cfg.waklen;
    st.vaccel = cfg.vaccel;
    st.idamp  = cfg.idamp;
    st.lvisc  = cfg.lvisc;

    st.lwake = false; st.lblini = false; st.lipan = false; st.lvconv = false;
    st.ladij = false; st.lwdij = false;
    st.dij_sys_src = nullptr; st.dij_sys_ist = -1; st.dij_sys_nsys = 0;
    st.schur.valid = false; st.schur.reuse_cnt = 0; st.schur.prev_reuse = false;
    st.awake = -999.0f; st.avisc = -999.0f; st.mvisc = -999.0f;
    st.xoctr[0] = 1.0f; st.xoctr[1] = 1.0f;
    st.bl.par.reset();

    mrcl(st, 1.0f, st.minf_cl, st.reinf_cl);
    comset(st);
}

inline void attach_wake_cache(SolverState& st, const WakeCache& wc) {
    int n = st.n;
    st.nw = wc.nw;
    for (int iw = 1; iw <= wc.nw; ++iw) {
        st.x[n + iw] = wc.wx[iw];
        st.y[n + iw] = wc.wy[iw];
        st.s[n + iw] = wc.ws[iw];
        st.nx[n + iw] = wc.wnx[iw];
        st.ny[n + iw] = wc.wny[iw];
        st.apanel[n + iw] = wc.wapanel[iw];
        st.qinvu[n + iw][0] = wc.qinvu_wake[iw][0];
        st.qinvu[n + iw][1] = wc.qinvu_wake[iw][1];
    }
    st.dij_ptr = wc.dij.data();
    st.ld_dij  = wc.ld_tot;
    st.dij_sys_src = nullptr;
    st.lwake   = true;
    st.awake   = wc.alpha_rad;
    st.ladij   = true;
    st.lwdij   = true;
}

inline void specal(SolverState& st) {
    st.cosa = std::cos(st.alfa);
    st.sina = std::sin(st.alfa);
    for (int i = 1; i <= st.n; ++i) {
        st.gam[i]   =  st.cosa * st.gamu[i][0] + st.sina * st.gamu[i][1];
        st.gam_a[i] = -st.sina * st.gamu[i][0] + st.cosa * st.gamu[i][1];
    }
    st.psio = st.cosa * st.gamu[st.n + 1][0] + st.sina * st.gamu[st.n + 1][1];

    float scs = st.sharp ? 1.0f : (st.ante / st.dste);
    float sds = st.sharp ? 0.0f : (st.aste / st.dste);
    st.sigte   =  0.5f * (st.gam[1]   - st.gam[st.n])   * scs;
    st.gamte   = -0.5f * (st.gam[1]   - st.gam[st.n])   * sds;
    st.sigte_a =  0.5f * (st.gam_a[1] - st.gam_a[st.n]) * scs;
    st.gamte_a = -0.5f * (st.gam_a[1] - st.gam_a[st.n]) * sds;

    qiset(st);

    float clm = 1.0f;
    float minf_clm = 0.0f, reinf_clm = 0.0f;
    mrcl(st, clm, minf_clm, reinf_clm);
    comset(st);
    clcalc(st);

    for (int itcl = 1; itcl <= 20; ++itcl) {
        float msq_clm = 2.0f * st.minf * minf_clm;
        float dclm = (st.cl - clm) / (1.0f - st.cl_msq * msq_clm);
        float clm1 = clm;
        float rlx = 1.0f;
        for (int irlx = 1; irlx <= 12; ++irlx) {
            clm = clm1 + rlx * dclm;
            mrcl(st, clm, minf_clm, reinf_clm);
            if (st.matyp == 1 || st.minf == 0.0f || minf_clm != 0.0f) break;
            rlx *= 0.5f;
        }
        comset(st);
        clcalc(st);
        if (std::fabs(dclm) <= 1.0e-6f) break;
    }

    mrcl(st, st.cl, st.minf_cl, st.reinf_cl);
    comset(st);
    clcalc(st);
    if (st.lvisc && st.nw > 0) {
        cpcalc(st.n + st.nw, st.qvis, st.qinf, st.minf, st.cpv);
        cpcalc(st.n + st.nw, st.qinv, st.qinf, st.minf, st.cpi);
    } else {
        cpcalc(st.n, st.qinv, st.qinf, st.minf, st.cpi);
    }
}

inline void speccl(SolverState& st) {
    mrcl(st, st.clspec, st.minf_cl, st.reinf_cl);
    comset(st);

    st.cosa = std::cos(st.alfa);
    st.sina = std::sin(st.alfa);
    for (int i = 1; i <= st.n; ++i) {
        st.gam[i]   =  st.cosa * st.gamu[i][0] + st.sina * st.gamu[i][1];
        st.gam_a[i] = -st.sina * st.gamu[i][0] + st.cosa * st.gamu[i][1];
    }
    st.psio = st.cosa * st.gamu[st.n + 1][0] + st.sina * st.gamu[st.n + 1][1];
    clcalc(st);

    for (int ital = 1; ital <= 20; ++ital) {
        float dalfa = (st.clspec - st.cl) / st.cl_alf;
        st.alfa += dalfa;
        st.cosa = std::cos(st.alfa);
        st.sina = std::sin(st.alfa);
        for (int i = 1; i <= st.n; ++i) {
            st.gam[i]   =  st.cosa * st.gamu[i][0] + st.sina * st.gamu[i][1];
            st.gam_a[i] = -st.sina * st.gamu[i][0] + st.cosa * st.gamu[i][1];
        }
        st.psio = st.cosa * st.gamu[st.n + 1][0] + st.sina * st.gamu[st.n + 1][1];
        clcalc(st);
        if (std::fabs(dalfa) <= 1.0e-6f) break;
    }

    qiset(st);
}

inline bool trchek_skip_mrchdu_cpu(SolverState& st) {
    auto& b = st.bl;
    float clmr = st.lalfa ? st.cl : st.clspec;
    float ma_c = 0.0f, re_c = 0.0f;
    mrcl(st, clmr, ma_c, re_c);
    comset(st);
    b.tkbl = st.tklam; b.tkbl_ms = st.tkl_msq;
    float msq = st.minf * st.minf, tr = 1.0f + 0.2f * msq;
    b.rstbl = tr * tr * std::sqrt(tr); b.rstbl_ms = 0.5f * b.rstbl / tr;
    b.hstinv = 0.4f * msq / tr; b.hstinv_ms = 0.4f / tr - 0.2f * b.hstinv / tr;
    float hr = 1.0f - 0.5f * b.hstinv, hrm = -0.5f * b.hstinv_ms;
    float suth = std::sqrt(hr * hr * hr) * (1.0f + b.hvrat) / (hr + b.hvrat);
    b.reybl = st.reinf * suth; b.reybl_re = suth;
    b.reybl_ms = b.reybl * (1.5f / hr - 1.0f / (hr + b.hvrat)) * hrm;
    b.idampv = st.idamp; b.dwte = st.wgap[1];

    int new_it[2] = { st.itran[0], st.itran[1] };
    for (int is = 0; is < 2; ++is) {
        b.amcrit = st.acrit[is];
        xifset(st, is);
        b.tran = false; b.turb = false;
        int itrold = st.itran[is];
        int nit = st.iblte[is];
        int ilim = std::min(st.iblte[is], itrold + 1);
        for (int ibl = 2; ibl <= ilim; ++ibl) {
            b.simi = (ibl == 2); b.wake = false;
            float uei = st.uedg[is][ibl], thi = st.thet[is][ibl], dsi = st.dstr[is][ibl];
            float ami = (ibl < itrold) ? st.ctau[is][ibl] : 0.0f;
            float cti = (ibl >= itrold) ? st.ctau[is][ibl] : 0.03f;
            blprv(b, st.xssi[is][ibl], ami, cti, thi, dsi, 0.0f, uei);
            blkin(b);
            if (!b.simi && !b.turb) {
                trchek2(b);
                if (b.tran) { nit = ibl; break; }
                else nit = ibl + 2;
            }
            b.s1 = b.s2;
        }
        bool old_lam = (itrold > st.iblte[is]), new_lam = (nit > st.iblte[is]);
        if (old_lam && new_lam) { new_it[is] = itrold; continue; }
        if (nit == itrold) { new_it[is] = itrold; continue; }
        // Allow fast skip only for small 1-2 station upstream shift (e.g. 0.5 deg warm sweep);
        // larger shifts or downstream shifts run full exact MRCHDU!
        if (nit < itrold && (itrold - nit) <= 4) {
            new_it[is] = nit;
        } else {
            return false;
        }
    }
    for (int is = 0; is < 2; ++is) {
        if (new_it[is] < st.itran[is]) {
            int itrold = st.itran[is];
            st.itran[is] = new_it[is];
            st.ctau[is][new_it[is]] = 0.03f;
            int lim = std::min(itrold, st.iblte[is] + 1);
            for (int ibl = new_it[is] + 1; ibl < lim; ++ibl) {
                st.ctau[is][ibl] = st.ctau[is][ibl - 1];
            }
        }
    }
    return true;
}

// Give up on this point and start the next one afresh.
inline void layers_do_not_fit(SolverState& st) {
    st.lblini = st.lipan = st.lvconv = false;
    st.schur.valid = false;
    st.rmsbl = st.cl = st.cm = st.cd = st.cdp = st.cdf = std::numeric_limits<float>::quiet_NaN();
}

inline int viscal(SolverState& st, const AirfoilData& af, int niter, const WakeCache* precomputed_wake = nullptr) {
    constexpr float eps1 = 1.0e-4f;

    WakeCache local_wc;
    if (!st.lwake) {
        if (precomputed_wake && std::fabs(precomputed_wake->alpha_rad - st.alfa) <= 1.0e-5f) {
            attach_wake_cache(st, *precomputed_wake);
        } else {
            build_wake_cache(af, st.alfa, st.waklen, local_wc);
            st.dij_owned = std::move(local_wc.dij);
            local_wc.dij.clear();
            int n = st.n;
            st.nw = local_wc.nw;
            for (int iw = 1; iw <= local_wc.nw; ++iw) {
                st.x[n + iw] = local_wc.wx[iw];
                st.y[n + iw] = local_wc.wy[iw];
                st.s[n + iw] = local_wc.ws[iw];
                st.nx[n + iw] = local_wc.wnx[iw];
                st.ny[n + iw] = local_wc.wny[iw];
                st.apanel[n + iw] = local_wc.wapanel[iw];
                st.qinvu[n + iw][0] = local_wc.qinvu_wake[iw][0];
                st.qinvu[n + iw][1] = local_wc.qinvu_wake[iw][1];
            }
            st.dij_ptr = st.dij_owned.data();
            st.ld_dij  = local_wc.ld_tot;
            st.dij_sys_src = nullptr;
            st.lwake   = true;
            st.awake   = st.alfa;
            st.ladij   = true;
            st.lwdij   = true;
        }
    }

    qiset(st);

    if (!st.lipan) {
        if (st.lblini) gamqv(st);
        stfind(st);
        if (!layers_fit(st)) { layers_do_not_fit(st); return 0; }
        iblpan(st);
        xicalc(st);
        iblsys(st);
    }

    uicalc(st);

    if (!st.lblini) {
        for (int is = 0; is < 2; ++is)
            for (int ibl = 1; ibl <= st.nbl[is]; ++ibl)
                st.uedg[is][ibl] = st.uinv[is][ibl];
    }

    if (st.lvconv) {
        qvfue(st);
        cpcalc(st.n + st.nw, st.qvis, st.qinf, st.minf, st.cpv);
        cpcalc(st.n + st.nw, st.qinv, st.qinf, st.minf, st.cpi);
        gamqv(st);
        clcalc(st);
        cdcalc(st);
    }

    int iter_done = 0;
    float rms_prev1 = 1e9f, rms_prev2 = 1e9f;
    bool use_exact_blsolv = false;
    st.schur.valid = false;
    st.schur.reuse_cnt = 0;
    st.schur.prev_reuse = false;
    for (int iter = 1; iter <= niter; ++iter) {
        iter_done = iter;
        // Escalate from float32 Schur to exact MIT BLSOLV if ill-conditioned (thick/separated/stall)
        if (!use_exact_blsolv &&
            (iter >= 14 || (iter >= 3 && st.rmsbl > 2.5f * rms_prev1 && st.rmsbl > 0.2f))) {
            use_exact_blsolv = true;
            st.schur.valid = false;
        }
        bool break_cycle = (iter >= 15 && st.rmsbl < 0.01f &&
            (std::fabs(st.rmsbl - rms_prev1) < 2e-4f || std::fabs(st.rmsbl - rms_prev2) < 2e-4f ||
             (iter >= 25 && st.rmsbl < 2e-3f && (iter % 3 == 0))));
        bool skip_mrch = !use_exact_blsolv && st.lblini && (iter < 10) && trchek_skip_mrchdu_cpu(st);
        if (use_exact_blsolv) {
            if (!setbl_and_solve_blsolv(st, break_cycle, true, false, iter, rms_prev1)) {
                st.lvconv = false;
                break;
            }
            const int nsys = st.nsys;
            if (nsys > 0 && nsys <= IZX) {
                const int ld_s = pad16(nsys);
                float* vm = SolverState::align64(st.vm_raw, static_cast<size_t>(3 * nsys) * ld_s);
                blsolv_avx512(nsys, ld_s, st.isys[0][st.iblte[0]], st.isys[1][st.iblte[1] + 1],
                              st.va, st.vb, st.vz, vm, st.vdel, st.vaccel, st.s[st.n] - st.s[1]);
            }
        } else {
            if (!setbl_and_solve_blsolv(st, break_cycle, false, skip_mrch, iter, rms_prev1)) {
                st.lvconv = false;
                break;
            }
        }
        rms_prev2 = rms_prev1;
        rms_prev1 = st.rmsbl;
        update_bl(st);

        if (st.lalfa) {
            mrcl(st, st.cl, st.minf_cl, st.reinf_cl);
            comset(st);
        } else {
            qiset(st);
            uicalc(st);
        }

        qvfue(st);
        gamqv(st);
        if (!stmove(st)) { layers_do_not_fit(st); return iter; }
        if (st.ist != st.schur.ist) st.schur.valid = false;
        clcalc(st);
        cdcalc(st);

        if (st.rmsbl < eps1) {
            st.lvconv = true;
            st.avisc = st.alfa;
            st.mvisc = st.minf;
            break;
        }
        if (!std::isfinite(st.rmsbl) || st.rmsbl > 1.0e8f) {
            st.lblini = false;
            st.lipan  = false;
            st.lvconv = false;
            st.schur.valid = false;
            break;
        }
    }

    cpcalc(st.n + st.nw, st.qinv, st.qinf, st.minf, st.cpi);
    cpcalc(st.n + st.nw, st.qvis, st.qinf, st.minf, st.cpv);
    return iter_done;
}

inline PolarPoint solve_alpha(SolverState& st, const AirfoilData& af, float alpha_deg, int itmax,
                              const WakeCache* precomputed_wake = nullptr) {
    st.lalfa = true;
    st.adeg = alpha_deg;
    st.alfa = alpha_deg * DTOR_F;
    st.qinf = 1.0f;

    specal(st);
    if (std::fabs(st.alfa - st.awake) > 1.0e-5f) st.lwake = false;
    if (std::fabs(st.alfa - st.avisc) > 1.0e-5f) st.lvconv = false;
    if (std::fabs(st.minf - st.mvisc) > 1.0e-5f) st.lvconv = false;

    int iters = 0;
    if (st.lvisc) {
        bool was_warm = st.lblini;
        iters = viscal(st, af, itmax, precomputed_wake);
        if (!st.lvconv && was_warm && !st.lblini && (!std::isfinite(st.rmsbl) || st.rmsbl > 1.0e8f)) {
            // 1-time clean cold retry on warm-start blowup (matching GPU)
            specal(st);
            iters += viscal(st, af, itmax, precomputed_wake);
        }
    } else {
        st.lvconv = true;
    }

    PolarPoint pt;
    pt.alpha_deg = st.alfa / DTOR_F;
    pt.cl        = st.cl;
    pt.cd        = st.cd;
    pt.cdp       = st.cd - st.cdf; // Note: XFOIL polar CDp = CD - CDF!
    pt.cdf       = st.cdf;
    pt.cm        = st.cm;
    pt.top_xtr   = st.xoctr[0];
    pt.bot_xtr   = st.xoctr[1];
    pt.rmsbl     = st.rmsbl;
    pt.iters     = iters;
    pt.converged = st.lvconv;
    return pt;
}

inline PolarPoint solve_cl(SolverState& st, const AirfoilData& af, float cl_target, int itmax) {
    st.lalfa = false;
    st.clspec = cl_target;
    st.qinf = 1.0f;

    speccl(st);
    if (std::fabs(st.alfa - st.awake) > 1.0e-5f) st.lwake = false;
    if (std::fabs(st.alfa - st.avisc) > 1.0e-5f) st.lvconv = false;
    if (std::fabs(st.minf - st.mvisc) > 1.0e-5f) st.lvconv = false;
    specal(st);

    int iters = 0;
    if (st.lvisc) {
        iters = viscal(st, af, itmax, nullptr);
    } else {
        st.lvconv = true;
    }

    PolarPoint pt;
    pt.alpha_deg = st.alfa / DTOR_F;
    pt.cl        = st.cl;
    pt.cd        = st.cd;
    pt.cdp       = st.cd - st.cdf;
    pt.cdf       = st.cdf;
    pt.cm        = st.cm;
    pt.top_xtr   = st.xoctr[0];
    pt.bot_xtr   = st.xoctr[1];
    pt.rmsbl     = st.rmsbl;
    pt.iters     = iters;
    pt.converged = st.lvconv;
    return pt;
}

inline std::vector<PolarPoint> solve_alpha_sequence(AirfoilData& af, const PolarConfig& cfg,
                                                    const std::vector<float>& alphas_deg,
                                                    const std::vector<WakeCache>* shared_wakes = nullptr) {
    ensure_airfoil_inviscid(af);
    SolverState st;
    init_solver_state(st, af, cfg);
    std::vector<PolarPoint> out;
    out.reserve(alphas_deg.size());
    for (size_t k = 0; k < alphas_deg.size(); ++k) {
        const WakeCache* wc = (shared_wakes && k < shared_wakes->size()) ? &(*shared_wakes)[k] : nullptr;
        out.push_back(solve_alpha(st, af, alphas_deg[k], cfg.itmax, wc));
    }
    return out;
}

// High-throughput multi-core AVX-512 / AVX2 OpenMP batch solver:
// 1. Computes inviscid LU + DIJ_airfoil once per distinct airfoil (in parallel).
// 2. Deduplicates (airfoil_idx, round(alpha*1e4), round(waklen*1e3)) and builds WakeCache once
//    in parallel, sharing read-only across all (Re, Ma, Ncrit, Xtr, Type) polars!
// 3. Runs all polars in parallel with dynamic load balancing and reused thread-local SolverState
//    (each SolverState working set ~550 KB fits completely in each Xeon core's 1 MB private L2!).
inline std::vector<std::vector<PolarPoint>>
solve_batch_cpu(std::vector<AirfoilData>& airfoils,
                const std::vector<PolarJob>& jobs,
                int num_threads = 0,
                bool share_wakes = true) {
    const int n_af = static_cast<int>(airfoils.size());
    const int n_jobs = static_cast<int>(jobs.size());
    std::vector<std::vector<PolarPoint>> results(n_jobs);

#ifdef _OPENMP
    const int nt = (num_threads > 0) ? num_threads : omp_get_max_threads();
#else
    (void)num_threads;
#endif

    // Stage 1: Inviscid operators once per airfoil (parallel)
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) num_threads(nt)
#endif
    for (int a = 0; a < n_af; ++a) {
        ensure_airfoil_inviscid(airfoils[a]);
    }

    // Stage 2: Deduplicate (airfoil_idx, alpha, waklen) and build WakeCaches once (parallel)
    struct WakeKey {
        int af_idx;
        int alpha_key;
        int wlen_key;
        bool operator<(const WakeKey& o) const {
            if (af_idx != o.af_idx) return af_idx < o.af_idx;
            if (alpha_key != o.alpha_key) return alpha_key < o.alpha_key;
            return wlen_key < o.wlen_key;
        }
    };

    std::vector<WakeCache> wake_pool;
    std::vector<std::vector<int>> job_wake_ids(n_jobs);
    if (share_wakes) {
        std::map<WakeKey, int> wake_map;
        std::vector<std::tuple<int, float, float>> wake_specs;
        for (int j = 0; j < n_jobs; ++j) {
            const auto& job = jobs[j];
            job_wake_ids[j].resize(job.alphas_deg.size(), -1);
            int wk = static_cast<int>(std::lround(job.cfg.waklen * 1000.0f));
            for (size_t k = 0; k < job.alphas_deg.size(); ++k) {
                int ak = static_cast<int>(std::lround(job.alphas_deg[k] * 10000.0f));
                WakeKey key{job.airfoil_idx, ak, wk};
                auto it = wake_map.find(key);
                if (it == wake_map.end()) {
                    int id = static_cast<int>(wake_specs.size());
                    wake_map[key] = id;
                    wake_specs.emplace_back(job.airfoil_idx, job.alphas_deg[k] * DTOR_F, job.cfg.waklen);
                    job_wake_ids[j][k] = id;
                } else {
                    job_wake_ids[j][k] = it->second;
                }
            }
        }
        const int n_wakes = static_cast<int>(wake_specs.size());
        wake_pool.resize(n_wakes);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) num_threads(nt)
#endif
        for (int w = 0; w < n_wakes; ++w) {
            auto [af_idx, alpha_rad, wlen] = wake_specs[w];
            build_wake_cache(airfoils[af_idx], alpha_rad, wlen, wake_pool[w]);
        }
    }

    // Stage 3: Solve all polars in parallel with thread-local zero-alloc SolverState
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt)
#endif
    {
#if defined(__SSE__) && defined(__SSE3__)
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
        std::unique_ptr<SolverState> st(new SolverState());
        #pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < n_jobs; ++j) {
            const auto& job = jobs[j];
            const AirfoilData& af = airfoils[job.airfoil_idx];
            init_solver_state(*st, af, job.cfg);
            auto& out = results[j];
            out.reserve(job.alphas_deg.size());
            for (size_t k = 0; k < job.alphas_deg.size(); ++k) {
                const WakeCache* wc = share_wakes ? &wake_pool[job_wake_ids[j][k]] : nullptr;
                out.push_back(solve_alpha(*st, af, job.alphas_deg[k], job.cfg.itmax, wc));
            }
        }
    }
    return results;
}

// Run a pre-selected subset of jobs on CPU OpenMP workers using shared prebuilt WakeCaches
inline void solve_cpu_subset(const std::vector<AirfoilData>& airfoils,
                             const std::vector<PolarJob>& jobs,
                             const std::vector<int>& cpu_orig_idx,
                             const std::vector<WakeCache>& wake_pool,
                             const std::vector<std::vector<int>>& job_wake_ids,
                             std::vector<std::vector<PolarPoint>>& results,
                             int cpu_threads) {
    const int n_cpu_actual = static_cast<int>(cpu_orig_idx.size());
    if (n_cpu_actual <= 0) return;
#ifdef _OPENMP
    int nt = (cpu_threads > 0) ? cpu_threads : omp_get_max_threads();
    #pragma omp parallel num_threads(nt)
#endif
    {
#if defined(__SSE__) && defined(__SSE3__)
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
        std::unique_ptr<SolverState> st(new SolverState());
        #pragma omp for schedule(dynamic, 4)
        for (int ci = 0; ci < n_cpu_actual; ++ci) {
            int oj = cpu_orig_idx[ci];
            const auto& job = jobs[oj];
            const AirfoilData& af = airfoils[job.airfoil_idx];
            init_solver_state(*st, af, job.cfg);
            auto& out = results[oj];
            out.reserve(job.alphas_deg.size());
            for (size_t k = 0; k < job.alphas_deg.size(); ++k) {
                out.push_back(solve_alpha(*st, af, job.alphas_deg[k], job.cfg.itmax, &wake_pool[job_wake_ids[oj][k]]));
            }
        }
    }
}

#ifdef XFOIL_COMPUTE_NS
} // namespace XFOIL_COMPUTE_NS
#endif
} // namespace xfoil
