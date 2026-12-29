#include "xfoil_inverse.hpp"
#include "xfoil_cuda.hpp"
#ifdef XFOIL_USE_DISPATCH
#include "xfoil_dispatch.hpp"
#endif

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define XT_API __declspec(dllexport)
#else
#include <dlfcn.h>
#define XT_API __attribute__((visibility("default")))
#endif

using namespace xfoil;

namespace {

std::string detect_dll_project_root() {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path d1;
#ifdef _WIN32
    HMODULE hm = nullptr;
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&detect_dll_project_root), &hm)) {
        char path[MAX_PATH]{};
        if (GetModuleFileNameA(hm, path, MAX_PATH)) {
            d1 = fs::path(path).parent_path();
        }
    }
#elif defined(__linux__) || defined(__APPLE__)
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&detect_dll_project_root), &info) && info.dli_fname && info.dli_fname[0]) {
        fs::path p = fs::weakly_canonical(fs::path(info.dli_fname), ec);
        d1 = (!ec && !p.empty()) ? p.parent_path() : fs::path(info.dli_fname).parent_path();
    }
#endif
    if (!d1.empty()) {
        if (fs::exists(d1 / "xfoil_cuda_kernels.cuh", ec) || fs::exists(d1 / "src" / "xfoil_cuda_kernels.cuh", ec)) {
            return d1.string();
        }
        auto d2 = d1.parent_path();
        if (fs::exists(d2 / "src" / "xfoil_cuda_kernels.cuh", ec)) return d2.string();
        auto d3 = d2 / "share" / "xfoil-turbo";
        if (fs::exists(d3 / "src" / "xfoil_cuda_kernels.cuh", ec)) return d3.string();
    }
    return "";
}

} // namespace

extern "C" {

struct XtPanelParams {
    int32_t npan;
    float cvpar, cterat, ctrrat;
    float xsref1, xsref2, xpref1, xpref2;
};

struct XtPolarConfig {
    float reinf1, minf1;
    int32_t retyp, matyp;
    float acrit0, acrit1;
    float xstrip0, xstrip1;
    float waklen, vaccel;
    int32_t itmax, idamp, lvisc;
};

struct XtPolarPoint {
    float alpha_deg, cl, cd, cdp, cdf, cm;
    float top_xtr, bot_xtr, rmsbl;
    int32_t iters, converged;
};

struct XtBenchStats {
    double cpu_prep_ms, h2d_ms, gpu_exec_ms, cpu_exec_ms, d2h_ms, total_ms;
    int32_t waves, gpu_steps;
};

struct XtGeomSummary {
    float chord, area, thick, xthick, cambr, xcambr, radle, angte_deg;
};

struct XtQdesResult {
    int32_t converged, iters;
    float dnmax, dgmax, cl, cm;
    float qdof[4];
};

static PanelParams to_pp(const XtPanelParams* p) {
    PanelParams pp;
    if (!p) return pp;
    if (p->npan > 0) pp.npan = std::max(20, std::min<int>(p->npan, IQX - 2)); // the same limit as PPAR on the command line
    if (p->cvpar > 0) pp.cvpar = p->cvpar;
    if (p->cterat >= 0) pp.cterat = p->cterat;
    if (p->ctrrat > 0) pp.ctrrat = p->ctrrat;
    pp.xsref1 = p->xsref1; pp.xsref2 = p->xsref2;
    pp.xpref1 = p->xpref1; pp.xpref2 = p->xpref2;
    return pp;
}

static PolarConfig to_cfg(const XtPolarConfig* c) {
    PolarConfig cfg;
    if (!c) return cfg;
    cfg.reinf1 = c->reinf1;
    cfg.minf1  = c->minf1;
    cfg.retyp  = c->retyp > 0 ? c->retyp : 1;
    cfg.matyp  = c->matyp > 0 ? c->matyp : 1;
    cfg.acrit[0]  = c->acrit0;
    cfg.acrit[1]  = c->acrit1;
    cfg.xstrip[0] = c->xstrip0;
    cfg.xstrip[1] = c->xstrip1;
    cfg.waklen = c->waklen > 0 ? c->waklen : 1.0f;
    cfg.vaccel = c->vaccel >= 0 ? c->vaccel : 0.01f;
    cfg.itmax  = c->itmax > 0 ? c->itmax : 100;
    cfg.idamp  = c->idamp;
    cfg.lvisc  = (c->lvisc != 0);
    return cfg;
}

static XtPolarPoint to_xt_pt(const PolarPoint& p) {
    XtPolarPoint o{};
    o.alpha_deg = p.alpha_deg;
    o.cl = p.cl; o.cd = p.cd; o.cdp = p.cdp; o.cdf = p.cdf; o.cm = p.cm;
    o.top_xtr = p.top_xtr; o.bot_xtr = p.bot_xtr; o.rmsbl = p.rmsbl;
    o.iters = p.iters;
    o.converged = p.converged ? 1 : 0;
    return o;
}

XT_API const char* xt_version() {
    return "1.0.0";
}

XT_API void xt_cpu_isa_name(char* buf, int32_t buf_len) {
    if (!buf || buf_len <= 0) return;
#ifdef XFOIL_USE_DISPATCH
    const char* name = xfoil::dispatch::active_isa_name();
#else
    const char* name = "native";
#endif
    std::strncpy(buf, name, static_cast<size_t>(buf_len - 1));
    buf[buf_len - 1] = '\0';
}

XT_API int32_t xt_default_cpu_threads() {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::default_cpu_threads();
#else
    return cuda::cuda_default_threads();
#endif
}

XT_API int32_t xt_cuda_init(const char* project_root) {
    std::string root = (project_root && project_root[0]) ? std::string(project_root) : detect_dll_project_root();
    auto& rt = cuda::CudaRuntime::instance(root);
    return rt.ready ? 1 : 0;
}

XT_API void xt_cuda_device_name(char* buf, int32_t buf_len) {
    if (!buf || buf_len <= 0) return;
    std::string root = detect_dll_project_root();
    auto& rt = cuda::CudaRuntime::instance(root);
    if (rt.ready) {
        std::strncpy(buf, rt.dev_name, static_cast<size_t>(buf_len - 1));
        buf[buf_len - 1] = '\0';
    } else {
        std::strncpy(buf, rt.last_error.c_str(), static_cast<size_t>(buf_len - 1));
        buf[buf_len - 1] = '\0';
    }
}

XT_API void* xt_airfoil_naca(int32_t ides, const XtPanelParams* pp) {
    auto* af = new AirfoilData();
    if (!generate_naca(*af, ides, to_pp(pp))) {
        delete af;
        return nullptr;
    }
    return af;
}

XT_API void* xt_airfoil_load(const char* path, const XtPanelParams* pp, int32_t do_pane) {
    if (!path) return nullptr;
    auto* af = new AirfoilData();
    if (!load_airfoil_file(*af, path, to_pp(pp), do_pane != 0)) {
        delete af;
        return nullptr;
    }
    return af;
}

XT_API void* xt_airfoil_from_xy(const float* x, const float* y, int32_t nb,
                                const char* name, const XtPanelParams* pp, int32_t do_pane) {
    if (!x || !y || nb < 3) return nullptr;
    auto* af = new AirfoilData();
    if (!load_airfoil_points(*af, x, y, nb, name ? name : "Custom", to_pp(pp), do_pane != 0)) {
        delete af;
        return nullptr;
    }
    return af;
}

XT_API void* xt_airfoil_clone(const void* h) {
    if (!h) return nullptr;
    return new AirfoilData(*static_cast<const AirfoilData*>(h));
}

XT_API void xt_airfoil_free(void* h) {
    delete static_cast<AirfoilData*>(h);
}

XT_API int32_t xt_airfoil_save(const void* h, const char* path, int32_t use_buffer) {
    if (!h || !path) return 0;
    return save_airfoil_file(*static_cast<const AirfoilData*>(h), path, use_buffer != 0) ? 1 : 0;
}

XT_API int32_t xt_airfoil_get_n(const void* h, int32_t use_buffer) {
    if (!h) return 0;
    const auto* af = static_cast<const AirfoilData*>(h);
    return use_buffer ? af->nb : af->n;
}

XT_API int32_t xt_airfoil_get_xy(const void* h, float* x_out, float* y_out, int32_t max_n, int32_t use_buffer) {
    if (!h || !x_out || !y_out || max_n <= 0) return 0;
    const auto* af = static_cast<const AirfoilData*>(h);
    int n = use_buffer ? af->nb : af->n;
    int m = std::min(n, max_n);
    const float* xs = use_buffer ? af->xb : af->x;
    const float* ys = use_buffer ? af->yb : af->y;
    for (int i = 0; i < m; ++i) {
        x_out[i] = xs[i + 1];
        y_out[i] = ys[i + 1];
    }
    return m;
}

XT_API void xt_airfoil_repanel(void* h, const XtPanelParams* pp) {
    if (!h) return;
    pangen(*static_cast<AirfoilData*>(h), to_pp(pp));
}

XT_API void xt_airfoil_geom_summary(const void* h, int32_t use_buffer, XtGeomSummary* out) {
    if (!h || !out) return;
    auto g = geopar_summary(*static_cast<const AirfoilData*>(h), use_buffer != 0);
    out->chord = g.chord; out->area = g.area;
    out->thick = g.thick; out->xthick = g.xthick;
    out->cambr = g.cambr; out->xcambr = g.xcambr;
    out->radle = g.radle; out->angte_deg = g.angte_deg;
}

XT_API void xt_gdes_flap(void* h, float xh, float yh, float deg_down, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_flap(*static_cast<AirfoilData*>(h), xh, yh, deg_down, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_tgap(void* h, float doc, float blend, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_tgap(*static_cast<AirfoilData*>(h), doc, blend, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_lerad(void* h, float rfac, float doc, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_lerad(*static_cast<AirfoilData*>(h), rfac, doc, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_tset(void* h, float thick, float cambr, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_tset(*static_cast<AirfoilData*>(h), thick, cambr, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_camb_thick(void* h, float tfac, float cfac, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_camb_thick(*static_cast<AirfoilData*>(h), tfac, cfac, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_scale(void* h, float xfac, float yfac, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_scale(*static_cast<AirfoilData*>(h), xfac, yfac, repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_norm(void* h, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_norm(*static_cast<AirfoilData*>(h), repanel != 0, to_pp(pp));
}

XT_API void xt_gdes_rotate(void* h, float deg_cw, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return;
    gdes_rotate(*static_cast<AirfoilData*>(h), deg_cw, repanel != 0, to_pp(pp));
}

XT_API float xt_gdes_dero(void* h, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return 0.0f;
    return gdes_dero(*static_cast<AirfoilData*>(h), repanel != 0, to_pp(pp));
}

XT_API void xt_qdes_mixed(void* h, float alpha_deg, float minf,
                          int32_t iq1, int32_t iq2,
                          const float* qspec_in, int32_t n_in,
                          int32_t niter, int32_t lcpxx, XtQdesResult* out) {
    if (!h || !qspec_in || n_in < 3) return;
    auto* af = static_cast<AirfoilData*>(h);
    std::vector<float> qspec(af->n + 2, 0.0f);
    int m = std::min(af->n, n_in);
    for (int i = 1; i <= m; ++i) qspec[i] = qspec_in[i - 1];
    auto r = qdes_mixed_inverse(*af, alpha_deg, minf, iq1, iq2, qspec, niter, lcpxx != 0);
    if (out) {
        out->converged = r.converged ? 1 : 0;
        out->iters = r.iters;
        out->dnmax = r.dnmax;
        out->dgmax = r.dgmax;
        out->cl = r.cl;
        out->cm = r.cm;
        for (int k = 0; k < 4; ++k) out->qdof[k] = r.qdof[k];
    }
}

XT_API int32_t xt_mdes_perturb(void* h, float alpha_deg, float minf,
                               const int32_t* modes, const double* dcn_re, const double* dcn_im,
                               int32_t n_pert, double ffilt, int32_t repanel, const XtPanelParams* pp) {
    if (!h) return 0;
    auto* af = static_cast<AirfoilData*>(h);
    MdesSession mdes;
    mdes.init(*af, alpha_deg, minf);
    for (int k = 0; k < n_pert; ++k) {
        if (modes && dcn_re && dcn_im) mdes.perturb_cn(modes[k], dcn_re[k], dcn_im[k]);
    }
    return mdes.mapgen(*af, ffilt, repanel != 0, to_pp(pp)) ? 1 : 0;
}

XT_API int32_t xt_solve_polar(void* h, const XtPolarConfig* c_cfg,
                              const float* values, int32_t n_pts, int32_t is_cl_sweep,
                              XtPolarPoint* out_pts,
                              const char* dump_path, const char* cpwr_path) {
    if (!h || !values || n_pts <= 0 || !out_pts) return 0;
    auto* af = static_cast<AirfoilData*>(h);
    PolarConfig cfg = to_cfg(c_cfg);
#ifdef XFOIL_USE_DISPATCH
    const auto& ops = xfoil::dispatch::get_ops();
    ops.ensure_airfoil_inviscid(*af);
#else
    ensure_airfoil_inviscid(*af);
#endif
    auto st = std::make_unique<SolverState>();
    init_solver_state(*st, *af, cfg);

#if defined(__SSE__) && defined(__SSE3__)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif

    int32_t n_conv = 0;
    for (int i = 0; i < n_pts; ++i) {
#ifdef XFOIL_USE_DISPATCH
        PolarPoint pt = is_cl_sweep
            ? ops.solve_cl(*st, *af, values[i], cfg.itmax)
            : ops.solve_alpha(*st, *af, values[i], cfg.itmax, nullptr);
#else
        PolarPoint pt = is_cl_sweep
            ? solve_cl(*st, *af, values[i], cfg.itmax)
            : solve_alpha(*st, *af, values[i], cfg.itmax);
#endif
        if (pt.converged) ++n_conv;
        out_pts[i] = to_xt_pt(pt);
    }
    if (dump_path && dump_path[0]) write_dump_file(*st, *af, dump_path);
    if (cpwr_path && cpwr_path[0]) write_cpwr_file(*st, *af, cpwr_path);
    return n_conv;
}

XT_API int32_t xt_solve_batch(void** af_handles, int32_t n_af,
                              const int32_t* job_af_idx,
                              const XtPolarConfig* job_cfgs,
                              const float* all_alphas,
                              const int32_t* job_alpha_off,
                              const int32_t* job_alpha_len,
                              int32_t n_jobs,
                              int32_t backend,
                              int32_t num_threads,
                              double cpu_fraction,
                              int32_t max_wave_slots,
                              XtPolarPoint* out_pts,
                              XtBenchStats* out_stats) {
    if (!af_handles || n_af <= 0 || !job_af_idx || !job_cfgs || !all_alphas ||
        !job_alpha_off || !job_alpha_len || n_jobs <= 0 || !out_pts) {
        return 0;
    }

    std::vector<AirfoilData> airfoils;
    airfoils.reserve(n_af);
    for (int a = 0; a < n_af; ++a) {
        airfoils.push_back(*static_cast<const AirfoilData*>(af_handles[a]));
    }

    std::vector<PolarJob> jobs(n_jobs);
    for (int j = 0; j < n_jobs; ++j) {
        jobs[j].airfoil_idx = job_af_idx[j];
        jobs[j].cfg = to_cfg(&job_cfgs[j]);
        int off = job_alpha_off[j];
        int len = job_alpha_len[j];
        jobs[j].alphas_deg.assign(all_alphas + off, all_alphas + off + len);
    }

    std::string root = detect_dll_project_root();
    if (max_wave_slots < 0) max_wave_slots = 0;
    cuda::GpuBenchStats st{};
    std::vector<std::vector<PolarPoint>> res;

    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now();
    if (backend == 0) {
#ifdef XFOIL_USE_DISPATCH
        res = xfoil::dispatch::get_ops().solve_batch_cpu(airfoils, jobs, num_threads, true);
#else
        res = solve_batch_cpu(airfoils, jobs, num_threads, true);
#endif
        st.total_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        st.cpu_exec_ms = st.total_ms;
    } else if (backend == 1) {
        res = cuda::solve_batch_gpu(airfoils, jobs, &st, max_wave_slots, root);
    } else {
        double cf = (cpu_fraction > 0.0 && cpu_fraction < 1.0) ? cpu_fraction : 0.0;
        int ct = (num_threads > 0) ? num_threads : 0;
        res = cuda::solve_batch_hybrid(airfoils, jobs, &st, max_wave_slots, cf, ct, root);
    }

    int32_t n_conv = 0;
    for (int j = 0; j < n_jobs; ++j) {
        int off = job_alpha_off[j];
        int len = job_alpha_len[j];
        for (int k = 0; k < len; ++k) {
            if (k < static_cast<int>(res[j].size())) {
                if (res[j][k].converged) ++n_conv;
                out_pts[off + k] = to_xt_pt(res[j][k]);
            }
        }
    }

    if (out_stats) {
        out_stats->cpu_prep_ms = st.cpu_prep_ms;
        out_stats->h2d_ms      = st.h2d_ms;
        out_stats->gpu_exec_ms = st.gpu_exec_ms;
        out_stats->cpu_exec_ms = st.cpu_exec_ms;
        out_stats->d2h_ms      = st.d2h_ms;
        out_stats->total_ms    = st.total_ms;
        out_stats->waves       = st.waves;
        out_stats->gpu_steps   = st.gpu_steps;
    }
    return n_conv;
}

} // extern "C"
