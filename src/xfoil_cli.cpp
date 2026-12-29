#include "xfoil_inverse.hpp"
#include "xfoil_cuda.hpp"
#ifdef XFOIL_USE_DISPATCH
#include "xfoil_dispatch.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace xfoil;

namespace {

constexpr const char* XT_VERSION_STR = "xfoil-turbo 1.0.0 by Yuntu Aviation (exact MIT XFOIL 6.99 physics, GPLv3)";

inline void cli_ensure_inviscid(AirfoilData& af) {
#ifdef XFOIL_USE_DISPATCH
    xfoil::dispatch::get_ops().ensure_airfoil_inviscid(af);
#else
    ensure_airfoil_inviscid(af);
#endif
}

inline PolarPoint cli_solve_alpha(SolverState& st, const AirfoilData& af, float a, int itmax) {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::get_ops().solve_alpha(st, af, a, itmax, nullptr);
#else
    return solve_alpha(st, af, a, itmax);
#endif
}

inline PolarPoint cli_solve_cl(SolverState& st, const AirfoilData& af, float cl, int itmax) {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::get_ops().solve_cl(st, af, cl, itmax);
#else
    return solve_cl(st, af, cl, itmax);
#endif
}

inline std::vector<std::vector<PolarPoint>>
cli_solve_batch_cpu(std::vector<AirfoilData>& airfoils, const std::vector<PolarJob>& jobs, int threads) {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::get_ops().solve_batch_cpu(airfoils, jobs, threads, true);
#else
    return solve_batch_cpu(airfoils, jobs, threads, true);
#endif
}

inline const char* cli_isa_name() {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::active_isa_name();
#else
    return "native";
#endif
}

inline int cli_default_threads() {
#ifdef XFOIL_USE_DISPATCH
    return xfoil::dispatch::default_cpu_threads();
#else
    return cuda::cuda_default_threads();
#endif
}

std::string trim(const std::string& s) {
    size_t start = 0;
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB && static_cast<unsigned char>(s[2]) == 0xBF) {
        start = 3;
    }
    size_t a = s.find_first_not_of(" \t\r\n", start);
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string upper_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

bool split_cmd(const std::string& line, std::string& cmd, std::string& rest) {
    std::string t = trim(line);
    if (t.empty()) { cmd.clear(); rest.clear(); return false; }
    size_t sp = t.find_first_of(" \t");
    if (sp == std::string::npos) {
        cmd = upper_str(t);
        rest.clear();
    } else {
        cmd = upper_str(t.substr(0, sp));
        rest = trim(t.substr(sp + 1));
    }
    return true;
}

std::vector<float> parse_floats(const std::string& s) {
    std::vector<float> v;
    std::istringstream iss(s);
    float x = 0.0f;
    while (iss >> x) v.push_back(x);
    return v;
}

bool read_line(std::istream& in, std::string& line) {
    if (!std::getline(in, line)) return false;
    return true;
}

// Copy buffer airfoil xb,yb directly to current x,y (matching MIT XFOIL GDES EXEC)
void copy_buffer_to_current(AirfoilData& af) {
    if (af.nb < 3) return;
    af.n = std::min(af.nb, IQX);
    for (int i = 1; i <= af.n; ++i) {
        af.x[i] = af.xb[i];
        af.y[i] = af.yb[i];
    }
    scalc(af.x, af.y, af.s, af.n);
    segspl(af.x, af.xp, af.s, af.n);
    segspl(af.y, af.yp, af.s, af.n);
    lefind(af.sle, af.x, af.xp, af.y, af.yp, af.s, af.n);
    af.xle = seval(af.sle, af.x, af.xp, af.s, af.n);
    af.yle = seval(af.sle, af.y, af.yp, af.s, af.n);
    af.xte = 0.5f * (af.x[1] + af.x[af.n]);
    af.yte = 0.5f * (af.y[1] + af.y[af.n]);
    af.chord = std::sqrt((af.xte - af.xle) * (af.xte - af.xle) + (af.yte - af.yle) * (af.yte - af.yle));
    af.xof = af.xbf;
    af.yof = af.ybf;
    af.lflap = af.lbflap;
    tecalc(af);
    ncalc(af.x, af.y, af.s, af.n, af.nx, af.ny);
    apcalc(af);
    af.lgamu = af.lqaij = af.ladij = false;
}

struct PolarAccum {
    bool active = false;
    std::string polar_file;
    std::string dump_file;
    FILE* fp = nullptr;

    void close() {
        if (fp) { std::fclose(fp); fp = nullptr; }
        active = false;
    }

    void open(const std::string& pfile, const std::string& dfile,
              const AirfoilData& af, const PolarConfig& cfg) {
        close();
        polar_file = pfile;
        dump_file = dfile;
        active = true;
        if (!polar_file.empty()) {
            fp = std::fopen(polar_file.c_str(), "w");
            if (fp) {
                std::fprintf(fp, "\n");
                std::fprintf(fp, "       XFOIL-TURBO 1.0.0 (Yuntu Aviation)   Version 6.99-exact\n");
                std::fprintf(fp, "\n");
                std::fprintf(fp, " Calculated polar for: %-32s\n", af.name.c_str());
                std::fprintf(fp, "\n");
                std::fprintf(fp, " %d %d Reynolds number %-10s  Mach number %-10s\n",
                             cfg.retyp, cfg.matyp,
                             cfg.retyp == 1 ? "fixed" : (cfg.retyp == 2 ? "1/sqrt(CL)" : "1/CL"),
                             cfg.matyp == 1 ? "fixed" : "1/sqrt(CL)");
                std::fprintf(fp, "\n");
                std::fprintf(fp, " xtrf =  %6.3f (top)       %6.3f (bottom)\n", cfg.xstrip[0], cfg.xstrip[1]);
                std::fprintf(fp, " Mach =  %6.3f     Re =  %8.3f e 6     Ncrit =  %6.3f\n",
                             cfg.minf1, cfg.reinf1 * 1e-6f, cfg.acrit[0]);
                std::fprintf(fp, "\n");
                std::fprintf(fp, "   alpha    CL        CD       CDp       CM     Top_Xtr  Bot_Xtr\n");
                std::fprintf(fp, "  ------ -------- --------- --------- -------- -------- --------\n");
                std::fflush(fp);
            }
        }
    }

    void record(const PolarPoint& pt) {
        if (!active || !pt.converged || !fp) return;
        std::fprintf(fp, " %7.3f %8.4f %9.5f %9.5f %8.4f %8.4f %8.4f\n",
                     pt.alpha_deg, pt.cl, pt.cd, pt.cdp, pt.cm, pt.top_xtr, pt.bot_xtr);
        std::fflush(fp);
    }

    ~PolarAccum() { close(); }
};

void print_point(const PolarPoint& pt) {
    std::printf("  a = %7.3f  CL = %7.4f  CD = %8.5f  CDp = %8.5f  CM = %7.4f  TopXtr = %6.4f  BotXtr = %6.4f  it=%d %s\n",
                pt.alpha_deg, pt.cl, pt.cd, pt.cdp, pt.cm, pt.top_xtr, pt.bot_xtr,
                pt.iters, pt.converged ? "CONV" : "NOT_CONV");
}

void run_plop(std::istream& in) {
    std::string line;
    while (read_line(in, line)) {
        if (trim(line).empty()) break;
    }
}

void run_ppar(std::istream& in, AirfoilData& af, PanelParams& pp, bool& geom_dirty) {
    std::string line;
    bool changed = false;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);
        if (cmd == "N") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { pp.npan = std::max(20, std::min(IQX - 2, static_cast<int>(std::lround(vals[0])))); changed = true; }
        } else if (cmd == "P") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { pp.cvpar = vals[0]; changed = true; }
        } else if (cmd == "T") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { pp.cterat = vals[0]; changed = true; }
        } else if (cmd == "R") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { pp.ctrrat = vals[0]; changed = true; }
        } else if (cmd == "XT") {
            if (vals.size() < 2 && read_line(in, line)) {
                auto v2 = parse_floats(line);
                vals.insert(vals.end(), v2.begin(), v2.end());
            }
            if (vals.size() >= 2) { pp.xsref1 = vals[0]; pp.xsref2 = vals[1]; changed = true; }
        } else if (cmd == "XB") {
            if (vals.size() < 2 && read_line(in, line)) {
                auto v2 = parse_floats(line);
                vals.insert(vals.end(), v2.begin(), v2.end());
            }
            if (vals.size() >= 2) { pp.xpref1 = vals[0]; pp.xpref2 = vals[1]; changed = true; }
        }
    }
    if (changed && af.nb >= 3) {
        pangen(af, pp);
        geom_dirty = true;
    }
}

void run_gdes(std::istream& in, AirfoilData& af, const PanelParams& pp, bool& geom_dirty) {
    std::string line;
    bool buf_changed = false;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);

        if (cmd.rfind("FLAP", 0) == 0) {
            float xh = 0.7f, yh = 0.0f, deg = 0.0f;
            if (vals.size() >= 3) {
                xh = vals[0]; yh = vals[1]; deg = vals[2];
            } else {
                if (vals.size() >= 1) xh = vals[0];
                else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) xh = v[0]; }
                if (vals.size() >= 2) yh = vals[1];
                else if (read_line(in, line)) {
                    auto v = parse_floats(line);
                    if (!v.empty()) {
                        if (v[0] == 999.0f) {
                            // Relative y/t hinge position (MIT XFOIL convention: 999 -> prompt rel y/t)
                            if (read_line(in, line)) {
                                auto vr = parse_floats(line);
                                float ry = vr.empty() ? 0.5f : vr[0];
                                float tops = af.sb[1] + (af.xb[1] - xh);
                                float bots = af.sb[af.nb] - (af.xb[af.nb] - xh);
                                sinvrt(tops, xh, af.xb, af.xbp, af.sb, af.nb);
                                sinvrt(bots, xh, af.xb, af.xbp, af.sb, af.nb);
                                float yt = seval(tops, af.yb, af.ybp, af.sb, af.nb);
                                float yb = seval(bots, af.yb, af.ybp, af.sb, af.nb);
                                yh = yb + ry * (yt - yb);
                            }
                        } else {
                            yh = v[0];
                        }
                    }
                }
                if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) deg = v[0]; }
            }
            if (!gdes_flap(af, xh, yh, deg, false, pp)) std::printf("Too many points. Airfoil unchanged.\n");
            buf_changed = true;
        } else if (cmd.rfind("TGAP", 0) == 0) {
            float doc = 0.0f, blend = 0.8f;
            if (vals.size() >= 1) doc = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) doc = v[0]; }
            if (vals.size() >= 2) blend = vals[1];
            else if (vals.size() < 2 && read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) blend = v[0]; }
            gdes_tgap(af, doc, blend, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("LERA", 0) == 0) {
            float rfac = 1.0f, doc = 1.0f;
            if (vals.size() >= 1) rfac = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) rfac = v[0]; }
            if (vals.size() >= 2) doc = vals[1];
            else if (vals.size() < 2 && read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) doc = v[0]; }
            gdes_lerad(af, rfac, doc, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("TSET", 0) == 0) {
            float th = -1.0f, cm = -1.0f;
            if (vals.size() >= 1) th = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) th = v[0]; }
            if (vals.size() >= 2) cm = vals[1];
            else if (vals.size() < 2 && read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) cm = v[0]; }
            gdes_tset(af, th, cm, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("TFAC", 0) == 0) {
            float tf = 1.0f, cf = 1.0f;
            if (vals.size() >= 1) tf = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) tf = v[0]; }
            if (vals.size() >= 2) cf = vals[1];
            else if (vals.size() < 2 && read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) cf = v[0]; }
            gdes_camb_thick(af, tf, cf, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("SCAL", 0) == 0) {
            float xf = 1.0f, yf = 1.0f;
            if (vals.size() >= 2) { xf = vals[0]; yf = vals[1]; }
            else if (vals.size() == 1) { xf = yf = vals[0]; }
            else if (read_line(in, line)) {
                auto v = parse_floats(line);
                if (v.size() >= 2) { xf = v[0]; yf = v[1]; }
                else if (v.size() == 1) { xf = yf = v[0]; }
            }
            gdes_scale(af, xf, yf, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("NORM", 0) == 0) {
            gdes_norm(af, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("ADEG", 0) == 0 || cmd.rfind("ROTA", 0) == 0) {
            float deg = 0.0f;
            if (!vals.empty()) deg = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) deg = v[0]; }
            gdes_rotate(af, deg, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("DERO", 0) == 0) {
            gdes_dero(af, false, pp);
            buf_changed = true;
        } else if (cmd.rfind("CADD", 0) == 0) {
            float atol = -1.0f, x1 = -1e9f, x2 = 1e9f;
            int ispl = 1;
            if (vals.size() >= 1) atol = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) atol = v[0]; }
            if (vals.size() >= 2) ispl = static_cast<int>(std::lround(vals[1]));
            else if (vals.size() < 2 && read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) ispl = static_cast<int>(std::lround(v[0])); }
            if (vals.size() >= 4) { x1 = vals[2]; x2 = vals[3]; }
            else if (vals.size() < 4 && read_line(in, line)) {
                auto v = parse_floats(line);
                if (v.size() >= 2) { x1 = v[0]; x2 = v[1]; }
            }
            int added = gdes_cadd(af, atol, ispl, x1, x2, false, pp);
            std::printf("  GDES CADD: added %d points (nb=%d)\n", added, af.nb);
            buf_changed = true;
        } else if (cmd.rfind("EXEC", 0) == 0) {
            copy_buffer_to_current(af);
            buf_changed = false;
            geom_dirty = true;
        }
    }
    if (buf_changed) {
        copy_buffer_to_current(af);
        geom_dirty = true;
    }
}

void run_qdes(std::istream& in, AirfoilData& af, const PolarConfig& cfg, bool& geom_dirty) {
    cli_ensure_inviscid(af);
    float adeg = 0.0f;
    int iq1 = std::max(2, af.n / 8), iq2 = std::min(af.n - 1, af.n / 3);
    std::vector<float> qspec(af.n + 2, 0.0f);
    auto init_qspec = [&]() {
        float alfa = adeg * DTOR_F;
        float ca = std::cos(alfa), sa = std::sin(alfa);
        for (int i = 1; i <= af.n; ++i) qspec[i] = ca * af.gamu[i][0] + sa * af.gamu[i][1];
    };
    init_qspec();

    std::string line;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);
        if (cmd == "A" || cmd.rfind("ALFA", 0) == 0) {
            if (!vals.empty()) adeg = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) adeg = v[0]; }
            init_qspec();
        } else if (cmd.rfind("MARK", 0) == 0) {
            if (vals.size() >= 2) { iq1 = static_cast<int>(vals[0]); iq2 = static_cast<int>(vals[1]); }
        } else if (cmd.rfind("BUMP", 0) == 0) {
            float amp = vals.empty() ? 0.03f : vals[0];
            for (int i = iq1; i <= iq2; ++i) {
                float t = static_cast<float>(i - iq1) / static_cast<float>(std::max(1, iq2 - iq1));
                qspec[i] *= (1.0f + amp * 0.5f * (1.0f - std::cos(2.0f * PI_F * t)));
            }
        } else if (cmd.rfind("SMOO", 0) == 0) {
            std::vector<float> ss(af.n + 2, 0.0f);
            for (int i = 1; i <= af.n; ++i) ss[i] = af.s[i];
            smooq(qspec, ss, iq1, iq2, false);
        } else if (cmd.rfind("EXEC", 0) == 0) {
            int niter = vals.empty() ? 10 : static_cast<int>(vals[0]);
            auto qr = qdes_mixed_inverse(af, adeg, cfg.minf1, iq1, iq2, qspec, niter, false);
            std::printf("  QDES EXEC: conv=%d it=%d dnmax=%.3e dgmax=%.3e CL=%.4f CM=%.4f\n",
                        qr.converged ? 1 : 0, qr.iters, qr.dnmax, qr.dgmax, qr.cl, qr.cm);
            // Update buffer to match
            af.nb = af.n;
            for (int i = 1; i <= af.n; ++i) { af.xb[i] = af.x[i]; af.yb[i] = af.y[i]; }
            scalc(af.xb, af.yb, af.sb, af.nb);
            segspl(af.xb, af.xbp, af.sb, af.nb);
            segspl(af.yb, af.ybp, af.sb, af.nb);
            geom_dirty = true;
        }
    }
}

void run_mdes(std::istream& in, AirfoilData& af, const PanelParams& pp, const PolarConfig& cfg, bool& geom_dirty) {
    MdesSession mdes;
    float adeg = 0.0f;
    mdes.init(af, adeg, cfg.minf1);

    std::string line;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);
        if (cmd == "A" || cmd.rfind("ALFA", 0) == 0) {
            if (!vals.empty()) adeg = vals[0];
            else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) adeg = v[0]; }
            mdes.init(af, adeg, cfg.minf1);
        } else if (cmd.rfind("FILT", 0) == 0) {
            double ff = vals.empty() ? 1.0 : static_cast<double>(vals[0]);
            mdes.cnfilt(ff);
        } else if (cmd.rfind("PERT", 0) == 0) {
            int mode = 2; double dr = 0.0, di = 0.0;
            if (vals.size() >= 3) { mode = static_cast<int>(vals[0]); dr = vals[1]; di = vals[2]; }
            else {
                if (vals.size() >= 1) mode = static_cast<int>(vals[0]);
                else if (read_line(in, line)) { auto v = parse_floats(line); if (!v.empty()) mode = static_cast<int>(v[0]); }
                if (vals.size() >= 3) { dr = vals[1]; di = vals[2]; }
                else if (read_line(in, line)) {
                    auto v = parse_floats(line);
                    if (v.size() >= 1) dr = v[0];
                    if (v.size() >= 2) di = v[1];
                }
            }
            mdes.perturb_cn(mode, dr, di);
        } else if (cmd.rfind("EXEC", 0) == 0) {
            bool ok = mdes.mapgen(af, 0.0, true, pp);
            std::printf("  MDES EXEC: conv=%d nb=%d n=%d\n", ok ? 1 : 0, af.nb, af.n);
            geom_dirty = true;
        }
    }
}

void run_vpar(std::istream& in, PolarConfig& cfg, SolverState& st) {
    std::string line;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);
        if (cmd == "N") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { cfg.acrit[0] = cfg.acrit[1] = vals[0]; st.acrit[0] = st.acrit[1] = vals[0]; }
        } else if (cmd.rfind("XTR", 0) == 0) {
            if (vals.size() < 2 && read_line(in, line)) {
                auto v2 = parse_floats(line);
                vals.insert(vals.end(), v2.begin(), v2.end());
            }
            if (vals.size() >= 1) { cfg.xstrip[0] = st.xstrip[0] = vals[0]; }
            if (vals.size() >= 2) { cfg.xstrip[1] = st.xstrip[1] = vals[1]; }
        } else if (cmd.rfind("VACC", 0) == 0) {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { cfg.vaccel = st.vaccel = vals[0]; }
        } else if (cmd.rfind("WAKL", 0) == 0) {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) { cfg.waklen = st.waklen = vals[0]; }
        }
    }
}

void run_oper(std::istream& in, AirfoilData& af, PolarConfig& cfg,
              SolverState& st, bool& state_ready, bool& geom_dirty) {
    auto sync_state = [&]() {
        if (geom_dirty || !state_ready) {
            cli_ensure_inviscid(af);
            init_solver_state(st, af, cfg);
            geom_dirty = false;
            state_ready = true;
        }
    };
    sync_state();

    PolarAccum pacc;
    std::string line;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) break;
        auto vals = parse_floats(rest);

        if (cmd.rfind("VISC", 0) == 0 || cmd == "V") {
            if (!vals.empty()) {
                cfg.lvisc = true;
                cfg.reinf1 = vals[0];
            } else {
                cfg.lvisc = !cfg.lvisc;
            }
            st.lvisc = cfg.lvisc;
            st.reinf1 = cfg.reinf1;
            st.lvconv = false;
            mrcl(st, 1.0f, st.minf_cl, st.reinf_cl);
            comset(st);
        } else if (cmd == "RE") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) {
                cfg.reinf1 = st.reinf1 = vals[0];
                st.lvconv = false;
                mrcl(st, 1.0f, st.minf_cl, st.reinf_cl);
                comset(st);
            }
        } else if (cmd.rfind("MACH", 0) == 0 || cmd == "M") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) {
                cfg.minf1 = st.minf1 = vals[0];
                st.lvconv = false;
                mrcl(st, 1.0f, st.minf_cl, st.reinf_cl);
                comset(st);
            }
        } else if (cmd.rfind("TYPE", 0) == 0) {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) {
                int t = static_cast<int>(std::lround(vals[0]));
                if (t == 1) { cfg.retyp = 1; cfg.matyp = 1; }
                else if (t == 2) { cfg.retyp = 2; cfg.matyp = 2; }
                else if (t == 3) { cfg.retyp = 3; cfg.matyp = 1; }
                st.retyp = cfg.retyp;
                st.matyp = cfg.matyp;
                st.lvconv = false;
            }
        } else if (cmd.rfind("ITER", 0) == 0) {
            if (!vals.empty()) cfg.itmax = std::max(1, static_cast<int>(std::lround(vals[0])));
            else cfg.itmax = 100;
        } else if (cmd.rfind("INIT", 0) == 0) {
            st.lblini = false;
            st.lipan = false;
            st.lvconv = false;
        } else if (cmd.rfind("VPAR", 0) == 0) {
            run_vpar(in, cfg, st);
        } else if (cmd.rfind("PACC", 0) == 0) {
            if (pacc.active) {
                pacc.close();
            } else {
                std::string pfile, dfile;
                if (!rest.empty()) {
                    std::istringstream iss(rest);
                    iss >> pfile >> dfile;
                } else {
                    if (read_line(in, line)) pfile = trim(line);
                    if (read_line(in, line)) dfile = trim(line);
                }
                pacc.open(pfile, dfile, af, cfg);
            }
        } else if (cmd == "A" || cmd.rfind("ALFA", 0) == 0) {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) {
                sync_state();
                auto pt = cli_solve_alpha(st, af, vals[0], cfg.itmax);
                print_point(pt);
                pacc.record(pt);
            }
        } else if (cmd == "C" || cmd == "CL") {
            if (vals.empty() && read_line(in, line)) vals = parse_floats(line);
            if (!vals.empty()) {
                sync_state();
                auto pt = cli_solve_cl(st, af, vals[0], cfg.itmax);
                print_point(pt);
                pacc.record(pt);
            }
        } else if (cmd.rfind("ASEQ", 0) == 0) {
            while (vals.size() < 3 && read_line(in, line)) {
                auto v2 = parse_floats(line);
                vals.insert(vals.end(), v2.begin(), v2.end());
            }
            if (vals.size() >= 3 && std::fabs(vals[2]) > 1e-7f) {
                sync_state();
                float a1 = vals[0], a2 = vals[1], da = vals[2];
                if ((a2 > a1 && da < 0) || (a2 < a1 && da > 0)) da = -da;
                int npts = static_cast<int>(std::floor((a2 - a1) / da + 1.0001f));
                for (int k = 0; k < npts; ++k) {
                    float a = a1 + k * da;
                    auto pt = cli_solve_alpha(st, af, a, cfg.itmax);
                    print_point(pt);
                    pacc.record(pt);
                }
            }
        } else if (cmd.rfind("CSEQ", 0) == 0) {
            while (vals.size() < 3 && read_line(in, line)) {
                auto v2 = parse_floats(line);
                vals.insert(vals.end(), v2.begin(), v2.end());
            }
            if (vals.size() >= 3 && std::fabs(vals[2]) > 1e-7f) {
                sync_state();
                float c1 = vals[0], c2 = vals[1], dc = vals[2];
                if ((c2 > c1 && dc < 0) || (c2 < c1 && dc > 0)) dc = -dc;
                int npts = static_cast<int>(std::floor((c2 - c1) / dc + 1.0001f));
                for (int k = 0; k < npts; ++k) {
                    float c = c1 + k * dc;
                    auto pt = cli_solve_cl(st, af, c, cfg.itmax);
                    print_point(pt);
                    pacc.record(pt);
                }
            }
        } else if (cmd.rfind("DUMP", 0) == 0) {
            std::string fn = rest;
            if (fn.empty() && read_line(in, line)) fn = trim(line);
            if (!fn.empty()) write_dump_file(st, af, fn);
        } else if (cmd.rfind("CPWR", 0) == 0) {
            std::string fn = rest;
            if (fn.empty() && read_line(in, line)) fn = trim(line);
            if (!fn.empty()) write_cpwr_file(st, af, fn);
        } else if (cmd.rfind("FNEW", 0) == 0) {
            if (vals.size() >= 2) { af.xof = vals[0]; af.yof = vals[1]; af.lflap = true; }
            else if (vals.size() == 1) { af.xof = vals[0]; af.yof = -999.0f; af.lflap = true; }
            else {
                if (read_line(in, line)) {
                    auto v = parse_floats(line);
                    if (v.size() >= 1) af.xof = v[0];
                    if (v.size() >= 2) af.yof = v[1]; else af.yof = -999.0f;
                    af.lflap = true;
                }
            }
        } else if (cmd.rfind("FMOM", 0) == 0) {
            sync_state();
            float xof = af.lflap ? af.xof : 0.7f;
            float yof = af.lflap ? af.yof : -999.0f;
            auto hr = calc_mhinge(st, af, xof, yof);
            std::printf("  Flap hinge (%.4f, %.4f): HMOM = %9.6f  HFX = %9.6f  HFY = %9.6f\n",
                        hr.xof, hr.yof, hr.hmom, hr.hfx, hr.hfy);
        } else if (cmd.rfind("CPMN", 0) == 0) {
            sync_state();
            float cpmni = 1e9f, xcpmni = 0.0f, cpmnv = 1e9f, xcpmnv = 0.0f;
            for (int i = 1; i <= st.n; ++i) {
                if (st.cpi[i] < cpmni) { cpmni = st.cpi[i]; xcpmni = st.x[i]; }
                if (st.cpv[i] < cpmnv) { cpmnv = st.cpv[i]; xcpmnv = st.x[i]; }
            }
            std::printf("  Minimum Inviscid Cp = %8.4f at x = %8.4f\n", cpmni, xcpmni);
            if (st.lvisc) std::printf("  Minimum Viscous  Cp = %8.4f at x = %8.4f\n", cpmnv, xcpmnv);
        } else if (cmd.rfind("PDEL", 0) == 0 || cmd.rfind("PLIS", 0) == 0 ||
                   cmd.rfind("PSUM", 0) == 0 || cmd.rfind("CINC", 0) == 0 ||
                   cmd.rfind("HINC", 0) == 0) {
            // Accepted for drop-in compatibility with MIT XFOIL single-session scripts
        }
    }
}

int run_interactive(std::istream& in) {
    auto af = std::make_unique<AirfoilData>();
    auto st = std::make_unique<SolverState>();
    PanelParams pp;
    PolarConfig cfg;
    cfg.lvisc = false; // MIT XFOIL starts inviscid until VISC is entered!
    bool state_ready = false;
    bool geom_dirty = true;

    std::string line;
    while (read_line(in, line)) {
        std::string cmd, rest;
        if (!split_cmd(line, cmd, rest)) continue;
        if (cmd == "QUIT" || cmd == "Q") break;

        if (cmd.rfind("PLOP", 0) == 0) {
            run_plop(in);
        } else if (cmd.rfind("NACA", 0) == 0) {
            std::string code = rest;
            if (code.empty() && read_line(in, line)) code = trim(line);
            if (!code.empty()) {
                int ides = std::atoi(code.c_str());
                if (generate_naca(*af, ides, pp)) {
                    geom_dirty = true;
                    state_ready = false;
                    std::printf("Generated %s (N=%d)\n", af->name.c_str(), af->n);
                } else {
                    std::fprintf(stderr, "Invalid NACA code: %s\n", code.c_str());
                }
            }
        } else if (cmd.rfind("LOAD", 0) == 0) {
            std::string fn = rest;
            if (fn.empty() && read_line(in, line)) fn = trim(line);
            if (!fn.empty()) {
                if (load_airfoil_file(*af, fn, pp, false)) {
                    geom_dirty = true;
                    state_ready = false;
                    std::printf("Loaded %s (N=%d)\n", af->name.c_str(), af->n);
                } else {
                    std::fprintf(stderr, "Failed to load: %s\n", fn.c_str());
                }
            }
        } else if (cmd.rfind("SAVE", 0) == 0) {
            std::string fn = rest;
            if (fn.empty() && read_line(in, line)) fn = trim(line);
            if (!fn.empty()) save_airfoil_file(*af, fn, false);
        } else if (cmd.rfind("PSAV", 0) == 0) {
            std::string fn = rest;
            if (fn.empty() && read_line(in, line)) fn = trim(line);
            if (!fn.empty()) save_airfoil_file(*af, fn, true);
        } else if (cmd.rfind("NORM", 0) == 0) {
            if (af->nb >= 3) {
                gdes_norm(*af, true, pp);
                geom_dirty = true;
                state_ready = false;
            }
        } else if (cmd.rfind("PANE", 0) == 0) {
            if (af->nb >= 3) {
                pangen(*af, pp);
                geom_dirty = true;
                state_ready = false;
            }
        } else if (cmd.rfind("PPAR", 0) == 0) {
            run_ppar(in, *af, pp, geom_dirty);
        } else if (cmd.rfind("GDES", 0) == 0) {
            run_gdes(in, *af, pp, geom_dirty);
        } else if (cmd.rfind("QDES", 0) == 0) {
            run_qdes(in, *af, cfg, geom_dirty);
        } else if (cmd.rfind("MDES", 0) == 0) {
            run_mdes(in, *af, pp, cfg, geom_dirty);
        } else if (cmd.rfind("OPER", 0) == 0) {
            if (af->n >= 3) {
                run_oper(in, *af, cfg, *st, state_ready, geom_dirty);
            } else {
                std::fprintf(stderr, "No airfoil loaded before OPER.\n");
            }
        }
    }
    return 0;
}

int run_bench_cli(int argc, char** argv) {
    std::string backend = "hybrid";
    int n_polars = 16384;
    int n_airfoils = 1;
    int naca = 2412;
    float a1 = 0.0f, a2 = 10.0f, da = 0.5f;
    int threads = 0;       // 0 = auto-detect host CPU threads
    double cpu_frac = 0.0; // 0.0 = auto-tune for host CPU + GPU

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--polars" && i + 1 < argc) n_polars = std::atoi(argv[++i]);
        else if (a == "--airfoils" && i + 1 < argc) n_airfoils = std::atoi(argv[++i]);
        else if (a == "--naca" && i + 1 < argc) naca = std::atoi(argv[++i]);
        else if (a == "--a1" && i + 1 < argc) a1 = std::strtof(argv[++i], nullptr);
        else if (a == "--a2" && i + 1 < argc) a2 = std::strtof(argv[++i], nullptr);
        else if (a == "--da" && i + 1 < argc) da = std::strtof(argv[++i], nullptr);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--cpu-frac" && i + 1 < argc) cpu_frac = std::atof(argv[++i]);
    }

    std::vector<AirfoilData> airfoils(n_airfoils);
    for (int a = 0; a < n_airfoils; ++a) {
        if (n_airfoils == 1) {
            generate_naca(airfoils[a], naca);
        } else {
            int m = (a % 5);
            int p = 2 + ((a / 5) % 4);
            int t = 10 + ((a / 20) % 7) * 2;
            generate_naca(airfoils[a], m * 1000 + p * 100 + t);
        }
    }

    std::vector<float> alphas;
    int npts = static_cast<int>(std::floor((a2 - a1) / da + 1.0001f));
    for (int k = 0; k < npts; ++k) alphas.push_back(a1 + k * da);

    std::vector<PolarJob> jobs(n_polars);
    for (int j = 0; j < n_polars; ++j) {
        jobs[j].airfoil_idx = j % n_airfoils;
        jobs[j].cfg.reinf1 = 3.0e5f + (5.7e6f * static_cast<float>(j % 64)) / 63.0f;
        jobs[j].cfg.minf1  = 0.30f * static_cast<float>((j / 64) % 8) / 7.0f;
        jobs[j].cfg.acrit[0] = jobs[j].cfg.acrit[1] = 6.0f + 6.0f * static_cast<float>((j / 512) % 4) / 3.0f;
        jobs[j].cfg.itmax = 100;
        jobs[j].alphas_deg = alphas;
    }

    // Warm up GPU runtime once if gpu/hybrid (smoothly falls back to CPU if unavailable!)
    if (backend == "gpu" || backend == "hybrid") {
        auto& rt = cuda::CudaRuntime::instance();
        if (!rt.ready) {
            std::fprintf(stderr, "Note: CUDA unavailable (%s); falling back to multi-core %s CPU.\n",
                         rt.last_error.c_str(), cli_isa_name());
        }
    }

    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now();
    cuda::GpuBenchStats st{};
    std::vector<std::vector<PolarPoint>> res;
    if (backend == "cpu") {
        res = cli_solve_batch_cpu(airfoils, jobs, threads);
        st.total_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    } else if (backend == "gpu") {
        res = cuda::solve_batch_gpu(airfoils, jobs, &st, 0);
    } else {
        res = cuda::solve_batch_hybrid(airfoils, jobs, &st, 0, cpu_frac, threads);
    }
    double wall_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    long long tot = 0, conv = 0;
    for (const auto& pol : res) {
        for (const auto& pt : pol) { ++tot; if (pt.converged) ++conv; }
    }
    double rate = static_cast<double>(tot) / (wall_ms * 1e-3);
    std::printf("BENCH backend=%s airfoils=%d polars=%d alphas=%lld conv=%lld/%lld wall_ms=%.2f alpha_per_s=%.1f\n",
                backend.c_str(), n_airfoils, n_polars, tot, conv, tot, wall_ms, rate);
    if (backend != "cpu") {
        std::printf("  prep=%.1fms h2d=%.1fms gpu=%.1fms cpu=%.1fms d2h=%.1fms\n",
                    st.cpu_prep_ms, st.h2d_ms, st.gpu_exec_ms, st.cpu_exec_ms, st.d2h_ms);
    }
    return 0;
}

int run_batch_csv(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: xfoil_turbo --batch <in.csv> <out.csv> [--backend cpu|gpu|hybrid] [--threads T]\n");
        return 1;
    }
    std::string in_path = argv[2], out_path = argv[3];
    std::string backend = "hybrid";
    int threads = 0; // 0 = auto-detect host CPU threads
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
    }

    std::ifstream ifs(in_path);
    if (!ifs) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }

    std::vector<AirfoilData> airfoils;
    std::map<std::string, int> af_map;
    std::vector<PolarJob> jobs;
    std::string line;
    while (std::getline(ifs, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        // Skip header line
        std::string u = upper_str(line);
        if (u.rfind("AIRFOIL", 0) == 0) continue;

        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) cols.push_back(trim(cell));
        if (cols.size() < 7) continue;

        std::string af_key = cols[0];
        int af_idx = -1;
        auto it = af_map.find(af_key);
        if (it == af_map.end()) {
            AirfoilData af;
            std::string uk = upper_str(af_key);
            bool ok = false;
            if (uk.rfind("NACA", 0) == 0) {
                int ides = std::atoi(trim(uk.substr(4)).c_str());
                ok = generate_naca(af, ides);
            } else {
                ok = load_airfoil_file(af, af_key, PanelParams{}, true);
            }
            if (!ok) { std::fprintf(stderr, "Skipping invalid airfoil: %s\n", af_key.c_str()); continue; }
            af_idx = static_cast<int>(airfoils.size());
            airfoils.push_back(std::move(af));
            af_map[af_key] = af_idx;
        } else {
            af_idx = it->second;
        }

        PolarJob job;
        job.airfoil_idx = af_idx;
        job.cfg.reinf1 = std::strtof(cols[1].c_str(), nullptr);
        job.cfg.minf1  = std::strtof(cols[2].c_str(), nullptr);
        job.cfg.acrit[0] = job.cfg.acrit[1] = std::strtof(cols[3].c_str(), nullptr);
        float a1 = std::strtof(cols[4].c_str(), nullptr);
        float a2 = std::strtof(cols[5].c_str(), nullptr);
        float da = std::strtof(cols[6].c_str(), nullptr);
        if (cols.size() > 7 && !cols[7].empty()) job.cfg.retyp = std::atoi(cols[7].c_str());
        if (cols.size() > 8 && !cols[8].empty()) job.cfg.xstrip[0] = std::strtof(cols[8].c_str(), nullptr);
        if (cols.size() > 9 && !cols[9].empty()) job.cfg.xstrip[1] = std::strtof(cols[9].c_str(), nullptr);
        if (cols.size() > 10 && !cols[10].empty()) job.cfg.itmax = std::atoi(cols[10].c_str());
        if (std::fabs(da) > 1e-7f) {
            if ((a2 > a1 && da < 0) || (a2 < a1 && da > 0)) da = -da;
            int npts = static_cast<int>(std::floor((a2 - a1) / da + 1.0001f));
            for (int k = 0; k < npts; ++k) job.alphas_deg.push_back(a1 + k * da);
        }
        jobs.push_back(std::move(job));
    }

    std::vector<std::vector<PolarPoint>> res;
    if (backend == "cpu") res = cli_solve_batch_cpu(airfoils, jobs, threads);
    else if (backend == "gpu") res = cuda::solve_batch_gpu(airfoils, jobs, nullptr, 0);
    else res = cuda::solve_batch_hybrid(airfoils, jobs, nullptr, 0, 0.0, threads);

    FILE* fp = std::fopen(out_path.c_str(), "w");
    if (!fp) { std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str()); return 1; }
    std::fprintf(fp, "job_id,airfoil,re,mach,ncrit,alpha,cl,cd,cdp,cm,top_xtr,bot_xtr,iters,converged\n");
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto& job = jobs[j];
        const auto& af = airfoils[job.airfoil_idx];
        for (const auto& pt : res[j]) {
            std::fprintf(fp, "%zu,%s,%.1f,%.4f,%.2f,%.4f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%d,%d\n",
                         j, af.name.c_str(), job.cfg.reinf1, job.cfg.minf1, job.cfg.acrit[0],
                         pt.alpha_deg, pt.cl, pt.cd, pt.cdp, pt.cm, pt.top_xtr, pt.bot_xtr,
                         pt.iters, pt.converged ? 1 : 0);
        }
    }
    std::fclose(fp);
    std::printf("Batch complete: %zu polars written to %s\n", jobs.size(), out_path.c_str());
    return 0;
}

void print_info() {
    std::printf("%s\n", XT_VERSION_STR);
    std::printf("  CPU ISA     : %s (auto-dispatched; override via XFOIL_CPU_ISA=avx512|avx2|base)\n", cli_isa_name());
    std::printf("  CPU Threads : %d\n", cli_default_threads());
    auto& rt = cuda::CudaRuntime::instance();
    if (rt.ready) {
        int ht = 0, ws = 0; double cf = 0.0;
        cuda::auto_tune_hybrid(rt, ht, cf, ws);
        std::printf("  CUDA GPU    : %s (sm_%d%d, %d SMs, module=%s)\n",
                    rt.dev_name, rt.cc_major, rt.cc_minor, rt.sm_count, rt.kernel_source.c_str());
        std::printf("  GPU SMEM    : blsys<=%d B, lu<=%d B (default=%d B, optin=%d B)\n",
                    rt.max_blsys_smem, rt.max_lu_smem, rt.smem_default, rt.smem_optin);
        std::printf("  Hybrid Auto : cpu_threads=%d, cpu_frac=%.3f, gpu_slots=%d\n", ht, cf, ws);
    } else {
        std::printf("  CUDA GPU    : unavailable (%s) -> CPU mode active\n", rt.last_error.c_str());
    }
}

void print_help() {
    std::printf(
        "%s\n"
        "Usage:\n"
        "  xfoil_turbo                             Interactive / stdin-scripted XFOIL CLI\n"
        "  xfoil_turbo --info                      Show detected CPU ISA, threads, and CUDA GPU\n"
        "  xfoil_turbo --batch <in.csv> <out.csv>  High-throughput CSV polar batch\n"
        "              [--backend cpu|gpu|hybrid] [--threads T]\n"
        "  xfoil_turbo --bench [--backend cpu|gpu|hybrid] [--polars N] [--airfoils M]\n"
        "              [--naca 2412] [--a1 0] [--a2 10] [--da 0.5] [--threads T]\n",
        XT_VERSION_STR
    );
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2) {
        std::string arg = argv[1];
        if (arg == "--help" || arg == "-h") { print_help(); return 0; }
        if (arg == "--info" || arg == "--version" || arg == "-v") { print_info(); return 0; }
        if (arg == "--bench") return run_bench_cli(argc, argv);
        if (arg == "--batch") return run_batch_csv(argc, argv);
    }
    return run_interactive(std::cin);
}
