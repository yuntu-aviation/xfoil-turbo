#include "../src/xfoil_cuda.hpp"
#include <cstdio>
#include <cmath>
#include <chrono>

using namespace xfoil;
using clk = std::chrono::high_resolution_clock;

int main(int argc, char** argv) {
    bool gold_only = (argc > 1 && std::string(argv[1]) == "--gold");
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    auto& rt = cuda::CudaRuntime::instance();
    if (!rt.ready) {
        std::fprintf(stderr, "CUDA init FAILED: %s\n", rt.last_error.c_str());
        return 1;
    }
    std::printf("CUDA Ready: %s (sm_%d%d)\n", rt.dev_name, rt.cc_major, rt.cc_minor);

    // 1. Accuracy verification on all 7 alpha-sweep gold cases (GPU vs CPU!)
    std::vector<AirfoilData> gold_afs(5);
    generate_naca(gold_afs[0], 12);
    generate_naca(gold_afs[1], 2412);
    generate_naca(gold_afs[2], 4415);
    generate_naca(gold_afs[3], 23012);
    generate_naca(gold_afs[4], 12);
    gdes_flap(gold_afs[4], 0.75f, 0.0f, 10.0f, true);

    auto make_seq = [](float a0, float a1, float da) {
        std::vector<float> v;
        for (float a = a0; (da > 0 ? a <= a1 + 1e-4f : a >= a1 - 1e-4f); a += da) v.push_back(a);
        return v;
    };

    std::vector<PolarJob> gjobs;
    std::vector<const char*> gnames;
    auto add_case = [&](const char* name, int afi, PolarConfig cfg, std::vector<float> seq) {
        gnames.push_back(name);
        PolarJob j; j.airfoil_idx = afi; j.cfg = cfg; j.alphas_deg = std::move(seq);
        gjobs.push_back(std::move(j));
    };
    { PolarConfig c; c.reinf1 = 1e6f; c.minf1 = 0.0f; add_case("0012_pos", 0, c, make_seq(0, 14, 1)); add_case("0012_neg", 0, c, make_seq(-1, -4, -1)); }
    { PolarConfig c; c.reinf1 = 3e5f; c.minf1 = 0.0f; add_case("2412_pos", 1, c, make_seq(0, 14, 1)); add_case("2412_neg", 1, c, make_seq(-1, -4, -1)); }
    { PolarConfig c; c.reinf1 = 5e5f; c.minf1 = 0.35f; add_case("4415_pos", 2, c, make_seq(0, 12, 1)); add_case("4415_neg", 2, c, make_seq(-1, -4, -1)); }
    { PolarConfig c; c.reinf1 = 3e6f; c.minf1 = 0.50f; add_case("23012_pos", 3, c, make_seq(0, 10, 1)); add_case("23012_neg", 3, c, make_seq(-1, -2, -1)); }
    { PolarConfig c; c.reinf1 = 5e5f; c.minf1 = 0.10f; c.xstrip[0]=0.1f; c.xstrip[1]=0.1f; c.acrit[0]=5.0f; c.acrit[1]=5.0f; add_case("xtr_ncrit5", 0, c, make_seq(0, 10, 2)); }
    { PolarConfig c; c.reinf1 = 5e5f; c.minf1 = 0.20f; c.retyp=2; c.matyp=2; add_case("type2", 1, c, make_seq(2, 10, 2)); }
    { PolarConfig c; c.reinf1 = 1e6f; c.minf1 = 0.0f; add_case("flap10_pos", 4, c, make_seq(0, 8, 2)); add_case("flap10_neg", 4, c, make_seq(-2, -2, -2)); }
    { PolarConfig c; c.reinf1 = 1e5f; c.minf1 = 0.0f; c.idamp = 1; add_case("0012_idamp1", 0, c, make_seq(0, 8, 1)); }

    std::printf("Running CPU gold...\n");
    auto cpu_res = solve_batch_cpu(gold_afs, gjobs, 0, true);
    std::printf("CPU gold done! Running GPU gold...\n");
    cuda::GpuBenchStats st_gold;
    auto gpu_res = cuda::solve_batch_gpu(gold_afs, gjobs, &st_gold);
    std::printf("GPU gold done! (%.1f ms)\n", st_gold.total_ms);

    int tot = 0, conv_g = 0, conv_both = 0, nonfinite = 0;
    float max_dcl = 0, max_dcd = 0, max_dcm = 0, max_dxtr = 0;
    for (size_t j = 0; j < gjobs.size(); ++j) {
        float jcl = 0, jcd = 0, jcm = 0;
        int jc = 0;
        for (size_t k = 0; k < gjobs[j].alphas_deg.size(); ++k) {
            ++tot;
            const auto& cp = cpu_res[j][k];
            const auto& gp = gpu_res[j][k];
            bool fin_c = std::isfinite(cp.cl) && std::isfinite(cp.cd) && std::isfinite(cp.cm) && std::isfinite(cp.top_xtr) && std::isfinite(cp.bot_xtr);
            bool fin_g = std::isfinite(gp.cl) && std::isfinite(gp.cd) && std::isfinite(gp.cm) && std::isfinite(gp.top_xtr) && std::isfinite(gp.bot_xtr);
            if (!fin_c || !fin_g) ++nonfinite;
            if (gp.converged && fin_g) ++conv_g, ++jc;
            if (cp.converged && gp.converged && fin_c && fin_g) {
                ++conv_both;
                jcl = std::max(jcl, std::fabs(cp.cl - gp.cl));
                jcd = std::max(jcd, std::fabs(cp.cd - gp.cd));
                jcm = std::max(jcm, std::fabs(cp.cm - gp.cm));
                max_dxtr = std::max(max_dxtr, std::max(std::fabs(cp.top_xtr - gp.top_xtr), std::fabs(cp.bot_xtr - gp.bot_xtr)));
            } else {
                std::printf("  [MISMATCH] %s a=%.1f cpu_conv=%d(it=%d,rms=%.2e,fin=%d) gpu_conv=%d(it=%d,rms=%.2e,fin=%d,CL=%.4f)\n",
                            gnames[j], gjobs[j].alphas_deg[k], cp.converged, cp.iters, cp.rmsbl, int(fin_c), gp.converged, gp.iters, gp.rmsbl, int(fin_g), gp.cl);
            }
        }
        max_dcl = std::max(max_dcl, jcl);
        max_dcd = std::max(max_dcd, jcd);
        max_dcm = std::max(max_dcm, jcm);
        std::printf("  %-12s conv=%2d/%2zu  max|dCL|=%.6f  max|dCD|=%.6f  max|dCM|=%.6f\n",
                    gnames[j], jc, gjobs[j].alphas_deg.size(), jcl, jcd, jcm);
    }
    bool gold_ok = (tot > 0 && nonfinite == 0 && conv_g == tot && conv_both == tot
                    && std::isfinite(max_dcl) && std::isfinite(max_dcd) && std::isfinite(max_dcm)
                    && max_dcl < 5e-4f && max_dcd < 5e-5f && max_dcm < 2e-4f);
    std::printf("GPU vs CPU Gold Summary: %d/%d converged (both=%d, nonfinite=%d) | max|dCL|=%.6f max|dCD|=%.6f max|dCM|=%.6f max|dXtr|=%.6f | %s\n",
                conv_g, tot, conv_both, nonfinite, max_dcl, max_dcd, max_dcm, max_dxtr, gold_ok ? "PASS" : "FAIL");
    if (gold_only) return gold_ok ? 0 : 1;
    if (!gold_ok) return 1;

    // 2. GPU Throughput Benchmark A: 1 airfoil x 2,048 (Re, Ma) polars x 15 alphas = 30,720 alphas!
    {
        std::vector<AirfoilData> afs(1);
        generate_naca(afs[0], 2412);
        auto alphas = make_seq(0, 14, 1);
        std::vector<PolarJob> jobs;
        jobs.reserve(2048);
        for (int r = 0; r < 128; ++r) {
            for (int m = 0; m < 16; ++m) {
                PolarJob j;
                j.airfoil_idx = 0;
                j.cfg.reinf1 = 2.0e5f * std::pow(10.0f, 1.5f * r / 127.0f);
                j.cfg.minf1  = 0.025f * m; // 0.0 .. 0.375
                j.cfg.itmax  = 100;
                j.alphas_deg = alphas;
                jobs.push_back(std::move(j));
            }
        }
        cuda::GpuBenchStats st;
        auto res = cuda::solve_batch_gpu(afs, jobs, &st, 2048);
        int conv = 0, pts = 0, iters = 0;
        for (auto& v : res) for (auto& p : v) { ++pts; if (p.converged) ++conv; iters += p.iters; }
        double rate_tot = 1000.0 * pts / st.total_ms;
        double rate_gpu = 1000.0 * pts / st.gpu_exec_ms;
        std::printf("\nGPU Batch A (1 airfoil, 2048 polars, %d/%d conv, %d iters, %d gpu_steps):\n", conv, pts, iters, st.gpu_steps);
        std::printf("  prep=%.1f ms | h2d=%.1f ms | gpu_exec=%.1f ms | d2h=%.1f ms | TOTAL=%.1f ms\n",
                    st.cpu_prep_ms, st.h2d_ms, st.gpu_exec_ms, st.d2h_ms, st.total_ms);
        std::printf("  End-to-End : %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_tot, rate_tot / 18.2, rate_tot / 40.5);
        std::printf("  GPU Compute: %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_gpu, rate_gpu / 18.2, rate_gpu / 40.5);
    }

    // 3. GPU Throughput Benchmark B: 64 distinct airfoils x 32 (Re, Ma) polars x 10 alphas = 20,480 alphas!
    {
        std::vector<AirfoilData> afs(64);
        #pragma omp parallel for
        for (int i = 0; i < 64; ++i) {
            int m = i % 4;
            int p = (m == 0) ? 0 : (2 + (i / 4) % 4);
            int t = 9 + (i / 16) * 3; // 09, 12, 15, 18
            generate_naca(afs[i], m * 1000 + p * 100 + t);
        }
        auto alphas = make_seq(0, 9, 1);
        std::vector<PolarJob> jobs;
        jobs.reserve(2048);
        for (int i = 0; i < 64; ++i) {
            for (int r = 0; r < 32; ++r) {
                PolarJob j;
                j.airfoil_idx = i;
                j.cfg.reinf1 = 3.0e5f + r * 1.5e5f;
                j.cfg.minf1  = 0.1f;
                j.cfg.itmax  = 100;
                j.alphas_deg = alphas;
                jobs.push_back(std::move(j));
            }
        }
        cuda::GpuBenchStats st;
        auto res = cuda::solve_batch_gpu(afs, jobs, &st, 2048);
        int conv = 0, pts = 0;
        for (auto& v : res) for (auto& p : v) { ++pts; if (p.converged) ++conv; }
        double rate_tot = 1000.0 * pts / st.total_ms;
        double rate_gpu = 1000.0 * pts / st.gpu_exec_ms;
        std::printf("\nGPU Batch B (64 distinct airfoils, 2048 polars, %d/%d conv):\n", conv, pts);
        std::printf("  prep=%.1f ms | h2d=%.1f ms | gpu_exec=%.1f ms | d2h=%.1f ms | TOTAL=%.1f ms\n",
                    st.cpu_prep_ms, st.h2d_ms, st.gpu_exec_ms, st.d2h_ms, st.total_ms);
        std::printf("  End-to-End : %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_tot, rate_tot / 18.2, rate_tot / 40.5);
        std::printf("  GPU Compute: %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_gpu, rate_gpu / 18.2, rate_gpu / 40.5);
    }

    // 4. GPU Throughput Benchmark C: 1 airfoil x 4,096 (Re, Ma) polars x 21 alphas (0.5 deg step: 0..10 deg, matching MIT baseline!) = 86,016 alphas!
    {
        std::vector<AirfoilData> afs(1);
        generate_naca(afs[0], 2412);
        auto alphas = make_seq(0, 10, 0.5f);
        std::vector<PolarJob> jobs;
        jobs.reserve(4096);
        for (int r = 0; r < 256; ++r) {
            for (int m = 0; m < 16; ++m) {
                PolarJob j;
                j.airfoil_idx = 0;
                j.cfg.reinf1 = 3.0e5f * std::pow(10.0f, 1.3f * r / 255.0f);
                j.cfg.minf1  = 0.02f * m; // 0.0 .. 0.30
                j.cfg.itmax  = 100;
                j.alphas_deg = alphas;
                jobs.push_back(std::move(j));
            }
        }
        cuda::GpuBenchStats st;
        auto res = cuda::solve_batch_gpu(afs, jobs, &st, 4096);
        int conv = 0, pts = 0, iters = 0;
        for (auto& v : res) for (auto& p : v) { ++pts; if (p.converged) ++conv; iters += p.iters; }
        double rate_tot = 1000.0 * pts / st.total_ms;
        double rate_gpu = 1000.0 * pts / st.gpu_exec_ms;
        std::printf("\nGPU Batch C (1 airfoil, 4096 polars x 21 alphas @ 0.5 deg, %d/%d conv, avg %.2f it/pt, %d steps):\n",
                    conv, pts, (double)iters / pts, st.gpu_steps);
        std::printf("  prep=%.1f ms | h2d=%.1f ms | gpu_exec=%.1f ms | d2h=%.1f ms | TOTAL=%.1f ms\n",
                    st.cpu_prep_ms, st.h2d_ms, st.gpu_exec_ms, st.d2h_ms, st.total_ms);
        std::printf("  End-to-End : %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_tot, rate_tot / 18.2, rate_tot / 40.5);
        std::printf("  GPU Compute: %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                    rate_gpu, rate_gpu / 18.2, rate_gpu / 40.5);
    }

    // 5. Batch D (Saturated Dynamic Queue + Hybrid CPU+GPU): 16,384 (Re, Ma, Ncrit) polars x 21 alphas @ 0.5 deg = 344,064 alphas!
    {
        std::vector<AirfoilData> afs(1);
        generate_naca(afs[0], 2412);
        auto alphas = make_seq(0, 10, 0.5f);
        std::vector<PolarJob> jobs;
        jobs.reserve(16384);
        for (int r = 0; r < 256; ++r) {
            for (int m = 0; m < 16; ++m) {
                for (int nc = 0; nc < 4; ++nc) {
                    PolarJob j;
                    j.airfoil_idx = 0;
                    j.cfg.reinf1 = 3.0e5f * std::pow(10.0f, 1.3f * r / 255.0f);
                    j.cfg.minf1  = 0.02f * m;
                    j.cfg.acrit[0] = j.cfg.acrit[1] = 6.0f + 2.0f * nc;
                    j.cfg.itmax  = 100;
                    j.alphas_deg = alphas;
                    jobs.push_back(std::move(j));
                }
            }
        }
        {
            cuda::GpuBenchStats st;
            auto res = cuda::solve_batch_gpu(afs, jobs, &st, 4096);
            int conv = 0, pts = 0, iters = 0;
            for (auto& v : res) for (auto& p : v) { ++pts; if (p.converged) ++conv; iters += p.iters; }
            double rate_tot = 1000.0 * pts / st.total_ms;
            double rate_gpu = 1000.0 * pts / st.gpu_exec_ms;
            std::printf("\nGPU-Only Batch D (16,384 polars x 21 alphas @ 0.5 deg, %d/%d conv, avg %.2f it/pt, %d steps):\n",
                        conv, pts, (double)iters / pts, st.gpu_steps);
            std::printf("  prep=%.1f ms | h2d=%.1f ms | gpu_exec=%.1f ms | d2h=%.1f ms | TOTAL=%.1f ms\n",
                        st.cpu_prep_ms, st.h2d_ms, st.gpu_exec_ms, st.d2h_ms, st.total_ms);
            std::printf("  End-to-End : %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                        rate_tot, rate_tot / 18.2, rate_tot / 40.5);
            std::printf("  GPU Compute: %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                        rate_gpu, rate_gpu / 18.2, rate_gpu / 40.5);
        }
        {
            cuda::GpuBenchStats st;
            auto res = cuda::solve_batch_hybrid(afs, jobs, &st, 4096, 0.295, 46);
            int conv = 0, pts = 0, iters = 0;
            for (auto& v : res) for (auto& p : v) { ++pts; if (p.converged) ++conv; iters += p.iters; }
            double rate_tot = 1000.0 * pts / st.total_ms;
            std::printf("\nHYBRID (RTX A4000 + 46T Xeon AVX-512) Batch D (16,384 polars x 21 alphas, %d/%d conv, avg %.2f it/pt):\n",
                        conv, pts, (double)iters / pts);
            std::printf("  prep=%.1f ms | gpu_exec=%.1f ms | cpu_exec=%.1f ms | TOTAL=%.1f ms\n",
                        st.cpu_prep_ms, st.gpu_exec_ms, st.cpu_exec_ms, st.total_ms);
            std::printf("  End-to-End : %8.0f alpha/sec (%.1fx vs 18.2 MIT per-polar | %.1fx vs 40.5 MIT single-session)\n",
                        rate_tot, rate_tot / 18.2, rate_tot / 40.5);
        }
    }
    return 0;
}
