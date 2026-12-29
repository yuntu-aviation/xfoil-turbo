"""End-to-end verification of the xfoil_turbo Python API (CPU, GPU, Hybrid, GDES, MDES, QDES)."""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import xfoil_turbo as xt

# Official xfoil.exe 6.99 with DAMP on: PANE, Mach 0, Ncrit 9, ITER 100, alpha 0..8 step 1.
# NACA code, Re, ((alpha index, CL, CD), ...)
MIT_DAMP = (("0012", 1e5, ((1, 0.2184, 0.0149), (4, 0.5315, 0.01507))),
            ("0018", 3e4, ((1, 0.3045, 0.04407), (7, 0.6576, 0.0542))))


def main():
    gpu_ok = xt.cuda_init()
    print(f"CUDA ready={gpu_ok}, device='{xt.cuda_device_name()}'")
    if os.getenv("XFOIL_TEST_REQUIRE_GPU") == "1":
        assert gpu_ok, "CUDA execution required for this test run"
    if os.getenv("XFOIL_DISABLE_GPU") == "1":
        assert not gpu_ok, "GPU was not disabled"
    threads = max(1, min(48, xt.system_info()["cpu_threads"]))

    # 1. NACA 2412 single polar (ALFA & CL sweep) + DUMP/CPWR
    af = xt.Airfoil.naca(2412)
    x, y = af.xy()
    assert len(x) == 160 and len(y) == 160
    gs = af.geom_summary()
    assert abs(gs["thick"] - 0.12) < 0.002 and abs(gs["cambr"] - 0.02) < 0.001

    cfg = xt.PolarConfig(re=1e6, mach=0.2, ncrit=9.0, itmax=100)
    with tempfile.TemporaryDirectory() as td:
        dp = Path(td) / "dump.txt"
        cp = Path(td) / "cp.txt"
        pol = xt.solve_polar(af, alphas=[0.0, 2.0, 4.0, 6.0, 8.0], config=cfg, dump_path=dp, cpwr_path=cp)
        assert np.all(pol["converged"] == 1)
        assert abs(pol["cl"][2] - 0.7314) < 5e-4, f"Unexpected CL@4: {pol['cl'][2]}"
        assert abs(pol["cd"][2] - 0.00707) < 5e-5, f"Unexpected CD@4: {pol['cd'][2]}"
        assert dp.exists() and len(dp.read_text().splitlines()) > 170
        assert cp.exists() and len(cp.read_text().splitlines()) == 163

    # CL sweep check
    pol_cl = xt.solve_polar(af, cls=[0.4, 0.7, 1.0], config=cfg)
    assert np.all(pol_cl["converged"] == 1)
    assert np.max(np.abs(pol_cl["cl"] - np.array([0.4, 0.7, 1.0]))) < 1e-3

    # 2. GDES edits + MDES conformal perturbation
    af2 = af.clone().tset(thick=0.15, cambr=0.04)
    g2 = af2.geom_summary()
    assert abs(g2["thick"] - 0.15) < 5e-4 and abs(g2["cambr"] - 0.04) < 5e-4

    af_flap = af.clone().flap(0.7, 0.0, 10.0)
    p_flap = xt.solve_polar(af_flap, alphas=[0.0, 4.0], config=xt.PolarConfig(re=1e6))
    assert np.all(p_flap["converged"] == 1) and p_flap["cl"][0] > 0.7

    af_mdes = xt.Airfoil.naca(2412)
    conv_m = af_mdes.mdes_perturb([(2, 0.02, 0.01)], alpha_deg=2.0)
    assert conv_m
    pm = xt.solve_polar(af_mdes, alphas=[2.0], config=xt.PolarConfig(re=1e6, viscous=False))
    assert abs(pm["cl"][0] - 0.4761) < 2e-3, f"MDES CL={pm['cl'][0]}"

    # 3. Batch solver parity: CPU vs GPU vs Hybrid (512 polars x 11 alphas)
    alphas = np.linspace(0.0, 10.0, 11, dtype=np.float32)
    jobs = []
    for j in range(512):
        re = 4e5 + 4.6e6 * (j % 32) / 31.0
        ma = 0.25 * ((j // 32) % 8) / 7.0
        nc = 6.0 + 6.0 * ((j // 256) % 2)
        jobs.append((0, xt.PolarConfig(re=re, mach=ma, ncrit=nc, itmax=100), alphas))

    res_cpu, st_cpu = xt.solve_batch([af], jobs, backend="cpu", num_threads=threads)
    res_gpu, st_gpu = xt.solve_batch([af], jobs, backend="gpu")
    res_hyb, st_hyb = xt.solve_batch([af], jobs, backend="hybrid", num_threads=min(threads, 44), cpu_fraction=0.235)
    if gpu_ok:
        assert st_gpu.gpu_steps > 0, "CUDA initialized but GPU batch fell back"
        assert st_hyb.gpu_steps > 0, "Hybrid did not use CUDA"
    else:
        assert st_gpu.gpu_steps == st_hyb.gpu_steps == 0
        print("CUDA unavailable. Both GPU and hybrid requests used CPU fallback.")

    max_dcl = max_dcd = 0.0
    n_both = 0
    for pc, pg, ph in zip(res_cpu, res_gpu, res_hyb):
        m = (pc["converged"] == 1) & (pg["converged"] == 1) & (ph["converged"] == 1)
        n_both += int(np.sum(m))
        if np.any(m):
            assert all(np.isfinite(p[key][m]).all() for p in (pc, pg, ph) for key in ("cl", "cd"))
            max_dcl = max(max_dcl, float(np.max(np.abs(pc["cl"][m] - pg["cl"][m]))))
            max_dcd = max(max_dcd, float(np.max(np.abs(pc["cd"][m] - pg["cd"][m]))))
            max_dcl = max(max_dcl, float(np.max(np.abs(pc["cl"][m] - ph["cl"][m]))))
            max_dcd = max(max_dcd, float(np.max(np.abs(pc["cd"][m] - ph["cd"][m]))))

    print(
        f"Batch parity ({n_both}/{512*11} conv): max|dCL|={max_dcl:.6f}, max|dCD|={max_dcd:.6f} | "
        f"CPU={st_cpu.total_ms:.1f}ms GPU={st_gpu.total_ms:.1f}ms HYB={st_hyb.total_ms:.1f}ms"
    )
    assert n_both > 5500 and max_dcl < 5e-4 and max_dcd < 5e-5
    print("PYTHON API TESTS: ALL PASSED")


def check_modified_amplification(backend):
    """idamp=1 (DAMPL2) against official xfoil.exe 6.99 with OPER DAMP on."""
    afs = [xt.Airfoil.naca(code) for code, _, _ in MIT_DAMP]
    alphas = np.arange(0.0, 8.1, 1.0)
    jobs = [(k, xt.PolarConfig(re=re, idamp=1), alphas) for k, (_, re, _) in enumerate(MIT_DAMP)]
    polars, stats = xt.solve_batch(afs, jobs, backend=backend)
    if backend == "gpu":
        assert stats.gpu_steps > 0
    for (code, _, points), pol in zip(MIT_DAMP, polars):
        assert np.all(pol["converged"] == 1), (backend, code)
        for i, cl, cd in points:
            assert abs(pol["cl"][i] - cl) < 5e-4, (backend, code, i, pol["cl"][i], cl)
            assert abs(pol["cd"][i] - cd) < 5e-5, (backend, code, i, pol["cd"][i], cd)


def test_modified_amplification_cpu():
    check_modified_amplification("cpu")


def test_modified_amplification_gpu():
    if not xt.cuda_init():
        if os.environ.get("XFOIL_TEST_REQUIRE_GPU") == "1":
            raise AssertionError(f"GPU required, found: {xt.cuda_device_name()}")
        import pytest
        pytest.skip("CUDA is not available")
    check_modified_amplification("gpu")


def test_python_api():
    main()


if __name__ == "__main__":
    main()
