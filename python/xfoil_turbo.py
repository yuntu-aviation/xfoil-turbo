"""
xfoil_turbo: Python wrapper (ctypes + NumPy) for XFOIL-TURBO
C++ port of the XFOIL 6.99 equations with CPU and optional CUDA backends.
"""

from __future__ import annotations

import ctypes
import operator
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# C ABI Structs (exact match to src/xfoil_capi.cpp)
# ---------------------------------------------------------------------------

class XtPanelParams(ctypes.Structure):
    _fields_ = [
        ("npan", ctypes.c_int32),
        ("cvpar", ctypes.c_float),
        ("cterat", ctypes.c_float),
        ("ctrrat", ctypes.c_float),
        ("xsref1", ctypes.c_float),
        ("xsref2", ctypes.c_float),
        ("xpref1", ctypes.c_float),
        ("xpref2", ctypes.c_float),
    ]


class XtPolarConfig(ctypes.Structure):
    _fields_ = [
        ("reinf1", ctypes.c_float),
        ("minf1", ctypes.c_float),
        ("retyp", ctypes.c_int32),
        ("matyp", ctypes.c_int32),
        ("acrit0", ctypes.c_float),
        ("acrit1", ctypes.c_float),
        ("xstrip0", ctypes.c_float),
        ("xstrip1", ctypes.c_float),
        ("waklen", ctypes.c_float),
        ("vaccel", ctypes.c_float),
        ("itmax", ctypes.c_int32),
        ("idamp", ctypes.c_int32),
        ("lvisc", ctypes.c_int32),
    ]


class XtPolarPoint(ctypes.Structure):
    _fields_ = [
        ("alpha_deg", ctypes.c_float),
        ("cl", ctypes.c_float),
        ("cd", ctypes.c_float),
        ("cdp", ctypes.c_float),
        ("cdf", ctypes.c_float),
        ("cm", ctypes.c_float),
        ("top_xtr", ctypes.c_float),
        ("bot_xtr", ctypes.c_float),
        ("rmsbl", ctypes.c_float),
        ("iters", ctypes.c_int32),
        ("converged", ctypes.c_int32),
    ]


class XtBenchStats(ctypes.Structure):
    _fields_ = [
        ("cpu_prep_ms", ctypes.c_double),
        ("h2d_ms", ctypes.c_double),
        ("gpu_exec_ms", ctypes.c_double),
        ("cpu_exec_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("waves", ctypes.c_int32),
        ("gpu_steps", ctypes.c_int32),
    ]


class XtGeomSummary(ctypes.Structure):
    _fields_ = [
        ("chord", ctypes.c_float),
        ("area", ctypes.c_float),
        ("thick", ctypes.c_float),
        ("xthick", ctypes.c_float),
        ("cambr", ctypes.c_float),
        ("xcambr", ctypes.c_float),
        ("radle", ctypes.c_float),
        ("angte_deg", ctypes.c_float),
    ]


class XtQdesResult(ctypes.Structure):
    _fields_ = [
        ("converged", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("dnmax", ctypes.c_float),
        ("dgmax", ctypes.c_float),
        ("cl", ctypes.c_float),
        ("cm", ctypes.c_float),
        ("qdof", ctypes.c_float * 4),
    ]


POLAR_DTYPE = np.dtype([
    ("alpha_deg", np.float32),
    ("cl", np.float32),
    ("cd", np.float32),
    ("cdp", np.float32),
    ("cdf", np.float32),
    ("cm", np.float32),
    ("top_xtr", np.float32),
    ("bot_xtr", np.float32),
    ("rmsbl", np.float32),
    ("iters", np.int32),
    ("converged", np.int32),
], align=True)

assert POLAR_DTYPE.itemsize == ctypes.sizeof(XtPolarPoint), (
    f"POLAR_DTYPE mismatch: {POLAR_DTYPE.itemsize} vs {ctypes.sizeof(XtPolarPoint)}"
)


# ---------------------------------------------------------------------------
# DLL loader
# ---------------------------------------------------------------------------

__version__ = "1.0.0"
_ROOT = Path(__file__).resolve().parent.parent
_DLL_HANDLES = []
_LIB: Optional[ctypes.CDLL] = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_name = "libxfoil_turbo.dll" if os.name == "nt" else "libxfoil_turbo.so"
    here = Path(__file__).resolve().parent
    override = os.environ.get("XFOIL_TURBO_LIB")
    if override:
        dll_path = Path(override).expanduser().resolve()
        if not dll_path.is_file():
            raise FileNotFoundError(f"XFOIL_TURBO_LIB is not a library file: {dll_path}")
    else:
        candidates = [here / lib_name]
        if not __package__:  # Unpacked development or portable tree only.
            candidates += [_ROOT / sub / lib_name for sub in ("build", "bin", "")]
        dll_path = next((p for p in candidates if p.is_file()), None)
        if dll_path is None:
            raise FileNotFoundError(
                f"Cannot find {lib_name}. Build the library with CMake, install a platform "
                "wheel, or set XFOIL_TURBO_LIB to a trusted library file."
            )

    if os.name == "nt":
        for rel in (
            dll_path.parent,
            _ROOT / "toolchains" / "mingw64" / "bin",
            _ROOT / "toolchains" / "nvrtc" / "nvidia" / "cuda_nvrtc" / "bin",
        ):
            if rel.is_dir() and (not __package__ or rel == dll_path.parent):
                _DLL_HANDLES.append(os.add_dll_directory(str(rel)))

    lib = ctypes.CDLL(str(dll_path))

    c_vp = ctypes.c_void_p
    c_cp = ctypes.c_char_p
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int32)
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_f64 = ctypes.c_double

    lib.xt_version.argtypes = []
    lib.xt_version.restype = c_cp
    lib.xt_cpu_isa_name.argtypes = [ctypes.c_char_p, c_i32]
    lib.xt_cpu_isa_name.restype = None
    lib.xt_default_cpu_threads.argtypes = []
    lib.xt_default_cpu_threads.restype = c_i32
    lib.xt_cuda_init.argtypes = [c_cp]
    lib.xt_cuda_init.restype = c_i32
    lib.xt_cuda_device_name.argtypes = [ctypes.c_char_p, c_i32]
    lib.xt_cuda_device_name.restype = None

    lib.xt_airfoil_naca.argtypes = [c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_airfoil_naca.restype = c_vp
    lib.xt_airfoil_load.argtypes = [c_cp, ctypes.POINTER(XtPanelParams), c_i32]
    lib.xt_airfoil_load.restype = c_vp
    lib.xt_airfoil_from_xy.argtypes = [c_fp, c_fp, c_i32, c_cp, ctypes.POINTER(XtPanelParams), c_i32]
    lib.xt_airfoil_from_xy.restype = c_vp
    lib.xt_airfoil_clone.argtypes = [c_vp]
    lib.xt_airfoil_clone.restype = c_vp
    lib.xt_airfoil_free.argtypes = [c_vp]
    lib.xt_airfoil_free.restype = None
    lib.xt_airfoil_save.argtypes = [c_vp, c_cp, c_i32]
    lib.xt_airfoil_save.restype = c_i32
    lib.xt_airfoil_get_n.argtypes = [c_vp, c_i32]
    lib.xt_airfoil_get_n.restype = c_i32
    lib.xt_airfoil_get_xy.argtypes = [c_vp, c_fp, c_fp, c_i32, c_i32]
    lib.xt_airfoil_get_xy.restype = c_i32
    lib.xt_airfoil_repanel.argtypes = [c_vp, ctypes.POINTER(XtPanelParams)]
    lib.xt_airfoil_repanel.restype = None
    lib.xt_airfoil_geom_summary.argtypes = [c_vp, c_i32, ctypes.POINTER(XtGeomSummary)]
    lib.xt_airfoil_geom_summary.restype = None

    lib.xt_gdes_flap.argtypes = [c_vp, c_f32, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_tgap.argtypes = [c_vp, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_lerad.argtypes = [c_vp, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_tset.argtypes = [c_vp, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_camb_thick.argtypes = [c_vp, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_scale.argtypes = [c_vp, c_f32, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_norm.argtypes = [c_vp, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_rotate.argtypes = [c_vp, c_f32, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_dero.argtypes = [c_vp, c_i32, ctypes.POINTER(XtPanelParams)]
    lib.xt_gdes_dero.restype = c_f32

    lib.xt_qdes_mixed.argtypes = [
        c_vp, c_f32, c_f32, c_i32, c_i32, c_fp, c_i32, c_i32, c_i32, ctypes.POINTER(XtQdesResult)
    ]
    lib.xt_mdes_perturb.argtypes = [
        c_vp, c_f32, c_f32, c_ip, c_dp, c_dp, c_i32, c_f64, c_i32, ctypes.POINTER(XtPanelParams)
    ]
    lib.xt_mdes_perturb.restype = c_i32

    lib.xt_solve_polar.argtypes = [
        c_vp, ctypes.POINTER(XtPolarConfig), c_fp, c_i32, c_i32,
        ctypes.POINTER(XtPolarPoint), c_cp, c_cp
    ]
    lib.xt_solve_polar.restype = c_i32

    lib.xt_solve_batch.argtypes = [
        ctypes.POINTER(c_vp), c_i32,
        c_ip, ctypes.POINTER(XtPolarConfig),
        c_fp, c_ip, c_ip, c_i32,
        c_i32, c_i32, c_f64, c_i32,
        ctypes.POINTER(XtPolarPoint), ctypes.POINTER(XtBenchStats)
    ]
    lib.xt_solve_batch.restype = c_i32

    _LIB = lib
    return lib


# ---------------------------------------------------------------------------
# High-level Pythonic API
# ---------------------------------------------------------------------------

@dataclass
class PanelParams:
    npan: int = 160
    cvpar: float = 1.0
    cterat: float = 0.15
    ctrrat: float = 0.2
    xsref1: float = 1.0
    xsref2: float = 1.0
    xpref1: float = 1.0
    xpref2: float = 1.0

    def to_c(self) -> XtPanelParams:
        if self.npan > 0 and not 20 <= self.npan <= 498:
            raise ValueError(f"npan={self.npan} is outside the range of 20 to 498 panel nodes")
        return XtPanelParams(
            self.npan, self.cvpar, self.cterat, self.ctrrat,
            self.xsref1, self.xsref2, self.xpref1, self.xpref2,
        )


@dataclass
class PolarConfig:
    re: float = 1.0e6
    mach: float = 0.0
    retyp: int = 1
    matyp: int = 1
    ncrit: float = 9.0
    ncrit_bot: Optional[float] = None
    xtr_top: float = 1.0
    xtr_bot: float = 1.0
    waklen: float = 1.0
    vaccel: float = 0.01
    itmax: int = 100
    idamp: int = 0
    viscous: bool = True

    def to_c(self) -> XtPolarConfig:
        nb = self.ncrit if self.ncrit_bot is None else self.ncrit_bot
        return XtPolarConfig(
            float(self.re), float(self.mach),
            int(self.retyp), int(self.matyp),
            float(self.ncrit), float(nb),
            float(self.xtr_top), float(self.xtr_bot),
            float(self.waklen), float(self.vaccel),
            int(self.itmax), int(self.idamp), 1 if self.viscous else 0,
        )


@dataclass
class BenchStats:
    cpu_prep_ms: float
    h2d_ms: float
    gpu_exec_ms: float
    cpu_exec_ms: float
    d2h_ms: float
    total_ms: float
    waves: int
    gpu_steps: int


def cuda_init(project_root: Optional[str] = None) -> bool:
    lib = _load_lib()
    root = project_root if project_root is not None else str(Path(__file__).parent if __package__ else _ROOT)
    return bool(lib.xt_cuda_init(root.encode("utf-8")))


def cuda_device_name() -> str:
    lib = _load_lib()
    buf = ctypes.create_string_buffer(256)
    lib.xt_cuda_device_name(buf, 256)
    return buf.value.decode("utf-8", errors="replace")


class Airfoil:
    """Airfoil geometry handle supporting NACA, coordinate I/O, GDES, QDES, MDES."""

    def __init__(self, handle: int):
        if not handle:
            raise RuntimeError("Failed to create Airfoil handle")
        self._lib = _load_lib()
        self._handle = ctypes.c_void_p(handle)

    def __del__(self):
        h = getattr(self, "_handle", None)
        if h and h.value:
            self._lib.xt_airfoil_free(h)
            self._handle = ctypes.c_void_p(0)

    @classmethod
    def naca(cls, code: Union[int, str], panel: Optional[PanelParams] = None) -> "Airfoil":
        lib = _load_lib()
        ides = int(str(code).upper().replace("NACA", "").strip())
        pp = panel.to_c() if panel is not None else None
        h = lib.xt_airfoil_naca(ides, ctypes.byref(pp) if pp else None)
        if not h:
            raise ValueError(f"Invalid NACA code: {code}")
        return cls(h)

    @classmethod
    def load(cls, path: Union[str, Path], panel: Optional[PanelParams] = None,
             repanel: bool = True) -> "Airfoil":
        lib = _load_lib()
        pp = panel.to_c() if panel is not None else None
        h = lib.xt_airfoil_load(str(path).encode("utf-8"), ctypes.byref(pp) if pp else None, 1 if repanel else 0)
        if not h:
            raise IOError(f"Failed to load airfoil file: {path}")
        return cls(h)

    @classmethod
    def from_xy(cls, x: Sequence[float], y: Sequence[float], name: str = "Custom",
                panel: Optional[PanelParams] = None, repanel: bool = True) -> "Airfoil":
        lib = _load_lib()
        xa = np.ascontiguousarray(x, dtype=np.float32)
        ya = np.ascontiguousarray(y, dtype=np.float32)
        if xa.shape != ya.shape or xa.ndim != 1 or xa.size < 3:
            raise ValueError("x and y must be 1D arrays of equal length >= 3")
        pp = panel.to_c() if panel is not None else None
        h = lib.xt_airfoil_from_xy(
            xa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ya.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xa.size, name.encode("utf-8"),
            ctypes.byref(pp) if pp else None, 1 if repanel else 0,
        )
        return cls(h)

    def clone(self) -> "Airfoil":
        return Airfoil(self._lib.xt_airfoil_clone(self._handle))

    def save(self, path: Union[str, Path], use_buffer: bool = False) -> None:
        ok = self._lib.xt_airfoil_save(self._handle, str(path).encode("utf-8"), 1 if use_buffer else 0)
        if not ok:
            raise IOError(f"Failed to save airfoil to {path}")

    def xy(self, use_buffer: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        ub = 1 if use_buffer else 0
        n = self._lib.xt_airfoil_get_n(self._handle, ub)
        x = np.empty(n, dtype=np.float32)
        y = np.empty(n, dtype=np.float32)
        self._lib.xt_airfoil_get_xy(
            self._handle,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n, ub,
        )
        return x, y

    def repanel(self, panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_airfoil_repanel(self._handle, ctypes.byref(pp) if pp else None)
        return self

    def geom_summary(self, use_buffer: bool = False) -> dict:
        g = XtGeomSummary()
        self._lib.xt_airfoil_geom_summary(self._handle, 1 if use_buffer else 0, ctypes.byref(g))
        return {
            "chord": g.chord, "area": g.area,
            "thick": g.thick, "xthick": g.xthick,
            "cambr": g.cambr, "xcambr": g.xcambr,
            "radle": g.radle, "angte_deg": g.angte_deg,
        }

    # --- GDES geometry editing ---
    def flap(self, x_hinge: float, y_hinge: float, deg_down: float,
             repanel: bool = True, panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_flap(self._handle, x_hinge, y_hinge, deg_down, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def tgap(self, doc: float, blend: float = 0.8, repanel: bool = True,
             panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_tgap(self._handle, doc, blend, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def lerad(self, rfac: float, doc: float = 1.0, repanel: bool = True,
              panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_lerad(self._handle, rfac, doc, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def tset(self, thick: float = -1.0, cambr: float = -1.0, repanel: bool = True,
             panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_tset(self._handle, thick, cambr, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def scale_camb_thick(self, tfac: float = 1.0, cfac: float = 1.0, repanel: bool = True,
                         panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_camb_thick(self._handle, tfac, cfac, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def scale(self, xfac: float, yfac: Optional[float] = None, repanel: bool = True,
              panel: Optional[PanelParams] = None) -> "Airfoil":
        if yfac is None:
            yfac = xfac
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_scale(self._handle, xfac, yfac, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def norm(self, repanel: bool = True, panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_norm(self._handle, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def rotate(self, deg_cw: float, repanel: bool = True, panel: Optional[PanelParams] = None) -> "Airfoil":
        pp = panel.to_c() if panel is not None else None
        self._lib.xt_gdes_rotate(self._handle, deg_cw, 1 if repanel else 0, ctypes.byref(pp) if pp else None)
        return self

    def dero(self, repanel: bool = True, panel: Optional[PanelParams] = None) -> float:
        pp = panel.to_c() if panel is not None else None
        return float(self._lib.xt_gdes_dero(self._handle, 1 if repanel else 0, ctypes.byref(pp) if pp else None))

    # --- QDES & MDES inverse design ---
    def qdes_mixed(self, alpha_deg: float, iq1: int, iq2: int, qspec: Sequence[float],
                   mach: float = 0.0, niter: int = 10, lcpxx: bool = False) -> dict:
        qa = np.ascontiguousarray(qspec, dtype=np.float32)
        out = XtQdesResult()
        self._lib.xt_qdes_mixed(
            self._handle, float(alpha_deg), float(mach), int(iq1), int(iq2),
            qa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), qa.size,
            int(niter), 1 if lcpxx else 0, ctypes.byref(out),
        )
        return {
            "converged": bool(out.converged), "iters": int(out.iters),
            "dnmax": float(out.dnmax), "dgmax": float(out.dgmax),
            "cl": float(out.cl), "cm": float(out.cm),
            "qdof": [float(out.qdof[k]) for k in range(4)],
        }

    def mdes_perturb(self, perturbations: Sequence[Tuple[int, float, float]],
                     alpha_deg: float = 0.0, mach: float = 0.0, ffilt: float = 0.0,
                     repanel: bool = True, panel: Optional[PanelParams] = None) -> bool:
        n_p = len(perturbations)
        modes = np.array([p[0] for p in perturbations], dtype=np.int32)
        dre = np.array([p[1] for p in perturbations], dtype=np.float64)
        dim = np.array([p[2] for p in perturbations], dtype=np.float64)
        pp = panel.to_c() if panel is not None else None
        ok = self._lib.xt_mdes_perturb(
            self._handle, float(alpha_deg), float(mach),
            modes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_p else None,
            dre.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_p else None,
            dim.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_p else None,
            n_p, float(ffilt), 1 if repanel else 0, ctypes.byref(pp) if pp else None,
        )
        return bool(ok)


def solve_polar(
    airfoil: Airfoil,
    alphas: Optional[Sequence[float]] = None,
    cls: Optional[Sequence[float]] = None,
    config: Optional[PolarConfig] = None,
    dump_path: Optional[Union[str, Path]] = None,
    cpwr_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Solve a single alpha or CL sweep; returns structured NumPy array (POLAR_DTYPE)."""
    if (alphas is None) == (cls is None):
        raise ValueError("Provide exactly one of `alphas` or `cls`")
    lib = _load_lib()
    is_cl = cls is not None
    vals = np.ascontiguousarray(cls if is_cl else alphas, dtype=np.float32)
    if vals.ndim != 1 or not vals.size or not np.isfinite(vals).all():
        raise ValueError("Supply a nonempty one-dimensional sweep of finite values")
    cfg_c = (config or PolarConfig()).to_c()
    out = np.empty(vals.size, dtype=POLAR_DTYPE)
    lib.xt_solve_polar(
        airfoil._handle,
        ctypes.byref(cfg_c),
        vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vals.size,
        1 if is_cl else 0,
        out.ctypes.data_as(ctypes.POINTER(XtPolarPoint)),
        str(dump_path).encode("utf-8") if dump_path else None,
        str(cpwr_path).encode("utf-8") if cpwr_path else None,
    )
    return out


def system_info() -> dict:
    """Return detected xfoil-turbo version, CPU ISA, default threads, and CUDA GPU status."""
    lib = _load_lib()
    isa_buf = ctypes.create_string_buffer(64)
    lib.xt_cpu_isa_name(isa_buf, 64)
    gpu_ready = cuda_init()
    dev_buf = ctypes.create_string_buffer(128)
    lib.xt_cuda_device_name(dev_buf, 128)
    return {
        "version": lib.xt_version().decode("utf-8", errors="ignore"),
        "cpu_isa": isa_buf.value.decode("utf-8", errors="ignore"),
        "cpu_threads": int(lib.xt_default_cpu_threads()),
        "cuda_ready": gpu_ready,
        "cuda_device": dev_buf.value.decode("utf-8", errors="ignore"),
    }


def info() -> dict:
    """Return the same runtime summary as system_info()."""
    return system_info()


def solve_batch(
    airfoils: Sequence[Airfoil],
    jobs: Sequence[Tuple[int, PolarConfig, Sequence[float]]],
    backend: str = "hybrid",
    num_threads: int = 0,
    cpu_fraction: float = 0.0,
    max_wave_slots: int = 0,
) -> Tuple[List[np.ndarray], BenchStats]:
    """
    Solve a batch of polar sweeps across CPU / GPU / Hybrid engines.

    Parameters
    ----------
    airfoils : sequence of Airfoil
    jobs : sequence of (airfoil_idx, PolarConfig, alphas_deg)
    backend : 'cpu' | 'gpu' | 'hybrid'
    num_threads : OpenMP threads (0 = auto-detect host CPU threads)
    cpu_fraction : fraction of polars assigned to CPU in hybrid mode (0.0 = auto-tune)
    max_wave_slots : GPU active resident polar slots (0 = auto-tune from SM count)

    Returns
    -------
    (polars_list, BenchStats)
    """
    lib = _load_lib()
    bmap = {"cpu": 0, "gpu": 1, "hybrid": 2}
    if backend not in bmap:
        raise ValueError(f"Unknown backend '{backend}', choose from 'cpu', 'gpu', 'hybrid'")

    n_af = len(airfoils)
    n_jobs = len(jobs)
    if not n_af or not n_jobs:
        raise ValueError("A batch requires airfoils and jobs")
    af_arr = (ctypes.c_void_p * n_af)(*[af._handle for af in airfoils])

    job_af_idx = np.empty(n_jobs, dtype=np.int32)
    job_cfgs = (XtPolarConfig * n_jobs)()
    job_off = np.empty(n_jobs, dtype=np.int32)
    job_len = np.empty(n_jobs, dtype=np.int32)

    alpha_chunks = []
    cur = 0
    for j, (af_i, cfg, alfs) in enumerate(jobs):
        a = np.ascontiguousarray(alfs, dtype=np.float32)
        index = operator.index(af_i)
        if not 0 <= index < n_af:
            raise IndexError(f"Job {j} references missing airfoil {index}")
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError(f"Job {j} requires a nonempty one-dimensional finite sweep")
        if cur + a.size > np.iinfo(np.int32).max:
            raise OverflowError("Batch too large for the native point offsets")
        job_af_idx[j] = index
        job_cfgs[j] = cfg.to_c()
        job_off[j] = cur
        job_len[j] = a.size
        alpha_chunks.append(a)
        cur += a.size

    all_alphas = np.concatenate(alpha_chunks)
    flat_out = np.empty(cur, dtype=POLAR_DTYPE)
    c_stats = XtBenchStats()

    lib.xt_solve_batch(
        af_arr, n_af,
        job_af_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        job_cfgs,
        all_alphas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        job_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        job_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n_jobs,
        bmap[backend],
        int(num_threads),
        float(cpu_fraction),
        int(max_wave_slots),
        flat_out.ctypes.data_as(ctypes.POINTER(XtPolarPoint)),
        ctypes.byref(c_stats),
    )

    polars = [flat_out[job_off[j]: job_off[j] + job_len[j]] for j in range(n_jobs)]
    stats = BenchStats(
        cpu_prep_ms=c_stats.cpu_prep_ms,
        h2d_ms=c_stats.h2d_ms,
        gpu_exec_ms=c_stats.gpu_exec_ms,
        cpu_exec_ms=c_stats.cpu_exec_ms,
        d2h_ms=c_stats.d2h_ms,
        total_ms=c_stats.total_ms,
        waves=int(c_stats.waves),
        gpu_steps=int(c_stats.gpu_steps),
    )
    return polars, stats
