"""Input that does not fit the fixed arrays must be refused, not written past their end."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import xfoil_turbo as xt


def outline(upper, lower):
    """A thin section with the given number of panels on each side."""
    t = np.linspace(0.0, 1.0, upper + 1)[::-1]
    b = np.linspace(0.0, 1.0, lower + 1)[1:]
    return np.concatenate([t, b]), np.concatenate([0.1 * t * (1 - t), -0.1 * b * (1 - b)])


def solves(airfoil):
    return bool(xt.solve_polar(airfoil, alphas=[2.0], config=xt.PolarConfig(re=1e6))["converged"][0])


def flap():
    airfoil = xt.Airfoil.naca(2412)
    before = [v.copy() for v in airfoil.xy(use_buffer=True)]
    airfoil.flap(0.7, -50.0, 40.0, repanel=False)
    assert all(np.array_equal(p, q) for p, q in zip(before, airfoil.xy(use_buffer=True)))
    assert solves(airfoil)


def one_side():
    assert not solves(xt.Airfoil.from_xy(*outline(470, 20), repanel=False))
    assert solves(xt.Airfoil.naca(2412))


def many_points():
    airfoil = xt.Airfoil.from_xy(*outline(330, 330), repanel=False)
    assert len(airfoil.xy()[0]) == 160
    assert solves(xt.Airfoil.naca(2412))


def panel_count():
    for npan in (5, 600):
        try:
            xt.Airfoil.naca(2412, xt.PanelParams(npan=npan))
        except ValueError:
            continue
        raise AssertionError(f"{npan} panel nodes were accepted")


def corners():
    x, y = outline(245, 245)
    for doubled in (5, 40, 482):
        i = np.arange(5, 5 + doubled)
        airfoil = xt.Airfoil.from_xy(np.insert(x, i, x[i]), np.insert(y, i, y[i]), panel=xt.PanelParams(npan=498))
        assert len(airfoil.xy()[0]) == 500
    assert solves(xt.Airfoil.naca(2412))


CASES = {f.__name__: f for f in (flap, one_side, many_points, panel_count, corners)}


def check(name):
    """Each case has its own process, because a write past an array can end it."""
    run = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[-500:]


def test_flap_with_too_many_points(): check("flap")
def test_too_many_points_on_one_side(): check("one_side")
def test_airfoil_with_more_points_than_panels(): check("many_points")
def test_panel_count_out_of_range(): check("panel_count")
def test_corners_that_exceed_the_panel_nodes(): check("corners")


if __name__ == "__main__":
    for case in sys.argv[1:] or CASES:
        CASES[case]()
        print("ok", case)
