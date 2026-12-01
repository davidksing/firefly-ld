"""Tests of the limb rescaling and of the mode handling (no download needed).

    python -m pytest tests            (or: python tests/test_ld.py)
"""
import sys

import numpy as np

import firefly_ld as fld


def _spherical_profile(u1=0.4, u2=0.2, mu_cut=0.08, n=400):
    """A quadratic-law profile squeezed into mu_cut..1, with a steep fall to zero outside it, like a spherical model."""
    mus = np.linspace(0.0, 1.0, n)
    x = (mus - mu_cut) / (1 - mu_cut)
    law = 1 - u1 * (1 - x) - u2 * (1 - x)**2
    return mus, np.where(x > 0, law, 0.0) * (1 / (1 + np.exp(-(mus - mu_cut) / 0.004)))


def test_rescale_limb_recovers_the_law():
    mus, prof = _spherical_profile()
    even, resampled, mu_cri = fld.rescale_limb(mus, prof)
    assert len(even) == 16 and even[0] == 0.0 and even[-1] == 1.0
    assert 0.0 < mu_cri < 0.2
    u1, u2 = fld.quadratic_limb_rescaled(mus, prof, mu_min=0.2)
    # the cut is taken 4 points from the steepest point, so the law is recovered to about 0.005 at this sampling
    assert abs(u1 - 0.4) < 0.01 and abs(u2 - 0.2) < 0.01, (u1, u2)


def test_firefly_throughputs():
    for mode in fld.FIREFLY_MODES:
        w, t = fld.throughput(mode)
        assert len(w) == len(t) > 100 and np.all(np.diff(w) > 0) and np.nanmax(t) > 0
    assert fld.throughput('JWST_NIRCam_F322W2') is None
    assert fld.throughput('JWST_NIRISS_SOSSo2_firefly')[0][0] < 7000.      # Angstrom


def test_choose_grid_without_the_grid():
    import tempfile
    with tempfile.TemporaryDirectory() as d:                    # an empty folder: no stagger_pollux there
        name, reason = fld.choose_grid(5485., 4.45, 0.0, grid_dir=d)
        assert name == 'stagger' and 'not installed' in reason
        assert fld.choose_grid(4000., 4.6, 0.0, grid_dir=d)[0] == 'phoenix'


def test_limb_rescale_is_for_phoenix_only():
    class Star:                       # stands in for an ExoTiC-LD star of another grid
        firefly_model = 'stagger'
    try:
        fld.coefficients([8000., 12000.], 'PRISM', sld=Star(), limb_rescale=True)
        raise AssertionError('ValueError expected')
    except ValueError as e:
        assert 'phoenix' in str(e)


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ' + name)
    sys.exit(0)
