"""Tests of the interpolation on a small made-up grid (no download needed), and of the installed grid if there is one.

    python -m pytest tests            (or: python tests/test_grid.py)
"""
import os
import sys
import tempfile

import numpy as np

import firefly_ld as sp

MUS = np.array([1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01])
WVS = np.linspace(2000., 200000., 400)


def _value(teff, logg, mh):
    """Intensity scale of a made-up model: linear in the three parameters, so interpolation must be exact."""
    return 1.0 + teff / 1000. + 0.3 * logg + 0.5 * mh


def make_grid(folder, nan_limb_at=None):
    rows = []
    for mh in (-0.5, 0.0, 0.5):
        for teff in (5000., 5500., 6000.):
            for logg in (4.0, 4.5):
                inten = _value(teff, logg, mh) * np.outer(np.ones_like(WVS), MUS**0.5)
                if nan_limb_at is not None and mh == nan_limb_at:
                    inten[:, -1] = np.nan
                name = f't{teff:.0f}g{logg:.2f}m{mh:+.2f}.npz'
                np.savez(os.path.join(folder, name), wavelengths=WVS, mus=MUS, intensities=inten.astype(np.float32))
                rows.append(f'{name},{mh},0.0,{teff:.0f},{logg}')
    with open(os.path.join(folder, sp.INDEX), 'w') as f:
        f.write('file,M_H,alpha,Teff,logg\n' + '\n'.join(rows) + '\n')
    return folder


def test_interpolation_is_linear():
    with tempfile.TemporaryDirectory() as d:
        make_grid(d)
        star = (5320., 4.3, 0.2)
        wts, inside, lines = sp.weights(*star, d)
        assert inside
        assert abs(sum(w for _, w in wts) - 1.0) < 1e-9
        assert len(lines) == 2                               # two metallicities
        wvs, mus, inten = sp.intensities(*star, d)
        assert mus[0] == 1.0 and inten.shape == (len(wvs), len(mus))
        assert np.allclose(inten[:, 0], _value(*star), rtol=1e-5)


def test_on_a_model_and_outside():
    with tempfile.TemporaryDirectory() as d:
        make_grid(d)
        wts, inside, _ = sp.weights(5500., 4.5, 0.0, d)
        assert inside and len(wts) == 1 and abs(wts[0][1] - 1.0) < 1e-9
        assert not sp.covers(4000., 4.5, 0.0, d)            # too cool
        assert not sp.covers(5500., 4.3, 1.0, d)            # metallicity out of range
        assert sp.covers(5500., 4.3, 0.5, d)


def test_uncertain_angles_are_dropped():
    with tempfile.TemporaryDirectory() as d:
        make_grid(d, nan_limb_at=0.5)
        assert len(sp.intensities(5320., 4.3, -0.2, d)[1]) == 10      # solar and -0.5 only: all angles
        mus = sp.intensities(5320., 4.3, 0.2, d)[1]                   # uses +0.5: mu = 0.01 is left out
        assert len(mus) == 9 and mus[-1] == 0.05


def test_find_grid():
    with tempfile.TemporaryDirectory() as d:
        assert sp.find_grid(d) != d                          # nothing there (an installed grid may be found instead)
        sub = os.path.join(d, 'stagger_pollux')
        os.mkdir(sub)
        make_grid(sub)
        assert sp.find_grid(d) == sub and sp.find_grid(sub) == sub
        saved = os.environ.pop('STAGGER_POLLUX_DIR', None)
        try:
            if sp.find_grid() is None:                       # no installed grid: a missing one must raise
                try:
                    sp.find_grid(os.path.join(d, 'nowhere'), required=True)
                    raise AssertionError('GridNotFoundError expected')
                except sp.GridNotFoundError:
                    pass
        finally:
            if saved is not None:
                os.environ['STAGGER_POLLUX_DIR'] = saved


def test_installed_grid():
    """On a machine with the real grid: WASP-39 is inside it and the coefficients are as expected."""
    grid = sp.find_grid()
    if grid is None:
        print('   (no installed grid: skipped)')
        return
    assert sp.covers(5485., 4.453, 0.01, grid)
    assert not sp.covers(4100., 4.6, 0.0, grid)              # a cool dwarf is outside
    ld = sp.coefficients([8000., 12000.], 'JWST_NIRSpec_Prism', 5485., 4.453, 0.01, mu_min=0.2, grid_dir=grid)
    assert ld['model'] == 'stagger_pollux' and abs((ld['u1'] + ld['u2']) - 0.462) < 0.003


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ' + name)
    sys.exit(0)
