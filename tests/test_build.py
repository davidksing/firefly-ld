"""The build must give the same grid whatever the labels of the downloaded files say.

A small made-up 'download' (three models, black-body spectra with linear limb darkening) is written
three times: with correct labels, with the angle labels shifted by one place, and with the angles
shifted and every set of files stored under the name of another model. Each must build the same grid.

    python -m pytest tests            (or: python tests/test_build.py)
"""
import csv
import os
import sys
import tempfile
import zipfile

import numpy as np

from firefly_ld import build as B
from firefly_ld import check_grid, build_grid

MODELS = [(5000, 4.5, 0.60), (5500, 4.5, 0.50), (6000, 4.5, 0.40)]      # Teff, logg, linear limb-darkening coefficient
MH = 0.5
EDGES = {'UV': (2000., 3000.1), 'VIS': (3000.1, 12000.5), 'IR': (12000.5, 200001.)}
N = {'UV': 300, 'VIS': 1500, 'IR': 1500}


def _wave(rng):
    lo, hi = EDGES[rng]
    return np.geomspace(lo, hi, N[rng], endpoint=False)


def _planck(w, teff):
    return 1.0 / (w**5 * np.expm1(1.43878e8 / (w * teff)))


def _intensity(teff, u, rng, mu):
    """I(wavelength) at one angle, scaled so that the bolometric flux of the model is sigma Teff^4."""
    mus = np.array(B.LABELS)
    total = 0.0
    for r in B.RANGES:
        w = _wave(r)
        band = B._trapz(_planck(w, teff), w)
        total += B.disk_integral(mus, band * (1 - u * (1 - mus))) / B.QUAD
    return _planck(_wave(rng), teff) * (1 - u * (1 - mu)) * B.SIGMA_SB * teff**4 / total


def _flux(teff, u, rng):
    mus = np.array(B.LABELS)
    cols = np.array([_intensity(teff, u, rng, m) for m in mus])
    return np.array([B.disk_integral(mus, cols[:, k]) for k in range(cols.shape[1])]) / B.QUAD


def _write(folder, name, w, y):
    with zipfile.ZipFile(os.path.join(folder, 'spectra', name), 'w') as z:
        z.writestr(name[:-4], '\n'.join(f'{a:.6f} {b:.8e}' for a, b in zip(w, y)))


def make_download(root, shift_angles, misfile):
    inten, flux = os.path.join(root, 'I'), os.path.join(root, 'F')
    rows_i, rows_f = [], []
    for d in (inten, flux):
        os.makedirs(os.path.join(d, 'spectra'))
    for k, (teff, logg, u) in enumerate(MODELS):
        src_teff, _, src_u = MODELS[k - 1] if misfile else MODELS[k]      # what the files under this name really hold
        for rng in B.RANGES:
            w = _wave(rng)
            for j, label in enumerate(B.LABELS):
                mu = label if not shift_angles else (0.01 if j == 0 else B.LABELS[j - 1])
                name = f't{teff}_{rng}_mu{label:.2f}.spec.zip'
                _write(inten, name, w, _intensity(src_teff, src_u, rng, mu))
                rows_i.append(dict(file=name, metallic=MH, teff=teff, logg=logg, spec_range=rng, cos_theta=label, alpha=0.0))
            name = f't{teff}_{rng}_flux.spec.zip'
            _write(flux, name, w, _flux(teff, u, rng))                    # the flux spectra are under the right names
            rows_f.append(dict(file=name, metallic=MH, teff=teff, logg=logg, spec_range=rng, cos_theta='', alpha=0.0))
    for d, rows in ((inten, rows_i), (flux, rows_f)):
        with open(os.path.join(d, 'manifest.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return inten, flux


def _build(shift_angles, misfile):
    with tempfile.TemporaryDirectory() as root:
        inten, flux = make_download(root, shift_angles, misfile)
        out = os.path.join(root, 'grid')
        res = build_grid(inten, flux, out)
        assert res['built'] == len(MODELS), res
        assert check_grid(out)['passed'] == len(MODELS)
        got = {}
        for teff, logg, u in MODELS:
            with np.load(os.path.join(out, f't{teff}g{logg:.2f}m{MH:+.2f}a0.00.npz')) as d:
                w, mus, inten_arr = d['wavelengths'], d['mus'], d['intensities'].astype(float)
            vis = (w > 5000) & (w < 6000)
            prof = inten_arr[vis].mean(axis=0)
            got[teff] = prof / prof[0]
            ok = np.isfinite(got[teff])
            assert np.allclose(got[teff][ok], (1 - u * (1 - mus))[ok], atol=2e-4), (teff, got[teff])     # the right model, the right angles
            assert ok.sum() == (9 if shift_angles else 10)               # mu = 0.01 is not certain when the labels are shifted
        return got


def test_correct_labels():
    _build(shift_angles=False, misfile=False)


def test_shifted_angle_labels():
    _build(shift_angles=True, misfile=False)


def test_shifted_and_misfiled():
    _build(shift_angles=True, misfile=True)


def test_misfiled_only():
    _build(shift_angles=False, misfile=True)


def test_cache_follows_the_files():
    """A changed download must not be read from the cache of the old one."""
    with tempfile.TemporaryDirectory() as root:
        inten, flux = make_download(root, False, False)
        cache = os.path.join(root, 'cache.pkl')
        first = B.load_tables(inten, flux, cache)
        assert B.load_tables(inten, flux, cache)['I'] == first['I']
        name = sorted(os.listdir(os.path.join(inten, 'spectra')))[0]
        w = _wave(name.split('_')[1])
        _write(inten, name, w, np.full_like(w, 123.0))
        os.utime(os.path.join(inten, 'spectra', name), (1, 1))
        assert B.load_tables(inten, flux, cache)['I'] != first['I']


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ' + name)
    sys.exit(0)
