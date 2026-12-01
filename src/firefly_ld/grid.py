"""The stagger_pollux grid on disk: where it is, which models it has, and the interpolation to a star.

The grid is a folder with `stagger_pollux_index.csv` and one .npz per model (written by
`firefly_ld.install_grid()`). A model file holds wavelengths [A] (n,), mus (10,) from 1.0 down and
intensities (n, 10) in photon units; angles or wavelengths that POLLUX does not give reliably are NaN.

Interpolation (`weights`): at each of the two metallicities that bracket the star, the models are
triangulated (Delaunay) in (Teff, logg), with the ExoTiC-LD scaling of the two axes, and the three
models of the triangle that holds the star are weighted linearly (barycentric). The two
metallicities are then weighted linearly in [Fe/H].
"""
import csv
import os

import numpy as np

INDEX = 'stagger_pollux_index.csv'
ENV_VAR = 'STAGGER_POLLUX_DIR'
SCALE = np.array([607., 1.54])     # ExoTiC-LD scaling of (Teff, logg): 607 K counts as much as 1.54 dex
MAX_DTEFF = 800.                   # largest Teff distance [K] from the star to a model used in a triangle
MAX_DLOGG = 1.0                    # ... and largest logg distance [dex]
NEAR = 0.3                         # a single model this close (scaled units: 180 K, or 0.46 dex) stands in for a missing triangle
DATA_ENV_VAR = 'FIREFLY_LD_DATA'

_index_cache = {}
_model_cache = {}


class GridNotFoundError(FileNotFoundError):
    """The stagger_pollux grid is not installed where it was looked for."""


def data_dir():
    """The package's data folder: $FIREFLY_LD_DATA, or ~/.firefly_ld (grid, downloads, ExoTiC-LD files)."""
    return os.path.abspath(os.path.expanduser(os.environ.get(DATA_ENV_VAR) or os.path.join('~', '.firefly_ld')))


def default_grid_dir():
    """Where install_grid() puts the grid when no folder is given: $STAGGER_POLLUX_DIR, or <data_dir()>/stagger_pollux."""
    return os.path.abspath(os.path.expanduser(os.environ.get(ENV_VAR) or os.path.join(data_dir(), 'stagger_pollux')))


def _candidates(path):
    if path is not None:               # a folder that is given is the only place looked in
        return [str(path), os.path.join(str(path), 'stagger_pollux')]
    return [default_grid_dir()]


def find_grid(path=None, required=False):
    """
    Folder of the grid (the one that holds stagger_pollux_index.csv), or None if it is not installed.

    `path` given: the grid folder itself, or a folder with 'stagger_pollux' inside it (e.g. an
    ExoTiC-LD data folder). Not given: the environment variable STAGGER_POLLUX_DIR, else
    ~/.firefly_ld/stagger_pollux (where install_grid() puts it).
    With required=True a missing grid raises GridNotFoundError instead of returning None.
    """
    tried = _candidates(path)
    for d in tried:
        if os.path.isfile(os.path.join(d, INDEX)):
            return d
    if required:
        raise GridNotFoundError("stagger_pollux grid not found: no '" + INDEX + "' in any of\n   " + '\n   '.join(tried) +
                                "\nGive its folder, set " + ENV_VAR + ", or make the grid with firefly_ld.install_grid() "
                                "(command line: firefly-ld install).")
    return None


def models(grid_dir=None):
    """The model table of the grid: dict of arrays 'file', 'M_H', 'alpha', 'Teff', 'logg' (one entry per model)."""
    grid_dir = find_grid(grid_dir, required=True)
    if grid_dir not in _index_cache:
        with open(os.path.join(grid_dir, INDEX), newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 0:
            raise ValueError('no models listed in ' + os.path.join(grid_dir, INDEX))
        _index_cache[grid_dir] = {'file': np.array([r['file'] for r in rows]),
                                  **{k: np.array([float(r[k]) for r in rows]) for k in ('M_H', 'alpha', 'Teff', 'logg')}}
    return _index_cache[grid_dir]


def weights(Teff, logg, M_H, grid_dir=None):
    """
    Models of the grid, and their weights, that make up a star.

    At each of the two metallicities that bracket M_H: the three models whose triangle in
    (Teff, logg) holds the star, weighted linearly. The two metallicities are then weighted
    linearly in [Fe/H]. Where the star is outside the models of a metallicity, or one of the
    three models is further than 800 K or 1.0 dex from it, the nearest model of that metallicity
    is taken, and that metallicity counts as covered only if the model is within 0.3 scaled
    units. If only one of the two metallicities is covered and it is the nearer one in [Fe/H],
    it is used alone. M_H outside the grid is clipped to its range.

    Returns (weights, inside, lines):
        weights : list of (row in the table of `models`, weight); the weights sum to 1
        inside  : True when the star is within the grid (a real interpolation)
        lines   : text, one line per metallicity, saying which models were used
    """
    from scipy.spatial import Delaunay
    idx = models(grid_dir)
    mhs = np.unique(idx['M_H'])
    inside = True
    mh = float(M_H)
    if mh < mhs[0] or mh > mhs[-1]:
        inside = False
        mh = float(np.clip(mh, mhs[0], mhs[-1]))
    m0, m1 = mhs[mhs <= mh].max(), mhs[mhs >= mh].min()
    f = 0.0 if m1 == m0 else (mh - m0) / (m1 - m0)
    x = np.array([Teff, logg], dtype=float) / SCALE
    planes = []                      # per metallicity: [m, weight in [Fe/H], covered, {row: weight}, text]
    for m, wm in ((m0, 1.0 - f), (m1, f)):
        if wm <= 1e-9:
            continue
        sel = np.where(idx['M_H'] == m)[0]
        pts = np.column_stack([idx['Teff'][sel], idx['logg'][sel]]) / SCALE
        covered = True
        simplex = -1
        if len(sel) >= 3:
            tri = Delaunay(pts)
            simplex = int(tri.find_simplex(x))
        if simplex >= 0:
            T = tri.transform[simplex]
            b = T[:2].dot(x - T[2])
            verts, bary = tri.simplices[simplex], np.clip(np.append(b, 1.0 - b.sum()), 0.0, 1.0)
            bary = np.where(bary < 1e-4, 0.0, bary)
            how = 'interpolated'
            # a triangle that reaches a model far from the star (e.g. a giant, for a cool dwarf at the edge
            # of the grid) is not used. 800 K bridges the holes left by models that are missing.
            far = np.abs(pts[verts[bary > 0]] - x) * SCALE
            if np.any(far[:, 0] > MAX_DTEFF) or np.any(far[:, 1] > MAX_DLOGG):
                simplex = -1
        if simplex < 0:
            dist = np.sqrt(np.sum((pts - x)**2, axis=1))
            verts, bary = np.array([np.argmin(dist)]), np.array([1.0])
            if dist[verts[0]] <= NEAR:
                how = 'no triangle of models around the star, nearest model is close'
            else:
                covered = False
                how = 'no close models around the star: NEAREST model'
        bary = bary / bary.sum()
        w_plane = {int(sel[v]): float(wv) for v, wv in zip(verts, bary) if wv > 0}
        text = ', '.join(f"{idx['Teff'][row]:.0f} K / {idx['logg'][row]:.2f} ({wv:.2f})" for row, wv in w_plane.items())
        planes.append([m, wm, covered, w_plane, how + ': ' + text])
    # one of the two metallicities has no models near the star: the other is used alone when it is the
    # nearer of the two in [Fe/H]; otherwise the star is outside the grid
    note = ''
    if len(planes) == 2 and planes[0][2] != planes[1][2]:
        good, poor = (planes[0], planes[1]) if planes[0][2] else (planes[1], planes[0])
        if good[1] >= 0.5:
            note = f" (alone: no models near the star at [Fe/H] = {poor[0]:+.1f})"
            good[1] = 1.0
            planes = [good]
    if not all(p[2] for p in planes):
        inside = False
    out, lines = {}, []
    for m, wm, covered, w_plane, text in planes:
        for row, wv in w_plane.items():
            out[row] = out.get(row, 0.0) + wm * wv
        lines.append(f"[Fe/H] = {m:+.1f} (weight {wm:.2f}){note}, {text}")
    return sorted(out.items()), inside, lines


def covers(Teff, logg, M_H, grid_dir=None):
    """True when the star is inside the grid, so that its intensities are a real interpolation."""
    return weights(Teff, logg, M_H, grid_dir)[1]


def intensities(Teff, logg, M_H, grid_dir=None, verbose=False):
    """
    Specific intensities of the grid interpolated to a star (see `weights`).

    Returns (wavelengths [A, air], mus, intensities[n_wavelength, n_mu]) in the form ExoTiC-LD takes
    as a 'custom' stellar model: photon units, mu = 1 in the first column. Angles and wavelengths
    that are not complete in every model used are left out (mu = 0.01 away from [Fe/H] = 0).
    Outside the grid the nearest models are used; check with `covers`, or see the warning with verbose=True.
    """
    grid_dir = find_grid(grid_dir, required=True)
    key = (grid_dir, float(Teff), float(logg), float(M_H))
    wts, inside, lines = weights(Teff, logg, M_H, grid_dir)
    if verbose:
        print(f"firefly_ld: Teff = {Teff:.0f} K, logg = {logg:.2f}, [Fe/H] = {M_H:+.2f}, from {len(wts)} model(s) in {grid_dir}")
        for line in lines:
            print('   ' + line)
        if not inside:
            print('   Warning: the star is outside the stagger_pollux grid; this is not a full interpolation.')
    if key not in _model_cache:
        idx = models(grid_dir)
        wvs = mus = total = None
        for row, w in wts:
            with np.load(os.path.join(grid_dir, idx['file'][row])) as d:
                w_i, mu_i, I_i = d['wavelengths'].astype(float), d['mus'].astype(float), d['intensities'].astype(float)
            if wvs is None:
                wvs, mus, total = w_i, mu_i, np.zeros_like(I_i)
            if not np.array_equal(mu_i, mus):
                raise ValueError('stagger_pollux: the mu angles of ' + str(idx['file'][row]) + ' differ from the other models')
            if w_i.shape != wvs.shape or not np.allclose(w_i, wvs, rtol=0, atol=1e-3):
                I_i = np.column_stack([np.interp(wvs, w_i, I_i[:, k]) for k in range(I_i.shape[1])])
            total += w * I_i
        red = wvs > 12000.5
        col = np.all(np.isfinite(total[red]), axis=0)
        if not col[0]:
            raise ValueError('stagger_pollux: a model used for this star has no disk-centre (mu = 1) intensities')
        mus, total = mus[col], total[:, col]
        keep = np.all(np.isfinite(total), axis=1)
        wvs, total = wvs[keep], total[keep]
        if len(_model_cache) >= 4:      # a few stars at most are kept in memory
            _model_cache.clear()
        _model_cache[key] = (wvs, mus, total)
    wvs, mus, total = _model_cache[key]
    if verbose:
        print(f"   {len(mus)} angles (mu = {', '.join(f'{m:g}' for m in mus)}), wavelengths {wvs[0]:.0f} to {wvs[-1]:.0f} A")
    return wvs, mus, total
