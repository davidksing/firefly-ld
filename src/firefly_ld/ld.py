"""Limb-darkening coefficients as the FIREFLy JWST reduction computes them.

Stellar grids ('model'):
    'stagger_pollux'  3D STAGGER intensities from POLLUX, interpolated to the star (grid.py)
    'stagger', 'phoenix', 'mps1', 'mps2', ...   the grids of ExoTiC-LD, with its 'trilinear' option
    'auto'            'stagger_pollux' when that grid is installed and the star is inside it;
                      else 'stagger', or 'phoenix' when the star is too cool for the stagger grid

Every grid goes through ExoTiC-LD for the instrument throughput and the band integral. For
'phoenix' the quadratic law is then fitted the FIREFLy way (`quadratic_limb_rescaled`): the
PHOENIX models are spherical, so their intensity drops steeply to zero inside mu = 0. The limb is
cut where that drop is, mu is rescaled so that the cut is mu = 0, the profile is resampled on 16
even steps in mu, and the law is fitted to the points with mu >= mu_min. This is the numerical
max-derivative rescaling of Sing et al. 2026, AJ 172, 248 (Section III.1.1), which also recommends
mu_min = 0.2 for all grids.

Instrument modes: any ExoTiC-LD mode name (e.g. 'JWST_NIRCam_F322W2'), or one of the FIREFLy
throughput curves that come with this package: 'PRISM', 'G395H' (NIRSpec, from pandeia) and
'JWST_NIRISS_SOSSo2_firefly' (SOSS order 2, extended). Or give your own throughput.
"""
import glob
import os
import pickle

import numpy as np

from .grid import data_dir, find_grid, intensities, weights

EXOTIC_GRIDS = ('stagger', 'phoenix', 'mps1', 'mps2', 'kurucz')
FIREFLY_MODES = ('PRISM', 'G395H', 'JWST_NIRISS_SOSSo2_firefly')
_throughput_cache = {}


# ------------------------------------------------------------------------------------------------
# where things are
# ------------------------------------------------------------------------------------------------
def _exotic_data_path(ld_data_path, grid_dir):
    """The ExoTiC-LD data folder: the one given; else the folder that holds the grid if it is one; else <data_dir()>/exotic_ld_data."""
    if ld_data_path is not None:
        return str(ld_data_path)
    if grid_dir is not None:
        parent = os.path.dirname(os.path.abspath(grid_dir))
        if os.path.isdir(os.path.join(parent, 'Sensitivity_files')) or glob.glob(os.path.join(parent, '*_throughput.csv')):
            return parent
    return os.path.join(data_dir(), 'exotic_ld_data')


def _grid(grid_dir, ld_data_path):
    """The stagger_pollux grid: `grid_dir`, else 'stagger_pollux' inside the ExoTiC-LD data folder, else the default place. None if not installed."""
    if grid_dir is not None:
        return find_grid(grid_dir)
    if ld_data_path is not None:
        found = find_grid(ld_data_path)
        if found is not None:
            return found
    return find_grid()


# ------------------------------------------------------------------------------------------------
# which grid
# ------------------------------------------------------------------------------------------------
def choose_grid(Teff, logg, M_H=0.0, grid_dir=None, ld_data_path=None, verbose=False):
    """
    The stellar grid FIREFLy uses for a star ('auto'). Returns (name, reason).

    'stagger_pollux' when that grid is installed and the star is inside it (its models can be
    interpolated). Otherwise 'stagger', or 'phoenix' when the star is cooler than the coolest
    stagger model within 0.5 dex of its logg (dwarfs: 4500 K, giants: 4000 K): below that
    ExoTiC-LD could only take a hotter or much lower gravity model.
    """
    note = ''
    pollux = _grid(grid_dir, ld_data_path)
    if pollux is None:
        note = 'stagger_pollux grid not installed; '
    else:
        try:
            w, inside, _ = weights(Teff, logg, M_H, pollux)
        except Exception as e:
            inside, note = False, 'stagger_pollux grid could not be read (' + str(e) + '); '
        else:
            if inside:
                reason = (f'Teff = {Teff:.0f} K, logg = {logg:.2f}, [Fe/H] = {M_H:+.2f} is inside the stagger_pollux grid: '
                          f'interpolated from {len(w)} models')
                if verbose:
                    print('Limb-darkening grid: stagger_pollux   (' + reason + ')')
                return 'stagger_pollux', reason
            note = 'star is outside the stagger_pollux grid; '
    teff_min = None
    try:
        from importlib import resources
        with open(str(resources.files('grid_build.kd_trees').joinpath('stagger_tree.pickle')), 'rb') as f:
            tree = pickle.load(f)
        pts = np.asarray(tree.data) * np.array([1.00, 607., 1.54])     # ExoTiC-LD scaling -> (M_H, Teff, logg)
        near = np.abs(pts[:, 2] - logg) <= 0.5
        if np.any(near):
            teff_min = float(np.min(pts[near, 1]))
    except Exception:
        teff_min = None
    if teff_min is None:
        teff_min = 4500.0 if logg > 2.75 else 4000.0                    # stagger grid limits, if the table cannot be read
    if Teff < teff_min:
        grid, reason = 'phoenix', (note + f'Teff = {Teff:.0f} K is below the coolest stagger model for logg = {logg:.2f} '
                                   f'({teff_min:.0f} K): using phoenix')
    else:
        grid, reason = 'stagger', note + f'Teff = {Teff:.0f} K is inside the stagger grid (coolest model for logg = {logg:.2f}: {teff_min:.0f} K)'
    if verbose:
        print('Limb-darkening grid: ' + grid + '   (' + reason + ')')
    return grid, reason


# ------------------------------------------------------------------------------------------------
# throughputs
# ------------------------------------------------------------------------------------------------
def throughput(mode):
    """
    (wavelengths [A], throughput) of one of the FIREFLy curves that come with the package:
    'PRISM', 'G395H', 'JWST_NIRISS_SOSSo2_firefly'. None for any other mode (an ExoTiC-LD mode name).
    """
    key = 'JWST_NIRISS_SOSSo2_firefly' if 'SOSSo2_firefly' in str(mode) else str(mode)
    if key not in FIREFLY_MODES:
        return None
    if key not in _throughput_cache:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'throughputs', key + '.npz')) as d:
            _throughput_cache[key] = (d['wavelengths'].astype(float), d['throughput'].astype(float))
    return _throughput_cache[key]


# ------------------------------------------------------------------------------------------------
# the star
# ------------------------------------------------------------------------------------------------
def limb_darkening(Teff, logg, M_H, model='auto', grid_dir=None, ld_data_path=None, verbose=False):
    """
    The exotic_ld.StellarLimbDarkening of a star for one stellar grid (see the top of this file).

    For 'stagger_pollux' the grid intensities interpolated to the star are given to ExoTiC-LD as a
    'custom' stellar model; the other grids are read by ExoTiC-LD (interpolate_type='trilinear').
    The object has the grid name in `.firefly_model`. Use it as any ExoTiC-LD object, or pass it to
    `coefficients`.
    """
    from exotic_ld import StellarLimbDarkening
    if model == 'auto':
        model = choose_grid(Teff, logg, M_H, grid_dir, ld_data_path, verbose=verbose)[0]
    if model == 'stagger_pollux':
        pollux = _grid(grid_dir, ld_data_path)
        if pollux is None:
            find_grid(grid_dir if grid_dir is not None else None, required=True)      # raises, with where it was looked for
        wvs, mus, inten = intensities(Teff, logg, M_H, pollux, verbose=verbose)
        sld = StellarLimbDarkening(M_H=M_H, Teff=Teff, logg=logg, ld_model='custom', ld_data_path=_exotic_data_path(ld_data_path, pollux),
                                   custom_wavelengths=wvs, custom_mus=mus, custom_stellar_model=inten, verbose=1 if verbose else 0)
    else:
        sld = StellarLimbDarkening(M_H=M_H, Teff=Teff, logg=logg, ld_model=model, ld_data_path=_exotic_data_path(ld_data_path, _grid(grid_dir, ld_data_path)),
                                   interpolate_type='trilinear', verbose=1 if verbose else 0)
    sld.firefly_model = model
    return sld


# ------------------------------------------------------------------------------------------------
# the law
# ------------------------------------------------------------------------------------------------
def _quadratic_law():
    from astropy.modeling.models import custom_model

    @custom_model
    def quadratic_limb_darkening(x, aLD=0.0, bLD=0.0):
        return 1. - aLD * (1. - x) - bLD * (1. - x) ** (4. / 2.)
    return quadratic_limb_darkening()


def rescale_limb(mus, I_mu, n=16):
    """
    Cut the limb of a spherical model (PHOENIX) and put its profile on an even grid of mu.

    The limb is where I(mu) falls fastest (largest dI/dmu); the cut, mu_cri, is taken 4 points
    inside it. mu is rescaled to (mu - mu_cri) / (1 - mu_cri), so the cut becomes mu = 0, and the
    profile is interpolated (cubic) on `n` even steps from 0 to 1.
    Returns (mus, I_mu) of the resampled profile, and mu_cri.
    """
    from scipy.interpolate import interp1d
    mus, I_mu = np.asarray(mus, float), np.asarray(I_mu, float)
    mu_cri = mus[np.argmax(np.gradient(I_mu, mus)) - 4]
    mu_new = (mus - mu_cri) / (1 - mu_cri)
    good = (mu_new > 0).nonzero()
    even = np.linspace(0., 1., n)
    return even, interp1d(mu_new[good], I_mu[good], kind='cubic', fill_value='extrapolate')(even), float(mu_cri)


def quadratic_limb_rescaled(mus, I_mu, mu_min=0.2):
    """(u1, u2) of the quadratic law fitted to a profile after `rescale_limb`, for mu >= mu_min. The FIREFLy procedure for PHOENIX."""
    from astropy.modeling.fitting import LevMarLSQFitter
    even, prof, _ = rescale_limb(mus, I_mu)
    keep = (even >= mu_min).nonzero()
    fit = LevMarLSQFitter()(_quadratic_law(), even[keep], prof[keep], maxiter=500)
    u1, u2 = fit.parameters
    return float(u1), float(u2)


def coefficients(wavelength_ranges, mode, Teff=None, logg=None, M_H=None, model='auto', mu_min=0.2, nonlinear=False,
                 limb_rescale=None, custom_wavelengths=None, custom_throughput=None, grid_dir=None, ld_data_path=None,
                 sld=None, verbose=False):
    """
    Quadratic limb-darkening coefficients of a star in one or more wavelength bins, as FIREFLy computes them.

    wavelength_ranges : (lo, hi) in Angstrom, or a list / array of them, shape (n, 2)
    mode       : ExoTiC-LD mode name, or 'PRISM', 'G395H', 'JWST_NIRISS_SOSSo2_firefly' (FIREFLy curves, see `throughput`);
                 'custom' with custom_wavelengths [A] and custom_throughput
    model      : stellar grid, or 'auto' (see `choose_grid`)
    mu_min     : the law is fitted to mu >= mu_min. Default 0.2, as recommended by Sing et al. 2026
    nonlinear  : also the 4-parameter non-linear law, 'c1'..'c4' (always fitted by ExoTiC-LD directly, also for phoenix)
    limb_rescale : for 'phoenix' only, the one spherical grid. None or True = cut and rescale the limb (FIREFLy);
                 False = fit the PHOENIX profile as ExoTiC-LD gives it. True with another grid is an error.
    sld        : a star from `limb_darkening`, to compute several modes without reading the grid again
                 (Teff, logg, M_H and model are then not needed)
    Returns a dict: 'model', 'u1', 'u2' (and 'c1'..'c4'); arrays of length n, or floats for a single (lo, hi).
    """
    ranges = np.asarray(wavelength_ranges, dtype=float)
    single = ranges.ndim == 1
    ranges = np.atleast_2d(ranges)
    if sld is None:
        if Teff is None or logg is None or M_H is None:
            raise ValueError('coefficients: give Teff, logg and M_H (or sld)')
        sld = limb_darkening(Teff, logg, M_H, model, grid_dir, ld_data_path, verbose=verbose)
    model = getattr(sld, 'firefly_model', model)
    if limb_rescale and model != 'phoenix':
        raise ValueError(f"limb_rescale is for the 'phoenix' grid only (spherical models); the grid here is '{model}', "
                         "which is plane-parallel or 3D and has no limb to cut")
    limb_rescale = (model == 'phoenix') and limb_rescale is not False
    kw = dict(mode=mode, mu_min=mu_min)
    own = throughput(mode)
    if custom_wavelengths is not None:
        kw.update(mode='custom', custom_wavelengths=np.asarray(custom_wavelengths, float), custom_throughput=np.asarray(custom_throughput, float))
    elif own is not None:
        kw.update(mode='custom', custom_wavelengths=own[0], custom_throughput=own[1])
    out = {'model': model, 'u1': np.empty(len(ranges)), 'u2': np.empty(len(ranges))}
    if nonlinear:
        out.update({c: np.empty(len(ranges)) for c in ('c1', 'c2', 'c3', 'c4')})
    for i, rng in enumerate(ranges):
        u1, u2 = sld.compute_quadratic_ld_coeffs(wavelength_range=rng, **kw)
        if limb_rescale:
            u1, u2 = quadratic_limb_rescaled(sld.mus, sld.I_mu, mu_min)
        out['u1'][i], out['u2'][i] = u1, u2
        if nonlinear:
            for c, v in zip(('c1', 'c2', 'c3', 'c4'), sld.compute_4_parameter_non_linear_ld_coeffs(wavelength_range=rng, **kw)):
                out[c][i] = v
    if single:
        out = {k: (v if k == 'model' else float(v[0])) for k, v in out.items()}
    return out
