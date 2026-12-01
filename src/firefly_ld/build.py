#!/usr/bin/env python3
"""Build the 'stagger_pollux' limb-darkening grid from the POLLUX downloads.

Input : --download  folder written by `firefly-ld download`
                    (collection STAGGER-INTENSITY: 10 angles x 3 spectral ranges per model)
        --flux      folder written by `firefly-ld download --collection STAGGER-SPEC`
                    (the disk-integrated flux spectrum of every model). Optional but strongly
                    advised: without it the misfiled models cannot be found (see below).
Output: <out>/stagger_pollux_index.csv     the models that are used
        <out>/stagger_pollux_excluded.csv  the models left out, and why
        <out>/<model>.npz                  wavelengths [A] (n,), mus (10,) from 1.0 down,
                                           intensities (n, 10) float32 in photon units

    firefly-ld build --download STAGGER-INTENSITY --flux STAGGER-SPEC \
        --exotic-stagger exotic_stagger --out /path/to/grid

firefly_ld.install_grid() does the two downloads, this build and the check in one call.

Why this is more than a format conversion. The files of the POLLUX collection are not all
what their names say (download of 29 Nov 2026):
  1. Angles. Outside [Fe/H] = 0 the ten files of a model are rotated by one place: the file
     labelled mu = 0.90 is the disk centre, 0.80 is mu = 0.9, ..., 0.01 is mu = 0.05. The
     file labelled 1.00 is a limb (mu = 0.01) spectrum, but not always of the same model.
  2. Models. Whole sets are filed under another model (at [Fe/H] = +0.5 most sets are under
     the name of the next model of the list), and single spectral ranges can be too.
So each set of files is identified from its physics, not from its name:
  - order of the angles: from the brightness (it must fall from centre to limb in the
    visible and the infrared);
  - which model: the intensities integrated over angle, F = 2 pi int I mu dmu, must give the
    flux spectrum of the model (STAGGER-SPEC) in every band of the range, to 1% (2% in the
    UV), and the bolometric flux must give its Teff: |Teff_eff / Teff - 1| < 0.25%
    (0.15% for a set taken from under another name). The flux spectra are checked the same
    way (sigma Teff^4) before they are used; a few of those are misfiled too.
A model is built when its visible and infrared sets are found. Its UV set is optional (the
UV rows are NaN without it and the index says uv_ok = 0). Where the angle of a column is not
certain the column is NaN: mu = 0.01 of every rotated set, and mu = 0.05 when that file is
brighter than mu = 0.1. NaN columns and rows are dropped when the grid is read.

Models that POLLUX does not give correctly can be filled from the stagger grid of ExoTiC-LD
(--exotic-stagger <folder>; [M/H] = 0, -1, -2, -3 only; files that are not there
are downloaded, 17 MB each). Those files are the same OPTIM3D spectra. One is accepted only if
its angle-integrated intensities have the shape of the POLLUX flux spectrum of the model: the
same ratio, to 1%, in the bands from 0.35 to 4 micron (2% in the UV band), after allowing for a
difference in Teff of at most 0.5% between the two spectra. It is then scaled so that its
bolometric flux is that of the model. (The absolute scale of the ExoTiC-LD files
is not always the same: the 7000 K solar model is a factor 4 pi / 10 too bright. ExoTiC-LD
normalises every model to the disk centre and is not affected; the interpolation here weights
the models by their intensities and needs the scale.)

Intensities: POLLUX gives erg/cm^2/s/A/sr; exotic-ld wants photon units, so they are multiplied
by the wavelength (the constant h*c does not matter: exotic-ld normalises to mu = 1).
Wavelengths are kept as given (air).
"""
import argparse
import csv
import io
import os
import pickle
import sys
import zipfile
from collections import defaultdict

import numpy as np
from scipy.interpolate import PchipInterpolator

INDEX = 'stagger_pollux_index.csv'
EXCLUDED = 'stagger_pollux_excluded.csv'
RANGES = ('UV', 'VIS', 'IR')
LABELS = [1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01]          # the mu of the file names
# bands [A] of each range; the first is the whole range (for the bolometric flux)
BANDS = {'UV': [(2000., 3000.1), (2500., 2900.)],
         'VIS': [(3000.1, 12000.5), (3500., 4500.), (5000., 6000.), (9000., 10000.)],
         'IR': [(12000.5, 200001.), (15000., 17000.), (20000., 22000.), (39500., 40500.)]}
TOL_BAND = {'UV': 0.02, 'VIS': 0.01, 'IR': 0.01}     # intensity set against flux spectrum, per band
TOL_TEFF_OWN = 0.0025                                # Teff from the bolometric flux, set under its own name (1% in flux)
TOL_TEFF_OTHER = 0.0015                              # ... set taken from under another name, and flux spectra
QUAD = 1.0025                                        # the 10-angle quadrature gives 1.002-1.003 for a correct set
SIGMA_SB = 5.670374e-5
_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
_X = np.linspace(0., 1., 2001)


def read_spectrum(zip_path):
    """(wavelength [A], intensity or flux) of one downloaded spectrum."""
    with zipfile.ZipFile(zip_path) as outer:
        inner_names = [n for n in outer.namelist() if n.lower().endswith('.zip')]
        zf = zipfile.ZipFile(io.BytesIO(outer.read(inner_names[0]))) if inner_names else outer
        spec = [n for n in zf.namelist() if n.endswith('.spec')]
        if len(spec) != 1:
            raise ValueError('expected one .spec file in ' + zip_path)
        data = np.loadtxt(io.BytesIO(zf.read(spec[0])), usecols=(0, 1))
    return data[:, 0], data[:, 1]


def band_integrals(w, y, rng):
    return [float(_trapz(y[(w >= lo) & (w < hi)], w[(w >= lo) & (w < hi)])) for lo, hi in BANDS[rng]]


def disk_integral(mus, values):
    """2 pi int I mu dmu from the angles given (I mu = 0 at mu = 0)."""
    o = np.argsort(mus)
    f = PchipInterpolator(np.concatenate([[0.], mus[o]]), np.concatenate([[0.], (values * mus)[o]]))
    return 2 * np.pi * _trapz(f(_X), _X)


def _signature(*folders):
    """Names, sizes and times of the downloaded files: the cache is only valid for exactly these."""
    sig = []
    for folder in folders:
        d = os.path.join(folder, 'spectra') if folder else None
        if d and os.path.isdir(d):
            for e in sorted(os.scandir(d), key=lambda e: e.name):
                st = e.stat()
                sig.append((e.name, st.st_size, int(st.st_mtime)))
    return sig


def load_tables(download, flux, cache):
    """Band integrals of every file (cached: reading 5900 spectra takes a few minutes)."""
    sig = _signature(download, flux)
    if cache and os.path.exists(cache):
        try:
            with open(cache, 'rb') as f:
                tab = pickle.load(f)
            if tab.get('signature') == sig:
                return tab
            print('   the downloaded files have changed: reading them again', flush=True)
        except Exception:
            pass
    tab = {'I': {}, 'F': {}, 'path': {}, 'alpha': {}, 'signature': sig}
    with open(os.path.join(download, 'manifest.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    for n, r in enumerate(rows):
        key = (float(r['metallic']), int(r['teff']), float(r['logg']), r['spec_range'], round(float(r['cos_theta']), 2))
        path = os.path.join(download, 'spectra', r['file'])
        if not os.path.exists(path):
            continue
        tab['I'][key] = band_integrals(*read_spectrum(path), r['spec_range'])
        tab['path'][key] = path
        tab['alpha'][key[:3]] = float(r['alpha'])
        if (n + 1) % 500 == 0:
            print(f'   read {n + 1}/{len(rows)} intensity spectra', flush=True)
    if flux:
        with open(os.path.join(flux, 'manifest.csv'), newline='') as f:
            for r in csv.DictReader(f):
                path = os.path.join(flux, 'spectra', r['file'])
                if os.path.exists(path):
                    key = (float(r['metallic']), int(r['teff']), float(r['logg']), r['spec_range'])
                    tab['F'][key] = band_integrals(*read_spectrum(path), r['spec_range'])
    if cache:
        with open(cache, 'wb') as f:
            pickle.dump(tab, f)
    return tab


def block_orders(tab, mh, label, rng):
    """
    The possible readings of the ten files filed under one model name and range:
    list of (kind, file labels in order of mu, mus). 'kind' is 'as labelled' or 'rotated'.
    In the visible and infrared the brightness must fall with mu; in the UV (limb brightening
    is possible) both readings are returned and the flux spectrum decides.
    """
    nb = len(BANDS[rng])
    tot = np.array([tab['I'].get((mh,) + label + (rng, l), [np.nan] * nb)[0] for l in LABELS])
    out = []
    as_labelled = (LABELS, np.array(LABELS))
    rotated = (LABELS[1:], np.array(LABELS[:9]))                 # file 0.90 is mu = 1, ..., file 0.01 is mu = 0.05
    if rng == 'UV':
        if np.isfinite(tot).all():
            out.append(('as labelled',) + as_labelled)
        if np.isfinite(tot[1:]).all():
            out.append(('rotated',) + rotated)
        return out
    if np.isfinite(tot).all() and np.all(np.diff(tot) < 0):
        out.append(('as labelled',) + as_labelled)
    elif np.isfinite(tot[1:]).all() and np.all(np.diff(tot[1:9]) < 0):
        if tot[9] < tot[8]:
            out.append(('rotated',) + rotated)
        else:                                                    # the mu = 0.05 file is not of this model
            out.append(('rotated, no mu=0.05', LABELS[1:9], np.array(LABELS[:8])))
    return out


def flux_of(photon_inten, w):
    """Bolometric flux [erg/cm^2/s] of a model array as stored (I * wavelength, 10 angles)."""
    i_bol = _trapz(photon_inten / w[:, None], w, axis=0)
    return disk_integral(np.array(LABELS), i_bol)


_exotic_nodes = None


def exotic_model(folder, row, anchors, tab, ref_wvs):
    """
    The model of `row` from the ExoTiC-LD stagger grid, scaled to the POLLUX flux spectrum.
    Returns (intensities as stored, text saying where it came from, scale) or a string saying why not,
    or None when ExoTiC-LD does not have the model.
    """
    global _exotic_nodes
    if _exotic_nodes is None:
        try:
            from importlib import resources
            with open(str(resources.files('grid_build.kd_trees').joinpath('stagger_tree.pickle')), 'rb') as f:
                _exotic_nodes = np.round(np.asarray(pickle.load(f).data) * np.array([1.00, 607., 1.54]), 2)
        except Exception as e:                                   # exotic-ld is not installed here
            print('exotic-ld model list not available (' + str(e) + '): nothing is filled from it')
            _exotic_nodes = np.zeros((0, 3))
    mh, teff, logg = float(row['M_H']), int(row['Teff']), float(row['logg'])
    near = _exotic_nodes[(_exotic_nodes[:, 0] == mh) & (np.abs(_exotic_nodes[:, 2] - logg) < 0.06)]
    near = near[np.abs(near[:, 1] - teff) <= 150.]               # ExoTiC-LD files are under the nominal Teff of the grid
    if len(near) == 0:
        return None
    node = near[np.argmin(np.abs(near[:, 1] - teff))]
    key = (mh, teff, logg)
    if key not in anchors:
        return 'no correct flux spectrum of the model to test it against'
    rel = os.path.join('MH' + str(round(float(node[0]), 2) + 0.0), 'teff' + str(int(round(node[1]))), 'logg' + str(round(float(node[2]), 1)),
                       'stagger_spectra.dat')
    path = os.path.join(folder, rel)
    if not os.path.exists(path):
        import urllib.request
        url = 'https://www.star.bris.ac.uk/exotic-ld-data/stagger/' + rel.replace(os.sep, '/')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print('   downloading ' + url, flush=True)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (firefly_ld build)'})
            with urllib.request.urlopen(req, timeout=600) as resp, open(path + '.part', 'wb') as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(path + '.part', path)
        except Exception as e:
            return 'download failed (' + str(e) + ')'
    mus = np.loadtxt(path, skiprows=1, max_rows=1)
    data = np.loadtxt(path, skiprows=2)
    w, inten = data[:, 0], data[:, 1:]                           # photon units: proportional to I[erg] * wavelength
    if inten.shape[1] != len(LABELS) or not np.allclose(mus, LABELS, atol=1e-3):
        return 'its angles are not the ten of the grid'
    energy = inten / w[:, None]
    for rng in ('VIS', 'IR'):
        m = (w >= BANDS[rng][0][0]) & (w < BANDS[rng][0][1])
        if not np.all(np.diff(_trapz(energy[m], w[m], axis=0)) < 0):
            return 'brightness does not fall from centre to limb'
    # intensity / flux spectrum in every band. For the same model it is one constant (the unit of the file).
    # A small difference in Teff between the two spectra tilts it smoothly with wavelength:
    # d ln B / d ln T = x / (1 - exp(-x)), x = h c / (lambda k T). Such a tilt is allowed up to 0.5% in Teff
    # (25-35 K; the ExoTiC-LD files are filed under the nominal Teff and need not be the same snapshots).
    ratios, xs, uv = [], [], []
    total_i = total_f = 0.0
    for rng in RANGES:
        fl = tab['F'][(mh,) + anchors[key] + (rng,)]
        for n, ((lo, hi), f_band) in enumerate(zip(BANDS[rng], fl)):
            m = (w >= lo) & (w < hi)
            val = disk_integral(np.array(LABELS), _trapz(energy[m], w[m], axis=0)) / QUAD
            if n == 0:                                           # the whole range: for the scale
                total_i, total_f = total_i + val, total_f + f_band
                continue
            x = 1.43878e8 / (0.5 * (lo + hi) * teff)
            ratios.append(val / f_band); xs.append(x / (1 - np.exp(-x))); uv.append(rng == 'UV')
    ratios, xs, uv = np.log(np.array(ratios)), np.array(xs), np.array(uv)
    slope, const = np.polyfit(xs, ratios, 1)                     # slope = dT/T
    resid = ratios - (const + slope * xs)
    if abs(slope) > 0.005:
        return (f'its spectrum is not that of the model (intensity / flux spectrum varies over the bands as for a '
                f'Teff different by {100 * slope:+.2f}%)')
    if np.max(np.abs(resid[~uv])) > TOL_BAND['VIS'] or np.max(np.abs(resid)) > TOL_BAND['UV']:
        return f'its spectrum is not that of the model (intensity / flux spectrum scatters by {100 * np.max(np.abs(resid)):.1f}% over the bands)'
    scale = total_i / total_f                                    # the bolometric flux becomes that of the flux spectrum
    out = np.column_stack([np.interp(ref_wvs, w, inten[:, k]) for k in range(len(LABELS))]) / scale
    teff_eff = (flux_of(out, ref_wvs) / QUAD / SIGMA_SB) ** 0.25
    if abs(teff_eff / teff - 1) > TOL_TEFF_OWN:
        return f'after scaling, bolometric flux gives Teff = {teff_eff:.0f} K'
    return out, f"exotic-ld stagger {rel.replace(os.sep, '/').replace('/stagger_spectra.dat', '')} (dTeff {slope * teff:+.0f} K)", scale


def build_grid(download, flux=None, out=None, exotic_stagger=None, cache=True):
    """
    Build the grid in the folder `out` from the downloaded collections (see the top of this file).

    download : folder of the STAGGER-INTENSITY download;  flux : folder of the STAGGER-SPEC download
    exotic_stagger : folder for the ExoTiC-LD stagger files used to fill models POLLUX does not give
                     correctly (missing files are downloaded into it); None = no filling
    Returns {'built', 'excluded', 'by_metallicity': {[Fe/H]: (built, listed)}}.
    """
    if out is None:
        raise ValueError('build_grid: give the output folder `out`')
    if flux is None:
        print('WARNING: no flux folder. Models are then taken under their own names only and tested with the\n'
              '         bolometric flux alone; misfiled sets are not recovered and the UV is not checked.')
    args = argparse.Namespace(download=download, flux=flux, out=out, exotic_stagger=exotic_stagger, no_cache=not cache)

    cache = None if args.no_cache else os.path.join(args.download, 'stagger_pollux_bands' + ('' if args.flux else '_noflux') + '.pkl')
    tab = load_tables(args.download, args.flux, cache)
    labels_by_mh = defaultdict(set)
    for k in tab['I']:
        labels_by_mh[k[0]].add(k[1:3])

    os.makedirs(args.out, exist_ok=True)
    index, excluded = [], []
    ref_wvs = None
    spectra_cache = {}

    def spectrum(key):
        if key not in spectra_cache:
            if len(spectra_cache) > 400:
                spectra_cache.clear()
            spectra_cache[key] = read_spectrum(tab['path'][key])
        return spectra_cache[key]

    all_anchors = {}
    for mh in sorted(labels_by_mh):
        labels = sorted(labels_by_mh[mh])
        # ---- flux spectra: which model each one really is
        anchors = {}
        f_teff = {}
        for lab in labels:
            try:
                f_teff[lab] = (sum(tab['F'][(mh,) + lab + (r,)][0] for r in RANGES) / SIGMA_SB) ** 0.25
            except KeyError:
                pass
        for model in labels:
            if model in f_teff and abs(f_teff[model] / model[0] - 1) <= TOL_TEFF_OTHER:
                anchors[model] = model
        for model in labels:                                     # a flux spectrum filed under another name
            if model in anchors:
                continue
            cand = [lab for lab, te in f_teff.items() if lab not in anchors.values()
                    and abs(te / model[0] - 1) <= TOL_TEFF_OTHER and abs(te / lab[0] - 1) > 2 * TOL_TEFF_OTHER]
            others = [m for m in labels if m != model and m not in anchors and cand
                      and abs(f_teff[cand[0]] / m[0] - 1) <= TOL_TEFF_OTHER]
            if len(cand) == 1 and not others:
                anchors[model] = cand[0]

        all_anchors.update({(mh,) + m: a for m, a in anchors.items()})

        # ---- every reading of every block, with its disk-integrated band fluxes
        blocks = {}
        for lab in labels:
            for rng in RANGES:
                for kind, files, mus in block_orders(tab, mh, lab, rng):
                    arr = np.array([tab['I'][(mh,) + lab + (rng, l)] for l in files])
                    blocks[(lab, rng, kind)] = (files, mus, np.array([disk_integral(mus, arr[:, b]) for b in range(arr.shape[1])]))

        # ---- which set of files is each model
        #   A model with a flux spectrum: the name whose visible AND infrared sets both give that flux spectrum
        #   (smallest deviation; each set is given to one model only, best match first). If no single name does,
        #   the best visible and the best infrared set separately. The UV set of the same name if it fits, else
        #   the best one, else none.
        #   A model without a (correct) flux spectrum: the sets under its own name, tested by the bolometric flux.
        def deviation(key, model):
            fl = np.array(tab['F'][(mh,) + anchors[model] + (key[1],)])
            return float(np.max(np.abs(blocks[key][2] / fl / QUAD - 1)))

        def passing(model, rng):
            out = [(deviation(k, model), k) for k in blocks if k[1] == rng]
            return sorted((d, k) for d, k in out if d <= TOL_BAND[rng])

        pairs = []                                               # (deviation, model, visible set, infrared set)
        for model in labels:
            if model not in anchors:
                continue
            vis, ir = passing(model, 'VIS'), passing(model, 'IR')
            same = [(max(dv, di), model, kv, ki) for dv, kv in vis for di, ki in ir if kv[0] == ki[0]]
            if same:
                pairs.extend(same)
            elif vis and ir:
                pairs.append((max(vis[0][0], ir[0][0]) + 1.0, model, vis[0][1], ir[0][1]))   # mixed names: after all the others
        assigned, used = {}, set()
        for dev, model, kv, ki in sorted(pairs):
            if model in assigned or (kv[0], 'VIS') in used or (ki[0], 'IR') in used:
                continue
            assigned[model] = {'VIS': kv, 'IR': ki}
            used.update([(kv[0], 'VIS'), (ki[0], 'IR')])

        for model in labels:
            name = f"t{model[0]:d}g{model[1]:.2f}m{mh:+.2f}a{tab['alpha'].get((mh,) + model, 0.0):.2f}.npz"
            row = {'file': name, 'M_H': mh, 'alpha': tab['alpha'].get((mh,) + model, 0.0), 'Teff': model[0], 'logg': model[1]}
            choice = dict(assigned.get(model, {}))
            if model in anchors:
                if not choice:
                    excluded.append(dict(row, reason='no visible + infrared set of files gives the flux spectrum of the model'))
                    continue
                uv = passing(model, 'UV')
                uv_same = [k for d, k in uv if k[0] == choice['VIS'][0]]
                if uv_same:
                    choice['UV'] = uv_same[0]
                elif uv:
                    choice['UV'] = uv[0][1]
            else:
                for rng in ('VIS', 'IR'):
                    own = [k for k in blocks if k[0] == model and k[1] == rng]
                    if own and (model, rng) not in used:
                        choice[rng] = own[0]
                if 'VIS' not in choice or 'IR' not in choice:
                    excluded.append(dict(row, reason='no flux spectrum of the model, and the files under its name are missing, '
                                                     'in no order, or belong to another model'))
                    continue
                own_uv = [k for k in blocks if k[0] == model and k[1] == 'UV' and k[2] == choice['VIS'][2].replace(', no mu=0.05', '')]
                if own_uv:
                    choice['UV'] = own_uv[0]
            borrowed = any(choice[r][0] != model for r in ('VIS', 'IR'))
            # Teff from the bolometric flux (needs the UV; without it the band test above has to do)
            teff_eff = None
            if 'UV' in choice:
                teff_eff = (sum(blocks[choice[r]][2][0] for r in RANGES) / QUAD / SIGMA_SB) ** 0.25
                tol = TOL_TEFF_OTHER if borrowed else TOL_TEFF_OWN
                if abs(teff_eff / model[0] - 1) > tol:
                    excluded.append(dict(row, reason=f'bolometric flux gives Teff = {teff_eff:.0f} K'
                                         + (f" (set filed under {choice['VIS'][0][0]} K / {choice['VIS'][0][1]})" if borrowed else '')))
                    continue
            elif model not in anchors:
                excluded.append(dict(row, reason='no UV set and no flux spectrum: cannot be tested'))
                continue

            # ---- assemble
            parts_w, parts_i = [], []
            for rng in RANGES:
                if rng not in choice:
                    continue
                lab, _, kind = choice[rng]
                files, mus, _ = blocks[choice[rng]]
                w = None
                block = np.full((0, len(LABELS)), np.nan)
                for l, mu in zip(files, mus):
                    wl, il = spectrum((mh,) + lab + (rng, l))
                    if w is None:
                        w = wl
                        block = np.full((len(w), len(LABELS)), np.nan)
                    elif wl.shape != w.shape or not np.allclose(wl, w, rtol=0, atol=1e-3):
                        il = np.interp(w, wl, il)
                    block[:, LABELS.index(float(mu))] = il
                parts_w.append(w)
                parts_i.append(block)
            w = np.concatenate(parts_w)
            inten = np.vstack(parts_i)
            order = np.argsort(w, kind='stable')
            w, inten = w[order], inten[order]
            keep = np.concatenate([[True], np.diff(w) > 0])
            w, inten = w[keep], inten[keep]
            if 'UV' not in choice:                               # same wavelength grid for every model: UV rows are NaN
                if ref_wvs is None:
                    excluded.append(dict(row, reason='no UV set (and no model before it to take the wavelength grid from)'))
                    continue
                full = np.full((len(ref_wvs), len(LABELS)), np.nan)
                sel = ref_wvs >= w[0] - 1e-3
                full[sel] = np.column_stack([np.interp(ref_wvs[sel], w, inten[:, k]) for k in range(len(LABELS))])
                w, inten = ref_wvs, full
            if ref_wvs is None:
                ref_wvs = w
            elif w.shape != ref_wvs.shape or not np.allclose(w, ref_wvs, rtol=0, atol=1e-3):
                inten = np.column_stack([np.interp(ref_wvs, w, inten[:, k]) for k in range(len(LABELS))])
            # a column must be complete in the visible and infrared, or it is dropped (NaN) everywhere
            visir = ref_wvs > BANDS['VIS'][0][0]
            for k in range(len(LABELS)):
                if not np.all(np.isfinite(inten[visir, k])):
                    inten[:, k] = np.nan
            inten = inten * ref_wvs[:, None]                     # erg -> photon units (constant factor dropped)
            source = {r: (f"{choice[r][0][0]}/{choice[r][0][1]:.2f} {choice[r][2]}" if r in choice else 'none') for r in RANGES}
            tmp = os.path.join(args.out, name + '.tmp.npz')
            np.savez(tmp, wavelengths=ref_wvs.astype(np.float64), mus=np.array(LABELS, dtype=np.float64),
                     intensities=inten.astype(np.float32), source=str(source))
            os.replace(tmp, os.path.join(args.out, name))
            index.append(dict(row, uv_ok=int('UV' in choice), n_mu=int(np.sum(np.isfinite(inten[-1]))),
                              teff_bol='' if teff_eff is None else round(teff_eff),
                              flux_checked=int(model in anchors),
                              source_VIS=source['VIS'], source_IR=source['IR'], source_UV=source['UV']))
        n_mh = sum(1 for r in index if r['M_H'] == mh)
        print(f'[Fe/H] = {mh:+.1f}: {n_mh} of {len(labels)} models built '
              f"({sum(1 for r in index if r['M_H'] == mh and not r['source_VIS'].startswith(str(r['Teff']) + '/' + format(r['logg'], '.2f')))} "
              f"from a set filed under another model, {sum(1 for r in index if r['M_H'] == mh and not r['uv_ok'])} without UV)", flush=True)

    # ---- models still missing: from the ExoTiC-LD stagger grid, if it has them and they pass the flux test
    if args.exotic_stagger and ref_wvs is not None:
        still = []
        for row in excluded:
            got = exotic_model(args.exotic_stagger, row, all_anchors, tab, ref_wvs)
            if got is None or isinstance(got, str):
                still.append(dict(row, reason=row['reason'] + ('' if got is None else '; exotic-ld: ' + got)))
                continue
            inten, source, scale = got
            tmp = os.path.join(args.out, row['file'] + '.tmp.npz')
            np.savez(tmp, wavelengths=ref_wvs.astype(np.float64), mus=np.array(LABELS, dtype=np.float64),
                     intensities=inten.astype(np.float32), source=source)
            os.replace(tmp, os.path.join(args.out, row['file']))
            teff_eff = (flux_of(inten, ref_wvs) / QUAD / SIGMA_SB) ** 0.25
            index.append(dict({k: row[k] for k in ('file', 'M_H', 'alpha', 'Teff', 'logg')}, uv_ok=1, n_mu=len(LABELS),
                              teff_bol=round(teff_eff), flux_checked=1, source_VIS=source, source_IR=source, source_UV=source))
            print(f"[Fe/H] = {row['M_H']:+.1f}  {row['Teff']} K / {row['logg']}: filled from {source}", flush=True)
        excluded = still
        index.sort(key=lambda r: (r['M_H'], r['Teff'], r['logg']))

    # files of an earlier build that are no longer in the index
    keep_files = {r['file'] for r in index}
    for f in os.listdir(args.out):
        if f.endswith('.npz') and f not in keep_files:
            os.remove(os.path.join(args.out, f))
    cols = ['file', 'M_H', 'alpha', 'Teff', 'logg', 'uv_ok', 'n_mu', 'teff_bol', 'flux_checked', 'source_VIS', 'source_IR', 'source_UV']
    with open(os.path.join(args.out, INDEX), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(index)
    with open(os.path.join(args.out, EXCLUDED), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'M_H', 'alpha', 'Teff', 'logg', 'reason'])
        w.writeheader()
        w.writerows(excluded)
    print(f'{len(index)} models built in {args.out}, {len(excluded)} left out (see {EXCLUDED})')
    by_mh = {float(mh): (sum(1 for r in index if r['M_H'] == mh), len(labels_by_mh[mh])) for mh in sorted(labels_by_mh)}
    return {'built': len(index), 'excluded': len(excluded), 'by_metallicity': by_mh}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--download', default='STAGGER-INTENSITY', help='folder with the intensity spectra')
    ap.add_argument('--flux', default=None, help='folder with the flux spectra (STAGGER-SPEC)')
    ap.add_argument('--out', required=True, help='output folder: the grid')
    ap.add_argument('--exotic-stagger', default=None,
                    help="folder of the ExoTiC-LD 'stagger' files: models POLLUX does not give correctly are filled from it")
    ap.add_argument('--no-cache', action='store_true', help='read every spectrum again')
    args = ap.parse_args()
    build_grid(args.download, args.flux, args.out, args.exotic_stagger, cache=not args.no_cache)


if __name__ == '__main__':
    main()
