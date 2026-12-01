#!/usr/bin/env python3
"""Independent check of the 'stagger_pollux' limb-darkening grid, after it is built.

'firefly-ld build' already tests every model against its flux spectrum. This script
reads the finished grid (the .npz files in stagger_pollux_index.csv) and tests it again:

1. Flux test. The intensities integrated over angle and wavelength give the bolometric
   flux, F = 2 pi int int I(lambda, mu) mu dmu dlambda, which must equal sigma * Teff^4.
   Correct models give 1.002 +/- 0.002 (the 0.2% is the angle quadrature). Limit: --tol
   (default 1%) from the median of the grid. Models without UV cannot be tested this way.
2. Neighbour test. I(mu = 0.3)/I(1) in five bands against the value predicted from the
   other models of the same metallicity (a plane in Teff and logg fitted to the models
   within 1 scaled unit: 607 K, 1.54 dex). Differences of a few 0.01 are normal at the
   edge of the grid; limit --tol-neighbour (default 0.15).

    firefly-ld check --grid /path/to/grid [--apply]

With --apply the models that fail are taken out of stagger_pollux_index.csv and added to
stagger_pollux_excluded.csv with the reason.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

INDEX = 'stagger_pollux_index.csv'
EXCLUDED = 'stagger_pollux_excluded.csv'
BANDS = [(5000., 6000.), (9000., 10000.), (20000., 22000.), (39500., 40500.), (90000., 110000.)]   # Angstrom
MU_CHECK = 0.3
SCALE = np.array([607., 1.54])
SIGMA_SB = 5.670374e-5                                  # erg cm^-2 s^-1 K^-4
_trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def measure(path, teff):
    """(F_bol / sigma Teff^4 or NaN without UV, I(mu = MU_CHECK)/I(1) in every band) of one model file."""
    with np.load(path) as d:
        w, mus, inten = d['wavelengths'], d['mus'].astype(float), d['intensities'].astype(float)
    col = np.all(np.isfinite(inten[w > 12000.5]), axis=0)        # angles the model has
    mus, inten = mus[col], inten[:, col]
    k = int(np.argmin(np.abs(mus - MU_CHECK)))
    prof = []
    for lo, hi in BANDS:
        m = (w > lo) & (w < hi)
        b = _trapz(inten[m], w[m], axis=0)
        prof.append(b[k] / b[0])
    if not np.all(np.isfinite(inten)):                           # no UV
        return np.nan, np.array(prof)
    energy = inten / w[:, None]                                  # the files hold I * wavelength (photon units)
    i_bol = _trapz(energy, w, axis=0)                            # erg cm^-2 s^-1 sr^-1 at every mu
    order = np.argsort(mus)
    x = np.linspace(0., 1., 2001)
    f_bol = 2 * np.pi * _trapz(PchipInterpolator(np.concatenate([[0.], mus[order]]),
                                                 np.concatenate([[0.], (i_bol * mus)[order]]))(x), x)
    return f_bol / (SIGMA_SB * teff**4), np.array(prof)


def check_grid(grid, tol=0.01, tol_neighbour=0.15, apply=False):
    """
    Test a finished grid (see the top of this file). With apply=True the models that fail are taken out of the index.
    Returns {'models', 'passed', 'failed': [(file, reason)], 'flux_range': (min, max) of F/(sigma Teff^4)}.
    """
    args = argparse.Namespace(grid=grid, tol=tol, tol_neighbour=tol_neighbour, apply=apply)
    with open(os.path.join(args.grid, INDEX), newline='') as f:
        full_rows = list(csv.DictReader(f))
    if not full_rows:
        raise ValueError('no models in ' + os.path.join(args.grid, INDEX))
    rows = [{'file': r['file'], 'M_H': float(r['M_H']), 'alpha': float(r['alpha']), 'Teff': int(float(r['Teff'])),
             'logg': float(r['logg']), 'all': r} for r in full_rows]
    rows.sort(key=lambda r: (r['M_H'], r['logg'], r['Teff']))
    meas = [measure(os.path.join(args.grid, r['file']), r['Teff']) for r in rows]
    fbol = np.array([m[0] for m in meas])
    prof = np.array([m[1] for m in meas])
    m_h = np.array([r['M_H'] for r in rows])
    pts = np.array([[r['Teff'], r['logg']] for r in rows]) / SCALE
    n = len(rows)

    # 1. flux test
    med = float(np.nanmedian(fbol))
    bad = np.abs(fbol - med) > args.tol          # NaN (no UV): not tested, not bad
    reason = ['' for _ in rows]
    for i in np.where(bad)[0]:
        reason[i] = f'flux test: F/(sigma Teff^4) = {fbol[i]:.3f} (grid median {med:.3f})'

    # 2. neighbour test, on the models that passed. A bad model also spoils the prediction of
    #    its neighbours, so the worst one is removed first and the rest are predicted again.
    resid = np.zeros_like(prof)
    while True:
        for i in range(n):
            near = (m_h == m_h[i]) & ~bad & (np.arange(n) != i) & (np.sqrt(np.sum((pts - pts[i])**2, axis=1)) <= 1.0)
            if near.sum() >= 4:
                A = np.column_stack([np.ones(near.sum()), pts[near] - pts[i]])
                resid[i] = prof[i] - np.linalg.lstsq(A, prof[near], rcond=None)[0][0]
            elif near.sum() >= 1:
                resid[i] = prof[i] - np.median(prof[near], axis=0)
            else:
                resid[i] = 0.0
        worst = np.where(bad, 0.0, np.max(np.abs(resid), axis=1))
        j = int(np.argmax(worst))
        if worst[j] <= args.tol_neighbour:
            break
        bad[j] = True
        reason[j] = f'neighbour test: I(0.3)/I(1) differs from the neighbouring models by {resid[j][np.argmax(np.abs(resid[j]))]:+.3f}'

    print(f"{'[Fe/H]':>6} {'Teff':>5} {'logg':>5}  {'F/sT^4':>7}  {'I(0.3)/I(1) 0.55um':>18}  {'max |meas-pred|':>15}")
    for i, r in enumerate(rows):
        print(f"{r['M_H']:+6.1f} {r['Teff']:5d} {r['logg']:5.2f}  {fbol[i]:7.3f}  {prof[i][0]:18.3f}  "
              f"{np.max(np.abs(resid[i])):15.3f}  {'EXCLUDED - ' + reason[i] if bad[i] else ''}")
    print(f'\n{n} models, {int(bad.sum())} excluded, {int((~bad).sum())} pass.  Flux test of the models that pass: '
          f'{np.nanmin(fbol[~bad]):.3f} to {np.nanmax(fbol[~bad]):.3f} (median {med:.3f})')
    for m in np.unique(m_h):
        print(f'   [Fe/H] = {m:+.1f}: {int(np.sum(~bad & (m_h == m)))} of {int(np.sum(m_h == m))} pass')

    if args.apply and bad.any():
        cols = list(full_rows[0].keys())
        with open(os.path.join(args.grid, INDEX), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows([r['all'] for r, b in zip(rows, bad) if not b])
        new_file = not os.path.exists(os.path.join(args.grid, EXCLUDED))
        with open(os.path.join(args.grid, EXCLUDED), 'a', newline='') as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(['file', 'M_H', 'alpha', 'Teff', 'logg', 'reason'])
            w.writerows([[r['file'], r['M_H'], r['alpha'], r['Teff'], r['logg'], why] for r, b, why in zip(rows, bad, reason) if b])
        print(f'{int(bad.sum())} model(s) taken out of {INDEX} and added to {EXCLUDED}')

    good = fbol[~bad]
    return {'models': n, 'passed': int((~bad).sum()), 'failed': [(r['file'], why) for r, b, why in zip(rows, bad, reason) if b],
            'flux_range': (float(np.nanmin(good)), float(np.nanmax(good))) if np.any(np.isfinite(good)) else (np.nan, np.nan)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--grid', required=True, help='the grid folder')
    ap.add_argument('--tol', type=float, default=0.01, help='flux test: largest allowed |F/(sigma Teff^4) - median|')
    ap.add_argument('--tol-neighbour', type=float, default=0.15, help='neighbour test: largest allowed |measured - predicted| of I(0.3)/I(1)')
    ap.add_argument('--apply', action='store_true', help='take the models that fail out of the index')
    args = ap.parse_args()
    res = check_grid(args.grid, args.tol, args.tol_neighbour, args.apply)
    sys.exit(1 if res['failed'] and not args.apply else 0)


if __name__ == '__main__':
    main()
