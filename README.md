# firefly-ld

Stellar limb-darkening coefficients as computed in the [FIREFLy] JWST reduction and [Sing et al. (2026)](https://iopscience.iop.org/article/10.3847/1538-3881/aea21e). 

```python
import firefly_ld as fld
ld = fld.coefficients([8000, 12000], 'PRISM', Teff=5485, logg=4.45, M_H=0.01)
ld['model'], ld['u1'], ld['u2']        # 'stagger_pollux', 0.29..., 0.17...
```

Three things are in it:

1. **`stagger_pollux`, a 3D grid that is interpolated.** The STAGGER grid spectra of [Chiavassa et al. (2018, A&A 611, A11)](https://www.aanda.org/articles/aa/abs/2018/03/aa32147-17/aa32147-17.html), distributed by the [POLLUX database](https://pollux.oreme.org): [Fe/H] = −4 to +0.5, Teff ≈ 3900–7000 K, log g = 1.5–5, ten angles, 0.2–20 µm. The package downloads them, verifies them, and interpolates them to the star in Teff, log g and [Fe/H]. The `stagger` grid inside ExoTiC-LD is the same set of spectra without [Fe/H] = −0.5, +0.5 and −4, and nearly always falls back to the nearest model.
2. **The grids of [ExoTiC-LD](https://github.com/Exo-TiC/ExoTiC-LD)** (Grant & Wakeford 2024): `stagger`, `phoenix`, `mps1`, `mps2`. ExoTiC-LD also does the throughput weighting and the band integral for every grid, including `stagger_pollux`.
3. **The FIREFLy treatment of PHOENIX** ([Sing et al. 2026, AJ 172, 248](https://iopscience.iop.org/article/10.3847/1538-3881/aea21e)). PHOENIX models are spherical, so their intensity falls steeply to zero before mu = 0. The limb is cut where that fall is, mu is rescaled so that the cut is mu = 0, the profile is resampled on 16 even steps, and the quadratic law is fitted to mu ≥ `mu_min`.

The procedure is described in Sing et al. (2026); see [Credit](#credit) for what to cite.

## Install

```bash
pip install -e .          # from this folder; installs numpy, scipy, astropy and exotic-ld if missing
```

Then make the `stagger_pollux` grid, once per machine (without it `'auto'` uses the ExoTiC-LD grids):

```python
import firefly_ld as spl
spl.install_grid()
```

or `firefly-ld install` from the command line. This downloads the spectra from POLLUX (5372 intensity and 543 flux spectra, 1.9 GB, about 40 minutes), identifies and verifies every model, and builds the grid (620 MB). It can be interrupted and run again; it continues where it stopped.

| What | Default place | To change it |
|---|---|---|
| Grid | `~/.firefly_ld/stagger_pollux` | `install_grid(grid_dir=...)`, or the environment variable `STAGGER_POLLUX_DIR` |
| Downloads | `~/.firefly_ld/downloads` | `install_grid(downloads=...)`. Can be deleted once the grid is built |
| ExoTiC-LD data (throughputs, its stellar grids; fetched as needed) | `~/.firefly_ld/exotic_ld_data` | `coefficients(ld_data_path=...)` |

`FIREFLY_LD_DATA` moves all three at once. A grid folder can also be copied from another machine. If you already have an ExoTiC-LD data folder, pass it as `ld_data_path`; a `stagger_pollux` folder inside it is found too.

## Use

```python
import firefly_ld as fld

# one bin, or many: (lo, hi) in Angstrom
ld = fld.coefficients([[8000, 12000], [20000, 24000]], 'PRISM', Teff=6091, logg=4.45, M_H=0.01)
ld['u1'], ld['u2']                    # arrays; ld['model'] says which grid was used

fld.coefficients(bins, 'JWST_NIRCam_F322W2', 6091, 4.45, 0.01, model='phoenix')      # a grid by name
fld.coefficients(bins, 'G395H', 6091, 4.45, 0.01, nonlinear=True)                    # also c1..c4

fld.choose_grid(6091, 4.45, 0.01)     # ('stagger_pollux', reason): what 'auto' picks
```

**Stellar grid (`model`).** `'auto'` (the default) is the FIREFLy rule: `stagger_pollux` when the star is inside that grid; otherwise `stagger`; or `phoenix` when the star is cooler than the coolest stagger model near its log g (dwarfs: 4500 K). Or name one: `stagger_pollux`, `stagger`, `phoenix`, `mps1`, `mps2`.

**Instrument (`mode`).** Any ExoTiC-LD mode name (`JWST_NIRCam_F322W2`, `JWST_NIRISS_SOSSo1`, `JWST_NIRSpec_G395M`, ...), or one of the FIREFLy throughput curves that come with the package: `PRISM` and `G395H` (NIRSpec, from pandeia) and `JWST_NIRISS_SOSSo2_firefly` (SOSS order 2, extended). FIREFLy uses these three instead of the ExoTiC-LD curves for those modes. For your own curve: `mode='custom', custom_wavelengths=..., custom_throughput=...`.

**`mu_min`.** The law is fitted to the intensities with mu ≥ `mu_min`. The default is 0.2, the value recommended by Sing et al. (2026); ExoTiC-LD's own default is 0.1.

**PHOENIX limb.** The cut-and-rescale procedure is applied to `phoenix` only: it is the one spherical grid, and the others have no limb to cut. `limb_rescale=False` turns it off for `phoenix`; asking for it with any other grid is an error. The 4-parameter non-linear coefficients always come from ExoTiC-LD directly. `fld.rescale_limb(mus, I_mu)` returns the resampled profile itself.

**More than coefficients.**

```python
sld = fld.limb_darkening(6091, 4.45, 0.01)          # the exotic_ld.StellarLimbDarkening; reuse it with coefficients(..., sld=sld)
fld.covers(6091, 4.45, 0.01)                         # is the star inside stagger_pollux?
weights, inside, lines = fld.weights(6091, 4.45, 0.01)      # which models, with what weights
wavelengths, mus, I = fld.intensities(6091, 4.45, 0.01)     # the interpolated I(wavelength, mu)
```

With the data as of November 2026, stars outside `stagger_pollux` are main-sequence stars cooler than about 4400 K, and two metal-rich regions ([Fe/H] > +0.25 with Teff > 6000 K, or 4400–4700 K). `'auto'` uses `stagger` or `phoenix` there.

From the command line:

```bash
firefly-ld star 6091 4.45 0.01 --mode PRISM --range 8000 12000
```

## How `stagger_pollux` is interpolated

At each of the two metallicities that bracket the star, the models are triangulated (Delaunay) in Teff and log g, using the real Teff of each simulation and the ExoTiC-LD scaling of the axes (607 K = 1.54 dex). The intensities are interpolated linearly inside the triangle that holds the star, then linearly in [Fe/H]. A triangle is not used if one of its models is more than 800 K or 1.0 dex from the star.

## How `stagger_pollux` is verified

The file names on POLLUX are not relied on. As retrieved on 29 November 2026, the angle labels are shifted by one place away from [Fe/H] = 0, and some sets of files are stored under the name of another model (most of [Fe/H] = +0.5). The build therefore identifies every set of intensity files from its physics:

1. **Angles:** ordered by brightness, which must fall from disk centre to limb in the visible and infrared.
2. **Model:** the intensities integrated over angle, 2π∫I μ dμ, must give the POLLUX flux spectrum of the model to 1% in every band from 0.3 to 4 µm (2% in the UV). The flux spectra are themselves tested first against σTeff⁴.
3. **Bolometric flux:** must give the Teff of the model to 0.25%.

Models that cannot be recovered are taken from the ExoTiC-LD stagger files where those exist, after a test of their spectral shape against the POLLUX flux spectrum. The finished grid is then tested again independently (bolometric flux, and smoothness between neighbouring models), and models that fail are taken out.

Because nothing depends on the labels, the same build works if POLLUX corrects its files: correctly labelled sets pass the same tests under their own names. To pick up changes on the web site:

```python
spl.install_grid(refresh=True)        # downloads every file again and rebuilds
```

A new grid replaces the installed one only if at least 100 models pass; the old grid is kept beside it as `stagger_pollux.previous`. If the web site's interface itself changes (collection names, download form), the download stops with an error and the installed grid is left untouched.

With the November 2026 data the result is 153 of the 181 models. `stagger_pollux_index.csv` in the grid folder names the source of each model, and `stagger_pollux_excluded.csv` lists the rest with the reason. The steps can also be run one at a time (`download_collection`, `build_grid`, `check_grid`, or `firefly-ld download | build | check`); the docstring of `firefly_ld/build.py` has the details.

## Tests

```bash
python -m pytest tests        # or: python tests/test_grid.py; python tests/test_build.py; python tests/test_ld.py
```

The tests need no download. `test_ld.py` tests the limb rescaling on a made-up profile. `test_build.py` builds a small made-up download four times (correct labels, shifted angle labels, misfiled sets, both) and requires the same grid each time.

## Credit

If you use this package, please cite:

**The procedure** (limb-darkening calculation, the PHOENIX limb rescaling, and the choice of `mu_min`):

- Sing, D. K., Lothringer, J. D., Valenti, J. A., et al. 2026, "A JWST Transiting Survey of FGK Stellar Limb Darkening: Empirical Evidence for Quadratic Laws and Atmospheric Model Comparisons", AJ, 172, 248. [doi:10.3847/1538-3881/aea21e](https://doi.org/10.3847/1538-3881/aea21e), [arXiv:2609.00263](https://arxiv.org/abs/2609.00263), [ADS](https://scixplorer.org/abs/2026AJ....172..248S/abstract)

  The PHOENIX treatment in this package is the numerical max-derivative rescaling of Section III.1.1 of that paper. The paper finds that all the grids fit JWST limb-darkening measurements best with `mu_min = 0.2`, and recommends it; it is the default here.

**The tools and stellar models you used:**

| What | Reference |
|---|---|
| ExoTiC-LD (throughput weighting, band integrals, law fits; used for every grid) | Grant, D., & Wakeford, H. R. 2024, JOSS, 9(100), 6816 |
| `phoenix` | Husser, T.-O., Wende-von Berg, S., Dreizler, S., et al. 2013, A&A, 553, A6 |
| `stagger` | Magic, Z., Chiavassa, A., Collet, R., & Asplund, M. 2015, A&A, 573, A90 |
| `mps1`, `mps2` (MPS-ATLAS) | Kostogryz, N., Witzke, V., Shapiro, A., et al. 2022, A&A, 666, A60; Kostogryz, N., Shapiro, A., Witzke, V., et al. 2023, RNAAS, 7, 39 |
| `stagger_pollux` | Chiavassa, A., Casagrande, L., Collet, R., Magic, Z., Bigot, L., Thévenin, F., & Asplund, M. 2018, [A&A, 611, A11](https://www.aanda.org/articles/aa/abs/2018/03/aa32147-17/aa32147-17.html) |
| FIREFLy | Rustamkulov, Z., Sing, D. K., Liu, R., & Wang, A. 2022, ApJL, 928, L7 |

## Use of AI

Claude (Anthropic) was used to assist in developing the `firefly_ld` software; the authors reviewed and verified all results and take full responsibility for the content. The methods are those of Sing et al. (2026) and of the FIREFLy reduction code.
