"""Make the grid from the POLLUX web site in one call: download, identify, build, check."""
import os
import shutil

from .build import build_grid
from .check import check_grid
from .download import download_collection
from .grid import INDEX, _index_cache, _model_cache, data_dir, default_grid_dir

MIN_MODELS = 100          # a build with fewer models than this is not installed (the grid has 181; 153 were usable in Nov 2026)


def install_grid(grid_dir=None, downloads=None, exotic_fill=True, refresh=False, workers=4, min_models=MIN_MODELS):
    """
    Download the STAGGER spectra from POLLUX and build the limb-darkening grid from them.

    Steps: (1) download the intensity spectra (collection STAGGER-INTENSITY, 5372 files, 1.6 GB) and
    (2) the flux spectra (STAGGER-SPEC, 543 files) of the same models; (3) build the grid: every set
    of intensity files is identified from its physics, not from its file name (order of the angles
    from the brightness, the model from the flux spectrum and the bolometric flux; see build.py),
    so the grid is right whether or not the labels on the web site are; (4) test the finished grid
    independently (check.py) and take out any model that fails; (5) put it in place. A grid that
    is already installed is only replaced when the new one has at least `min_models` models; the
    old one is kept next to it as '<grid_dir>.previous'.

    grid_dir    : where the grid goes. Default: $STAGGER_POLLUX_DIR, or ~/.firefly_ld/stagger_pollux
    downloads   : folder for the downloaded files (STAGGER-INTENSITY, STAGGER-SPEC and exotic_stagger
                  inside it). Default: ~/.firefly_ld/downloads. It can be deleted afterwards.
    exotic_fill : fill models that POLLUX does not give correctly from the ExoTiC-LD stagger files,
                  where those pass the test against the POLLUX flux spectrum (about 17 MB per model)
    refresh     : download every file again, also those already on disk. Use it to pick up changes
                  on the web site; without it only missing files are fetched.
    The first run takes about 40 minutes (the downloads); it can be interrupted and run again.

    Returns a dict: 'grid_dir', 'built', 'excluded', 'by_metallicity', 'check'.
    """
    grid_dir = os.path.abspath(os.path.expanduser(str(grid_dir))) if grid_dir is not None else default_grid_dir()
    downloads = os.path.abspath(os.path.expanduser(str(downloads))) if downloads is not None else os.path.join(data_dir(), 'downloads')
    inten_dir = os.path.join(downloads, 'STAGGER-INTENSITY')
    flux_dir = os.path.join(downloads, 'STAGGER-SPEC')
    exotic_dir = os.path.join(downloads, 'exotic_stagger') if exotic_fill else None

    print('--- 1/4  intensity spectra', flush=True)
    got = download_collection('STAGGER-INTENSITY', inten_dir, workers=workers, refresh=refresh)
    if got['on_disk'] < got['listed']:
        raise RuntimeError(f"{got['listed'] - got['on_disk']} intensity spectra could not be downloaded "
                           f"(see {os.path.join(inten_dir, 'failed.txt')}). Run install_grid() again to fetch the rest.")
    print('--- 2/4  flux spectra', flush=True)
    got = download_collection('STAGGER-SPEC', flux_dir, workers=workers, refresh=refresh)
    if got['on_disk'] < got['listed']:
        raise RuntimeError(f"{got['listed'] - got['on_disk']} flux spectra could not be downloaded "
                           f"(see {os.path.join(flux_dir, 'failed.txt')}). Run install_grid() again to fetch the rest.")

    print('--- 3/4  build', flush=True)
    new_dir = grid_dir + '.building'
    if os.path.isdir(new_dir):
        shutil.rmtree(new_dir)
    summary = build_grid(inten_dir, flux_dir, new_dir, exotic_dir)

    print('--- 4/4  check', flush=True)
    check = check_grid(new_dir, apply=True)
    summary['check'] = check
    summary['built'] = check['passed']
    if check['passed'] < min_models:
        raise RuntimeError(f"only {check['passed']} models could be built and verified (at least {min_models} expected). "
                           f"The new grid is left in {new_dir} and was not installed"
                           + (f"; the grid in {grid_dir} is unchanged." if os.path.isfile(os.path.join(grid_dir, INDEX)) else '.')
                           + " The data on the POLLUX site may have changed in a way the build does not handle.")
    if os.path.isdir(grid_dir):
        previous = grid_dir + '.previous'
        if os.path.isdir(previous):
            shutil.rmtree(previous)
        os.replace(grid_dir, previous)
    os.makedirs(os.path.dirname(grid_dir), exist_ok=True)
    os.replace(new_dir, grid_dir)
    _index_cache.clear()
    _model_cache.clear()
    summary['grid_dir'] = grid_dir
    print(f"\nGrid installed in {grid_dir}: {check['passed']} models "
          f"(F/sigma Teff^4 from {check['flux_range'][0]:.3f} to {check['flux_range'][1]:.3f})")
    for mh, (n, total) in summary['by_metallicity'].items():
        print(f'   [Fe/H] = {mh:+.1f}: {n} of {total}')
    if os.environ.get('STAGGER_POLLUX_DIR') is None and grid_dir != default_grid_dir():
        print(f'It is not in the default place: pass grid_dir="{grid_dir}" to the functions, or set STAGGER_POLLUX_DIR.')
    return summary
