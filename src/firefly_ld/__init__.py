"""firefly_ld: stellar limb darkening as computed in the FIREFLy JWST reduction, as a stand-alone package.

    import firefly_ld as fld
    fld.install_grid()                 # once: download the 3D STAGGER spectra from POLLUX, verify, build
    ld = fld.coefficients([8000, 12000], 'PRISM', Teff=5485, logg=4.45, M_H=0.01)
    ld['model'], ld['u1'], ld['u2']    # 'stagger_pollux', ...
"""
from .grid import GridNotFoundError, INDEX, covers, data_dir, default_grid_dir, find_grid, intensities, models, weights
from .ld import (EXOTIC_GRIDS, FIREFLY_MODES, choose_grid, coefficients, limb_darkening, quadratic_limb_rescaled,
                 rescale_limb, throughput)

__version__ = '0.1.0'
__all__ = ['EXOTIC_GRIDS', 'FIREFLY_MODES', 'GridNotFoundError', 'INDEX', 'build_grid', 'check_grid', 'choose_grid',
           'coefficients', 'covers', 'data_dir', 'default_grid_dir', 'download_collection', 'find_grid', 'install_grid',
           'intensities', 'limb_darkening', 'models', 'quadratic_limb_rescaled', 'rescale_limb', 'throughput', 'weights']


def __getattr__(name):          # the grid-making functions are loaded on first use
    if name == 'install_grid':
        from .install import install_grid
        return install_grid
    if name == 'build_grid':
        from .build import build_grid
        return build_grid
    if name == 'check_grid':
        from .check import check_grid
        return check_grid
    if name == 'download_collection':
        from .download import download_collection
        return download_collection
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
