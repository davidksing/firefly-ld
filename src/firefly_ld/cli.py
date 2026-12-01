"""Command line: firefly-ld {install, download, build, check, star} ..."""
import argparse
import sys

USAGE = """usage: firefly-ld <command> [options]

  install    download from POLLUX, verify and build the grid (everything in one step)
  download   fetch a POLLUX collection (STAGGER-INTENSITY, or --collection STAGGER-SPEC)
  build      turn the downloads into the grid
  check      independent test of a finished grid
  star       the grid and models used for a star, and optionally its coefficients

'firefly-ld <command> -h' shows the options of a command."""


def _star(argv):
    from . import choose_grid, coefficients, find_grid, weights
    ap = argparse.ArgumentParser(prog='firefly-ld star', description='The grid chosen for a star, the models used, and optionally its coefficients.')
    ap.add_argument('teff', type=float)
    ap.add_argument('logg', type=float)
    ap.add_argument('m_h', type=float)
    ap.add_argument('--model', default='auto', help="stellar grid: auto (default), stagger_pollux, stagger, phoenix, mps1, mps2")
    ap.add_argument('--grid', default=None, help='stagger_pollux grid folder (default: STAGGER_POLLUX_DIR, or ~/.firefly_ld/stagger_pollux)')
    ap.add_argument('--mode', default=None, help="instrument mode, e.g. PRISM, G395H, JWST_NIRCam_F322W2: also print quadratic coefficients")
    ap.add_argument('--range', nargs=2, type=float, metavar=('LO', 'HI'), help='wavelength range [A] for --mode')
    ap.add_argument('--mu-min', type=float, default=0.2, help='the law is fitted to mu >= this (default 0.2)')
    ap.add_argument('--ld-data-path', default=None, help='ExoTiC-LD data folder')
    a = ap.parse_args(argv)
    model = a.model
    if model == 'auto':
        model, reason = choose_grid(a.teff, a.logg, a.m_h, a.grid, a.ld_data_path)
        print(f'grid: {model}   ({reason})')
    if model == 'stagger_pollux':
        grid = find_grid(a.grid if a.grid else (a.ld_data_path if a.ld_data_path and find_grid(a.ld_data_path) else None), required=True)
        wts, inside, lines = weights(a.teff, a.logg, a.m_h, grid)
        print(f"{grid}: {'inside the grid' if inside else 'OUTSIDE the grid (nearest models)'}, {len(wts)} model(s)")
        for line in lines:
            print('   ' + line)
    if a.mode:
        if not a.range:
            ap.error('--mode needs --range LO HI')
        ld = coefficients(list(a.range), a.mode, a.teff, a.logg, a.m_h, model=model, mu_min=a.mu_min, grid_dir=a.grid, ld_data_path=a.ld_data_path)
        print(f"quadratic law, {ld['model']}, {a.mode}, {a.range[0]:.0f}-{a.range[1]:.0f} A, mu_min = {a.mu_min:g}: u1 = {ld['u1']:.4f}, u2 = {ld['u2']:.4f}")


def _install(argv):
    from .install import MIN_MODELS, install_grid
    ap = argparse.ArgumentParser(prog='firefly-ld install',
                                 description='Download the STAGGER spectra from POLLUX, identify and verify them, and build the grid.')
    ap.add_argument('--grid', default=None, help='where the grid goes (default: STAGGER_POLLUX_DIR, or ~/.firefly_ld/stagger_pollux)')
    ap.add_argument('--downloads', default=None, help='folder for the downloaded files (default: ~/.firefly_ld/downloads)')
    ap.add_argument('--refresh', action='store_true', help='download every file again (to pick up changes on the web site)')
    ap.add_argument('--no-exotic-fill', action='store_true', help='do not fill missing models from the ExoTiC-LD stagger files')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--min-models', type=int, default=MIN_MODELS, help='do not install a grid with fewer models than this')
    a = ap.parse_args(argv)
    install_grid(a.grid, a.downloads, exotic_fill=not a.no_exotic_fill, refresh=a.refresh, workers=a.workers, min_models=a.min_models)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == 'star':
        return _star(rest)
    if cmd == 'install':
        return _install(rest)
    if cmd in ('download', 'build', 'check'):
        import importlib
        module = importlib.import_module('.' + cmd, __package__)
        sys.argv = ['firefly-ld ' + cmd] + rest      # these modules read sys.argv
        return module.main()
    print(f"firefly-ld: unknown command '{cmd}'\n\n{USAGE}", file=sys.stderr)
    return 2


if __name__ == '__main__':
    sys.exit(main())
