"""python -m acaero <car folder>                    open the editor
python -m acaero <car folder> --build [--kit kit.json] [--install]   build without the editor"""
import argparse
from pathlib import Path

from .kit import Kit


def main():
    ap = argparse.ArgumentParser(prog='acaero', description='Fit a rear wing, front splitter and canards to an Assetto Corsa car')
    ap.add_argument('car', type=Path, nargs='?', help='car folder, e.g. ...\\content\\cars\\bmw_m3_e92_s1')
    ap.add_argument('--kit', type=Path, help='kit settings saved from the editor (default: built-in defaults)')
    ap.add_argument('--build', action='store_true', help='build straight away instead of opening the editor')
    ap.add_argument('--build-dir', type=Path, default=Path(__file__).parent.parent / 'build')
    ap.add_argument('--no-previews', action='store_true')
    ap.add_argument('--install', action='store_true', help='copy the built car next to the source car')
    a = ap.parse_args()
    kit = Kit.load(a.kit) if a.kit else Kit()
    if not a.build:
        from .gui import run
        return run(a.car, kit, a.build_dir)
    assert a.car, 'a car folder is needed with --build'

    from .build import balance_table, build, install
    dst, report = build(a.car, kit, a.build_dir)
    print('built', dst, 'with', ', '.join(report['parts']))
    print('sound:', report['sound'])
    for tag in ('stock', 'kit'):
        print(f'{tag}:\n{balance_table(report["balance"][tag])}')
    if not a.no_previews:
        from .previews import make
        try:
            print('previews in', make(dst, a.build_dir / 'previews' / dst.name))
        except Exception as e:     # no GPU OpenGL, e.g. over Remote Desktop: the build itself is unaffected
            print(f'previews skipped, OpenGL could not start here ({e})')
    if a.install:
        print('installed', install(dst, a.car.parent))


if __name__ == '__main__':
    main()
