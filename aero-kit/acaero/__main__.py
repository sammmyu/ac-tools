"""python -m acaero <car folder>                    open the editor
python -m acaero <car folder> --build [--kit kit.json] [--install]   build a new car without the editor
python -m acaero <car folder> --build --in-place [--kit kit.json]    fit the kit to the car folder itself
python -m acaero <car folder> --revert                               take an in-place kit off again"""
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
    ap.add_argument('--in-place', action='store_true', help='with --build: fit the kit to the car folder itself, keeping a backup inside it')
    ap.add_argument('--revert', action='store_true', help='take an in-place kit off again and restore the original files')
    ap.add_argument('--update-pictures', action='store_true',
                    help='have Content Manager redraw the car\'s preview pictures; with --install, --in-place or --revert')
    a = ap.parse_args()
    kit = Kit.load(a.kit) if a.kit else Kit()
    assert not (a.in_place and a.install), '--install is for a new car; --in-place changes the car where it is'
    if not (a.build or a.revert):
        from .gui import run
        return run(a.car, kit, a.build_dir)
    assert not a.update_pictures or a.install or a.in_place or a.revert, '--update-pictures is for a car in the game: add --install or --in-place'
    assert a.car, 'a car folder is needed with --build and --revert'

    from acrhd import layers, pictures

    from .build import apply_in_place, balance_table, build, install, revert
    if a.revert:
        had = revert(a.car)
        print('kit removed, original files restored' if had else 'this car has no kit applied in place')
        if had and a.update_pictures and layers.shows(a.car):      # wheels stay on: the pictures still show the kit with them
            print(pictures.update(a.car))
        return
    if a.in_place:
        dst, report = apply_in_place(a.car, kit)
        print('applied to', dst, 'with', ', '.join(report['parts']))
    else:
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
        dst = install(dst, a.car.parent)
        print('installed', dst)
    if a.update_pictures:
        print(pictures.update(dst))


if __name__ == '__main__':
    main()
