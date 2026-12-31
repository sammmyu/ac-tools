"""python -m acparts <car folder>                                     open the editor
python -m acparts <car folder> --build --parts build.json [--install]   build a new car without the editor
python -m acparts <car folder> --build --in-place --parts build.json    put the parts on the car folder itself
python -m acparts <car folder> --revert                               take the parts off again
python -m acparts --list                                              what the catalogue holds"""
import argparse
from pathlib import Path

from .parts import Build


def listing():
    from . import catalogue
    cat = catalogue.load()
    for name in catalogue.CATEGORIES[:-1]:
        doc = getattr(cat, name)
        print(f'{doc["title"]}:')
        for p in doc['parts']:
            print(f'  {p["id"]:<28}{p["name"]}: {p["summary"]}')
    lo, hi = cat.power['range_percent']
    print(f'Power:\n  a percentage on the torque curve, {lo} to {hi}')
    print('Cars with real fitments:\n' + '\n'.join(f'  {c["platform"]:<28}{c["name"]}' for c in cat.cars))


def main():
    ap = argparse.ArgumentParser(prog='acparts', description='Fit catalogue parts to an Assetto Corsa car')
    ap.add_argument('car', type=Path, nargs='?', help='car folder, e.g. ...\\content\\cars\\bmw_m3_e92_s1')
    ap.add_argument('--parts', type=Path, help='build settings saved from the editor')
    ap.add_argument('--build', action='store_true', help='build straight away instead of opening the editor')
    ap.add_argument('--build-dir', type=Path, default=Path(__file__).parent.parent / 'build')
    ap.add_argument('--install', action='store_true', help='copy the built car next to the source car')
    ap.add_argument('--in-place', action='store_true', help='with --build: put the parts on the car folder itself, keeping a backup inside it')
    ap.add_argument('--revert', action='store_true', help='take the parts off a car changed in place')
    ap.add_argument('--list', action='store_true', help='print what the catalogue holds')
    ap.add_argument('--selftest', type=Path, metavar='OUT_DIR', help=argparse.SUPPRESS)   # drive the editor by itself
    a = ap.parse_args()
    if a.list:
        return listing()
    build = Build.load(a.parts) if a.parts else Build()
    assert not (a.in_place and a.install), '--install is for a new car; --in-place changes the car where it is'
    if not (a.build or a.revert):
        from .gui import run
        return run(a.car, build, a.selftest / 'build' if a.selftest else a.build_dir, a.selftest)
    assert a.car, 'a car folder is needed with --build and --revert'

    from .build import apply_in_place, build as build_car, describe, install, revert, summary
    if a.revert:
        return print('parts removed' if revert(a.car) else 'this car has no parts fitted in place')
    assert a.parts, '--build needs --parts: the settings saved from the editor'
    if a.in_place:
        dst, report = apply_in_place(a.car, build)
        print('applied to', dst)
    else:
        dst, report = build_car(a.car, build, a.build_dir)
        print('built', dst)
        print('sound:', report['sound'])
    print(describe(report))
    print(summary(report))
    if a.install:
        print('installed', install(dst, a.car.parent))


if __name__ == '__main__':
    main()
