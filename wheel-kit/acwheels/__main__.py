"""Put aftermarket wheels on a car, or take them off:

    python -m acwheels [<car>]                  choose them in a window, with a live 3D view
    python -m acwheels <car> --wheel split_mesh [--pcd 120] [--size 19] [--finish white]
    python -m acwheels <car> --revert
"""
import argparse

from acrhd import layers, pictures
from acrhd.paths import car_dir

from . import build, wheels


def main():
    ap = argparse.ArgumentParser(prog='acwheels', description='Put aftermarket wheels on an Assetto Corsa car.')
    ap.add_argument('car', nargs='?', help='the car\'s folder name, or a path to it')
    what = ap.add_mutually_exclusive_group()
    what.add_argument('--wheel', choices=sorted(wheels.WHEELS))
    what.add_argument('--revert', action='store_true', help='take the wheels off again; other tools\' changes stay')
    ap.add_argument('--pcd', type=float, default=114.3, help='bolt circle in mm (BMW 120, Renault Sport and most Japanese cars 114.3)')
    ap.add_argument('--size', type=int, choices=wheels.SIZES, default=18, help='inches; 19 for a car with brakes too big for an 18')
    ap.add_argument('--finish', help='; '.join(f'{w}: {" or ".join(f)}' for w, f in wheels.FINISHES.items()) + ' (the first is the default)')
    ap.add_argument('--update-pictures', action='store_true', help='have Content Manager redraw the car\'s preview pictures afterwards')
    a = ap.parse_args()
    if not (a.wheel or a.revert):
        from .gui import run
        return run(a.car)
    if not a.car:
        ap.error('a car is needed with --wheel and --revert')
    if a.wheel and a.finish and a.finish not in wheels.FINISHES[a.wheel]:
        ap.error(f'{a.wheel} comes in {" or ".join(wheels.FINISHES[a.wheel])}, not {a.finish}')
    car = car_dir(a.car)
    if a.revert:
        had = build.revert(car)
        print('wheels taken off' if had else 'this car has none of this tool\'s wheels on')
        if had and a.update_pictures and layers.shows(car):     # an aero kit stays on: the pictures still show the wheels with it
            print(pictures.update(car))
        return
    finish = a.finish or wheels.FINISHES[a.wheel][0]
    print(f'{a.wheel} in {finish} on {car.name}')
    build.apply(car, a.wheel, a.pcd / 1000, a.size, finish)
    if a.update_pictures:
        print(pictures.update(car))


if __name__ == '__main__':
    main()
