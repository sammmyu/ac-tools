"""python -m acrhd <car> [--no-previews] [--install]      convert a car, working out its settings first if it has none
python -m acrhd derive <car> [--force]                 only work out the settings and write cars/<car>.json

<car> is a car's folder name (or path), or a settings file."""
import argparse
import sys
from pathlib import Path

from .build import build, install
from .paths import car_dir, load_config

CARS = Path(__file__).parent.parent / 'cars'


def write_settings(car, out):
    """Work a car's settings out from its files and write them as its settings file."""
    from .derive import derive, dumps
    src = car_dir(car)
    assert src.is_dir(), f'no car folder {src}'
    cfg = derive(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(dict(source=f'content/cars/{src.name}', driver_dir='content/driver', **cfg)), 'utf-8')
    print('settings worked out and written to', out)
    print('  lettering:', ', '.join([*cfg['text_textures'], *(f'parts of {x}' for x in cfg.get('text_regions', ()))]) or 'none found')
    print('  units:', ', '.join(g['name'] for g in cfg['groups']))
    return out


def settings_for(car):
    """The settings file for a car name, a car folder or a settings file; made if there is none yet."""
    p = Path(car)
    if p.is_file():
        return p
    out = CARS / f'{car_dir(car).name}.json'
    return out if out.is_file() else write_settings(car, out)


def main():
    if sys.argv[1:2] == ['derive']:
        ap = argparse.ArgumentParser(prog='acrhd derive', description="Work out a car's settings from its files")
        ap.add_argument('car', help="the car's folder name or path")
        ap.add_argument('--force', action='store_true', help='replace an existing settings file')
        a = ap.parse_args(sys.argv[2:])
        out = CARS / f'{car_dir(a.car).name}.json'
        if out.is_file() and not a.force:
            sys.exit(f'{out} exists; pass --force to replace it')
        write_settings(a.car, out)
        return
    ap = argparse.ArgumentParser(prog='acrhd', description='Convert an Assetto Corsa car to the other hand of drive, nested under the original')
    ap.add_argument('car', help="the car's folder name or path, or a settings file")
    ap.add_argument('--build-dir', type=Path, default=Path(__file__).parent.parent / 'build')
    ap.add_argument('--no-previews', action='store_true')
    ap.add_argument('--install', action='store_true', help="copy the built car next to the source car")
    a = ap.parse_args()
    cfg = load_config(settings_for(a.car))
    dst, report = build(cfg, a.build_dir)
    print('built', dst)
    for lod, r in report['lods'].items():
        print(f'  {lod}: {r["summary"]}')
    if not a.no_previews:
        from .previews import make
        print('previews in', make(cfg, dst, a.build_dir / 'previews' / dst.name))
    if a.install:
        print('installed', install(dst, Path(cfg['source']).parent))


if __name__ == '__main__':
    main()
