"""python -m acrhd cars/<car>.json [--no-previews] [--install]"""
import argparse
from pathlib import Path

from .build import build, install
from .paths import load_config


def main():
    ap = argparse.ArgumentParser(prog='acrhd', description='Convert an Assetto Corsa car to the other hand of drive, nested under the original')
    ap.add_argument('config', type=Path)
    ap.add_argument('--build-dir', type=Path, default=Path(__file__).parent.parent / 'build')
    ap.add_argument('--no-previews', action='store_true')
    ap.add_argument('--install', action='store_true', help="copy the built car next to the source car")
    a = ap.parse_args()
    cfg = load_config(a.config)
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
