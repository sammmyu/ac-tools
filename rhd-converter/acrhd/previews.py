"""Before/after renders of the same views. 'after' cameras are the reflection of the 'before' ones.

The views are placed from the car's own driver eye point and steering wheel hub, so they work on any car;
a settings file can add or replace views under "views": {name: [eye, target, fov, {options}]}.
"""
import re
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
from PIL import Image

from . import acd
from . import formats as F
from .build import model_files
from .driver import pose, skinned_meshes
from .render import Renderer


def views(eye, hub, wiper, cfg):
    """name: (eye, target, fov, options). Options: inside (interior only), nowheel, driver, ortho (half-height)."""
    (ex, ey, ez), (hx, hy, hz), (_, wy, wz) = eye, hub, wiper
    v = {
        'driver_eye': ((ex, ey, ez), (ex, ey - .17, ez + .9), 75, {}),
        'wide': ((0, ey + .04, ez - .25), (0, ey - .26, ez + .9), 80, {'inside': True}),
        'cluster': ((ex, ey, ez), (hx, hy + .05, hz + .24), 25, {'inside': True, 'nowheel': True}),   # from the eye: nothing but the wheel is in the way
        'wheel': ((hx, hy + .1, hz - .45), (hx, hy - .03, hz + .1), 50, {'inside': True}),
        'centre_stack': ((0, hy - .02, hz - .25), (0, hy - .22, hz + .2), 55, {'inside': True}),
        'console': ((0, ey - .05, ez + .1), (0, hy - .45, ez + .3), 65, {'inside': True}),
        'pedals': ((hx, hy - .03, hz - .38), (hx, hy - .63, hz + .57), 60, {'inside': True, 'nowheel': True}),
        'driver_door': ((hx - .12, ey - .06, ez + .1), (hx + .4, ey - .46, ez + .55), 70, {'inside': True}),
        'passenger_door': ((-hx + .12, ey - .06, ez + .1), (-hx - .4, ey - .46, ez + .55), 70, {'inside': True}),
        'passenger_dash': ((-hx, ey - .06, ez + .25), (-hx, hy - .18, hz + .32), 60, {'inside': True}),
        'top_down': ((0, ey + .1, hz), (0, 0, hz), 0, {'inside': True, 'ortho': 1.0}),   # eye under the roof lining
        'wipers': ((0, wy + .85, wz + 1.3), (0, wy - .05, wz), 50, {}),
        'driver_front': ((0, ey + .15, hz + .65), (hx * .7, hy - .13, ez + .1), 65, {'inside': True, 'driver': True}),
        'driver_side': ((-hx, ey - .1, hz - .03), (hx, hy - .23, hz - .08), 85, {'inside': True, 'driver': True}),
        'outside_front': ((2.9, 1.5, 4.4), (0, .6, .2), 40, {}),
        'outside_rear': ((2.9, 1.6, -4.6), (0, .65, -.3), 40, {}),
    }
    for name, (e, t, fov, *opt) in cfg.get('views', {}).items():
        v[name] = (tuple(e), tuple(t), fov, opt[0] if opt else {})
    return v


def _load(car_dir, cfg, driver_dir):
    files = acd.load_data(car_dir)
    k = F.read_car_kn5(model_files(car_dir, files)[0])
    name = re.search(r'(?m)^NAME=(\S+)', files['driver3d.ini'].decode('latin-1'))[1]
    driver = F.read_kn5(Path(driver_dir) / f'{name}.kn5')
    steer = F.read_ksanim(car_dir / 'animations/steer.ksanim')
    base = F.read_knh(car_dir / 'driver_base_pos.knh')
    world = pose(base, steer, len(steer.tracks[0][1]) // 2)
    eye = [float(x) for x in re.search(r'(?m)^DRIVEREYES[ \t]*=[ \t]*([^;\r\n]+)', files['car.ini'].decode('latin-1'))[1].split(',')]
    return k, driver, skinned_meshes(driver, world, hide=('DRIVER:HELMET', 'DRIVER:GEO_Driver_FACE')), eye


def make(cfg, built, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hidden = cfg.get('preview_hide', ['COCKPIT_LR'])
    pairs, vs = {}, None
    for tag, folder, sx in (('before', Path(cfg['source']), 1), ('after', Path(built), -1)):
        k, driver, body, eye = _load(folder, cfg, cfg['driver_dir'])
        if vs is None:      # placed on the source car; the converted car is looked at through their reflection
            where = {n.name: w[3, :3] for n, w, _ in k.root.walk() if n.cls == 1}
            hub = next((where[n] for g in cfg['groups'] for n in g.get('nodes', ()) if n.startswith('STEER') and n in where),
                       np.array([eye[0], eye[1] - .2, eye[2] + .5]))
            wiper = next((where[n] for n in cfg.get('wiper_nodes', ()) if n in where), np.array([0, eye[1] - .2, eye[2] + 1.2]))
            vs = views(eye, hub, wiper, cfg)
        r = Renderer(k)
        for name, (eye_, tgt, fov, opt) in vs.items():
            ms = []
            for n, w, path in k.root.walk():
                names = [a.name for a in path]
                if n.cls != 2 or not n.renderable or any(a in hidden for a in names):
                    continue
                inside = any(a in cfg['interior_roots'] for a in names) or any(fnmatch(n.name, e) for e in cfg['interior_extra'])
                if opt.get('inside') and not inside or opt.get('nowheel') and any(a.startswith('STEER') for a in names):
                    continue
                ms.append((n, w))
            f = out / f'{name}_{tag}.png'
            r.render(ms, (eye_[0] * sx,) + tuple(eye_[1:]), (tgt[0] * sx,) + tuple(tgt[1:]), f, fov=fov or 60,
                     half_h=opt.get('ortho'), up=(0, 0, 1) if opt.get('ortho') else (0, 1, 0), label=f'{name} - {tag}',
                     extra=(driver, body) if opt.get('driver') else None)
            pairs.setdefault(name, []).append(f)
    for name, fs in pairs.items():
        a, b = map(Image.open, fs)
        im = Image.new('RGB', (a.width, a.height * 2))
        im.paste(a, (0, 0))
        im.paste(b, (0, a.height))
        im.save(out / f'{name}.png')
        for f in fs:
            f.unlink()
    return out
