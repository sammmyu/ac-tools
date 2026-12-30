"""Before/after renders of the same views. 'after' cameras are the reflection of the 'before' ones."""
from pathlib import Path

from PIL import Image

from . import formats as F
from .driver import pose, skinned_meshes
from .render import Renderer

# name: (eye, target, fov, options)
VIEWS = {
    'driver_eye': ((.3766, 1.006, -.203), (.3766, .84, .7), 75, {}),
    'wide': ((0, 1.05, -.45), (0, .75, .7), 80, {'inside': True}),
    'cluster': ((.3715, .90, .40), (.3715, .755, .70), 45, {'inside': True, 'nowheel': True}),
    'centre_stack': ((0, .80, .15), (0, .60, .60), 55, {'inside': True}),
    'pedals': ((.40, .85, .0), (.40, .25, .95), 60, {'inside': True, 'nowheel': True}),
    'driver_door': ((.25, .95, -.1), (.75, .55, .35), 70, {'inside': True}),
    'passenger_dash': ((-.38, .95, .05), (-.38, .70, .70), 60, {'inside': True}),
    'top_down': ((0, 3, .3), (0, 0, .3), 0, {'inside': True, 'ortho': 1.0, 'noroof': True}),
    'wipers': ((0, 1.7, 2.3), (0, .8, 1.0), 50, {}),
    'driver_front': ((0, 1.25, 1.0), (.25, .75, -.1), 65, {'inside': True, 'driver': True, 'noroof': True}),
    'driver_side': ((-.35, 1.0, .35), (.38, .65, .3), 85, {'inside': True, 'driver': True, 'noroof': True}),
}


def _set(car_dir, cfg, driver):
    k = F.read_kn5(car_dir / f'{car_dir.name}.kn5')
    steer = F.read_ksanim(car_dir / 'animations/steer.ksanim')
    base = F.read_knh(car_dir / 'driver_base_pos.knh')
    world = pose(base, steer, len(steer.tracks[0][1]) // 2)
    return k, skinned_meshes(driver, world, hide=('DRIVER:HELMET', 'DRIVER:GEO_Driver_FACE'))


def make(cfg, built, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    driver = F.read_kn5(next(Path(cfg['driver_dir']).glob('driver_no_HANS.kn5')))
    pairs = {}
    for tag, folder, sx in (('before', Path(cfg['source']), 1), ('after', Path(built), -1)):
        k, body = _set(folder, cfg, driver)
        r = Renderer(k)
        for name, (eye, tgt, fov, opt) in VIEWS.items():
            ms = []
            for n, w, path in k.root.walk():
                names = {a.name for a in path}
                if n.cls != 2 or not n.renderable or 'COCKPIT_LR' in names:
                    continue
                if opt.get('inside') and 'COCKPIT_HR' not in names and not n.name.startswith(('MIRROR_C', 'ren_meganers250_10_cockpit_interior_glass')):
                    continue
                if opt.get('nowheel') and 'STEER_HR' in names or opt.get('noroof') and 'headliner' in n.name:
                    continue
                ms.append((n, w))
            f = out / f'{name}_{tag}.png'
            r.render(ms, (eye[0] * sx,) + eye[1:], (tgt[0] * sx,) + tgt[1:], f, fov=fov, half_h=opt.get('ortho'),
                     up=(0, 0, 1) if opt.get('ortho') else (0, 1, 0), label=f'{name} - {tag}',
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
