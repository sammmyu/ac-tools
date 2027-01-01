"""Build the converted car folder, and install it next to the original."""
import json
import re
import shutil
from pathlib import Path

from . import acd
from . import formats as F
from .cockpit import convert, exterior_symmetry, mirror_wipers, summary
from .driver import DriverMirror, mirror_wiper_anim, retarget_anim

MARKER = '.acrhd_generated'
SKIP = {'data.acd', 'data_backup_cm.acd'}


def flipped(v):
    """A number as it is written, with the other sign."""
    return v if float(v) == 0 else v[1:] if v[0] == '-' else '-' + v.lstrip('+')


def negate_x(text, keys):
    """Flip the sign of the first component of 'KEY=x,y,z' lines, leaving all other bytes alone."""
    out, n = re.subn(rf'(?m)^((?:{"|".join(keys)})[ \t]*=[ \t]*)([-+]?[\d.]+)(?=[ \t]*,)', lambda m: m[1] + flipped(m[2]), text)
    assert n, f'none of {keys} found'
    return out


PATCH_WIPER_KEYS = r'GROUP_\d+_(?:PIVOT|END|RUBBER_FROM|RUBBER_TO|AXIS(?:_OFFSET_\d+)?|ANGLE_(?:FROM|TO))'


def mirror_patch_wipers(text):
    """Custom Shaders Patch can sweep the wipers itself, from pivots, blade ends, an axis and a sweep angle the car
    gives under [ANIMATED_WIPER_...] in extension/ext_config.ini; a car that does so usually has no wiper animation
    of its own. These are reflected with the wipers: points and axes change side, and the sweep turns the other way
    (a turn seen in a mirror is the same turn about the mirrored axis, backwards). Returns (text, sections changed)."""
    done = 0

    def section(m):
        nonlocal done
        body, n = re.subn(rf'(?m)^([ \t]*{PATCH_WIPER_KEYS}[ \t]*=[ \t]*)([-+]?[\d.]+)', lambda v: v[1] + flipped(v[2]), m[0])
        done += bool(n)
        return body
    return re.sub(r'(?ms)^[ \t]*\[[ \t]*ANIMATED_WIPER[^\]\r\n]*\].*?(?=^[ \t]*\[|\Z)', section, text), done


def edit(path, *fns):
    # latin-1 maps every byte to one character, so untouched bytes survive whatever the real encoding is
    t = path.read_bytes().decode('latin-1')
    for fn in fns:
        t = fn(t)
    path.write_bytes(t.encode('latin-1'))


def sub1(pattern, repl):
    def fn(t):
        out, n = re.subn(pattern, repl, t, count=1)
        assert n == 1, f'{pattern} not found'
        return out
    return fn


def target_hand(src):
    """The side the converted car drives from: 'RHD' when the source's eyes are on +X (the car's left)."""
    car_ini = acd.load_data(src)['car.ini'].decode('latin-1')
    x = float(re.search(r'(?m)^DRIVEREYES[ \t]*=[ \t]*([-+]?[\d.]+)', car_ini)[1])
    assert abs(x) > 0.05, 'driver sits on the centreline, nothing to convert'
    return 'RHD' if x > 0 else 'LHD'


def model_key(main, p):
    """What the settings and the report call a model: 'main', what follows the main model's name
    ('_LOD_1'), or its whole name where it is not named after the main one ('LOD_001')."""
    if p.stem == main.stem:
        return 'main'
    return p.stem[len(main.stem):] if p.stem.startswith(main.stem) else p.stem


def output_name(cfg):
    return cfg.get('output_name') or f"{Path(cfg['source']).name}_{target_hand(cfg['source']).lower()}"


def add_parent(parent):
    """Content Manager nests a car under the one named by "parent", as it does for the Kunos S1 cars."""
    def fn(t):
        if re.search(r'"parent"\s*:', t):    # the source is already a child: stay a sibling under its parent
            return t
        out, n = re.subn(r'(?m)^([ \t]*)("name"\s*:\s*"(?:[^"\\]|\\.)*"[ \t]*,[ \t]*)(\r?\n)',
                         lambda m: f'{m[1]}{m[2]}{m[3]}{m[1]}"parent": "{parent}",{m[3]}', t, count=1)
        assert n == 1, 'ui_car.json has no "name" line to put "parent" after'
        return out
    return fn


def upgrade_badge(path, hand):
    """The 64x64 icon Content Manager shows on a nested car (where the Kunos ones say S1)."""
    from PIL import Image, ImageDraw, ImageFont
    s = 4
    im = Image.new('RGBA', (64 * s, 64 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.arc([8 * s, 8 * s, 56 * s, 56 * s], 205, 335, fill=(226, 36, 28, 255), width=4 * s)
    try:
        font = ImageFont.truetype('arialbd.ttf', 21 * s)
    except OSError:
        font = ImageFont.load_default(21 * s)
    d.text((32 * s, 38 * s), hand, font=font, fill='white', anchor='mm')
    im.resize((64, 64), Image.LANCZOS).save(path)


def rename_sound(src, dst, new):
    """The game looks sounds up by folder name, so the copy needs its own bank name and event paths.

    Mod cars carry sfx/GUIDs.txt; Kunos cars rely on the game-wide list, from which this car's lines are taken.
    """
    old, sfx = src.name, dst / 'sfx'
    local, shared = sfx / 'GUIDs.txt', src.parent.parent / 'sfx' / 'GUIDs.txt'
    banks = [p for p in sfx.glob('*.bank') if p.stem.lower() == old.lower()] if sfx.is_dir() else []
    if not banks or not (local.is_file() or shared.is_file()):
        return 'unchanged (no bank of its own, or no GUIDs list found)'
    banks[0].rename(sfx / f'{new}.bank')
    own = local.is_file()
    lines = (local if own else shared).read_bytes().decode('latin-1').splitlines()
    out = []
    for ln in lines:
        m = re.search(r'(?i)\b(event:/cars/|bank:/)([^/\s]+)', ln)
        if m and m[2].lower() == old.lower():
            out.append(ln[:m.start(2)] + new + ln[m.end(2):])
        elif not m or m[1].lower() == 'bank:/' and m[2].lower() in ('common', 'showroom'):
            out.append(ln)
    local.write_bytes('\r\n'.join(out + ['']).encode('latin-1'))
    return 'renamed in its own GUIDs.txt' if own else 'GUIDs.txt made from the game-wide list'


def model_files(car_dir, files=None):
    """The car's models, most detailed first: the ones lods.ini names, else every .kn5 but the collider."""
    car_dir, files = Path(car_dir), acd.load_data(car_dir) if files is None else files
    names = re.findall(r'(?im)^FILE[ \t]*=[ \t]*([^\r\n;]+?)[ \t]*$', files.get('lods.ini', b'').decode('latin-1'))
    found = [car_dir / n for n in dict.fromkeys(names) if (car_dir / n).is_file()]
    return found or sorted(p for p in car_dir.glob('*.kn5') if p.name.lower() != 'collider.kn5')


def prepare_dir(dst):
    if dst.exists():
        assert (dst / MARKER).is_file(), f'{dst} exists and was not generated by this tool; refusing to touch it'
        shutil.rmtree(dst)


def build(cfg, build_root):
    src, new = Path(cfg['source']), output_name(cfg)
    hand = target_hand(src)
    old, dst = src.name, Path(build_root) / new
    assert new != old
    prepare_dir(dst)
    dst.mkdir(parents=True)
    (dst / MARKER).write_text(f'generated by acrhd from {old}\n')
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*SKIP))
    files = acd.load_data(src)
    acd.save_data(dst, files)       # shipped unpacked: a packed data.acd only opens under the folder name it was made for
    report = {'lods': {}}

    # models: named after the folder on most mods (then renamed with it), after the base car on Kunos upgrades
    models = [dst / p.name for p in model_files(src, files)]
    moved, alone, wiper_nodes = {}, {}, set()      # wiper_nodes: every node whose frame is reflected, wipers and others
    for p in models:
        k, log = F.read_car_kn5(p), []
        key = model_key(models[0], p)
        # the lower-detail models bake the cabin into meshes whose names mean something else in the others
        parts = cfg.get('lod_parts', {}).get(key, {})    # ... or, in a mesh that spans the car, into a few pieces of it
        own = dict(cfg, interior_extra=[*cfg['interior_extra'], *cfg.get('lod_interior', {}).get(key, ()), *parts], parts=parts)
        ext = exterior_symmetry(k, own)
        convert(k, own, log, moved, alone, wiper_nodes)
        if cfg['mirror_wipers']:
            wiper_nodes |= mirror_wipers(k, own, log)
        p.unlink()
        (dst / p.name.replace(old, new)).write_bytes(F.kn5_bytes(k))
        report['lods'][key] = dict(summary=summary(log), pieces=log, asymmetric_exterior=ext)
    edit(dst / 'data/lods.ini', lambda t: t.replace(old, new))

    # driver
    anims = dst / 'animations'
    d3d = (dst / 'data/driver3d.ini').read_text('latin-1')
    model = re.search(r'(?m)^NAME=(\S+)', d3d)[1]
    base = F.read_knh(dst / 'driver_base_pos.knh')
    dm = DriverMirror(F.read_kn5(Path(cfg['driver_dir']) / f'{model}.kn5'), base)
    (dst / 'driver_base_pos.knh').write_bytes(F.knh_bytes(dm.mirror_base(cfg['driver_seat_x'])))

    def mirrored(name, reverse=False):
        return F.ksanim_bytes(dm.mirror_anim(F.read_ksanim(anims / name), cfg['driver_seat_x'], reverse))
    (anims / 'steer.ksanim').write_bytes(mirrored('steer.ksanim', True))
    if (anims / 'shift.ksanim').is_file():
        # gear lever: the mirrored reach is made with the other hand, and the game has to be told which
        (anims / 'shift.ksanim').write_bytes(mirrored('shift.ksanim'))
        edit(dst / 'data/driver3d.ini', sub1(r'(?m)^(INVERT_SHIFTING_HANDS=)([01])', lambda m: m[1] + '10'[int(m[2])]))
    paddles = [n for n in ('shift_up.ksanim', 'shift_dw.ksanim') if (anims / n).is_file()]
    if len(paddles) == 2:
        # paddles keep their sides (right is up) while the body is mirrored, so each pull becomes the other one's
        up, dw = mirrored(paddles[0]), mirrored(paddles[1])
        (anims / paddles[0]).write_bytes(dw)
        (anims / paddles[1]).write_bytes(up)
    report['driver'] = dict(steer=True, lever=(anims / 'shift.ksanim').is_file(), paddles=len(paddles) == 2)

    # the car's own animations: wipers are reflected, and anything keyed on a node that slid follows it
    for p in sorted(anims.glob('*.ksanim')):
        a = F.read_ksanim(p)
        names = {n for n, _ in a.tracks}
        if names & wiper_nodes:
            a = mirror_wiper_anim(a, wiper_nodes)
        if names & set(moved):
            a = retarget_anim(a, moved, alone)
        if names & (wiper_nodes | set(moved)):
            p.write_bytes(F.ksanim_bytes(a))

    # wipers that Custom Shaders Patch sweeps from numbers in the car's own config
    patch = dst / 'extension/ext_config.ini'
    if cfg['mirror_wipers'] and patch.is_file():
        t, n = mirror_patch_wipers(patch.read_bytes().decode('latin-1'))
        if n:
            patch.write_bytes(t.encode('latin-1'))
        report['patch_wipers'] = n

    # data
    sfx = cfg.get('name_suffix', ' ' + hand)
    edit(dst / 'data/car.ini', lambda t: negate_x(t, ['DRIVEREYES']),
         sub1(r'(?m)^(SCREEN_NAME=[^\r\n]*?)([ \t]*\r?)$', lambda m: m[1] + sfx + m[2]))
    if (dst / 'data/dash_cam.ini').is_file():
        edit(dst / 'data/dash_cam.ini', lambda t: negate_x(t, ['POS']))
    if (dst / 'data/cameras.ini').is_file():
        edit(dst / 'data/cameras.ini', lambda t: negate_x(t, ['POSITION', 'FORWARD', 'UP']))
    edit(dst / 'ui/ui_car.json', sub1(r'("name"\s*:\s*"(?:[^"\\]|\\.)*)"', lambda m: m[1] + sfx + '"'), add_parent(old))
    upgrade_badge(dst / 'ui/upgrade.png', hand)

    # sound
    report['sound'] = rename_sound(src, dst, new)

    (Path(build_root) / f'{new}.report.json').write_text(json.dumps(report, indent=1))
    return dst, report


def install(built, cars_dir):
    dst = Path(cars_dir) / Path(built).name
    prepare_dir(dst)
    shutil.copytree(built, dst)
    return dst
