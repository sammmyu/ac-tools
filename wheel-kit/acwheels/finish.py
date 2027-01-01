"""Finishes: the baked shading, textures and material values that make the surfaces look like gold, polished lip and so on.

Shading in the corners is baked per vertex and carried in the texture coordinate: each finish has a texture that runs
from its colour in full shadow (u = 0) to its colour in the open (u = 1), so a wheel needs no unwrapping.
"""
from dataclasses import dataclass

import moderngl
import numpy as np
from acaero import model as AM
from PIL import Image, ImageDraw, ImageFont

from . import mesh as M

PREFIX = 'WHEEL_'
# colour, how dark full shadow is, then the values the game's ksPerPixelReflection shader takes
FINISH = {
    'gold': ((196, 156, 74), .16, dict(ksAmbient=.34, ksDiffuse=.36, ksSpecular=.45, ksSpecularEXP=45, fresnelC=.07, fresnelEXP=3.5, fresnelMaxLevel=.38)),
    'anthracite': ((68, 70, 74), .14, dict(ksAmbient=.33, ksDiffuse=.36, ksSpecular=.55, ksSpecularEXP=60, fresnelC=.10, fresnelEXP=3, fresnelMaxLevel=.50)),
    'bronze': ((112, 82, 57), .14, dict(ksAmbient=.34, ksDiffuse=.38, ksSpecular=.40, ksSpecularEXP=28, fresnelC=.06, fresnelEXP=3.5, fresnelMaxLevel=.32)),
    'white': ((226, 228, 232), .20, dict(ksAmbient=.36, ksDiffuse=.34, ksSpecular=.45, ksSpecularEXP=90, fresnelC=.04, fresnelEXP=4, fresnelMaxLevel=.35)),
    'polish': ((196, 198, 202), .22, dict(ksAmbient=.16, ksDiffuse=.14, ksSpecular=.8, ksSpecularEXP=220, fresnelC=.50, fresnelEXP=2.2, fresnelMaxLevel=.85)),
    'barrel': ((168, 168, 170), .12, dict(ksAmbient=.24, ksDiffuse=.24, ksSpecular=.3, ksSpecularEXP=40, fresnelC=.14, fresnelEXP=3, fresnelMaxLevel=.40)),
    'steel': ((186, 188, 192), .15, dict(ksAmbient=.22, ksDiffuse=.22, ksSpecular=.6, ksSpecularEXP=90, fresnelC=.28, fresnelEXP=3, fresnelMaxLevel=.60)),
    'seal': ((18, 18, 19), .5, dict(ksAmbient=.30, ksDiffuse=.25, ksSpecular=.15, ksSpecularEXP=20, fresnelC=.01, fresnelEXP=4, fresnelMaxLevel=.05)),
    'print': ((236, 234, 230), .25, dict(ksAmbient=.38, ksDiffuse=.36, ksSpecular=.2, ksSpecularEXP=40, fresnelC=.03, fresnelEXP=4, fresnelMaxLevel=.20)),
    'engraved': ((104, 106, 112), .20, dict(ksAmbient=.30, ksDiffuse=.28, ksSpecular=.5, ksSpecularEXP=70, fresnelC=.12, fresnelEXP=3, fresnelMaxLevel=.40)),
    'decal': (None, 1, dict(ksAmbient=.38, ksDiffuse=.36, ksSpecular=.2, ksSpecularEXP=40, fresnelC=.03, fresnelEXP=4, fresnelMaxLevel=.20)),
}
RESET = dict(ksEmissive=0, ksAlphaRef=0, useDetail=0, damageZones=0, dirt=0, isAdditive=0, sunSpecular=0, nmObjectSpace=0)


# ------------------------------------------------------------------ baked shading

def open_sky(solids, points, normals, rays=160, size=1024, radius=.27):
    """How much of what each point faces is open, 0..1: the wheel is drawn from many directions as a depth map."""
    pos, tri = M.merge(solids)
    ctx = moderngl.create_standalone_context()
    prog = ctx.program(vertex_shader='#version 330\nuniform mat4 m; in vec3 p; void main(){ gl_Position=m*vec4(p,1); }',
                       fragment_shader='#version 330\nvoid main(){}')
    depth = ctx.depth_texture((size, size))
    fbo = ctx.framebuffer(depth_attachment=depth)
    vao = ctx.vertex_array(prog, [(ctx.buffer(pos.astype('f4').tobytes()), '3f', 'p')], ctx.buffer(tri.astype('u4').tobytes()))
    ctx.enable(moderngl.DEPTH_TEST)
    seen, total = np.zeros(len(points)), np.zeros(len(points))
    k = np.arange(rays) + .5
    z, turn = 1 - 2 * k / rays, k * np.pi * (1 + 5 ** .5)
    dirs = np.c_[np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z]
    start = points + normals * .0009
    for d in dirs[dirs[:, 2] > -.3]:                            # nothing much is lit from the car's side
        side = np.cross(d, [0, 0, 1] if abs(d[2]) < .9 else [1, 0, 0])
        side /= np.linalg.norm(side)
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = side / radius, np.cross(d, side) / radius, -d / radius
        fbo.use()
        fbo.clear(depth=1.0)
        prog['m'].write(m.T.astype('f4').tobytes())
        vao.render()
        z = np.frombuffer(depth.read(), 'f4').reshape(size, size)
        q = start @ m[:3, :3].T
        i = np.clip(((q[:, :2] * .5 + .5) * size).astype(int), 0, size - 1)
        facing = np.maximum(normals @ d, 0)
        seen += facing * (q[:, 2] * .5 + .5 < z[i[:, 1], i[:, 0]] + .0009 / radius)
        total += facing
    ctx.release()
    return seen / np.maximum(total, 1e-6)


# ------------------------------------------------------------------ textures

def ramp(kind):
    colour, dark, _ = FINISH[kind]
    f = np.linspace(0, 1, 64)
    f = dark + (1 - dark) * f ** 1.15
    return np.broadcast_to(np.clip(np.array(colour) * f[:, None], 0, 255).astype('u1'), (8, 64, 3))


DECALS = ('lip', 'maker', 'model', 'forged', 'origin')
TEXT = dict(lip='BBS', maker='WedsSport', model='TC105X', forged='FORGED', origin='Made in Japan')    # as on the real wheels
CELL = (512, 96)


def _font(size, name='arialbi.ttf'):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size)


def _word(text, size, fill, back, width):
    """One word stretched to a width, on its background."""
    f = _font(size)
    box = f.getbbox(text)
    im = Image.new('RGB', (box[2] - box[0] + 8, box[3] - box[1] + 8), back)
    ImageDraw.Draw(im).text((4 - box[0], 4 - box[1]), text, font=f, fill=fill)
    return im.resize((width, im.size[1]), Image.LANCZOS)


def decal_sheet():
    """Every marking, one above the other."""
    paint = tuple(int(c * .93) for c in FINISH['anthracite'][0])
    sheet = Image.new('RGB', (CELL[0], 768), paint)
    for i, name in enumerate(DECALS):
        y = i * CELL[1]
        if name == 'lip':
            sheet.paste((206, 20, 28), (0, y, CELL[0], y + CELL[1]))
            word = _word(TEXT[name], 92, (244, 244, 244), (206, 20, 28), 400)
        else:
            word = _word(TEXT[name], 62, (186, 189, 194), paint, 430 if len(TEXT[name]) > 7 else 360)
        sheet.paste(word, ((CELL[0] - word.size[0]) // 2, y + (CELL[1] - word.size[1]) // 2))
    return np.asarray(sheet)


def decal_uv(uv, name):
    i = DECALS.index(name)
    return np.c_[.004 + uv[:, 0] * .992, (i + .02 + uv[:, 1] * .96) * CELL[1] / 768]


def dds(rgb, alpha=None):
    """Uncompressed DDS; the alpha channel replaces the opaque one the shared writer makes."""
    if alpha is None:
        return AM.dds_rgba8(rgb)
    out, levels = bytearray(AM.dds_rgba8(rgb)), Image.fromarray(alpha)
    at = 128
    while True:
        a = np.asarray(levels, 'u1').ravel()
        out[at + 3:at + 4 * len(a):4] = a.tobytes()
        at += 4 * len(a)
        if levels.size == (1, 1):
            return bytes(out)
        levels = levels.resize((max(1, levels.size[0] // 2), max(1, levels.size[1] // 2)), Image.BOX)


def texture(kind):
    return AM.Texture(1, f'wheel_{kind}.dds', dds(decal_sheet() if kind == 'decal' else ramp(kind)))


# ------------------------------------------------------------------ surfaces ready for a model

@dataclass
class Surface:
    kind: str
    pos: np.ndarray         # wheel frame: u right, v up, h outwards
    normal: np.ndarray
    uv: np.ndarray
    tri: np.ndarray


def surfaces(wheel, bake=True):
    """{'centre': [Surface], 'rim': [Surface]} with the shading baked in."""
    raw = [(part, k, *M.shade(*M.merge(v))) for part in ('centre', 'rim') for k, v in getattr(wheel, part).items() if v]
    solids = [(p, t) for _, _, p, _, t in raw]
    allp, alln = np.vstack([r[2] for r in raw]), np.vstack([r[3] for r in raw])
    ao = open_sky(solids, allp, alln) if bake else np.full(len(allp), .8)
    out, at = {'centre': [], 'rim': []}, 0
    for part, k, p, n, t in raw:
        a = ao[at:at + len(p)]
        at += len(p)
        out[part].append(Surface(k, p, n, np.c_[np.clip(a, .01, .99), np.full(len(p), .5)], t))
    for p, t, uv, name in wheel.decals:
        p, n, tri, uv = _smooth(p, t, decal_uv(uv, name))
        out['rim' if name == 'lip' else 'centre'].append(Surface('decal', p, n, uv, tri))
    for part in out:                                            # one mesh per finish
        kinds = dict.fromkeys(s.kind for s in out[part])
        out[part] = [_join([s for s in out[part] if s.kind == k]) for k in kinds]
    return out


def _smooth(p, t, uv):
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n = np.zeros_like(p)
    for c in range(3):
        np.add.at(n, t[:, c], fn)
    return p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), t, uv


def _join(ss):
    at = np.cumsum([0] + [len(s.pos) for s in ss[:-1]])
    return Surface(ss[0].kind, *(np.vstack([getattr(s, a) for s in ss]) for a in ('pos', 'normal', 'uv')),
                   np.vstack([s.tri + o for s, o in zip(ss, at)]))
