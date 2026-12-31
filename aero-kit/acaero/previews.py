"""Renders of a built car from fixed angles, for checking the fit without starting the game."""
from pathlib import Path

import numpy as np
from acrhd import formats as F
from acrhd.render import Renderer

# name: (eye, target, fov, ortho half-height[, up]) for a 4.6 m car centred on the origin, +Z front; scaled to the car
VIEWS = {
    'front34': ((2.7, 1.3, 4.2), (0, 0.55, 0.2), 38, None),
    'rear34': ((-2.7, 1.6, -4.4), (0, 0.65, -0.3), 38, None),
    'side': ((6, 0.7, 0), (0, 0.7, 0), 0, 1.0),
    'front_corner': ((1.9, 0.75, 3.1), (0.65, 0.33, 2.0), 30, None),
    'wing': ((-1.5, 1.45, -3.5), (0.1, 0.98, -2.0), 30, None),
    'diffuser': ((-1.1, 0.22, -4.3), (0.0, 0.25, -2.1), 32, None),
    'underside': ((0, -6, 0), (0, 0, 0), 0, 1.6, (1, 0, 0)),       # from the road looking up
}


def make(built, out):
    built, out = Path(built), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    main = max(built.glob('*.kn5'), key=lambda p: p.stat().st_size)
    k = F.read_kn5(main)
    # the shattered-glass overlays are only shown by the game after a crash; here they would hide the windows
    meshes = [(n, w) for n, w, path in k.root.walk()
              if n.cls == 2 and n.renderable and not any(a.name == 'COCKPIT_LR' for a in path)
              and k.materials[n.material][1] != 'ksBrokenGlass']
    pts = np.concatenate([n.verts['pos'] @ w[:3, :3] + w[3, :3] for n, w in meshes])
    lo, hi = pts.min(0), pts.max(0)
    mid, s = np.array([0, 0, (lo[2] + hi[2]) / 2]), (hi[2] - lo[2]) / 4.6
    r = Renderer(k)
    for name, (eye, tgt, fov, half, *up) in VIEWS.items():
        r.render(meshes, tuple(np.array(eye) * s + mid), tuple(np.array(tgt) * s + mid), out / f'{name}.png',
                 fov=fov or 60, half_h=half and half * s, label=f'{built.name} - {name}', **(dict(up=up[0]) if up else {}))
    return out
