"""Mirror the driver's pose (upper body: left/right bone swap; legs: slid sideways with the seat)."""
import re

import numpy as np

from . import formats as F
from .cockpit import S4, slide4

LEG = re.compile(r'RIG_(Leg|Shin|Hill|Foot)_')


def partner(name):
    m = re.fullmatch(r'(.*HAND_(?:Index|Middle|Ring|Pinkie))([1-6])', name)
    if m:
        return m[1] + str((int(m[2]) + 2) % 6 + 1)
    return re.sub(r'_([LR])(?=_|$)', lambda k: '_R' if k[1] == 'L' else '_L', name)


class DriverMirror:
    def __init__(self, driver_kn5, base):
        """driver_kn5: shared driver model (rest pose). base: the car's driver_base_pos hierarchy."""
        self.rest = {n.name: w for n, w, _ in driver_kn5.root.walk() if n.cls == 1}
        self.base = base
        self.parent = {n.name: p for n, _, p in F.knh_walk(base)}
        # an animation may also move parts of the driver model that the pose file leaves out (a helmet's visor)
        self.model_parent = {n.name: (p[-1].name if p else None) for n, _, p in driver_kn5.root.walk() if n.cls == 1}
        for b in self.parent:
            a, c = self._rest(b)[3, :3] * [-1, 1, 1], self._rest(partner(b))[3, :3]
            assert np.abs(a - c).max() < 0.005, f'driver rest pose is not symmetric at {b}'

    def _rest(self, b):
        return self.rest.get(b, np.eye(4)) if b else np.eye(4)

    def _c(self, b):
        """World pose W_b of bone b becomes C_b @ W_b @ S on its partner (row vectors)."""
        return S4 if b is None else self._rest(partner(b)) @ S4 @ np.linalg.inv(self._rest(b))

    def local(self, b, mats):
        """New local matrices of partner(b), from the old local matrices of b. The S cancels out,
        so this is a constant conjugation: C_b @ L @ C_parent^-1."""
        parent = self.parent[b] if b in self.parent else self.model_parent.get(b)
        return self._c(b) @ mats @ np.linalg.inv(self._c(parent))

    def mirror_base(self, seat_x):
        old = {n.name: (n.matrix.astype('f8'), w) for n, w, _ in F.knh_walk(self.base)}

        def build(n, parent_w):
            src = partner(n.name)
            if not LEG.search(n.name):
                m = self.local(src, old[src][0])
            elif not LEG.search(self.parent[n.name]):
                m = old[n.name][1] @ slide4(seat_x) @ np.linalg.inv(parent_w)
            else:
                m = old[n.name][0]
            return F.Knh(n.name, m.astype('f4'), [build(c, m @ parent_w) for c in n.children])
        return build(self.base, np.eye(4))

    def mirror_anim(self, anim, seat_x, reverse):
        """reverse=True for the steering animation: a mirrored driver turns the wheel the other way,
        so lock-to-lock has to be played backwards to match the (unmirrored) wheel rotation."""
        src = {n: F.track_mats(anim, fr) for n, fr in anim.tracks}
        same_sides = set(src) == {partner(n) for n in src}
        out = []
        for name, _ in anim.tracks:
            b = name if same_sides else partner(name)
            if LEG.search(name):
                b, m, p = name, src[name], self.parent[name]
                if not LEG.search(p):  # hip joint: W' = W @ slide, expressed under the mirrored parent
                    wp = np.array([pose(self.base, anim, f)[p] for f in range(len(m))])
                    m = m @ wp @ slide4(seat_x) @ np.linalg.inv(self._c(p) @ wp @ S4)
            else:
                m = self.local(partner(b), src[partner(b)])
            out.append((b, F.mats_track(anim, m[::-1] if reverse else m)))
        return F.Anim(anim.version, out)


def pose(base, anim=None, frame=0):
    """World matrix per bone, with animated bones replacing the base locals."""
    tr = {n: F.track_mats(anim, fr[frame:frame + 1])[0] for n, fr in anim.tracks} if anim else {}
    out = {}

    def go(n, pw):
        out[n.name] = tr.get(n.name, n.matrix.astype('f8')) @ pw
        for c in n.children:
            go(c, out[n.name])
    go(base, np.eye(4))
    return out


def skinned_meshes(driver_kn5, world, hide=()):
    """Static, posed copies of the driver's meshes for preview renders."""
    out, world = [], dict(world)
    for n, _, path in driver_kn5.root.walk():       # bones a car's pose leaves out (some have no neck or head)
        if n.cls == 1 and n.name not in world and path and path[-1].name in world:     # keep the model's own stance
            world[n.name] = n.matrix.astype('f8') @ world[path[-1].name]
    for n, w, path in driver_kn5.root.walk():
        if n.cls == 1 or any(a.name in hide for a in path):
            continue
        if n.cls == 2:
            bone = next((a for a in reversed(path) if a.name in world), None)
            rest = {id(x): xw for x, xw, _ in driver_kn5.root.walk()}[id(bone)] if bone else np.eye(4)
            out.append((n, w @ np.linalg.inv(rest) @ world[bone.name] if bone else w))
            continue
        ms = np.array([b @ world[name] for name, b in n.bones])
        idx = np.clip(n.verts['bones'].astype(int), 0, len(ms) - 1)
        wt = np.where(n.verts['bones'] >= 0, n.verts['weights'], 0)
        m = np.einsum('vb,vbij->vij', wt, ms[idx])
        v = np.zeros(len(n.verts), F.VERT)
        v['pos'] = np.einsum('vi,vij->vj', np.c_[n.verts['pos'], np.ones(len(v))], m)[:, :3]
        v['nrm'] = np.einsum('vi,vij->vj', n.verts['nrm'], m[:, :3, :3])
        v['uv'] = n.verts['uv']
        out.append((F.Node(2, n.name, 1, flags=n.flags, verts=v, idx=n.idx, material=n.material), np.eye(4)))
    return out


def mirror_wiper_anim(anim, nodes):
    tracks = []
    for name, fr in anim.tracks:
        if name in nodes:
            fr = fr.copy()
            if anim.version == 2:
                fr['q'] *= np.array([1, -1, -1, 1], 'f4')
                fr['t'][:, 0] *= -1
            else:                               # matrices: S @ M @ S flips the signs that mix x with y or z
                fr[:, 0, 1:3] *= -1
                fr[:, 1:, 0] *= -1
        tracks.append((name, fr))
    return F.Anim(anim.version, tracks)


def retarget_anim(anim, moved, alone=None):
    """Follow nodes whose rest matrix was right-multiplied by moved[name] (the slid wheel, needles, ...).

    What moves inside a unit keeps its motion as the unit keeps its layout. A unit that is one node may also
    travel as a whole (a screen that comes up out of the dash): alone[name] is (where it rests, what mirrors a
    step) in its parent's frame, and its way from there is mirrored with the cabin it travels through, not
    turned with the unit, so it arrives in the mirrored place."""
    tracks = []
    for n, fr in anim.tracks:
        if n in moved:
            was = F.track_mats(anim, fr)
            now = was @ moved[n]
            if alone and n in alone:
                rest, mirror = alone[n]
                now[:, 3, :3] += (was[:, 3, :3] - rest) @ (mirror - moved[n][:3, :3])
            fr = F.mats_track(anim, now)
        tracks.append((n, fr))
    return F.Anim(anim.version, tracks)
