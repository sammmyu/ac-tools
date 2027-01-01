"""Move the interior of a KN5 from LHD to RHD.

Every connected piece of interior geometry gets one of these actions:
  slide    x -> x - 2c      piece keeps its handedness (groups, or text pieces that are symmetric); a group
                            on a panel angled at the driver also turns, to sit flush in the mirrored panel
  mirror   x -> -x          plain reflection, used for everything that carries no readable texture
  uvflip   mirror + reflect the piece's UVs about their own centre, so its text still reads correctly
  remove                    only where a group asks for it
Everything is computed in world space and written back through the node's (unchanged) world matrix.
"""
import re
from collections import Counter
from fnmatch import fnmatch

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import acd

S4 = np.diag([-1.0, 1, 1, 1])
SAME_SURFACE = 0.002    # a label this much higher or lower after the move is over something else than it was


def slide4(center, yaw=0.0, z=0.0):
    """Carry a unit to the other side without mirroring it: a reflection in the car's centre plane followed
    by one in the unit's own, so its layout and lettering survive.

    A unit that faces straight back (yaw 0) just slides by twice its centre. One built into a panel that is
    angled at the driver has its width axis `yaw` degrees off the car's X in plan; it then also turns by twice
    that, to sit flush in the mirrored panel. `z` is where the unit's centre line crosses that panel."""
    a = np.radians(yaw)
    n = np.array([-np.cos(a), 0.0, np.sin(a)])              # the unit's width axis, as mirrored
    m = np.eye(4)
    m[:3, :3] = np.diag([-1.0, 1, 1]) @ (np.eye(3) - 2 * np.outer(n, n))
    m[3, :3] = 2 * (np.array([-center, 0.0, z]) @ n) * n
    return m


def group_move(g):
    return slide4(g['center'], g.get('yaw', 0.0), g.get('z', 0.0))


def components(node):
    """Component id per vertex; vertices at the same position are welded."""
    _, inv = np.unique(np.round(node.verts['pos'], 4), axis=0, return_inverse=True)
    inv = inv.ravel()
    t = inv[node.idx.reshape(-1, 3).astype(int)]
    n = inv.max() + 1
    g = coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n))
    return connected_components(g, directed=False)[1][inv]


def islands(node):
    """Island id per vertex: the parts of a mesh that are joined on the car and in the texture as well, so a
    button's printed face apart from its sides."""
    v = node.verts
    _, inv = np.unique(np.c_[np.round(v['pos'], 4), np.round(v['uv'], 4)], axis=0, return_inverse=True)
    inv = inv.ravel()
    t = inv[node.idx.reshape(-1, 3).astype(int)]
    n = inv.max() + 1
    g = coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n))
    return connected_components(g, directed=False)[1][inv]


def world_pos(node, w):
    return node.verts['pos'] @ w[:3, :3] + w[3, :3]


def own_slide(p, normal, tol):
    """The move that puts a left-right symmetric piece on its own mirror image without mirroring it, or None
    if it has no such symmetry. On a face square to the car that is a plain slide; a label on a face turned
    towards the driver (anything from a degree up to 45) is symmetric about its own upright plane instead,
    and turns by twice the face's angle as it crosses."""
    yaw = 0.0
    if np.hypot(normal[0], normal[2]) > 0.3:
        a = (np.degrees(np.arctan2(normal[0], -normal[2])) + 90) % 180 - 90
        yaw = a if 1 <= abs(a) <= 45 else 0.0
    a = np.radians(yaw)
    axis = np.array([np.cos(a), 0.0, np.sin(a)])
    s = p @ axis
    mid = (s.min() + s.max()) / 2
    q = p - 2 * np.outer(s - mid, axis)
    if cKDTree(p).query(q)[0].max() >= tol:
        return None
    return slide4(mid * axis[0], yaw, mid * axis[2])


def in_box(p, box):
    return bool(np.all(p.min(0) >= box[0]) and np.all(p.max(0) <= box[1]))


def set_sphere(n):
    lo, hi = n.verts['pos'].min(0), n.verts['pos'].max(0)
    n.center = (lo + hi) / 2
    n.radius = float(np.linalg.norm(n.verts['pos'] - n.center, axis=1).max())


def transform(n, w, mask, m4, flip_uv=False):
    """Apply world-space matrix m4 to the masked vertices of a mesh (and re-wind triangles if it reflects)."""
    v, inv = n.verts, np.linalg.inv(w)
    p = world_pos(n, w)[mask] @ m4[:3, :3] + m4[3, :3]
    v['pos'][mask] = p @ inv[:3, :3] + inv[3, :3]
    r = w[:3, :3] @ m4[:3, :3] @ inv[:3, :3]
    if np.linalg.det(m4) > 0:               # a slide: at most a turn (a unit in an angled panel), which the
        if not np.allclose(r, np.eye(3)):   # lighting has to follow
            v['nrm'][mask] = v['nrm'][mask] @ r
            v['tan'][mask] = v['tan'][mask] @ r
        return
    v['nrm'][mask] = v['nrm'][mask] @ r
    # B is derived from cross(N,T), which changes sign under reflection. Negating T keeps B (up/down
    # bump lighting) right and inverts only left/right; with a flipped U the negated T is exactly right.
    v['tan'][mask] = -(v['tan'][mask] @ r)
    if flip_uv:
        u = v['uv'][mask, 0]
        v['uv'][mask, 0] = u.min() + u.max() - u
    tri = n.idx.reshape(-1, 3)
    sel = mask[tri[:, 0]]
    tri[sel] = tri[sel][:, ::-1]


def lettered(kn5, cfg, n, comp, whole=True):
    """Per connected piece of a mesh, whether it carries lettering: its whole texture does (text_textures),
    or the part of a shared texture that the piece is cut from (text_regions), used the way round that reads.
    With whole=False, comp is any other split of the mesh (its islands) and only the regions count."""
    tex = kn5.materials[n.material][2].get('txDiffuse', '')
    count = comp.max() + 1
    if any(fnmatch(tex, t) for t in cfg['text_textures']):
        return np.full(count, whole)
    part = cfg.get('text_regions', {}).get(tex)
    if not part or not len(part['boxes']):
        return np.zeros(count, bool)
    each = np.arange(count)
    uv = n.verts['uv'].astype('f8')
    lo = np.c_[ndimage.minimum(uv[:, 0], comp, each), ndimage.minimum(uv[:, 1], comp, each)]
    hi = np.c_[ndimage.maximum(uv[:, 0], comp, each), ndimage.maximum(uv[:, 1], comp, each)]
    t = n.idx.reshape(-1, 3).astype(int)
    e, f = uv[t[:, 1]] - uv[t[:, 0]], uv[t[:, 2]] - uv[t[:, 0]]
    p = n.verts['pos'].astype('f8')
    area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    way = np.bincount(comp[t[:, 0]], area * np.sign(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]), count)
    boxes = np.array(part['boxes'], 'f8')
    held = (lo[:, None] >= boxes[None, :, 0]).all(2) & (hi[:, None] <= boxes[None, :, 1]).all(2)
    return held.any(1) & (np.sign(way) == part['way'])


def surfaces(kn5, cfg):
    """World-space triangles (n,3,3) of the interior's unlettered geometry: what labels sit on."""
    out = []
    for n, w, path in kn5.root.walk():
        if n.cls == 2 and len(n.idx) and (any(a.name in cfg['interior_roots'] for a in path)
                                          or any(fnmatch(n.name, e) for e in cfg['interior_extra'])):
            comp = components(n)
            t = n.idx.reshape(-1, 3).astype(int)
            out.append(world_pos(n, w)[t[~lettered(kn5, cfg, n, comp)[comp[t[:, 0]]]]])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def heights(tris, p, normal, reach=0.005):
    """How far each corner of a label, and then its middle, stands in front of the surfaces within reach of it
    (negative: buried), as a pair: the nearest surface, and the outermost that faces the way the label does and
    so can hide it. inf where there is none."""
    c, points = p.mean(0), len(p) + 1
    near = tris[np.linalg.norm(tris.mean(1) - c, axis=1) < np.ptp(p, axis=0).max() + 0.05]
    nearest, outer = np.full(points, np.inf), np.full(points, np.inf)
    e1, e2 = near[:, 1] - near[:, 0], near[:, 2] - near[:, 0]
    h = np.cross(-normal, e2)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-12
    f = np.where(ok, 1 / np.where(ok, a, 1), 0)
    facing = np.cross(e1, e2) @ normal > 0
    for i, o in enumerate(np.vstack([p, c])):
        s = o - near[:, 0]
        u = f * (s * h).sum(1)
        q = np.cross(s, e1)
        v, d = f * (q @ -normal), f * (e2 * q).sum(1)   # d: distance from the point back to the surface
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (np.abs(d) < reach)
        if hit.any():
            nearest[i] = d[hit][np.argmin(np.abs(d[hit]))]
        outer[i] = d[hit & facing].min(initial=np.inf)
    return nearest, outer


def standoff(tris, p, normal, reach=0.005):
    """How far a label stands in front of the surface behind it (negative: buried), at its worst point.
    None when nothing lies within reach of it."""
    low = heights(tris, p, normal, reach)[0].min()
    return float(low) if np.isfinite(low) else None


def lift(before, after):
    """How far to raise a label that was carried over a mirrored surface, from its heights before and after, to
    put it back at the height it had. None when it is not over the same surface any more.

    The surface is the nearest one. Where two shells overlap that may now be the inner one, with the label out
    of sight under the outer: one that had nothing over it and is now covered all over goes onto the outermost."""
    (near, outer), (near_now, outer_now) = before, after
    if not np.isfinite([near.min(), near_now.min()]).all() or abs(near.min() - near_now.min()) > SAME_SURFACE:
        return None
    by = near.min() - near_now.min()
    if outer.min() >= 0 and (outer_now + by < 0).all() and abs(outer.min() - outer_now.min()) <= SAME_SURFACE:
        by = outer.min() - outer_now.min()
    return float(by)


def face_normal(n, w, mask):
    v = (n.verts['nrm'][mask] @ w[:3, :3]).sum(0)
    return v / max(np.linalg.norm(v), 1e-12)


def mirror_glass(cfg):
    """Names of the meshes the game draws the view behind onto, from the car's data/mirrors.ini."""
    if 'source' not in cfg:
        return set()
    ini = acd.load_data(cfg['source']).get('mirrors.ini', b'').decode('latin-1')
    return set(re.findall(r'(?m)^NAME[ \t]*=[ \t]*([^\s;]+)', ini))


def swap_sides(kn5, pairs, log):
    """Exchange the meshes held by each pair of mirror-image nodes (door cards under their own hinge nodes),
    keeping every mesh where it is. After the mirroring that follows, each side's geometry then hangs from
    the node, and so the hinge and animation, of the side it ends up on.

    Only meshes change parent (re-expressed in the new parent's frame); transform nodes and their matrices
    are left alone because animations address them by name."""
    world = {id(n): w for n, w, _ in kn5.root.walk()}
    for a, b in pairs:
        ends = [next((n for n, _, _ in kn5.root.walk() if n.cls == 1 and n.name == x), None) for x in (a, b)]
        if None in ends:
            continue                                # lower-detail models rarely have them

        def holders(top):
            """Transform nodes under top (itself included) keyed by their child-index path."""
            out, todo = {}, [((), top)]
            while todo:
                key, n = todo.pop()
                out[key] = n
                todo += [(key + (i,), c) for i, c in enumerate(n.children) if c.cls == 1]
            return out
        ha, hb = holders(ends[0]), holders(ends[1])
        moves = []
        for src, dst in ((ha, hb), (hb, ha)):
            for key, n in src.items():
                to = dst.get(key, dst[()])
                moves.append((n, to, [c for c in n.children if c.cls == 2]))
        for n, to, meshes in moves:
            m = world[id(n)] @ np.linalg.inv(world[id(to)])
            assert np.linalg.det(m[:3, :3]) > 0, f'{a}/{b}: frames differ by a reflection'
            for c in meshes:
                n.children.remove(c)
                to.children.append(c)
                c.verts['pos'] = c.verts['pos'] @ m[:3, :3] + m[3, :3]
                c.verts['nrm'] = c.verts['nrm'] @ m[:3, :3]
                c.verts['tan'] = c.verts['tan'] @ m[:3, :3]
                set_sphere(c)
                log.append(dict(mesh=c.name, action='rehang', group=f'{n.name}->{to.name}', texture='', verts=len(c.verts)))


def reframe(kn5, names):
    """Reflect the frames of the named nodes, and of the nodes under them, moving nothing: each mesh is
    rewritten for its new frame and stays where it was. A part that an animation turns (a light switch, a
    gear lever off the car's middle) is mirrored piece by piece like the trim around it, which would leave
    its pivot behind on the old side; with its frame reflected first, the pivot is where the mirrored part
    will be, and the part's animation, reflected the same way, turns it there.
    Returns the names of the nodes reflected. A node whose parent is not square to the car is left alone."""
    done = set()
    for n, w, path in list(kn5.root.walk()):
        if n.cls != 1 or n.name not in names or not path or any(a.name in names for a in path):
            continue
        parent_w = np.linalg.inv(n.matrix.astype('f8')) @ w
        if not np.allclose(S4 @ parent_w @ S4, parent_w, atol=1e-5):
            continue
        for m, mw, _ in list(n.walk(parent_w)):
            if m.cls == 1:
                done.add(m.name)
                m.matrix = (S4 @ m.matrix.astype('f8') @ S4).astype('f4')
            elif len(m.verts):
                t = mw @ np.linalg.inv(S4 @ mw @ S4)        # from the old frame into the reflected one: a proper move
                m.verts['pos'] = m.verts['pos'].astype('f8') @ t[:3, :3] + t[3, :3]
                m.verts['nrm'] = m.verts['nrm'].astype('f8') @ t[:3, :3]
                m.verts['tan'] = m.verts['tan'].astype('f8') @ t[:3, :3]
                set_sphere(m)
    return done


def convert(kn5, cfg, log, moved=None, alone=None, reflected=None):
    """Edit kn5.root in place. log collects dicts, one per moved piece. moved collects, per slid transform
    node, the matrix its local matrix was right-multiplied by (animations of that node need the same).
    alone collects, for a node that is the whole of its unit, where it rested and what mirrors a step in its
    parent's frame: an animation may carry such a unit through the cabin (see driver.retarget_anim).
    reflected collects the names of the nodes whose frames were reflected (see reframe): their animations
    need reflecting too."""
    swap_sides(kn5, cfg.get('swap_nodes', ()), log)
    turned = reframe(kn5, cfg.get('mirror_nodes', ()))
    if reflected is not None:
        reflected |= turned
    inside, handled = cfg['interior_roots'], set()
    groups, glass = cfg['groups'], mirror_glass(cfg)
    tol = cfg.get('symmetry_tolerance', 0.001)

    def note(node, action, group, p, tex, center=None):
        log.append(dict(mesh=node.name, action=action, group=group, texture=tex, verts=len(p), center=center,
                        lo=p.min(0).round(3).tolist(), hi=p.max(0).round(3).tolist()))

    def is_interior(n, path):
        return n.name in inside or any(a.name in inside for a in path) or any(fnmatch(n.name, e) for e in cfg['interior_extra'])

    nodes = list(kn5.root.walk())
    backing, seated = surfaces(kn5, cfg), []
    # 1. whole transform nodes: only the matrix changes, so pivots, needles and digital displays follow
    for n, w, path in nodes:
        if n.cls != 1 or not path or any(id(a) in handled for a in path):
            continue
        for g in groups:
            if n.name in g.get('nodes', ()) and is_interior(n, path):
                parent_w = np.linalg.inv(n.matrix.astype('f8')) @ w
                if moved is not None:
                    moved[n.name] = parent_w @ group_move(g) @ np.linalg.inv(parent_w)
                if alone is not None and g.get('nodes') == [n.name] and not g.get('boxes') and not g.get('meshes'):
                    alone[n.name] = n.matrix[3, :3].astype('f8'), parent_w[:3, :3] @ S4[:3, :3] @ np.linalg.inv(parent_w[:3, :3])
                n.matrix = (w @ group_move(g) @ np.linalg.inv(parent_w)).astype('f4')
                handled.add(id(n))
                for m, mw, _ in n.walk(parent_w):
                    if m.cls == 2:
                        note(m, 'slide', g['name'], world_pos(m, mw), '', g['center'])
                break
    # 2. everything else, one connected component at a time
    for n, w, path in nodes:
        if n.cls != 2 or not len(n.idx) or any(id(a) in handled for a in path) or not is_interior(n, path):
            continue
        tex = kn5.materials[n.material][2].get('txDiffuse', '')
        world, comp = world_pos(n, w), components(n)
        text = lettered(kn5, cfg, n, comp)
        isl = islands(n) if tex in cfg.get('text_regions', {}) else None    # printed faces of solid pieces
        faces = lettered(kn5, cfg, n, isl, whole=False) if isl is not None else None
        gone, back = np.zeros(len(n.verts), bool), np.zeros(len(n.verts), bool)
        by_name = next((g for g in groups if any(fnmatch(n.name, x) for x in g.get('meshes', ()))), None)
        only = cfg.get('parts', {}).get(n.name)         # a mesh spanning the car: just the cabin pieces baked into it
        for c in range(comp.max() + 1):
            mask, readable = comp == c, bool(text[c])
            p = world[mask]
            if only and not any(in_box(p, b) for b in only):
                continue
            wide = np.ptp(p[:, 0])
            g = by_name or next((g for g in groups if wide >= g.get('min_width', 0) and (readable or not g.get('text_only'))
                                 and any(in_box(p, b) for b in g.get('boxes', ()))), None)
            if g and g.get('action') == 'remove':  # a part with no place in the mirrored car
                gone |= mask
                note(n, 'remove', g['name'], p, tex)
                continue
            if g and g.get('action') == 'mirror':  # config forces the default for this piece
                g = None
            own = own_slide(p, face_normal(n, w, mask), tol) if readable and not g else None
            if g or own is not None:                # carried over a face that is mirrored under it: see 3
                if readable and (not g or g.get('reseat')):
                    seated.append((n, w, mask, heights(backing, p, face_normal(n, w, mask)), len(log)))
            if g:
                transform(n, w, mask, group_move(g))
                note(n, 'slide', g['name'], p, tex, g['center'])
            elif own is not None:
                transform(n, w, mask, own)
                note(n, 'slide', 'auto', p, tex, float(p[:, 0].min() + p[:, 0].max()) / 2)
            else:
                transform(n, w, mask, S4, flip_uv=readable)
                turn = n.name in glass and not readable
                back |= mask & turn
                note(n, 'uvflip' if readable or turn else 'mirror', '', p, tex)
                if not (readable or turn) and faces is not None:    # a solid piece is mirrored whole, then each printed
                    for i in np.unique(isl[mask]):          # face has its picture turned back within its patch
                        if faces[i]:
                            u = n.verts['uv'][isl == i, 0]
                            n.verts['uv'][isl == i, 0] = u.min() + u.max() - u
                            log[-1]['faces'] = log[-1].get('faces', 0) + 1
        if back.any():                          # an inside mirror shows one picture over the whole glass, whatever
            u = n.verts['uv'][back, 0]          # its texture is called and however many pieces it is in
            n.verts['uv'][back, 0] = u.min() + u.max() - u
        if gone.any() and not gone.all():
            for i, (m, mw, mask, was, at) in enumerate(seated):
                if m is n:
                    seated[i] = (m, mw, mask[~gone], was, at)
            tri = n.idx.reshape(-1, 3)
            n.idx = (np.cumsum(~gone) - 1)[tri[~gone[tri[:, 0]]]].astype(n.idx.dtype).ravel()
            n.verts = n.verts[~gone]
        set_sphere(n)
    # 3. lettering carried across on its own, onto a face that was mirrored under it: the two rarely agree
    # to the fraction of a millimetre a label stands off, so put each back at the height it had
    if seated:
        backing = surfaces(kn5, cfg)
        for n, w, mask, was, at in seated:
            normal = face_normal(n, w, mask)
            by = lift(was, heights(backing, world_pos(n, w)[mask], normal))
            if by is None:
                continue
            up = np.eye(4)
            up[3, :3] = normal * by
            transform(n, w, mask, up)
            log[at]['reseated_mm'] = round(by * 1000, 3)
            set_sphere(n)


def mirror_wipers(kn5, cfg, log):
    """Reflect the front wiper nodes (frame and geometry), leaving proper rotations in the matrices.
    Returns the names of every transform node reflected, whose animation tracks need the same."""
    names, done, touched = cfg['wiper_nodes'], 0, set()
    for n, w, path in list(kn5.root.walk()):
        if n.cls == 1 and n.name in names and not any(a.name in names for a in path):
            for m, _, _ in n.walk():
                if m.cls == 1:
                    touched.add(m.name)
                    m.matrix = (S4 @ m.matrix @ S4).astype('f4')
                else:
                    transform(m, np.eye(4), np.ones(len(m.verts), bool), S4)
                    set_sphere(m)
                    log.append(dict(mesh=m.name, action='mirror', group='wipers', texture='', verts=len(m.verts)))
            done += 1
    if not done:  # LODs: wipers merged into plain meshes, possibly together with the rear one
        for n, w, path in kn5.root.walk():
            if n.cls == 2 and n.name in cfg['wiper_meshes']:
                comp, p = components(n), world_pos(n, w)
                for c in range(comp.max() + 1):
                    if p[comp == c][:, 2].min() > 0:
                        transform(n, w, comp == c, S4)
                set_sphere(n)
                log.append(dict(mesh=n.name, action='mirror', group='wipers', texture='', verts=len(n.verts)))
    return touched


def exterior_symmetry(kn5, cfg, tol=0.02):
    """Non-interior meshes that are not left-right symmetric, for manual review."""
    out = []
    for n, w, path in kn5.root.walk():
        if n.cls == 2 and not any(fnmatch(n.name, e) for e in cfg['interior_extra']) and not any(
                a.name in cfg['interior_roots'] or a.name.startswith(('WHEEL_', 'SUSP_')) for a in path):
            p = world_pos(n, w)
            d = cKDTree(p).query(p * [-1, 1, 1])[0]
            if np.percentile(d, 95) > tol:
                out.append((n.name, float(np.percentile(d, 95)), p.min(0).round(2).tolist(), p.max(0).round(2).tolist()))
    return out


def summary(log):
    out = dict(Counter((e['action'] + (':' + e['group'] if e['group'] else '')) for e in log))
    if faces := sum(e.get('faces', 0) for e in log):
        out['uvflip:faces'] = faces
    return out
