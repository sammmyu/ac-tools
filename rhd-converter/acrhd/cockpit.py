"""Move the interior of a KN5 from LHD to RHD.

Every connected piece of interior geometry gets one of these actions:
  slide    x -> x - 2c      piece keeps its handedness (groups, or text pieces that are symmetric)
  mirror   x -> -x          plain reflection, used for everything that carries no readable texture
  uvflip   mirror + reflect the piece's UVs about their own centre, so its text still reads correctly
Everything is computed in world space and written back through the node's (unchanged) world matrix.
"""
from collections import Counter
from fnmatch import fnmatch

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

S4 = np.diag([-1.0, 1, 1, 1])


def slide4(center):
    m = np.eye(4)
    m[3, 0] = -2 * center
    return m


def components(node):
    """Component id per vertex; vertices at the same position are welded."""
    _, inv = np.unique(np.round(node.verts['pos'], 4), axis=0, return_inverse=True)
    inv = inv.ravel()
    t = inv[node.idx.reshape(-1, 3).astype(int)]
    n = inv.max() + 1
    g = coo_matrix((np.ones(len(t) * 2), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n))
    return connected_components(g, directed=False)[1][inv]


def world_pos(node, w):
    return node.verts['pos'] @ w[:3, :3] + w[3, :3]


def symmetric(p, tol):
    c = (p[:, 0].min() + p[:, 0].max()) / 2
    q = p.copy()
    q[:, 0] = 2 * c - q[:, 0]
    return cKDTree(p).query(q)[0].max() < tol, c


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
    if np.linalg.det(m4) > 0:
        return
    r = w[:3, :3] @ m4[:3, :3] @ inv[:3, :3]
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


def convert(kn5, cfg, log):
    """Edit kn5.root in place. log collects dicts, one per moved piece."""
    inside, handled = cfg['interior_roots'], set()
    groups, text = cfg['groups'], cfg['text_textures']
    tol = cfg.get('symmetry_tolerance', 0.001)

    def note(node, action, group, p, tex, center=None):
        log.append(dict(mesh=node.name, action=action, group=group, texture=tex, verts=len(p), center=center,
                        lo=p.min(0).round(3).tolist(), hi=p.max(0).round(3).tolist()))

    def is_interior(n, path):
        return any(a.name in inside for a in path) or any(fnmatch(n.name, e) for e in cfg['interior_extra'])

    nodes = list(kn5.root.walk())
    # 1. whole transform nodes: only the matrix changes, so pivots, needles and digital displays follow
    for n, w, path in nodes:
        if n.cls != 1 or not path or any(id(a) in handled for a in path):
            continue
        for g in groups:
            if n.name in g.get('nodes', ()) and is_interior(n, path):
                parent_w = np.linalg.inv(n.matrix.astype('f8')) @ w
                n.matrix = (w @ slide4(g['center']) @ np.linalg.inv(parent_w)).astype('f4')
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
        readable = any(fnmatch(tex, t) for t in text)
        world, comp = world_pos(n, w), components(n)
        by_name = next((g for g in groups if any(fnmatch(n.name, x) for x in g.get('meshes', ()))), None)
        for c in range(comp.max() + 1):
            mask = comp == c
            p = world[mask]
            wide = np.ptp(p[:, 0])
            g = by_name or next((g for g in groups if wide >= g.get('min_width', 0)
                                 and any(in_box(p, b) for b in g.get('boxes', ()))), None)
            if g and g.get('action') == 'mirror':  # config forces the default for this piece
                g = None
            sym, center = symmetric(p, tol) if readable else (False, None)
            if g:
                transform(n, w, mask, slide4(g['center']))
                note(n, 'slide', g['name'], p, tex, g['center'])
            elif readable and sym:
                transform(n, w, mask, slide4(center))
                note(n, 'slide', 'auto', p, tex, float(center))
            else:
                transform(n, w, mask, S4, flip_uv=readable)
                note(n, 'uvflip' if readable else 'mirror', '', p, tex)
        set_sphere(n)


def mirror_wipers(kn5, cfg, log):
    """Reflect the front wiper nodes (frame and geometry), leaving proper rotations in the matrices."""
    names, done = cfg['wiper_nodes'], 0
    for n, w, path in list(kn5.root.walk()):
        if n.cls == 1 and n.name in names:
            for m, _, _ in n.walk():
                if m.cls == 1:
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


def exterior_symmetry(kn5, cfg, tol=0.02):
    """Non-interior meshes that are not left-right symmetric, for manual review."""
    out = []
    for n, w, path in kn5.root.walk():
        if n.cls == 2 and not any(a.name in cfg['interior_roots'] or a.name.startswith(('WHEEL_', 'SUSP_')) for a in path):
            p = world_pos(n, w)
            d = cKDTree(p).query(p * [-1, 1, 1])[0]
            if np.percentile(d, 95) > tol:
                out.append((n.name, float(np.percentile(d, 95)), p.min(0).round(2).tolist(), p.max(0).round(2).tolist()))
    return out


def summary(log):
    return dict(Counter((e['action'] + (':' + e['group'] if e['group'] else '')) for e in log))
