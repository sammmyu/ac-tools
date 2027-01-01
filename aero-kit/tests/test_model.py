import copy

import numpy as np
import pytest
from acrhd import formats as F

from acaero import model as M
from acaero.kit import PartMesh


def box(name='AERO_test', kind='wing', centre=(0.0, 1.6, 0.0), half=(0.3, 0.02, 0.15)):
    """A closed box with a vertex set per face, outward normals."""
    c, h = np.array(centre), np.array(half)
    pos, nrm, uv, idx = [], [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3)
            n[axis] = sign
            u, w = np.roll(n, 1), np.roll(n, 2)
            if np.cross(u, w) @ n < 0:
                u, w = w, u
            k = len(pos)
            for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                pos.append(c + (n + su * u + sw * w) * h)
                nrm.append(n)
                uv.append((su, sw))
            idx += [k, k + 1, k + 2, k, k + 2, k + 3]
    return PartMesh(name, kind, np.array(pos, 'f4'), np.array(nrm, 'f4'), np.array(uv, 'f4'), np.array(idx, np.uint32))


def mesh_materials(m):
    return [(n.name, n.material) for n, _, _ in m.root.walk() if n.cls in (2, 3)]


def material_key(mat):
    return mat.name, mat.shader, mat.blend, mat.alpha_tested, mat.depth, [(p.name, p.value, p.rest) for p in mat.props], mat.slots


@pytest.fixture(scope='module')
def paths(car_dir):
    return M.car_models(car_dir)


@pytest.fixture(scope='module')
def main(paths):
    return M.read_model(paths[0])


def test_every_kn5_round_trips(car_dir):
    files = sorted(car_dir.glob('*.kn5'))
    assert files
    for p in files:
        assert M.model_bytes(M.read_model(p)) == p.read_bytes(), p.name


def test_unreadable_file_says_so(tmp_path, paths):
    bad = tmp_path / 'protected.kn5'
    bad.write_bytes(paths[0].read_bytes()[:5000])
    with pytest.raises(AssertionError, match='protected.kn5 cannot be read'):
        M.read_model(bad)


def test_car_models_order(car_dir, paths):
    assert paths[0].stat().st_size == max(p.stat().st_size for p in car_dir.glob('*.kn5'))
    assert all(p.name.lower() != 'collider.kn5' for p in paths)
    ini = '[COCKPIT_HR]\r\nDISTANCE_SWITCH=7\r\n\r\n' + ''.join(
        f'[LOD_{i}]\r\nFILE={p.name} ; comment\r\nIN=0\r\n\r\n' for i, p in reversed(list(enumerate(reversed(paths)))))
    assert M.car_models(car_dir, {'lods.ini': ini.encode()}) == paths[::-1], 'by LOD number, whatever the order in the file'


@pytest.mark.parametrize('kind', ['carbon', 'black'])
def test_append_to_main(main, tmp_path, kind):
    m = copy.deepcopy(main)
    before = mesh_materials(m)
    i = M.ensure_material(m, kind)
    assert i == len(main.materials) and M.ensure_material(m, kind) == i, 'appended once, found again'
    group = M.add_parts(m, [box()], i)
    assert M.add_parts(m, [box()], i).name == group.name and sum(c.name == M.GROUP for c in m.root.children) == 1
    out = tmp_path / 'main.kn5'
    out.write_bytes(M.model_bytes(m))

    m2 = M.read_model(out)
    assert mesh_materials(m2) == before + [('AERO_test', i)]
    assert [(t.name, t.data) for t in m2.textures[:-1]] == [(t.name, t.data) for t in main.textures]
    assert [material_key(x) for x in m2.materials[:-1]] == [material_key(x) for x in main.materials]
    new = m2.materials[i]
    assert new.name == f'AERO_{kind}' and new.shader in M.SHADERS and (new.blend, new.alpha_tested) == (0, 0)
    assert dict((s[0], s[2]) for s in new.slots)['txDiffuse'] == m2.textures[-1].name == f'aero_{kind}.dds'
    template = next(x for x in main.materials if x.shader == new.shader)
    assert [p.name for p in new.props] == [p.name for p in template.props], 'property set is the shader\'s'
    assert M.model_bytes(m2) == out.read_bytes()
    assert F.kn5_bytes(F.read_kn5(out)) == out.read_bytes(), 'the plain acrhd reader takes it too'

    from PIL import Image
    import io
    im = Image.open(io.BytesIO(m2.textures[-1].data))
    assert im.size == ((64, 64) if kind == 'carbon' else (4, 4))


def test_append_to_lod(main, paths, tmp_path):
    if len(paths) < 2:
        pytest.skip('car has no lower LOD')
    m_main = copy.deepcopy(main)
    M.ensure_material(m_main, 'carbon')
    for p in paths[1:]:
        raw = M.read_model(p)
        lod = copy.deepcopy(raw)
        before = mesh_materials(lod)
        i = M.ensure_material(lod, 'carbon', main=m_main)
        M.add_parts(lod, [box()], i)
        out = tmp_path / p.name
        out.write_bytes(M.model_bytes(lod))
        back = M.read_model(out)
        assert mesh_materials(back) == before + [('AERO_test', i)]
        assert [t.name for t in back.textures] == [t.name for t in raw.textures], 'LODs get no texture of their own'
        got, want = back.materials[i], m_main.materials[-1]
        assert (got.shader, [(q.name, q.value) for q in got.props], got.slots) == \
               (want.shader, [(q.name, q.value) for q in want.props], want.slots), 'same definition as in the main model'


def test_mesh_node_contents(main):
    m = copy.deepcopy(main)
    part = box()
    node = M.add_parts(m, [part], M.ensure_material(m, 'black')).children[0]
    v = node.verts
    assert np.array_equal(v['pos'], part.pos) and np.array_equal(v['nrm'], part.normal) and len(node.idx) == 36
    assert np.allclose(np.linalg.norm(v['tan'], axis=1), 1, atol=1e-5)
    assert np.allclose((v['tan'] * v['nrm']).sum(1), 0, atol=1e-5)
    assert (np.linalg.norm(v['pos'] - node.center, axis=1) <= node.radius + 1e-6).all()
    assert (node.flags, node.tail, node.renderable) == (b'\x01\x01\x00', bytes(12), 1)


def test_split_past_index_limit(main):
    m = copy.deepcopy(main)
    part = box()
    group = M.add_parts(m, [part], 0, limit=9)
    assert len(group.children) == 4 and all(len(c.verts) <= 9 for c in group.children)
    tris = np.concatenate([c.verts['pos'][c.idx.reshape(-1, 3).astype(int)] for c in group.children])
    assert np.array_equal(tris, part.pos[part.idx.reshape(-1, 3)])


def test_no_template_is_reported(main):
    m = copy.deepcopy(main)
    m.materials = [x for x in m.materials if x.shader not in M.SHADERS]
    with pytest.raises(AssertionError, match='no opaque material'):
        M.ensure_material(m, 'carbon')
    with pytest.raises(AssertionError, match='material must be'):
        M.ensure_material(m, 'paint')


def test_keeps_a_tag_left_after_the_model(car_dir, tmp_path):
    """Some tools stamp a short text onto the end of a model: it is read all the same and written back. Megabytes there are
    locked meshes, which stay refused."""
    small = min((p for p in car_dir.glob('*.kn5') if p.name != 'collider.kn5'), key=lambda p: p.stat().st_size).read_bytes()
    p = tmp_path / 'tagged.kn5'
    p.write_bytes(small + b'SOME_TOOLS_TAG')
    m = M.read_model(p)
    assert m.trailer == b'SOME_TOOLS_TAG' and M.model_bytes(m) == p.read_bytes()
    p.write_bytes(small + bytes(4096))
    with pytest.raises(AssertionError, match='locked'):
        M.read_model(p)
