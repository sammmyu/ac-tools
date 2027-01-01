"""The editor: a live 3D view of the car with the kit on it, sliders for every part and the aero balance.

    python -m acaero <car folder>
    python -m acaero.gui --selftest <out dir> [car folder]     drives itself and saves screenshots

Mouse: left-drag orbit, right- or middle-drag pan, wheel zoom.
ACAERO_GL=software|hardware overrides the choice of OpenGL (software is picked by itself over Remote Desktop).
"""
import argparse
import ctypes
import io
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import moderngl
import numpy as np
import PySide6
from acrhd.render import FS, VS, look_at, perspective
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import model, physics
from acrhd import layers, pictures
from acrhd.paths import ac_root

from . import build as B
from .fit import analyse, visible_meshes
from .kit import ENDPLATES, FLOOR_REARS, SPLITTER_UNDERSIDES, WING_MOUNTS, Kit
from .parts import Parts, generate_part

TEST_CAR = ac_root() / 'content' / 'cars' / 'bmw_m3_e92_s1'
SW_DLL = Path(PySide6.__file__).parent / 'opengl32sw.dll'       # the Mesa software renderer Qt ships
KINDS = ('wing', 'splitter', 'canards', 'floor')
LOAD, SAVE = 'Load settings…', 'Save settings…'
BUILD, INSTALL = 'Preview build', 'Install as new car'
APPLY, REMOVE = 'Modify this car', 'Undo modification'
REDRAW = 'Update preview pictures'
# heading, then (button, what it does) pairs: the three things that can be done with a kit
ACTIONS = (
    ('Kit settings file', ((LOAD, 'Set the sliders from a settings file saved earlier'),
                           (SAVE, 'Save the slider settings to a file, to use again or on another car'))),
    ('New car — the original is left alone',
     ((BUILD, 'Make the new car in this tool\'s build folder only, to look at before it goes in the game'),
      (INSTALL, 'Make the new car and put it in the game, nested under this one with an AERO badge'))),
    ('This car — its own files are changed',
     ((APPLY, 'Fit the kit to the car that is open; its original files are kept so it can be undone'),
      (REMOVE, 'Put this car back to how it was before it was modified here'))),
)
PART_RGB = {'carbon': (58, 60, 66), 'black': (24, 24, 26)}
SPEEDS = (100, 150, 200, 250)

# unit: (display scale, slider step in metres/degrees, decimals, suffix)
UNITS = {'m': (1, 0.01, 2, ' m'), 'cm': (100, 0.005, 1, ' cm'), 'mm': (1000, 0.001, 0, ' mm'),
         'deg': (1, 0.5, 1, '°'), 'pct': (100, 0.01, 0, ' %'), '': (1, 0.01, 2, ''), 'n': (1, 1, 0, '')}
# what a drop-down calls each value; a value with no entry here is shown as kit.py spells it
# what each drop-down shows for each value, by setting: two settings may use the same word for different things
NAMES = {'replace_stock': {False: 'Keep it', True: 'Take it off'},
         'mount': {'standard': 'Standard', 'swan': 'Swan neck'},
         'elements': {1: 'Single', 2: 'Dual element'},
         'endplate': {'rect': 'Rectangular', 'cut': 'Cut corner', 'swept': 'Swept', 'none': 'None'},
         'rear': {'diffuser': 'Diffuser', 'flat': 'Flat, no diffuser'},
         'underside': {'plain': 'Plain plate', 'tunnels': 'Tunnels under the bumper',
                       'cut': 'Tunnels up inside the bumper'}}
# part: (title, rows); a row is (setting, label, low, high, unit) for a slider or (setting, label, values) for a drop-down
SPEC = {
    'wing': ('Rear wing', [
        ('replace_stock', 'Car\'s own wing', (False, True)),
        ('stock_share', 'Its share of the rear downforce', 0.0, 1.0, 'pct'),
        ('span', 'Span', 0.8, 2.0, 'm'), ('chord', 'Chord', 0.15, 0.50, 'cm'), ('angle', 'Angle', 0, 20, 'deg'),
        ('height', 'Height above boot', 0.05, 0.60, 'cm'), ('fore_aft', 'Forward / back', -0.30, 0.30, 'cm'),
        ('mount', 'Mount style', WING_MOUNTS), ('mount_offset', 'Mount position', -0.15, 0.25, 'cm'),
        ('upright_spacing', 'Upright spacing', 0.3, 1.4, 'cm'),
        ('elements', 'Elements', (1, 2)), ('flap_chord', 'Flap size', 0.25, 0.60, 'pct'),
        ('flap_angle', 'Flap angle', 10, 40, 'deg'),
        ('endplate', 'Endplates', ENDPLATES), ('endplate_h', 'Endplate height', 0.08, 0.40, 'cm'),
        ('endplate_len', 'Endplate length', 0.15, 0.60, 'cm')]),
    'splitter': ('Front splitter', [
        ('protrusion', 'Sticks out', 0.0, 0.20, 'cm'), ('depth', 'Reach under car', 0.15, 0.80, 'cm'),
        ('drop', 'Lowered by', -0.03, 0.08, 'cm'), ('thickness', 'Thickness', 0.005, 0.03, 'mm'),
        ('underside', 'Underside', SPLITTER_UNDERSIDES), ('tunnel_rise', 'Tunnel height', 0.02, 0.10, 'cm'),
        ('trim', 'Pit setting (0 least, 4 most)', 0, 4, 'n')]),
    'canards': ('Canards', [
        ('count', 'Per side', 1, 3, 'n'), ('length', 'Length', 0.15, 0.45, 'cm'), ('width', 'Width', 0.05, 0.18, 'cm'),
        ('rise', 'Rise', 0, 30, 'deg'), ('curl', 'Curl', 0, 0.8, '')]),
    'floor': ('Floor and diffuser', [
        ('rear', 'Rear of the floor', FLOOR_REARS),
        ('diffuser_len', 'Diffuser length', 0.30, 1.20, 'cm'), ('diffuser_angle', 'Diffuser angle', 0, 18, 'deg'),
        ('width', 'Diffuser width', 0.40, 1.00, 'pct'), ('strakes', 'Fences', 0, 7, 'n'),
        ('overhang', 'Past the tail', 0.0, 0.15, 'cm'), ('drop', 'Lowered by', -0.02, 0.06, 'cm')]),
}
# settings that only mean something while another one has a certain value
NEEDS = {('wing', 'stock_share'): lambda w: w.replace_stock,
         ('wing', 'flap_chord'): lambda w: w.elements == 2, ('wing', 'flap_angle'): lambda w: w.elements == 2,
         ('wing', 'endplate_h'): lambda w: w.endplate != 'none', ('wing', 'endplate_len'): lambda w: w.endplate != 'none',
         ('splitter', 'tunnel_rise'): lambda s: s.underside != 'plain',
         **{('floor', n): lambda f: f.rear == 'diffuser'
            for n in ('diffuser_len', 'diffuser_angle', 'width', 'strakes', 'overhang')}}


# ---------------------------------------------------------------- OpenGL choice

def gl_mode():
    """'software' or 'hardware'. A Remote Desktop session has no hardware OpenGL, so it gets Qt's bundled Mesa."""
    want = os.environ.get('ACAERO_GL', '').lower()
    if want in ('software', 'hardware'):
        return want
    try:
        remote = bool(ctypes.windll.user32.GetSystemMetrics(0x1000))     # SM_REMOTESESSION
    except AttributeError:
        remote = False
    return 'software' if remote and SW_DLL.is_file() else 'hardware'


def setup_gl(mode):
    """Must run before the QApplication exists."""
    fmt = QtGui.QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QtGui.QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    if mode == 'software':
        os.environ.setdefault('MESA_GL_VERSION_OVERRIDE', '3.3')         # the bundled Mesa offers only 3.0 unless asked
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseSoftwareOpenGL)
    else:
        fmt.setSamples(4)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)


# ---------------------------------------------------------------- work done off the GUI thread

def make_part(fit, kit, kind):
    """generate_part, with anything unexpected turned into a note instead of a crash."""
    try:
        return generate_part(fit, kit, kind)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        p = Parts(problems=[f'{kind}: cannot be made with these settings ({type(e).__name__}: {e})'])
        p.crashed = True                                         # not a fit that failed: the generator itself fell over
        return p


def load_car(car_dir, kit):
    """Everything slow about opening a car: data, model, body analysis, first fit and the meshes to draw."""
    car_dir = Path(car_dir)
    files, paths = B.load_source(car_dir)
    aero = physics.CarAero.from_data(files)
    m = model.read_model(paths[0])
    found, stock_notes = B.strip_stock(m, kit)                  # the car's own wing comes off before anything is measured
    fit = analyse(m, kit.exclude_nodes)
    parts = {k: make_part(fit, kit, k) for k in KINDS}
    draws = []
    for n, w, path in visible_meshes(m):
        if any(a.name == 'COCKPIT_LR' for a in path) or not len(n.idx):
            continue
        mat = m.materials[n.material]
        v = np.empty((len(n.verts), 8), 'f4')
        v[:, :3] = n.verts['pos'] @ w[:3, :3] + w[3, :3]
        v[:, 3:6] = n.verts['nrm'] @ w[:3, :3]
        v[:, 6:] = n.verts['uv']
        tex = next((t for s, _, t in mat.slots if s == 'txDiffuse'), '')
        draws.append((v, n.idx.astype('u4'), tex, bool(mat.blend) or bool(n.flags[2]), mat.shader.startswith('ksPerPixelAT')))
    draws.sort(key=lambda d: d[3])                               # opaque first, see-through last (no depth sort)
    used = {d[2] for d in draws}
    return SimpleNamespace(dir=car_dir, aero=aero, fit=fit, parts=parts, draws=draws, swap=B.swaps(kit),
                           stock=found, stock_notes=stock_notes,
                           textures={t.name: t.data for t in m.textures if t.name in used})


def decode_textures(textures, q, gen, max_side):
    """DDS/PNG -> RGBA bytes; the upload has to happen on the GUI thread."""
    for name, data in textures.items():
        try:
            im = Image.open(io.BytesIO(data)).convert('RGBA')
            if max_side and max(im.size) > max_side:
                # colour and alpha shrink separately: paint often has zero alpha, which a joint resize turns black
                bands = [b.copy() for b in im.split()]
                for b in bands:
                    b.thumbnail((max_side, max_side))
                im = Image.merge('RGBA', bands)
            q.put((gen, name, im.size, im.tobytes()))
        except Exception:  # noqa: BLE001  an unreadable texture just stays grey
            pass
    q.put((gen, None, None, None))


# ---------------------------------------------------------------- viewport

class Viewport(QOpenGLWidget):
    failed = QtCore.Signal(str)

    def __init__(self, software):
        super().__init__()
        self.software, self.ctx, self.error, self.info = software, None, None, ''
        self.draws, self.tex, self.parts, self.todo = [], {}, {}, []
        self.rgb = PART_RGB['carbon']
        self.yaw, self.pitch, self.dist, self.target = np.radians(215), np.radians(18), 6.0, np.array([0, 0.65, 0.0])
        self.frames, self.paint_ms, self.measure, self._last = 0, [], False, None
        self.setMinimumSize(480, 360)

    def gl(self, fn):
        """Run fn with the GL context current: now if there is one, else as soon as it exists."""
        if self.error:
            return
        self.todo.append(fn)
        if self.ctx is not None:
            self.makeCurrent()
            self._flush()
            self.doneCurrent()
            self.update()

    def _flush(self):
        todo, self.todo = self.todo, []
        for fn in todo:
            fn()

    def initializeGL(self):
        try:
            # moderngl must load GL from the same library Qt made the context with
            self.ctx = ctx = moderngl.create_context(libgl=str(SW_DLL)) if self.software else moderngl.create_context()
            self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        except Exception as e:  # noqa: BLE001
            self.ctx, self.error = None, str(e)
            return self.failed.emit(self.error)
        self.info = f"{ctx.info['GL_RENDERER']} / GL {ctx.info['GL_VERSION']}"
        self.grey = ctx.texture((1, 1), 4, bytes((150, 150, 155, 255)))
        self.part_tex = ctx.texture((1, 1), 4, bytes((*self.rgb, 255)))
        self._flush()

    def _mesh(self, v, idx):
        vbo, ibo = self.ctx.buffer(v.tobytes()), self.ctx.buffer(idx.tobytes())
        return self.ctx.vertex_array(self.prog, [(vbo, '3f 3f 2f', 'p', 'n', 'uv')], ibo), vbo, ibo

    def set_scene(self, draws, keep_textures=False):
        def go():
            for o in [o for d in self.draws for o in d[:3]] + ([] if keep_textures else list(self.tex.values())):
                o.release()
            if not keep_textures:
                self.tex = {}
            self.draws = [(*self._mesh(v, idx), tex, blend, atest) for v, idx, tex, blend, atest in draws]
        self.gl(go)

    def set_part(self, kind, mesh):
        def go():
            for o in self.parts.pop(kind, ()):
                o.release()
            if mesh is not None:
                self.parts[kind] = self._mesh(np.hstack([mesh.pos, mesh.normal, mesh.uv]).astype('f4'), mesh.idx.astype('u4'))
        self.gl(go)

    def set_colour(self, rgb):
        self.rgb = rgb
        self.gl(lambda: self.part_tex.write(bytes((*rgb, 255))))

    def add_texture(self, name, size, data):
        def go():
            t = self.ctx.texture(size, 4, data)
            t.build_mipmaps()
            if not self.software:
                t.anisotropy = 8.0
            self.tex[name] = t
        self.gl(go)

    def frame(self, bbox, front_sign):
        lo, hi = (np.asarray(b, 'f8') for b in bbox)
        self.target = np.array([0.0, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])
        self.dist = float(1.3 * np.linalg.norm(hi - lo))
        self.yaw, self.pitch = np.radians(215 if front_sign > 0 else 35), np.radians(18)    # behind and to one side
        self.update()

    def eye(self):
        cp = np.cos(self.pitch)
        return self.target + self.dist * np.array([cp * np.sin(self.yaw), np.sin(self.pitch), cp * np.cos(self.yaw)])

    def paintGL(self):
        if self.ctx is None:
            return
        t = time.perf_counter()
        ctx = self.ctx
        fbo = ctx.detect_framebuffer(self.defaultFramebufferObject())    # Qt's own, not 0, and it changes on resize
        fbo.use()
        dpr = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        fbo.viewport = (0, 0, w, h)
        fbo.depth_mask = True
        fbo.clear(0.45, 0.55, 0.65, 1.0, depth=1.0)
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)   # Qt leaves its own state behind
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        eye = self.eye()
        mvp = perspective(45, w / h, near=0.05, far=80) @ look_at(eye, self.target)
        self.prog['mvp'].write(mvp.T.astype('f4').tobytes())
        self.prog['eye'].value = tuple(map(float, eye))
        self.prog['blend'].value = self.prog['atest'].value = False
        ctx.disable(moderngl.CULL_FACE)
        self.part_tex.use()
        for vao, *_ in self.parts.values():
            vao.render()
        ctx.enable(moderngl.CULL_FACE)
        for vao, _, _, tex, blend, atest in self.draws:
            self.tex.get(tex, self.grey).use()
            self.prog['blend'].value = blend
            self.prog['atest'].value = atest
            fbo.depth_mask = not blend
            vao.render()
        fbo.depth_mask = True
        if self.measure:
            ctx.finish()
            self.paint_ms.append((time.perf_counter() - t) * 1000)
        self.frames += 1

    def mousePressEvent(self, e):
        self._last = e.position()

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        d = e.position() - self._last
        self._last = e.position()
        if e.buttons() & QtCore.Qt.LeftButton:
            self.yaw -= d.x() * 0.008
            self.pitch = float(np.clip(self.pitch + d.y() * 0.008, -1.5, 1.5))
        elif e.buttons() & (QtCore.Qt.RightButton | QtCore.Qt.MiddleButton):
            f = self.target - self.eye()
            f /= np.linalg.norm(f)
            r = np.cross(f, (0, 1, 0))
            r /= np.linalg.norm(r)
            k = self.dist * 0.0015
            self.target = self.target - r * d.x() * k + np.cross(r, f) * d.y() * k
        self.update()

    def mouseReleaseEvent(self, e):
        self._last = None

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * 0.9 ** (e.angleDelta().y() / 120), 0.4, 40))
        self.update()


# ---------------------------------------------------------------- panel pieces

class Field:
    """A slider with a number box beside it, shown in display units, for one setting of a part."""

    def __init__(self, form, label, lo, hi, unit, on_change):
        self.scale, self.step, dec, suffix = UNITS[unit]
        self.whole, self.on_change, self.quiet = unit == 'n', on_change, False
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(round(lo / self.step), round(hi / self.step))
        self.box = QtWidgets.QDoubleSpinBox(decimals=dec, suffix=suffix, keyboardTracking=False)
        self.box.setRange(lo * self.scale, hi * self.scale)
        self.box.setSingleStep(self.step * self.scale)
        self.box.setFixedWidth(100)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.slider, 1)
        row.addWidget(self.box)
        form.addRow(label, row)
        self.widgets = (form.labelForField(row), self.slider, self.box)
        self.slider.valueChanged.connect(self._moved)
        self.box.valueChanged.connect(lambda v: self.slider.setValue(round(v / self.scale / self.step)))

    def _moved(self, i):
        v = i * self.step
        self.box.blockSignals(True)
        self.box.setValue(v * self.scale)
        self.box.blockSignals(False)
        if not self.quiet:
            self.on_change(int(i) if self.whole else v)

    def show(self, v):
        """Display a value without reporting it as a change."""
        self.quiet = True
        self.slider.setValue(round(v / self.step))
        self._moved(self.slider.value())
        self.quiet = False

    def enable(self, on):
        for w in self.widgets:
            w.setEnabled(on)


class Choice:
    """A drop-down for a setting that takes one of a few values."""

    def __init__(self, form, label, values, on_change, names=None):
        self.values, self.box = list(values), QtWidgets.QComboBox()
        self.box.addItems([(names or {}).get(v, str(v)) for v in self.values])
        form.addRow(label, self.box)
        self.widgets = (form.labelForField(self.box), self.box)
        self.box.currentIndexChanged.connect(lambda i: on_change(self.values[i]))

    def show(self, v):
        """Display a value without reporting it as a change."""
        self.box.blockSignals(True)
        if v not in self.values:                                 # a kit from a newer version: keep what it says
            self.values.append(v)
            self.box.addItem(str(v))
        self.box.setCurrentIndex(self.values.index(v))
        self.box.blockSignals(False)

    enable = Field.enable


def pct_text(front_pct):
    """The front share as shown. Outside 0-100 one axle still has lift and the figure itself means little."""
    return '–' if front_pct is None else '>100' if front_pct > 100 else '<0' if front_pct < 0 else f'{front_pct:.0f}'


def verdict(front_pct, front_weight):
    """One sentence on where the downforce sits compared with the car's weight."""
    if front_pct is None:
        return 'No net downforce with these settings.'
    if front_pct > 100:
        return 'All the downforce is on the front axle and the rear still lifts: expect oversteer in fast corners.'
    if front_pct < 0:
        return 'All the downforce is on the rear axle and the front still lifts: expect understeer in fast corners.'
    w = 100 * front_weight
    split = f'{front_pct:.0f}% of the downforce is on the front axle, against {w:.0f}% of the weight'
    if front_pct - w > 3:
        return f'Front-heavy aero: expect oversteer in fast corners ({split}).'
    if front_pct - w < -12:
        return f'Rear-heavy aero: expect understeer in fast corners ({split}).'
    return f'Balanced ({split}).'


def balance_html(rows, stock, front_weight):
    def tr(tag, r, attr=''):
        cells = ''.join(f'<td align="right">{c}</td>' for c in
                        (f'{r["drag_n"]:.0f}', f'{r["down_kg"]:.0f}', f'{r["front_kg"]:.0f}', f'{r["rear_kg"]:.0f}',
                         pct_text(r['front_pct']).replace('<', '&lt;').replace('>', '&gt;')))
        return f'<tr{attr}><td>{tag}</td>{cells}</tr>'
    head = ''.join(f'<th align="right">{h}</th>' for h in ('drag N', 'downforce kg', 'front kg', 'rear kg', 'front %'))
    at200 = next(r for r in rows if r['kmh'] == 200)
    return (f'<table cellspacing="0" cellpadding="3"><tr><th align="left">km/h</th>{head}</tr>'
            + ''.join(tr(f'{r["kmh"]:.0f}', r) for r in rows) + tr('stock, 200', stock, ' style="color:gray"')
            + f'</table><p><b>{verdict(at200["front_pct"], front_weight)}</b></p>'
            '<p style="color:gray"><small>Estimates from textbook coefficients, not measured values; '
            'use them to compare settings, not as lap-time truth.</small></p>')


# ---------------------------------------------------------------- window

class Window(QtWidgets.QMainWindow):
    said = QtCore.Signal(str)
    finished = QtCore.Signal(object, object)

    def __init__(self, kit, build_dir, software):
        super().__init__()
        self.setWindowTitle('Aero kit')
        self.kit, self.build_dir, self.car, self.gen = kit, Path(build_dir), None, 0
        self.rebuild_ms, self.tex_left, self.buttons, self.rows = {}, 0, {}, []
        self.crashes, self.crash_shown = [], False               # generator or physics failures, as opposed to bad fits
        self.said.connect(self.say)
        self.finished.connect(self._finished)

        self.view = Viewport(software)
        self.no_view = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter, wordWrap=True, margin=40)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.no_view)
        self.view.failed.connect(self.view_failed, QtCore.Qt.QueuedConnection)
        QtCore.QTimer.singleShot(5000, lambda: self.view.ctx is None and self.view_failed('no OpenGL 3.3 context could be created'))

        body = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(body)
        box, lay = self.group('Car', col)
        self.car_label = QtWidgets.QLineEdit('no car open', readOnly=True, frame=False)   # a path has nowhere to wrap
        lay.addWidget(self.car_label)
        lay.addWidget(self.button('Open car…', self.pick_car))

        self.controls = QtWidgets.QWidget(enabled=False)          # everything that needs a car
        col.addWidget(self.controls)
        cc = QtWidgets.QVBoxLayout(self.controls)
        cc.setContentsMargins(0, 0, 0, 0)
        self.groups, self.fields, self.warns = {}, {}, {}
        for kind, (title, rows) in SPEC.items():
            g = QtWidgets.QGroupBox(title, checkable=True)
            form = QtWidgets.QFormLayout(g)
            for name, label, *rest in rows:
                report = lambda v, k=kind, n=name: self.changed(k, n, v)
                self.fields[kind, name] = (Choice(form, label, *rest, report, NAMES.get(name)) if len(rest) == 1
                                           else Field(form, label, *rest, report))
            self.warns[kind] = QtWidgets.QLabel(wordWrap=True, visible=False, styleSheet='color: #b25a00')
            form.addRow(self.warns[kind])                        # why this part, or a piece of it, is missing
            g.toggled.connect(lambda on, k=kind: self.changed(k, 'enabled', on))
            self.groups[kind] = g
            cc.addWidget(g)
        box, lay = self.group('Material', cc)
        self.material = QtWidgets.QComboBox()
        self.material.addItems(list(PART_RGB))
        self.material.currentTextChanged.connect(self.set_material)
        lay.addWidget(self.material)
        box, lay = self.group('Notes', cc)
        self.notes = QtWidgets.QLabel(wordWrap=True)
        lay.addWidget(self.notes)
        col.addStretch(1)
        col.addWidget(QtWidgets.QLabel('left-drag orbit · right-drag pan · wheel zoom'))
        self.scroll = QtWidgets.QScrollArea(widgetResizable=True, frameShape=QtWidgets.QFrame.NoFrame)
        self.scroll.setWidget(body)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        # the balance and the build buttons stay in sight below the scrolling settings
        self.panel = QtWidgets.QWidget()
        self.panel.setFixedWidth(430)
        side = QtWidgets.QVBoxLayout(self.panel)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self.scroll, 1)
        self.foot = QtWidgets.QWidget(enabled=False)
        side.addWidget(self.foot)
        fl = QtWidgets.QVBoxLayout(self.foot)
        box, lay = self.group('Aero balance', fl)
        self.balance = QtWidgets.QLabel(wordWrap=True, textFormat=QtCore.Qt.RichText)
        lay.addWidget(self.balance)
        does = {LOAD: self.load_kit, SAVE: self.save_kit, BUILD: lambda: self.start_build(False),
                INSTALL: lambda: self.start_build(True), APPLY: self.start_apply, REMOVE: self.start_revert}
        grid = QtWidgets.QGridLayout()
        grid.setVerticalSpacing(4)
        for row, (heading, pair) in enumerate(ACTIONS):
            head = QtWidgets.QLabel(heading)
            head.setStyleSheet('font-weight: 600; margin-top: 6px')
            grid.addWidget(head, row * 2, 0, 1, 2)
            for col, (text, tip) in enumerate(pair):
                b = self.button(text, does[text])
                b.setToolTip(tip)
                grid.addWidget(b, row * 2 + 1, col)
        fl.addLayout(grid)
        fl.addWidget(self.redraw_box())
        self.result = QtWidgets.QPlainTextEdit(readOnly=True, frameShape=QtWidgets.QFrame.NoFrame, visible=False)
        self.result.setWordWrapMode(QtGui.QTextOption.WrapAnywhere)
        self.result.setFixedHeight(110)
        fl.addWidget(self.result)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack, 1)
        lay.addWidget(self.panel)
        self.setCentralWidget(central)
        if software:
            self.statusBar().addPermanentWidget(QtWidgets.QLabel('software rendering (no graphics card in this session): slower view, same result'))
        self.resize(1500, 900)
        self.show_kit()

        self.q = queue.Queue()
        self.pump = QtCore.QTimer(self, interval=15, timeout=self.pump_textures)

    # -- small helpers
    def group(self, title, parent):
        g = QtWidgets.QGroupBox(title)
        parent.addWidget(g)
        return g, QtWidgets.QVBoxLayout(g)

    def button(self, text, fn):
        b = QtWidgets.QPushButton(text)
        b.clicked.connect(lambda: fn())
        self.buttons[text] = b
        return b

    def redraw_box(self):
        self.redraw = QtWidgets.QCheckBox(REDRAW)
        self.redraw.setToolTip('Have Content Manager draw the car\'s preview pictures again once its looks have changed.\n'
                               'The old ones are kept with the car\'s other original files, and undoing puts them back.')
        return self.redraw

    def redrawn(self, car_dir):
        """Ask for new preview pictures if the box is ticked. Returns the lines to add to the result."""
        return [pictures.update(car_dir)] if self.redraw.isChecked() else []

    def say(self, text):
        self.statusBar().showMessage(text)

    def show_result(self, text):
        self.result.setPlainText(text)
        self.result.setVisible(bool(text))

    def work(self, fn, then):
        """Run fn on a thread and hand its result, or the exception it raised, to then() on the GUI thread."""
        def go():
            try:
                r = fn()
            except Exception as e:  # noqa: BLE001
                if not isinstance(e, (AssertionError, OSError, ValueError)):     # those carry their own explanation
                    traceback.print_exc()
                r = e
            self.finished.emit(then, r)
        self.panel.setEnabled(False)
        threading.Thread(target=go, daemon=True).start()

    def _finished(self, then, r):
        self.panel.setEnabled(True)
        then(r)

    def view_failed(self, why):
        if self.stack.currentWidget() is self.no_view:
            return
        self.no_view.setText(f'The 3D view cannot start here: {why}.\n\nThe sliders, the balance readout and Build all still '
                             'work.\n\nOver Remote Desktop or without a graphics card, set ACAERO_GL=software before starting.')
        self.stack.setCurrentWidget(self.no_view)

    # -- car
    def pick_car(self):
        start = str(self.car.dir.parent) if self.car else ''
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Open a car folder (…\\content\\cars\\<car>)', start)
        if path:
            self.open_car(path)
        elif not self.car:
            self.say('Open a car folder to begin.')

    def open_car(self, path, keep_kit=False):
        self.say(f'opening {Path(path).name}…')
        try:
            applied = None if keep_kit else B.applied_kit(path)
        except Exception:  # noqa: BLE001
            applied = None                                       # a damaged manifest: the open below reports the car's state
        if applied:
            self.kit = applied
            self.show_kit()
        kit = Kit.from_dict(self.kit.to_dict())
        self.work(lambda: load_car(path, kit), self.opened)

    def opened(self, car):
        if isinstance(car, Exception):
            return self.say(f'Could not open that car: {car}')
        self.car, self.gen = car, self.gen + 1
        self.car_label.setText(str(car.dir))
        self.car_label.setToolTip(str(car.dir))
        self.controls.setEnabled(True)
        self.foot.setEnabled(True)
        self.show_result('')
        self.view.set_scene(car.draws)
        self.view.frame(car.fit.bbox, car.fit.front_sign)
        for kind in KINDS:
            self.view.set_part(kind, next(iter(car.parts[kind].meshes), None))
        self.refresh()
        self.tex_left = len(car.textures)
        threading.Thread(target=decode_textures, args=(car.textures, self.q, self.gen, 1024 if self.view.software else 0),
                         daemon=True).start()
        self.pump.start()
        self.sync_applied()
        self.say(f'{car.dir.name} open' + (', showing the kit applied to it' if self.buttons[REMOVE].isEnabled() else ''))

    def pump_textures(self):
        t = time.perf_counter()
        while time.perf_counter() - t < 0.008:                   # a few ms of uploads per tick keeps the window responsive
            try:
                gen, name, size, data = self.q.get_nowait()
            except queue.Empty:
                return
            if gen != self.gen:
                continue
            if name is None:
                self.tex_left = 0
                return self.pump.stop()
            self.tex_left -= 1
            if self.view.ctx is not None:
                self.view.add_texture(name, size, data)

    # -- kit
    def show_kit(self):
        """Put the kit's values into the widgets without treating that as edits."""
        for kind in KINDS:
            part = getattr(self.kit, kind)
            self.groups[kind].blockSignals(True)
            self.groups[kind].setChecked(part.enabled)
            self.groups[kind].blockSignals(False)
            for name, *_ in SPEC[kind][1]:
                self.fields[kind, name].show(getattr(part, name))
        self.sync_enabled()
        self.material.blockSignals(True)
        self.material.setCurrentText(self.kit.material if self.kit.material in PART_RGB else 'carbon')
        self.material.blockSignals(False)
        self.view.set_colour(PART_RGB[self.material.currentText()])

    def sync_enabled(self):
        """Grey out settings that do nothing just now. A group box re-enables all its children when ticked."""
        for (kind, name), wanted in NEEDS.items():
            self.fields[kind, name].enable(self.groups[kind].isChecked() and wanted(getattr(self.kit, kind)))

    def changed(self, kind, name, value):
        setattr(getattr(self.kit, kind), name, value)
        self.sync_enabled()
        if not self.refit():
            self.regen(kind)

    def refit(self):
        """Read and measure the car afresh if its own wing is now to come off, or to go back on. True if so."""
        if self.car is None or B.swaps(self.kit) == self.car.swap:
            return False
        car, kit = self.car, Kit.from_dict(self.kit.to_dict())
        self.say('taking the car\'s own wing off…' if B.swaps(kit) else 'putting the car\'s own wing back…')
        self.work(lambda: load_car(car.dir, kit), self.refitted)
        return True

    def refitted(self, car):
        if isinstance(car, Exception):
            return self.say(f'Could not read the car again: {car}')
        self.car = car
        self.view.set_scene(car.draws, keep_textures=True)
        for kind in KINDS:
            self.view.set_part(kind, next(iter(car.parts[kind].meshes), None))
        self.refresh()
        self.say('the car\'s own wing is off' if car.stock else f'{car.dir.name} open')

    def crashed(self, text):
        self.crashes.append(text)
        self.crash_shown = True
        self.say(text)

    def regen(self, kind):
        if self.car is None:
            return
        if self.crash_shown:
            self.crash_shown = False
            self.statusBar().clearMessage()
        t = time.perf_counter()
        p = self.car.parts[kind] = make_part(self.car.fit, self.kit, kind)
        if getattr(p, 'crashed', False):
            self.crashed(p.problems[0])
        self.view.set_part(kind, next(iter(p.meshes), None))
        self.rebuild_ms.setdefault(kind, []).append((time.perf_counter() - t) * 1000)
        self.refresh()

    def set_material(self, name):
        self.kit.material = name
        self.view.set_colour(PART_RGB[name])

    def wings(self):
        anchors = {k: a for p in self.car.parts.values() for k, a in p.anchors.items()}
        return physics.kit_wings(self.car.aero, self.kit, anchors)

    def refresh(self):
        """Balance and notes for the parts as they now stand."""
        aero, notes = self.car.aero, []
        less, _, cut_notes = B.less_stock(aero, self.kit, self.car.stock)
        try:
            self.rows = physics.balance(less, self.wings(), SPEEDS)
            self.balance.setText(balance_html(self.rows, physics.balance(aero, speeds=(200,))[0], aero.front_weight))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.rows = []
            self.balance.setText('The balance cannot be worked out for these settings.')
            self.crashed(f'balance: {type(e).__name__}: {e}')
        for kind in KINDS:
            p = self.car.parts[kind]
            notes += [f'{"Partly fitted" if p.meshes else "Not fitted"} — {x}' for x in p.problems]
            why = [x.split(': ', 1)[-1] for x in p.problems]
            if kind == 'wing' and self.car.swap and not self.car.stock:
                why += self.car.stock_notes                      # asked to take a wing off a car that has none
            self.warns[kind].setText('\n'.join(w[:1].upper() + w[1:] for w in why))
            self.warns[kind].setVisible(bool(why))
        notes += [n[:1].upper() + n[1:] for n in self.car.stock_notes + cut_notes] + aero.notes
        self.notes.setText('\n'.join(f'• {n}' for n in notes) or 'Every enabled part fits this car.')

    def load_kit(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load kit settings', '', 'Kit settings (*.json)')
        if not path:
            return
        try:
            self.kit = Kit.load(path)
        except Exception as e:  # noqa: BLE001
            return self.say(f'Could not load that kit: {e}')
        self.show_kit()
        if not self.refit():
            for kind in KINDS:
                self.regen(kind)
        self.say(f'kit loaded from {path}')

    def save_kit(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save kit settings', 'aero_kit.json', 'Kit settings (*.json)')
        if path:
            self.kit.save(path)
            self.say(f'kit saved to {path}')

    # -- build
    def kit_in_place(self):
        try:
            return bool(self.car) and B.has_kit(self.car.dir)
        except Exception:  # noqa: BLE001
            return False                                         # a damaged manifest: there is no kit this can take off

    def sync_applied(self):
        self.buttons[REMOVE].setEnabled(self.kit_in_place())

    def start_apply(self):
        car, kit = self.car, Kit.from_dict(self.kit.to_dict())
        again = self.kit_in_place()
        ask = (f'This changes the car folder itself:\n\n{car.dir}\n\n'
               + ('The kit already applied to it is replaced by this one. ' if again else '')
               + f'The original files are kept in {B.BACKUP} inside the folder, so the kit can be changed or removed later.\n\n'
               'A changed car no longer matches other people\'s copies online, and Steam\'s "verify files" puts an '
               'official car back. Go ahead?')
        if QtWidgets.QMessageBox.question(self, APPLY, ask) != QtWidgets.QMessageBox.Yes:
            return
        self.show_result('')
        self.say('modifying the car…')
        self.work(lambda: (*B.apply_in_place(car.dir, kit, say=self.said.emit), None), self.built)

    def start_revert(self):
        car = self.car
        ask = f'Put this car back to how it was before the kit was applied?\n\n{car.dir}'
        if QtWidgets.QMessageBox.question(self, REMOVE, ask) != QtWidgets.QMessageBox.Yes:
            return
        self.say('removing the kit…')
        self.work(lambda: B.revert(car.dir), self.reverted)

    def reverted(self, r):
        self.sync_applied()
        if isinstance(r, Exception):
            self.say('could not remove the kit')
            return self.show_result(f'Could not remove the kit: {r}')
        lines = [f'{self.car.dir.name} is back to how it was without the kit.' if r else 'This car had no kit applied to it.']
        if r and layers.shows(self.car.dir):                     # wheels stay on: the pictures still show the kit with them
            lines += self.redrawn(self.car.dir)
        self.show_result('\n'.join(lines))
        self.say('kit removed')

    def start_build(self, install):
        car, kit = self.car, Kit.from_dict(self.kit.to_dict())
        dest = car.dir.parent / B.output_name(car.dir, kit)
        if install:
            if dest.exists() and not (dest / B.MARKER).is_file():
                return self.show_result(f'Not installed: {dest} already exists and was not made by this tool, so it is left alone.')
            what = 'replace the earlier build in' if dest.exists() else 'create'
            ask = f'This will {what}:\n\n{dest}\n\nThe original car is not changed. Go ahead?'
            if QtWidgets.QMessageBox.question(self, INSTALL, ask) != QtWidgets.QMessageBox.Yes:
                return

        def job():
            dst, report = B.build(car.dir, kit, self.build_dir, say=self.said.emit)
            try:
                placed = B.install(dst, car.dir.parent) if install else None
            except AssertionError as e:                          # the destination is someone else's folder
                placed = e
            return dst, report, placed
        self.show_result('')
        self.say('building…')
        self.work(job, self.built)

    def built(self, r):
        if isinstance(r, Exception):
            self.sync_applied()
            self.say('build failed')
            return self.show_result(f'Build failed: {r}')
        dst, report, placed = r
        self.sync_applied()
        s, k = (next(x for x in report['balance'][tag] if x['kmh'] == 200) for tag in ('stock', 'kit'))
        pct = '' if k['front_pct'] is None else f', {pct_text(k["front_pct"])}% front'
        lines = [f'{"Modified" if report.get("in_place") else "Built"} {dst}', f'Parts: {", ".join(report["parts"])}',
                 f'At 200 km/h: downforce {s["down_kg"]:.0f} → {k["down_kg"]:.0f} kg{pct}; drag {s["drag_n"]:.0f} → {k["drag_n"]:.0f} N']
        if report['stock_wing']['removed']:
            lines.insert(2, 'The car\'s own rear wing was taken off')
        if isinstance(placed, Exception):
            lines.append(f'Not installed: {placed}')
        elif placed:
            lines += [f'Installed to {placed}', *self.redrawn(placed)]
        elif report.get('in_place'):
            lines += self.redrawn(dst)
        self.show_result('\n'.join(lines))
        self.say('car modified' if report.get('in_place') else 'built and installed' if placed and not isinstance(placed, Exception) else 'built')


# ---------------------------------------------------------------- self test

class SelfTest(QtCore.QObject):
    """Drives the real widgets with nobody at the keyboard and screenshots the window after each step."""

    def __init__(self, win, app, out):
        super().__init__()
        self.win, self.app, self.out, self.errors, self.shots, self.i, self.prev = win, app, Path(out), [], [], 0, None
        self.out.mkdir(parents=True, exist_ok=True)
        sys.stdout.reconfigure(errors='replace')                 # a piped console may not have every character
        sys.excepthook = lambda *a: (self.errors.append(a[1]), traceback.print_exception(*a))
        v, f, g = win.view, win.fields, win.groups
        v.measure = True

        def cam(yaw, pitch, dist=None):
            v.yaw, v.pitch, v.dist = np.radians(yaw), np.radians(pitch), dist or v.dist
            v.update()

        def put(kind, **kw):
            for name, value in kw.items():
                f[kind, name].slider.setValue(round(value / f[kind, name].step))

        def pick(name, value, kind='wing'):
            f[kind, name].box.setCurrentIndex(f[kind, name].values.index(value))
            expect(f[kind, name].box.currentText() == NAMES[name][value], f'{name} shows its own label for {value}')

        def usable(*names):
            return [f['wing', n].slider.isEnabled() for n in names]

        def expect(ok, what):
            if not ok:
                raise AssertionError(what)

        def at_wing():                                           # from behind and to one side, close on the wing
            a = win.car.parts['wing'].anchors.get('wing')
            if a:
                v.target = np.array([0.0, a.pos[1] - 0.1, a.pos[2]])
            cam(250 if win.car.fit.front_sign > 0 else 70, 10, 3.2)

        def canard_reason():
            p, w = win.car.parts['canards'], win.warns['canards']
            expect(p.problems and not w.isHidden() and w.text(), f'fewer canards than asked and no reason shown: {p.problems}')
            expect(all(x.split(': ', 1)[-1] in win.notes.text() for x in p.problems), 'the reason is missing from Notes')
            print('  canard reason shown:', w.text())

        def wing_back():
            g['wing'].setChecked(True)
            put('wing', span=1.5, height=0.26, angle=8, chord=0.28)
            at_wing()
            expect(usable('flap_chord', 'flap_angle') == [False, False], 'flap sliders usable on a single-element wing')
            expect(usable('endplate_h', 'endplate_len') == [True, True], 'endplate sliders greyed out with endplates on')

        def dual():
            put('wing', mount_offset=0)
            pick('elements', 2)
            expect(usable('flap_chord', 'flap_angle') == [True, True], 'flap sliders greyed out on a dual-element wing')

        def no_endplates():
            pick('endplate', 'none')
            expect(usable('endplate_h', 'endplate_len') == [False, False], 'endplate sliders usable with no endplates')

        def round_trip():
            before = Kit.from_dict(win.kit.to_dict())
            win.kit.save(self.out / 'kit.json')
            win.kit = Kit.load(self.out / 'kit.json')
            expect(win.kit == before, 'the kit changed between Save kit and Load kit')
            win.show_kit()
            shown = [f['wing', n].box.currentText() for n in ('mount', 'elements', 'endplate')]
            expect(shown == ['Swan neck', 'Dual element', 'None'], f'a reloaded kit shows {shown}')
            expect(usable('flap_chord', 'endplate_h') == [True, False], 'greying out is wrong after a reload')
            pick('endplate', 'swept')                            # what gets built in the next step

        def floor_held():                                        # a ramp steeper than the tail allows, and it says so
            p, w = win.car.parts['floor'], win.warns['floor']
            expect(p.meshes and p.problems and not w.isHidden() and 'held to' in w.text(),
                   f'a diffuser too steep for the car was not held back with a reason shown: {p.problems}')

        def diffuser_back():                                     # the flat floor was level and greyed its diffuser sliders
            p = win.car.parts['floor']
            expect(p.meshes and not p.problems and p.log['floor']['diffuser_angle'] == 0 and p.log['floor']['fences'] == 0,
                   f'the flat floor still has a diffuser: {p.log.get("floor")}')
            expect(not f['floor', 'diffuser_angle'].slider.isEnabled() and not f['floor', 'strakes'].slider.isEnabled(),
                   'diffuser sliders stay live with no diffuser')
            pick('rear', 'diffuser', 'floor')
            expect(f['floor', 'diffuser_angle'].slider.isEnabled(), 'diffuser sliders stay grey with the diffuser back')

        def tunnels_made():                                      # the lowered splitter got its tunnels, and the slider woke up
            p = win.car.parts['splitter']
            expect(p.meshes and p.log['splitter'].get('tunnel_rise', 0) > 0.03, f'no tunnels in the splitter: {p.problems}')
            expect(f['splitter', 'tunnel_rise'].slider.isEnabled(), 'the tunnel height slider stays grey with tunnels chosen')

        def own_wing():                                          # either it came off, or the editor says there is none
            car, w = win.car, win.warns['wing']
            expect(car.swap and f['wing', 'stock_share'].slider.isEnabled(), 'the share slider stays grey with the wing asked off')
            if car.stock:
                expect(B.less_stock(car.aero, win.kit, car.stock)[1] is None or 'goes with it' in win.notes.text(),
                       'the wing came off and Notes does not say what went from the physics')
            else:
                expect(not w.isHidden() and 'no separate rear wing' in w.text(), f'no wing to take off and no reason shown: {w.text()}')
            print('  own wing:', 'taken off' if car.stock else w.text())

        self.steps = [
            ('00_open', lambda: None),
            ('01_wing_tall_wide_steep', lambda: put('wing', span=1.8, height=0.45, angle=16)),
            ('02_front_splitter_out', lambda: (cam(35, 12, 5.0), put('splitter', protrusion=0.16, depth=0.7))),
            ('03_canards_three_steep', lambda: put('canards', count=3, rise=26, length=0.4)),
            ('04_canards_off_black', lambda: (canard_reason(), g['canards'].setChecked(False), win.material.setCurrentText('black'))),
            ('05_wing_off', lambda: (cam(215, 18, 6.5), g['wing'].setChecked(False))),
            ('06_wing_back', wing_back),
            ('07_swan_neck', lambda: pick('mount', 'swan')),
            ('08_mount_forward', lambda: put('wing', mount_offset=0.25)),
            ('09_mount_back', lambda: put('wing', mount_offset=-0.15)),
            ('10_dual_element', dual),
            ('11_flap_big_steep', lambda: put('wing', flap_chord=0.6, flap_angle=40)),
            *((f'12{chr(97 + i)}_endplate_{e}', lambda e=e: pick('endplate', e))
              for i, e in enumerate(e for e in ENDPLATES if e not in ('rect', 'none'))),
            ('13_endplate_none', no_endplates),
            ('14_kit_reloaded_swept', round_trip),
            ('15_floor_on', lambda: (cam(200, 3, 5.0), g['floor'].setChecked(True))),
            ('16_diffuser_too_steep', lambda: put('floor', diffuser_angle=18, diffuser_len=1.0)),
            ('17_diffuser_six_fences', lambda: (floor_held(), put('floor', diffuser_angle=8, diffuser_len=0.8, strakes=6))),
            ('18_floor_flat_no_diffuser', lambda: pick('rear', 'flat', 'floor')),
            ('19_diffuser_back', diffuser_back),
            ('20_splitter_low_with_tunnels', lambda: (cam(25, -12, 4.5), put('splitter', drop=0.06),
                                                      pick('underside', 'tunnels', 'splitter'))),
            ('21_tunnels_checked', tunnels_made),
            ('22_tunnels_inside_the_bumper', lambda: (put('splitter', drop=0.0), pick('underside', 'cut', 'splitter'))),
            ('23_inside_checked', tunnels_made),
            ('24_own_wing_asked_off', lambda: (cam(215, 18, 6.5), pick('replace_stock', True))),
            ('25_own_wing_answered', own_wing),
            ('26_built', lambda: win.buttons[BUILD].click()),
            ('27_settings_scrolled_down', lambda: win.scroll.verticalScrollBar().setValue(win.scroll.verticalScrollBar().maximum())),
        ]
        self.timer = QtCore.QTimer(self, interval=100, timeout=self.tick)
        self.timer.start()
        QtCore.QTimer.singleShot(240000, lambda: self.end('watchdog: not finished after 4 minutes'))

    def ready(self):
        w = self.win
        return w.panel.isEnabled() and w.car is not None and w.tex_left == 0 and (w.view.frames or w.view.error)

    def tick(self):
        if self.win.car is None and 'Could not open' in self.win.statusBar().currentMessage():
            return self.end('the car did not open: ' + self.win.statusBar().currentMessage())
        if not self.ready():
            return
        if self.prev:
            self.win.view.repaint()
            self.app.processEvents()
            path = self.out / f'{self.prev}.png'
            self.win.grab().save(str(path))
            at200 = next((r for r in self.win.rows if r['kmh'] == 200), None)
            bal = (f'downforce {at200["down_kg"]:.0f} kg, front {pct_text(at200["front_pct"])}%, drag {at200["drag_n"]:.0f} N'
                   if at200 else 'no balance')
            print(f'{self.prev}: {bal}; '
                  f'part verts {dict((k, len(p.meshes[0].pos) if p.meshes else 0) for k, p in self.win.car.parts.items())}')
            self.shots.append(path)
        if self.i == len(self.steps):
            return self.end()
        self.prev, fn = self.steps[self.i]
        self.i += 1
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            self.errors.append(e)
            traceback.print_exc()

    def end(self, problem=None):
        self.timer.stop()
        try:
            self.report(problem)
        finally:
            self.app.exit(1 if self.errors else 0)

    def report(self, problem):
        w, v = self.win, self.win.view
        if problem:
            self.errors.append(problem)
        if not v.frames:
            self.errors.append(f'the viewport never drew ({v.error or "no context"})')
        if 'Built' not in w.result.toPlainText():
            self.errors.append('the build did not finish: ' + w.result.toPlainText())
        self.errors += [f'crashed - {c}' for c in dict.fromkeys(w.crashes)]
        print(f'OpenGL: {"software" if v.software else "hardware"} - {v.info or v.error}')
        if v.paint_ms:
            print(f'frame: {np.mean(v.paint_ms):.1f} ms average, {np.max(v.paint_ms):.1f} ms worst, over {len(v.paint_ms)} frames '
                  f'at {v.width()}x{v.height()}')
        for kind, ms in w.rebuild_ms.items():
            print(f'rebuild {kind}: {np.mean(ms):.1f} ms average, {np.max(ms):.1f} ms worst ({len(ms)} changes)')
        print('build result:', w.result.toPlainText().replace('\n', ' | '))
        print('screenshots:', *self.shots, sep='\n  ')
        print('SELFTEST', 'FAILED: ' + '; '.join(map(str, self.errors)) if self.errors else 'OK')


# ---------------------------------------------------------------- entry points

def run(car, kit, build_dir, selftest=None):
    mode = gl_mode()
    setup_gl(mode)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = Window(kit, build_dir, mode == 'software')
    win.show()
    if car:
        win.open_car(car)
    else:
        QtCore.QTimer.singleShot(0, win.pick_car)
    if selftest:
        win._selftest = SelfTest(win, app, selftest)
    return app.exec()


def main():
    ap = argparse.ArgumentParser(prog='acaero.gui')
    ap.add_argument('car', type=Path, nargs='?')
    ap.add_argument('--kit', type=Path)
    ap.add_argument('--selftest', type=Path, metavar='OUT_DIR', help='drive the window by itself and save screenshots here')
    a = ap.parse_args()
    build_dir = a.selftest / 'build' if a.selftest else Path(__file__).parent.parent / 'build'
    sys.exit(run(a.car or (TEST_CAR if a.selftest else None), Kit.load(a.kit) if a.kit else Kit(), build_dir, a.selftest))


if __name__ == '__main__':
    main()
