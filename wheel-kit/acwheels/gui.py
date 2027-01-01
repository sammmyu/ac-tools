"""The wheel window: a live 3D view of the car with the wheels on it, to choose them by and then put them on.

    python -m acwheels [car]
    python -m acwheels.gui --selftest <out dir> <car folder>    drives itself, changing that folder and putting it back

It is the aero kit's window in small: the same view, mouse and buttons. Nothing is written until "Modify this car".
"""
import argparse
import copy
import io
import json
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import moderngl
import numpy as np
from acaero import gui as AG
from acaero import model as AM
from acaero.fit import visible_meshes
from acrhd import layers
from acrhd.paths import ac_root, car_dir
from acrhd.render import look_at, perspective
from PIL import Image
from PySide6 import QtCore, QtWidgets

from . import build as B
from . import preview, wheels

APPLY, REMOVE = AG.APPLY, AG.REMOVE
WHEEL_NAMES = {'split_mesh': 'Split-rim mesh', 'ten_spoke': 'Ten spoke', 'six_spoke': 'Six spoke'}
FINISH_NAMES = {'gold': 'Gold, polished lip', 'anthracite': 'Anthracite', 'bronze': 'Bronze', 'white': 'White'}
PCDS = (.098, .100, .108, .112, .1143, .120, .130)
# a first guess at the bolt circle by the car's maker; it only moves the bolts, and is there to be changed
BRAND_PCD = {'bmw': .120, 'alpina': .120, 'audi': .112, 'mercedes': .112, 'mercedes-benz': .112, 'volkswagen': .112, 'porsche': .130,
             'ferrari': .108, 'peugeot': .108, 'citroen': .108, 'volvo': .108, 'ford': .108, 'abarth': .098, 'fiat': .098}
VIEWS = ('Whole car', 'Front wheel', 'Rear wheel')


# ---------------------------------------------------------------- work done off the GUI thread

def slim(main):
    """Just the wheels, brakes and hubs of a model, each standing where it does on the car: what a set is measured from
    and put on. Meshes are shared with the model, so put wheels on a deep copy of its root."""
    root = copy.copy(main.root)
    root.children, root.matrix = [], np.eye(4, dtype='f4')
    for n, w, _ in main.root.walk():
        if n.cls == 1 and n.name in {f'{g}_{c}' for g in ('WHEEL', 'SUSP', 'DISC') for c in B.CORNERS}:
            n = copy.copy(n)
            n.matrix = w.astype('f4')
            root.children.append(n)
    return AM.Model(main.version, main.extra, list(main.textures), list(main.materials), root)


def draws(m, keep):
    """What to draw of a model: (points, triangles, texture name, blend, alpha test, material values)."""
    out = []
    for n, w, path in visible_meshes(m):
        names = [a.name for a in path] + [n.name]
        if not len(n.idx) or any('BLUR' in x or x == 'COCKPIT_LR' for x in names) or not keep(names):
            continue
        mat = m.materials[n.material]
        v = np.empty((len(n.verts), 8), 'f4')
        v[:, :3] = n.verts['pos'] @ w[:3, :3] + w[3, :3]
        v[:, 3:6] = n.verts['nrm'] @ w[:3, :3]
        v[:, 6:] = n.verts['uv']
        tex = next((t for s, _, t in mat.slots if s == 'txDiffuse'), '')
        out.append((v, n.idx.astype('u4'), tex, bool(mat.blend) or bool(n.flags[2]), bool(mat.alpha_tested), {p.name: p.value for p in mat.props}))
    return out


def is_wheel(names):
    return any(x.startswith('WHEEL_') and x[6:] in B.CORNERS for x in names)


def guess_pcd(car):
    try:
        brand = json.loads((Path(car) / 'ui/ui_car.json').read_text('utf-8-sig', errors='replace'), strict=False).get('brand', '')
    except (OSError, ValueError, AttributeError):
        brand = ''
    return BRAND_PCD.get(str(brand).strip().lower(), .1143)


def first_settings(car, main, cache):
    """What to show when a car opens: the wheels it carries, or the first ones in the size nearest its own that fits."""
    on = layers.applied(car).get(B.LAYER)
    if on:
        return dict(wheel=on['wheel'], size=on.get('size', 18), finish=on.get('finish') or wheels.FINISHES[on['wheel']][0], pcd=on['pcd'])
    name = next(iter(wheels.WHEELS))
    spaces = {s: [cache.setdefault(('space', a, s), B.measure(main, a, s)) for a in 'FR'] for s in wheels.SIZES}
    own = spaces[wheels.SIZES[0]][0][1]['rim_radius']
    ok = [s for s, both in spaces.items() if all(B.fits(f.clear, s) for f, _ in both)] or list(wheels.SIZES)
    return dict(wheel=name, size=min(ok, key=lambda s: abs(wheels.flange(s) - own)), finish=wheels.FINISHES[name][0], pcd=guess_pcd(car))


def load_car(path):
    """Everything slow about opening a car. It is shown as every other tool leaves it, and without this tool's wheels."""
    path = Path(path)
    state = layers.below(path, B.LAYER)
    file = AM.car_models(path, state.files)[0].name
    main = B._load(state.read(file), file)
    small, cache = slim(main), {}
    have = {n.name for n in small.root.children}
    assert all(f'WHEEL_{c}' in have for c in B.CORNERS), 'its model has no separate wheels'
    settings = first_settings(path, small, cache)
    body, own = draws(main, lambda names: not is_wheel(names)), draws(small, is_wheel)
    used = {d[2] for d in body + own}
    at = {n.name[6:]: n.matrix[3, :3].astype('f8') for n in small.root.children if n.name.startswith('WHEEL_')}
    pts = np.vstack([[d[0][:, :3].min(0), d[0][:, :3].max(0)] for d in body])
    return SimpleNamespace(dir=path, small=small, cache=cache, settings=settings, body=body, own=own, at=at, bbox=(pts.min(0), pts.max(0)),
                           textures={t.name: t.data for t in main.textures if t.name in used})


def wheel_draws(car, settings):
    """The chosen wheels on the car, made by the same code that puts them on for good: (what to draw, textures, text)."""
    new = B.Set(car.small, settings, car.cache)
    m = AM.Model(car.small.version, car.small.extra, list(car.small.textures), list(car.small.materials), copy.copy(car.small.root))
    m.root.children = [copy.deepcopy(n) for n in car.small.root.children if n.name.startswith('WHEEL_')]
    assert new.put_on(m, m, 0, {}, blur=False), 'its model has no rims this tool can find'
    tex = {}
    for t in m.textures:
        if t.name.startswith('wheel_'):
            im = Image.open(io.BytesIO(t.data)).convert('RGBA')
            tex[t.name] = im.size, im.tobytes()
    return draws(m, is_wheel), tex, [new.describe(a) for a in 'FR']


# ---------------------------------------------------------------- viewport

class Viewport(AG.Viewport):
    """The aero kit's view with reflections, which these finishes live by, and the wheels apart from the body."""

    def __init__(self, software):
        super().__init__(software)
        self.groups = {}

    def initializeGL(self):
        todo, self.todo = self.todo, []                         # kept back until our own program is there to draw with
        super().initializeGL()
        if self.ctx is not None:
            self.prog = self.ctx.program(vertex_shader=preview.VS, fragment_shader=preview.FS)
            self.todo = todo
            self._flush()

    def set_group(self, name, items):
        def go():
            for d in self.groups.get(name, ()):
                for o in d[:3]:
                    if hasattr(o, 'release'):
                        o.release()
            self.groups[name] = [(*self._mesh(v, idx), *rest) for v, idx, *rest in items]
        self.gl(go)

    def clear_textures(self):
        def go():
            for t in self.tex.values():
                t.release()
            self.tex = {}
        self.gl(go)

    def look(self, target, dist, yaw, pitch):
        self.target, self.dist, self.yaw, self.pitch = np.asarray(target, 'f8'), float(dist), np.radians(yaw), np.radians(pitch)
        self.update()

    def paintGL(self):
        if self.ctx is None:
            return
        t, ctx = time.perf_counter(), self.ctx
        fbo = ctx.detect_framebuffer(self.defaultFramebufferObject())    # Qt's own, not 0, and it changes on resize
        fbo.use()
        dpr = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        fbo.viewport = (0, 0, w, h)
        fbo.depth_mask = True
        fbo.clear(.80, .82, .84, 1.0, depth=1.0)
        ctx.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)            # Qt leaves its own state behind
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        eye = self.eye()
        self.prog['mvp'].write((perspective(45, w / h, near=0.05, far=80) @ look_at(eye, self.target)).T.astype('f4').tobytes())
        self.prog['eye'].value = tuple(map(float, eye))
        for vao, _, _, tex, blend, atest, v in sorted((d for g in self.groups.values() for d in g), key=lambda d: d[4]):    # see-through last
            g = lambda k, d=0.0: float(v.get(k, d))
            self.tex.get(tex, self.grey).use()
            self.prog['light'].value = g('ksAmbient'), g('ksDiffuse'), min(g('ksSpecular'), 1.0), g('ksSpecularEXP', 1)
            self.prog['fres'].value = min(g('fresnelC'), 1.0), g('fresnelEXP', 5), g('fresnelMaxLevel'), 0
            self.prog['blend'].value, self.prog['atest'].value = blend, atest
            fbo.depth_mask = not blend
            vao.render()
        fbo.depth_mask = True
        if self.measure:
            ctx.finish()
            self.paint_ms.append((time.perf_counter() - t) * 1000)
        self.frames += 1


# ---------------------------------------------------------------- window

class Window(QtWidgets.QMainWindow):
    said = QtCore.Signal(str)
    finished = QtCore.Signal(object, object)
    # the aero kit's own helpers: they only need say, finished, panel, buttons, q, gen, pump, view and tex_left
    group, button, say, _finished, pump_textures = (getattr(AG.Window, n) for n in ('group', 'button', 'say', '_finished', 'pump_textures'))
    show_result, work = AG.Window.show_result, AG.Window.work
    redraw_box, redrawn = AG.Window.redraw_box, AG.Window.redrawn

    def __init__(self, software):
        super().__init__()
        self.setWindowTitle('Wheels')
        self.car, self.settings, self.gen, self.tex_left, self.buttons = None, None, 0, 0, {}
        self.making, self.shown, self.problem = None, None, None        # settings being made, on show, and why there are none
        self.said.connect(self.say)
        self.finished.connect(self._finished)

        self.view = Viewport(software)
        self.no_view = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter, wordWrap=True, margin=40)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.view)
        self.stack.addWidget(self.no_view)
        self.view.failed.connect(self.view_failed, QtCore.Qt.QueuedConnection)

        self.panel = QtWidgets.QWidget()
        self.panel.setFixedWidth(400)
        col = QtWidgets.QVBoxLayout(self.panel)
        box, lay = self.group('Car', col)
        self.car_label = QtWidgets.QLineEdit('no car open', readOnly=True, frame=False)
        lay.addWidget(self.car_label)
        lay.addWidget(self.button('Open car…', self.pick_car))
        self.controls = QtWidgets.QWidget(enabled=False)
        col.addWidget(self.controls, 1)
        cc = QtWidgets.QVBoxLayout(self.controls)
        cc.setContentsMargins(0, 0, 0, 0)

        box = QtWidgets.QGroupBox('Wheels')
        cc.addWidget(box)
        form = QtWidgets.QFormLayout(box)
        every = list(dict.fromkeys(f for fs in wheels.FINISHES.values() for f in fs))
        self.fields = {
            'wheel': AG.Choice(form, 'Design', wheels.WHEELS, lambda v: self.changed('wheel', v), WHEEL_NAMES),
            'finish': AG.Choice(form, 'Finish', every, lambda v: self.changed('finish', v), FINISH_NAMES),
            'size': AG.Choice(form, 'Size', wheels.SIZES, lambda v: self.changed('size', v), {s: f'{s} inch' for s in wheels.SIZES}),
            'pcd': AG.Choice(form, 'Bolt circle', PCDS, lambda v: self.changed('pcd', v), {p: f'{p * 1000:g} mm' for p in PCDS})}
        self.fields['pcd'].box.setToolTip('How far apart the bolts are. First guessed from the car\'s maker; it only changes the look.')
        self.own = QtWidgets.QCheckBox('Show the car\'s own wheels')
        self.own.toggled.connect(lambda _: self.show_wheels())
        form.addRow(self.own)
        box, lay = self.group('Fit', cc)
        self.notes = QtWidgets.QLabel(wordWrap=True)
        lay.addWidget(self.notes)
        box, lay = self.group('View', cc)
        row = QtWidgets.QHBoxLayout()
        for name in VIEWS:
            row.addWidget(self.button(name, lambda n=name: self.look(n)))
        lay.addLayout(row)
        lay.addWidget(QtWidgets.QLabel('left-drag orbit · right-drag pan · wheel zoom'))
        cc.addStretch(1)
        head = QtWidgets.QLabel('This car — its own files are changed')
        head.setStyleSheet('font-weight: 600; margin-top: 6px')
        cc.addWidget(head)
        row = QtWidgets.QHBoxLayout()
        for text, fn, tip in ((APPLY, self.start_apply, 'Put these wheels on the car that is open; its original files are kept so it can be undone'),
                              (REMOVE, self.start_revert, 'Take this tool\'s wheels off again; an aero kit or parts stay on')):
            b = self.button(text, fn)
            b.setToolTip(tip)
            row.addWidget(b)
        cc.addLayout(row)
        cc.addWidget(self.redraw_box())
        self.result = QtWidgets.QPlainTextEdit(readOnly=True, frameShape=QtWidgets.QFrame.NoFrame, visible=False)
        self.result.setFixedHeight(110)
        cc.addWidget(self.result)

        central = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack, 1)
        lay.addWidget(self.panel)
        self.setCentralWidget(central)
        self.resize(1400, 850)
        self.q = queue.Queue()
        self.pump = QtCore.QTimer(self, interval=15, timeout=self.pump_textures)

    def view_failed(self, why):
        self.no_view.setText(f'The 3D view cannot start here: {why}.\n\nThe wheels can still be put on and taken off.')
        self.stack.setCurrentWidget(self.no_view)

    # -- car
    def pick_car(self):
        start = self.car.dir.parent if self.car else ac_root() / 'content' / 'cars'
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Open a car folder (…\\content\\cars\\<car>)', str(start))
        if path:
            self.open_car(path)
        elif not self.car:
            self.say('Open a car folder to begin.')

    def open_car(self, path):
        self.say(f'opening {Path(path).name}…')
        self.work(lambda: load_car(path), self.opened)

    def opened(self, car):
        if isinstance(car, Exception):
            return self.say(f'Could not open that car: {car}')
        self.car, self.gen, self.settings, self.shown, self.problem = car, self.gen + 1, dict(car.settings), None, None
        self.car_label.setText(str(car.dir))
        self.car_label.setToolTip(str(car.dir))
        self.controls.setEnabled(True)
        self.show_result('')
        self.view.clear_textures()
        self.view.set_group('body', car.body)
        self.view.set_group('wheels', car.own)
        self.look(VIEWS[0])
        self.tex_left = len(car.textures)
        threading.Thread(target=AG.decode_textures, args=(car.textures, self.q, self.gen, 1024 if self.view.software else 0), daemon=True).start()
        self.pump.start()
        self.show_settings()
        self.sync()
        self.say(f'{car.dir.name} open' + (', showing the wheels put on it' if self.carries() else ''))
        self.make()

    def look(self, name):
        lo, hi = self.car.bbox
        nose = 1 if self.car.at['LF'][2] > self.car.at['LR'][2] else -1
        if name == VIEWS[0]:
            mid = (np.asarray(lo, 'f8') + hi) / 2
            return self.view.look([0, mid[1], mid[2]], 1.2 * np.linalg.norm(np.asarray(hi, 'f8') - lo), 90 - 38 * nose, 10)
        self.view.look(self.car.at['LF' if name == VIEWS[1] else 'LR'], 1.35, 90 - 22 * nose * (1 if name == VIEWS[1] else -1), 6)

    # -- wheels
    def show_settings(self):
        """Put the settings into the widgets without treating that as edits; a design lists only its own finishes."""
        self.settings['finish'] = self.settings['finish'] if self.settings['finish'] in wheels.FINISHES[self.settings['wheel']] else wheels.FINISHES[self.settings['wheel']][0]
        f = self.fields['finish']
        f.box.blockSignals(True)
        f.box.clear()
        f.values = list(wheels.FINISHES[self.settings['wheel']])
        f.box.addItems([FINISH_NAMES.get(v, v) for v in f.values])
        f.box.blockSignals(False)
        f.box.setEnabled(len(f.values) > 1)
        for name, field in self.fields.items():
            field.show(self.settings[name])

    def changed(self, name, value):
        self.settings[name] = value
        self.show_settings()
        self.own.setChecked(False)
        self.statusBar().clearMessage()
        self.make()

    def make(self):
        """Make the chosen wheels off the GUI thread. A choice made meanwhile is picked up when this one is done."""
        if self.making or self.car is None:
            return
        car, want = self.car, dict(self.settings)
        self.making = want
        self.notes.setText('making the wheels…')
        self.sync()

        def go():
            try:
                r = wheel_draws(car, want)
            except Exception as e:  # noqa: BLE001
                if not isinstance(e, AssertionError):
                    traceback.print_exc()
                r = e
            self.finished.emit(lambda r: self.made(car, want, r), r)
        threading.Thread(target=go, daemon=True).start()

    def made(self, car, want, r):
        self.making = None
        if car is not self.car or want != self.settings:
            return self.make()
        if isinstance(r, Exception):
            self.shown, self.problem = None, str(r).split(': use --size')[0]
            other = [s for s in wheels.SIZES if s != want['size'] and f'use --size {s}' in str(r)]
            text = self.problem[:1].upper() + self.problem[1:] + '.' + (f' Choose {other[0]} inch.' if other else '')
            self.notes.setText(f'<span style="color:#b25a00">{text}</span>')
        else:
            items, tex, lines = r
            for name, (size, data) in tex.items():
                if name not in self.view.tex:
                    self.view.add_texture(name, size, data)
            self.shown, self.problem, self.items = want, None, items
            self.notes.setText('\n'.join(x[:1].upper() + x[1:] for x in lines))
        self.show_wheels()
        self.sync()

    def show_wheels(self):
        if self.car:
            self.view.set_group('wheels', self.items if self.shown and not self.own.isChecked() else self.car.own)

    # -- put on, take off
    def carries(self):
        try:
            return bool(self.car) and B.LAYER in layers.applied(self.car.dir)
        except Exception:  # noqa: BLE001
            return False                                        # a damaged manifest: there are no wheels this can take off

    def sync(self):
        self.buttons[APPLY].setEnabled(self.shown is not None and self.shown == self.settings and not self.making)
        self.buttons[REMOVE].setEnabled(self.carries())

    def start_apply(self):
        car, s = self.car, dict(self.settings)
        ask = (f'This changes the car folder itself:\n\n{car.dir}\n\n' + ('The wheels put on it earlier are replaced by these. ' if self.carries() else '')
               + f'The original files are kept in {layers.BACKUP} inside the folder, so the wheels can be changed or taken off later.\n\n'
               'Close the game first. A changed car no longer matches other people\'s copies online. Go ahead?')
        if QtWidgets.QMessageBox.question(self, APPLY, ask) != QtWidgets.QMessageBox.Yes:
            return
        self.show_result('')
        self.say('putting the wheels on…')
        self.work(lambda: B.apply(car.dir, s['wheel'], s['pcd'], s['size'], s['finish'], say=self.said.emit), self.applied)

    def applied(self, r):
        self.sync()
        if isinstance(r, Exception):
            self.say('the wheels were not put on')
            return self.show_result(f'Not done: {r}')
        self.show_result('\n'.join([f'{WHEEL_NAMES.get(r["wheel"], r["wheel"])} in {r["finish"]}, {r["size"]} inch, put on {self.car.dir.name}.',
                                    f'Models changed: {", ".join(r["models"])}', *self.redrawn(self.car.dir)]))
        self.say('car modified')

    def start_revert(self):
        car = self.car
        if QtWidgets.QMessageBox.question(self, REMOVE, f'Take this tool\'s wheels off this car?\n\n{car.dir}') != QtWidgets.QMessageBox.Yes:
            return
        self.say('taking the wheels off…')
        self.work(lambda: B.revert(car.dir), self.reverted)

    def reverted(self, r):
        self.sync()
        if isinstance(r, Exception):
            self.say('the wheels were not taken off')
            return self.show_result(f'Not done: {r}')
        lines = [f'{self.car.dir.name} has its own wheels back.' if r else 'This car had none of this tool\'s wheels on.']
        if r and layers.shows(self.car.dir):                    # an aero kit stays on: the pictures still show the wheels with it
            lines += self.redrawn(self.car.dir)
        self.show_result('\n'.join(lines))
        self.say('wheels taken off')


# ---------------------------------------------------------------- self test

class SelfTest(QtCore.QObject):
    """Drives the real widgets with nobody at the keyboard and screenshots the window after each step."""

    def __init__(self, win, app, out):
        super().__init__()
        self.win, self.app, self.out, self.errors, self.i, self.prev, self.t = win, app, Path(out), [], 0, None, time.perf_counter()
        self.out.mkdir(parents=True, exist_ok=True)
        sys.excepthook = lambda *a: (self.errors.append(a[1]), traceback.print_exception(*a))
        QtWidgets.QMessageBox.question = staticmethod(lambda *a: QtWidgets.QMessageBox.Yes)
        win.view.measure = True

        def pick(name, value):
            f = win.fields[name]
            f.box.setCurrentIndex(f.values.index(value))
        size = lambda: win.settings['size']
        self.steps = [
            ('01_open', lambda: None), ('02_front', lambda: win.look(VIEWS[1])), ('03_six_bronze', lambda: pick('wheel', 'six_spoke')),
            ('04_six_white', lambda: pick('finish', 'white')), ('05_own', lambda: win.own.setChecked(True)),
            ('06_other_size', lambda: pick('size', next(s for s in wheels.SIZES if s != size()))),
            ('07_back', lambda: pick('size', next(s for s in wheels.SIZES if s != size()))),
            ('08_ten_rear', lambda: (pick('wheel', 'ten_spoke'), win.look(VIEWS[2]))),
            ('09_on', lambda: (pick('wheel', 'six_spoke'), pick('finish', 'white'), win.look(VIEWS[0]))),
            ('10_modified', lambda: win.buttons[APPLY].click()), ('11_undone', lambda: win.buttons[REMOVE].click())]
        self.timer = QtCore.QTimer(self, interval=100, timeout=self.tick)
        self.timer.start()
        QtCore.QTimer.singleShot(240000, lambda: self.end('watchdog: not finished after 4 minutes'))

    def tick(self):
        w = self.win
        if w.car is None and 'Could not open' in w.statusBar().currentMessage():
            return self.end(w.statusBar().currentMessage())
        if not (w.car and w.panel.isEnabled() and not w.making and w.tex_left == 0 and (w.view.frames or w.view.error)):
            return
        if self.prev:
            w.view.repaint()
            self.app.processEvents()
            w.grab().save(str(self.out / f'{self.prev}.png'))
            print(f'{self.prev}: {time.perf_counter() - self.t:.1f} s; {w.settings}; {w.notes.text()!r}; {w.result.toPlainText()!r}', flush=True)
            if self.prev == '10_modified' and not w.carries() or self.prev == '11_undone' and w.carries():
                self.errors.append(f'{self.prev} did not take')
        if self.i == len(self.steps):
            return self.end()
        self.prev, fn = self.steps[self.i]
        self.i, self.t = self.i + 1, time.perf_counter()
        fn()

    def end(self, problem=None):
        self.timer.stop()
        v = self.win.view
        self.errors += [problem] if problem else []
        self.errors += [] if v.frames else [f'the viewport never drew ({v.error or "no context"})']
        print(f'OpenGL: {v.info or v.error}; frame {np.mean(v.paint_ms or [0]):.1f} ms average, {np.max(v.paint_ms or [0]):.1f} ms worst')
        print('SELFTEST', 'FAILED: ' + '; '.join(map(str, self.errors)) if self.errors else 'OK')
        self.app.exit(1 if self.errors else 0)


def run(car=None, selftest=None):
    mode = AG.gl_mode()
    AG.setup_gl(mode)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = Window(mode == 'software')
    win.show()
    if car:
        win.open_car(car_dir(car))
    else:
        QtCore.QTimer.singleShot(0, win.pick_car)
    if selftest:
        win._selftest = SelfTest(win, app, selftest)
    return app.exec()


def main():
    ap = argparse.ArgumentParser(prog='acwheels.gui')
    ap.add_argument('car')
    ap.add_argument('--selftest', type=Path, metavar='OUT_DIR', help='drive the window by itself and save screenshots here')
    a = ap.parse_args()
    sys.exit(run(a.car, a.selftest))


if __name__ == '__main__':
    main()
