"""The shop: choose parts for a car from the catalogue, see what they do to it, then build the car or change it in place.

Left to right: the car's slots, the parts that go in the chosen slot, and the chosen part's numbers. Where a number
was published, and how far to trust it, stays in the catalogue files. Underneath, the car before and after.
Everything shown is worked out from the car's original files each time a choice changes; nothing is written until
one of the buttons is pressed."""
import html
import sys
import traceback
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from acrhd.paths import ac_root

from . import build as B
from . import catalogue
from . import sizes
from .car import AXLES, Car, bars, brakes, compounds, ini, num, text
from .catalogue import CATEGORIES
from .parts import (HEIGHT_RANGE, SPRING_KEYS, SPRING_LIMITS, Build, apply, bar_holes, brake_reach, default_clicks, kit_torque, pad_bite, reference, size_made,
                    spring_choice, tyre_size, weighed, wheel_rates)

LOAD, SAVE = 'Load build…', 'Save build…'
BUILD, INSTALL = 'Preview build', 'Install as new car'
APPLY, REMOVE = 'Modify this car', 'Undo modification'
# heading, then (button, what it does) pairs: the three things that can be done with a build
ACTIONS = (
    ('Build settings file', ((LOAD, 'Set the choices from a file saved earlier'),
                             (SAVE, 'Save the choices to a file, to use again or on another car'))),
    ('New car — the original is left alone',
     ((BUILD, 'Make the new car in this tool\'s build folder only, to look at before it goes in the game'),
      (INSTALL, 'Make the new car and put it in the game, nested under this one'))),
    ('This car — its own files are changed',
     ((APPLY, 'Put the parts on the car that is open; its original files are kept so it can be undone'),
      (REMOVE, 'Take the parts off this car again'))),
)
NOTHING = '—'
# a slot that holds one part or none, and what the car has in it as it came
ONE_PART = {'coilovers': 'its own springs and dampers', 'anti_roll_bars': 'its own bars', 'brake_pads': 'its own pads',
            'brake_kit': 'its own calipers and discs'}
HP = 0.7457     # kW in a horsepower


def esc(s):
    return html.escape(str(s))


def table(rows):
    """Rows of (what, value) as an HTML table."""
    cells = ''.join(f'<tr><td style="padding:3px 14px 3px 0"><b>{a}</b></td><td style="padding:3px 0">{b}</td></tr>' for a, b in rows)
    return f'<table cellspacing="0">{cells}</table>'


class Window(QtWidgets.QMainWindow):
    def __init__(self, build, build_dir):
        super().__init__()
        self.setWindowTitle('Parts catalogue')
        self.cat, self.build, self.build_dir = catalogue.load(), build, Path(build_dir)
        self.car = self.files = self.profile = self.report = self.error = None
        self.loading, self.buttons = False, {}

        self.car_label = QtWidgets.QLineEdit('no car open', readOnly=True, frame=False)
        self.platform = QtWidgets.QLabel(wordWrap=True)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.button('Open car…', self.pick_car))
        top.addWidget(self.car_label, 1)

        self.slots = QtWidgets.QListWidget(spacing=2)
        self.slots.currentRowChanged.connect(lambda _: self.show_category())
        self.cards = QtWidgets.QListWidget(spacing=2, wordWrap=True)
        self.cards.currentRowChanged.connect(self.card_picked)
        self.cards.itemChanged.connect(self.card_ticked)
        self.power = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        lo, hi = self.cat.power['range_percent']
        self.power.setRange(lo, hi)
        self.power.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.power.setTickInterval(10)
        self.power.valueChanged.connect(self.power_moved)
        self.power_label = QtWidgets.QLabel(wordWrap=True)
        power = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(power)
        lay.addWidget(self.power_label)
        lay.addWidget(self.power)
        lay.addStretch(1)
        self.middle = QtWidgets.QStackedWidget()
        self.middle.addWidget(self.cards)
        self.middle.addWidget(power)

        self.detail = QtWidgets.QTextBrowser()
        self.settings = QtWidgets.QGroupBox('Set up')
        self.form = QtWidgets.QFormLayout(self.settings)
        right = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(right)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.detail, 1)
        lay.addWidget(self.settings)

        shop = QtWidgets.QSplitter()
        for w, stretch in ((self.slots, 2), (self.middle, 3), (right, 5)):
            shop.addWidget(w)
            shop.setStretchFactor(shop.count() - 1, stretch)

        self.compare = QtWidgets.QTextBrowser()
        self.log = QtWidgets.QPlainTextEdit(readOnly=True, maximumBlockCount=500)
        actions = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(actions)
        col.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QHBoxLayout()
        name.addWidget(QtWidgets.QLabel('A new car is named <car>_'))
        self.suffix = QtWidgets.QLineEdit(build.suffix, maxLength=12)
        self.suffix.setValidator(QtGui.QRegularExpressionValidator(QtCore.QRegularExpression('[a-z0-9]+')))
        self.suffix.textChanged.connect(self.suffix_changed)
        name.addWidget(self.suffix)
        col.addLayout(name)
        for head, pairs in ACTIONS:
            col.addWidget(QtWidgets.QLabel(f'<b>{esc(head)}</b>'))
            row = QtWidgets.QHBoxLayout()
            for label, tip in pairs:
                row.addWidget(self.button(label, getattr(self, {LOAD: 'load', SAVE: 'save', BUILD: 'preview', INSTALL: 'install',
                                                                 APPLY: 'modify', REMOVE: 'undo'}[label]), tip))
            col.addLayout(row)
        col.addWidget(self.log, 1)
        below = QtWidgets.QSplitter()
        below.addWidget(self.compare)
        below.addWidget(actions)
        below.setStretchFactor(0, 3)
        below.setStretchFactor(1, 2)

        whole = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        whole.addWidget(shop)
        whole.addWidget(below)
        whole.setStretchFactor(0, 3)
        whole.setStretchFactor(1, 2)
        body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(body)
        lay.addLayout(top)
        lay.addWidget(self.platform)
        lay.addWidget(whole, 1)
        self.setCentralWidget(body)
        self.resize(1320, 860)
        whole.setEnabled(False)
        self.whole = whole

    def button(self, label, slot, tip=''):
        b = QtWidgets.QPushButton(label, toolTip=tip)
        b.clicked.connect(lambda: self.guarded(slot))
        self.buttons[label] = b
        return b

    def say(self, line):
        self.log.appendPlainText(str(line))

    def guarded(self, slot):
        """Run a button's action; what goes wrong is said in a box and the window carries on."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            slot()
        except Exception as e:      # an AssertionError is the tool refusing; anything else is a fault in it
            if not isinstance(e, AssertionError):
                self.say(traceback.format_exc())
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, self.windowTitle(), str(e) or type(e).__name__)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ---------------------------------------------------------------- the car

    def pick_car(self):
        start = self.car.parent if self.car else ac_root() / 'content' / 'cars'
        path = QtWidgets.QFileDialog.getExistingDirectory(self, 'Open a car folder', str(start))
        if path:
            self.open_car(path)

    def open_car(self, path):
        """Open a car. One this tool built as a new folder is not opened itself: its original is, with the build it
        was made from loaded, so a change starts from the car as it came and not on top of the parts already on it."""
        car, fitted = Path(path), None
        made = None if B.applied_build(car) else B.built_from(car, [d for d in (self.car and self.car.parent, ac_root() / 'content' / 'cars') if d])
        if made and made[1]:
            self.say(f'{car.name} was built here from {made[0]}: the shop opens {made[0]} with that build loaded')
            car, fitted = made[1], made[2]
        elif made:
            self.say(f'{car.name} was built here from {made[0]}, which is not beside it or in the game: it is opened as it '
                     'stands, so parts go on top of the ones it already has')
        files = B.load_source(car)
        Car.read(files)             # a folder that is not a car this tool can work on is refused here
        self.car, self.files, self.profile = car, files, self.cat.profile(car.name)
        if fitted:
            self.build = fitted
        elif fitted := B.applied_build(car):
            self.build = fitted
            self.say(f'{car.name} carries parts fitted here earlier: the shop shows that build')
        self.car_label.setText(str(car))
        self.platform.setText(f'The catalogue knows this car as the {esc(self.profile["name"])}: coilovers use a real kit\'s springs.'
                              if 'motion_ratio' in (self.profile or {}) else
                              f'The catalogue knows this car as the {esc(self.profile["name"])}, but has no real coilover springs for it: '
                              'they are derived from its own corner weights.'
                              if self.profile else 'The catalogue has no fitment for this car: coilovers are derived from '
                              'the car\'s own corner weights, and tyres from what its compounds are called.')
        self.whole.setEnabled(True)
        self.suffix.setText(self.build.suffix)
        self.refresh()
        self.slots.setCurrentRow(max(0, self.slots.currentRow()))
        self.show_category()

    @property
    def category(self):
        return CATEGORIES[max(0, self.slots.currentRow())]

    def refresh(self):
        """Work the build out again from the car's original files and redraw everything that shows it."""
        try:
            _, self.report = apply(self.files, self.build, self.cat, self.car.name)
            self.error = None
        except AssertionError as e:
            self.report, self.error = None, str(e)
        self.draw_slots()
        self.draw_compare()
        for label in (BUILD, INSTALL):
            self.buttons[label].setEnabled(self.error is None and not self.build.empty)
        self.buttons[APPLY].setEnabled(self.error is None)
        self.buttons[REMOVE].setEnabled(B.applied_build(self.car) is not None)

    def chosen(self, category):
        """What the slot holds, in a few words."""
        b = self.build
        if category == 'coilovers':
            return self.cat.part('coilovers', b.coilovers['part'])['name'] if b.coilovers else 'As the car came'
        if category == 'anti_roll_bars':
            return self.cat.part(category, b.anti_roll_bars['part'])['name'] if b.anti_roll_bars else 'As the car came'
        if category in ('brake_pads', 'brake_kit'):
            return self.cat.part(category, getattr(b, category))['name'] if getattr(b, category) else 'As the car came'
        if category == 'tyres':
            size = ' / '.join((b.tyre_size or {}).get(a) or 'own size' for a in ('front', 'rear')) if any((b.tyre_size or {}).values()) else ''
            names = ', '.join(self.cat.part('tyres', t)['name'] for t in b.tyres)
            return ', '.join(x for x in (names or size and 'The car\'s own tyre', size) if x) or 'As the car came'
        if category == 'weight':
            return self.cat.part('weight', b.weight)['name']
        return f'{b.power:+g}%' if b.power else 'As the car came'

    def draw_slots(self):
        self.loading = True
        row = max(0, self.slots.currentRow())
        self.slots.clear()
        for c in CATEGORIES:
            self.slots.addItem(f'{getattr(self.cat, c)["title"]}\n    {self.chosen(c)}')
        self.slots.setCurrentRow(row)
        self.loading = False

    # ---------------------------------------------------------------- the parts of a slot

    def show_category(self):
        if self.loading or not self.car:
            return
        c, doc = self.category, getattr(self.cat, self.category)
        self.loading = True
        self.cards.clear()
        self.middle.setCurrentIndex(1 if c == 'power' else 0)
        if c == 'power':
            self.power.setValue(round(self.build.power))
        else:
            parts = ([None] if c in ONE_PART else []) + doc['parts']
            stock = ONE_PART.get(c)
            for p in parts:
                item = QtWidgets.QListWidgetItem(f'As the car came\n    {stock}' if p is None else f'{p["name"]}\n    {p["summary"]}')
                item.setData(QtCore.Qt.UserRole, p and p['id'])
                if c == 'tyres':
                    item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                    item.setCheckState(QtCore.Qt.Checked if p['id'] in self.build.tyres else QtCore.Qt.Unchecked)
                self.cards.addItem(item)
            now = {'coilovers': self.build.coilovers and self.build.coilovers['part'], 'weight': self.build.weight,
                   'anti_roll_bars': self.build.anti_roll_bars and self.build.anti_roll_bars['part'],
                   'brake_pads': self.build.brake_pads, 'brake_kit': self.build.brake_kit,
                   'tyres': (self.build.tyres or [doc['parts'][0]['id']])[0]}[c]
            self.cards.setCurrentRow(next(i for i in range(self.cards.count()) if self.cards.item(i).data(QtCore.Qt.UserRole) == now))
        self.loading = False
        self.draw_detail()

    def card_picked(self, row):
        """A card clicked. In a slot that holds one part, that fits it; tyres are fitted by their tick boxes."""
        if self.loading or row < 0:
            return
        part = self.cards.item(row).data(QtCore.Qt.UserRole)
        if self.category == 'coilovers':
            self.build.coilovers = dict(part=part) if part else None
        elif self.category == 'anti_roll_bars':
            self.build.anti_roll_bars = dict(part=part) if part else None
        elif self.category in ('brake_pads', 'brake_kit'):
            setattr(self.build, self.category, part)
        elif self.category == 'weight':
            self.build.weight = part
        self.refresh()
        self.draw_detail()

    def card_ticked(self, item):
        if self.loading or self.category != 'tyres':
            return
        part, on = item.data(QtCore.Qt.UserRole), item.checkState() == QtCore.Qt.Checked
        tyres = [t for t in self.build.tyres if t != part] + ([part] if on else [])
        self.build.tyres = tyres
        self.cards.setCurrentItem(item)
        self.refresh()
        self.draw_detail()

    def power_moved(self, value):
        if self.loading:
            return
        self.build.power = float(value)
        self.refresh()
        self.draw_detail()

    def suffix_changed(self, s):
        self.build.suffix = s or 'tuned'

    # ---------------------------------------------------------------- the chosen part's numbers

    def draw_detail(self):
        c, doc = self.category, getattr(self.cat, self.category)
        row = self.cards.currentRow()
        part_id = self.cards.item(row).data(QtCore.Qt.UserRole) if c != 'power' and row >= 0 else None
        part = self.cat.part(c, part_id) if part_id else None
        head, rows, note = getattr(self, f'{c}_detail')(doc, part)
        self.detail.setHtml(f'<h3>{esc(head)}</h3><p>{esc(doc["about"])}</p>{table(rows)}' + ''.join(f'<p>{esc(n)}</p>' for n in note))
        self.draw_settings(c, part)

    def coilovers_detail(self, doc, part):
        if part is None:
            return 'As the car came', [], ['The car keeps its own springs, dampers and ride height.']
        rates, basis, fit = wheel_rates(part, self.cat, self.profile, weighed(self.files, self.build, self.cat))
        both = lambda d, unit='': f'{d["front"]:g} front, {d["rear"]:g} rear{unit}'
        wheel = f'{rates["front"] / 1000:.0f} front, {rates["rear"] / 1000:.0f} rear N/mm'
        if basis['kind'] == 'real kit':
            rows = [('Springs', both(basis['springs_n_mm'], ' N/mm')),
                    ('Motion ratios', both(basis['motion_ratio'])),
                    ('Wheel rates', f'{wheel}<br>spring rate × ratio²')]
            if 'lowering_mm' in fit:
                low = fit['lowering_mm']
                rows.append(('Lowering range', f'{low["front"][0]}–{low["front"][1]} mm front, {low["rear"][0]}–{low["rear"][1]} mm rear'))
            if 'bump_travel_mm' in fit:
                rows.append(('Extra bump travel', both(fit['bump_travel_mm'], ' mm')))
        else:
            rows = [('Ride frequency', f'{basis["frequency_hz"]:g} Hz, averaged over both axles'),
                    ('Wheel rates', f'{wheel}<br>the car\'s own, × {basis["scale"]:.2f}')]
        rows += [(esc(a['label']), f'{a["clicks"]} clicks in the pit menu') for a in part['adjusters']]
        rows.append(('Click range', 'low-speed ×{} to ×{}, high-speed ×{} to ×{} of the baseline'.format(*doc['click_span']['slow'], *doc['click_span']['fast'])))
        return part['name'], rows, ['Damping keeps the share of critical damping the car came with, on the new springs. '
                                    f'A kit of this kind has camber top mounts: {part["camber_mounts"]}. '
                                    + (f'On front struts they open the pit menu to {doc["camber_mounts"]["front"]["most_negative_deg"]:g} degrees of '
                                       'camber if it did not reach that far; the rear range stays the car\'s own.'
                                       if 'front' in part['camber_mounts'] else 'The car keeps the camber range it has.')]

    def anti_roll_bars_detail(self, doc, part):
        if part is None:
            return 'As the car came', [], ['The car keeps its own anti-roll bars.']
        own, rows = bars(self.files), []
        for axle in ('front', 'rear'):
            holes, basis = bar_holes(part, self.profile, axle)
            name, n = axle.capitalize(), len(holes)
            if basis['kind'] == 'real bar':
                stock = self.profile.get('anti_roll_bars')
                rows += [(f'{name} bar', esc(basis['bar']) + (f'<br>stock: {esc(stock[axle])}' if stock else '')),
                         (f'{name} stiffness', ', '.join(f'{100 * (h - 1):+.0f}%' for h in holes) + ' over the stock bar, hole by hole')]
            else:
                rows.append((f'{name} stiffness', f"{100 * (holes[0] - 1):+.0f}% to {100 * (holes[-1] - 1):+.0f}% over the car's own bar, in {n} holes"))
            if own[axle]:
                rows.append((f'{name}, on this car', f'{own[axle] / 1000:g} → {own[axle] * holes[0] / 1000:.1f}'
                             + (f' to {own[axle] * holes[-1] / 1000:.1f}' if n > 1 else '') + ' N/mm'))
            else:
                rows.append((f'{name}, on this car', 'the car has no bar here, so none is fitted'))
        return part['name'], rows, ['Either end can be left as the car came, to move the balance: a stiffer rear bar alone makes '
                                    'the car turn more, a stiffer front bar alone less. The pit menu takes equal steps, so holes '
                                    'between the softest and the stiffest are spread evenly.']

    def heat_note(self):
        """Whether the game heats this car's brakes, which is where a pad's range and a kit's bigger discs would count."""
        has = 'brakes.ini' in self.files and 'TEMPS_FRONT' in ini(text(self.files, 'brakes.ini'))
        return ('This car\'s brakes heat up in the game. How they fade is left as the car came.' if has else
                'This car\'s brakes do not heat up in the game, so they never fade there, whatever is fitted.')

    def brake_pads_detail(self, doc, part):
        if part is None:
            return 'As the car came', [], ['The car keeps the pads it came with.']
        own, bite = brakes(self.files), pad_bite(part, self.cat)
        lo, hi = part['temperature_c']['value']
        rows = [('Friction', f'{part["friction"]["value"]:g}, against about {doc["stock"]["friction"]["value"]:g} for a road pad'),
                ('Brake torque', f'{100 * (bite - 1):+.0f}% at the same push on the pedal'),
                ('Works from', f'{lo} to {hi} °C'),
                ('On this car', f'{own["front"]:.0f} → {own["front"] * bite:.0f} Nm at each front wheel, '
                                f'{own["rear"]:.0f} → {own["rear"] * bite:.0f} Nm at each rear')]
        return part['name'], rows, ['The same pad goes on both axles, so the front-to-rear balance stays where it is. '
                                    'More torque only shortens a stop while the tyres have grip to spare; past that the '
                                    'wheels lock, or the ABS steps in.', self.heat_note()]

    def brake_kit_detail(self, doc, part):
        if part is None:
            return 'As the car came', [], ['The car keeps its own calipers and discs.']
        own, (by, basis), rows = brakes(self.files), kit_torque(part, self.profile), []

        def sizes(end):
            disc, pistons = end['disc_mm'], ', '.join(f'{d:g}' for d in end['pistons_mm'])
            return f'{esc(end["caliper"])}, {pistons} mm, on a {disc[0]:g} × {disc[1]:g} mm disc'

        if basis['kind'] == 'real kit':
            fit, stock = part['fitments'][self.profile['platform']], self.profile['brakes']
            for axle in ('front', 'rear'):
                rows += [(axle.capitalize(), f'{sizes(fit[axle])}<br>stock: {sizes(stock[axle])}'),
                         (f'{axle.capitalize()} brake torque', f'{100 * (by[axle] - 1):+.0f}% with the pads left alone<br>'
                                                               f'{brake_reach(fit[axle]) / 1e3:.0f} against {brake_reach(stock[axle]) / 1e3:.0f} cm³ '
                                                               'of piston area × pad radius')]
        else:
            rows.append(('Brake torque', 'taken to match the car\'s own brakes: the catalogue has no caliper and disc sizes for this kit on this car'))
        front, rear = own['front'] * by['front'], own['rear'] * by['rear']
        rows += [('On this car', f'{own["front"]:.0f} → {front:.0f} Nm at each front wheel, {own["rear"]:.0f} → {rear:.0f} Nm at each rear'),
                 ('Braking at the front', f'{100 * own["share"]:.1f}% → {100 * front / (front + rear):.1f}%')]
        return part['name'], rows, ['Pads are chosen in their own slot and work with either the car\'s brakes or the kit.', self.heat_note()]

    def tyres_detail(self, doc, part):
        cars = compounds(text(self.files, 'tyres.ini'))
        g = part['grip']
        rows = [('Treadwear', f'{part["treadwear"]["value"]:g}'),
                ('Tread depth', f'{part["tread_mm"]["value"]:g} mm'),
                ('Hot pressure', f'{part["hot_pressure_psi"]["value"]:g} psi'),
                ('Grip', f'{g["scale"]:.2f} × a {esc(doc["classes"][g["class"]]["name"])}'),
                ('When hot', f'loses {100 * part["heat_fade"]["value"]:.1f}% of its grip above its window'),
                ('Wear', f'{part["wear_rate"]["value"]:g} × the reference compound\'s')]
        try:
            ref, factor = reference(part, cars, self.cat, self.profile)
            made = [size_made(part, ref['width'][a], ref['radius'][a], tyre_size(self.profile, ref, a)) or 'not listed' for a in ('front', 'rear')]
            rows += [('On this car', f'the car\'s {esc(ref["name"])} compound with {100 * (factor - 1):+.1f}% grip'),
                     ('Made in the car\'s own size', f'{made[0]} front, {made[1]} rear')]
            note = []
        except AssertionError as e:
            note = [str(e)]
        return part['name'], rows, note + ['Tick a tyre to fit it. The car starts on the first one ticked, and the tyres it came '
                                           'with stay selectable in the pits.',
                                           'A size typed below goes on every tyre ticked, or on the car\'s own tyre if none is. Extra width '
                                           'adds a little grip, worked out from how the tyre\'s own grip falls with load: an estimate.']

    def weight_detail(self, doc, part):
        pct, mass = part['percent']['value'], Car.read(self.files).mass
        rows = [('Change', f'{pct:+g}% of the car\'s mass'),
                ('On this car', f'{mass:.0f} → {round(mass * (1 + pct / 100))} kg with driver')]
        return part['name'], rows, [part['summary'] + '.']

    def power_detail(self, doc, part):
        rows = [(f'{g["percent"]:+g}%', esc(g['label'])) for g in doc['guide']]
        b = self.report and (self.report['before']['power_kw'] / HP, self.report['after']['power_kw'] / HP)
        self.power_label.setText(f'<h3>{self.build.power:+g}%</h3>' + (f'{b[0]:.0f} → {b[1]:.0f} hp at the wheels' if b else ''))
        return 'Power', rows, ['A rough guide to what each figure stands for.']

    def draw_settings(self, category, part):
        """The fitted coilovers' springs, ride height and clicks, or the fitted bars' holes. These rows only exist for the
        part that is on the car."""
        while self.form.rowCount():
            self.form.removeRow(0)
        if category == 'tyres':
            return self.draw_tyre_sizes()
        c = getattr(self.build, category, None) if category in ('coilovers', 'anti_roll_bars') else None
        on = bool(part and c and c['part'] == part['id'])
        self.settings.setVisible(on)
        if not on:
            return
        if category == 'anti_roll_bars':
            at = list(c.get('holes') or [0, 0])

            def hole(i):
                def changed(v):
                    at[i] = v - 1 if v else None
                    c['holes'] = at
                    self.refresh()
                return changed

            for i, axle in enumerate(('front', 'rear')):
                n = len(bar_holes(part, self.profile, axle)[0])
                s = QtWidgets.QSpinBox(minimum=0, maximum=n, prefix='hole ', suffix=f' of {n}, 1 the softest')
                s.setSpecialValueText("the car's own bar")
                s.setValue(0 if at[i] is None else at[i] + 1)
                s.valueChanged.connect(hole(i))
                self.form.addRow(f'{axle.capitalize()} bar', s)
            return
        heights, clicks = list(c.get('ride_height_mm') or [0, 0]), {**default_clicks(part), **(c.get('clicks') or {})}

        def spin(value, lo, hi, suffix, changed):
            s = QtWidgets.QSpinBox(minimum=lo, maximum=hi, value=int(value), suffix=suffix)
            s.valueChanged.connect(changed)
            return s

        def height(i):
            def changed(v):
                heights[i] = v
                c['ride_height_mm'] = heights
                self.refresh()
            return changed

        def click(name):
            def changed(v):
                clicks[name] = v
                c['clicks'] = clicks
                self.refresh()
            return changed

        choice = spring_choice(part, self.cat, self.profile, weighed(self.files, self.build, self.cat))
        key = SPRING_KEYS[choice['given']]
        springs = list(c.get(key) or [None, None])

        def spring(i, kit):
            def changed(v):
                springs[i] = None if v == kit else v
                for k in SPRING_KEYS.values():      # a build from another car may give its springs the other way
                    c.pop(k, None)
                if any(springs):
                    c[key] = springs
                self.refresh()
            return changed

        for i, axle in enumerate(('front', 'rear')):
            kit, (lo, hi) = round(choice['kit'][axle], 1), choice['usual'][axle]
            s = QtWidgets.QDoubleSpinBox(minimum=SPRING_LIMITS[0], maximum=SPRING_LIMITS[1], decimals=1, singleStep=5,
                                         suffix=f' N/mm, usually {lo} to {hi}')
            s.setKeyboardTracking(False)        # taken when typing is done, not at every digit
            s.setValue(springs[i] or kit)
            s.setToolTip(f'The kit\'s own is {kit:g} N/mm.' + ('' if choice['given'] == 'spring' else
                         ' This is the rate at the wheel: the catalogue has no motion ratios for this car, so a spring\'s own rate cannot be worked from.'))
            s.valueChanged.connect(spring(i, kit))
            self.form.addRow(f'{axle.capitalize()} spring' if choice['given'] == 'spring' else f'{axle.capitalize()} wheel rate', s)
        for i, axle in enumerate(('front', 'rear')):
            self.form.addRow(f'Ride height, {axle}', spin(heights[i], *HEIGHT_RANGE, ' mm from where it sits', height(i)))
        for a in part['adjusters']:
            self.form.addRow(f'{a["label"]}, of {a["clicks"]}', spin(clicks[a['id']], 0, a['clicks'], ' clicks from full soft', click(a['id'])))

    def draw_tyre_sizes(self):
        """Two boxes to type a size in, for every tyre of the build. What is typed is taken on Enter or on leaving
        the box, and the boxes are not redrawn then, so the next one can be tabbed to."""
        self.settings.setVisible(True)
        t = text(self.files, 'tyres.ini')
        now = int(num(ini(t).get('COMPOUND_DEFAULT', {}).get('INDEX')))
        cars = compounds(t)
        ref = next((c for c in cars if c['index'] == now), cars[0])

        def typed(axle, box):
            def done():
                size = {**(self.build.tyre_size or {}), axle: box.text().strip() or None}
                size = size if any(size.values()) else None
                if size != self.build.tyre_size:
                    self.build.tyre_size = size
                    self.refresh()
            return done

        for axle, sec in AXLES:
            box = QtWidgets.QLineEdit((self.build.tyre_size or {}).get(axle) or '')
            try:
                own = sizes.own_size(ini(t)[sec + ref['suffix']], tyre_size(self.profile, ref, axle)).text
            except AssertionError:
                own = 'the car\'s own size'
            box.setPlaceholderText(f'{own} as the car came; type another, like 265/35R18')
            box.editingFinished.connect(typed(axle, box))
            self.form.addRow(f'{axle.capitalize()} size', box)

    # ---------------------------------------------------------------- before and after

    def draw_compare(self):
        if self.error:
            return self.compare.setHtml(f'<p style="color:#c4622d"><b>This build cannot be made:</b> {esc(self.error)}</p>')
        a, b = self.report['before'], self.report['after']

        def row(label, x, y, unit, places=0):
            moved = abs(y - x) >= 0.5 * 10 ** -places
            change = f'<span style="color:#2e7bd6">{y - x:+.{places}f}</span>' if moved else ''
            return (label, f'{x:.{places}f}', f'{y:.{places}f} {unit}', change)

        rows = [row('Mass with driver', a['mass'], b['mass'], 'kg'),
                row('Power at the wheels', a['power_kw'] / HP, b['power_kw'] / HP, 'hp'),
                row('Weight to power', a['mass'] * HP / a['power_kw'], b['mass'] * HP / b['power_kw'], 'kg/hp', 2)]
        for axle in ('front', 'rear'):
            x, y, name = a[axle], b[axle], axle.capitalize()
            rows += [row(f'{name} wheel rate', x['rate'] / 1000, y['rate'] / 1000, 'N/mm', 1),
                     row(f'{name} ride frequency', x['frequency'], y['frequency'], 'Hz', 2),
                     row(f'{name} ride height', x['height_mm'], y['height_mm'], 'mm against design'),
                     row(f'{name} travel to the stops', x['bump_left_mm'], y['bump_left_mm'], 'mm at rest'),
                     row(f'{name} anti-roll bar', a['arb'][axle] / 1000, b['arb'][axle] / 1000, 'N/mm', 1),
                     row(f'{name} tyre radius', a['tyre'][axle]['radius_mm'], b['tyre'][axle]['radius_mm'], 'mm', 1)]
            if a['tyre'][axle]['grip'] and b['tyre'][axle]['grip']:
                rows.append(row(f'{name} tyre grip', a['tyre'][axle]['grip'], b['tyre'][axle]['grip'], 'sideways, at rest', 3))
        rows.append(row('Roll stiffness at the front', 100 * a['roll_front_share'], 100 * b['roll_front_share'], '% of the car\'s'))
        rows += [row(f'{axle.capitalize()} brake torque', a['brakes'][axle], b['brakes'][axle], 'Nm at each wheel') for axle in ('front', 'rear')]
        rows.append(row('Braking at the front', 100 * a['brakes']['share'], 100 * b['brakes']['share'], '% of the car\'s', 1))
        cells = ''.join('<tr>' + ''.join(f'<td style="padding:2px 16px 2px 0">{c}</td>' for c in r) + '</tr>' for r in rows)
        head = '<tr>' + ''.join(f'<td style="padding:2px 16px 2px 0"><b>{h}</b></td>' for h in ('', 'Before', 'After', 'Change')) + '</tr>'
        tyres = ', '.join(esc(n) + (' (fitted)' if i == b['default_compound'] else '') for i, n in enumerate(b['compounds']))
        did = B.describe(self.report) if self.report['parts'] else 'Nothing is chosen yet: the car is as it came.'
        self.compare.setHtml(f'<table cellspacing="0">{head}{cells}</table><p><b>Tyres:</b> {tyres}</p>'
                             f'<p style="white-space:pre-wrap">{esc(did)}</p>'
                             '<p style="color:#8a8f98">Worked out from the car\'s files, not measured. To check a build on '
                             'track, record a lap before and after and compare them with aero-kit\'s telemetry command.</p>')

    # ---------------------------------------------------------------- the buttons

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, LOAD, '', 'Build settings (*.json)')
        if path:
            self.build = Build.load(path)
            self.suffix.setText(self.build.suffix)
            self.refresh()
            self.show_category()

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, SAVE, 'parts_build.json', 'Build settings (*.json)')
        if path:
            self.build.save(path)
            self.say(f'saved {path}')

    def preview(self):
        dst, report = B.build(self.car, self.build, self.build_dir, say=self.say)
        self.say(f'built {dst}')
        return dst

    def install(self):
        new = self.car.parent / B.output_name(self.car, self.build)
        ask = f'Make {new.name} and put it in the game next to {self.car.name}?' + (' The one already there is replaced.' if new.exists() else '')
        if QtWidgets.QMessageBox.question(self, INSTALL, ask) != QtWidgets.QMessageBox.Yes:
            return
        self.say(f'installed {B.install(self.preview(), self.car.parent)}')

    def modify(self):
        ask = (f'Change {self.car.name} itself? Its original files are kept inside the car folder, so this can be undone, '
               'and anything another of these tools did to the car is made again on top.')
        if QtWidgets.QMessageBox.question(self, APPLY, ask) != QtWidgets.QMessageBox.Yes:
            return
        _, report = B.apply_in_place(self.car, self.build, say=self.say)
        self.say(f'{self.car.name} now carries: ' + (', '.join(report['parts']) or 'no parts'))
        self.refresh()

    def undo(self):
        if QtWidgets.QMessageBox.question(self, REMOVE, f'Take the parts off {self.car.name}?') != QtWidgets.QMessageBox.Yes:
            return
        self.say('parts removed' if B.revert(self.car) else 'this car had no parts fitted')
        self.refresh()


def selftest(win, app, out):
    """Drive the window by itself: pick a part in every slot, check the car it shows, build it, and save pictures."""
    def go():
        try:
            def pick(category, part=None):
                win.slots.setCurrentRow(CATEGORIES.index(category))
                for i in range(win.cards.count()):
                    if part and win.cards.item(i).data(QtCore.Qt.UserRole) == part:
                        if category == 'tyres':
                            win.cards.item(i).setCheckState(QtCore.Qt.Checked)
                        else:
                            win.cards.setCurrentRow(i)
                app.processEvents()
                win.grab().save(str(out / f'{category}.png'))

            out.mkdir(parents=True, exist_ok=True)
            assert win.report and not win.report['parts'], 'a car opens with nothing fitted'
            pick('coilovers', 'clubsport')
            box = lambda i: win.form.itemAt(i, QtWidgets.QFormLayout.FieldRole).widget()
            box(0).setValue(130)
            box(1).setValue(150)
            box(1).setValue(120)        # back to the kit's own
            box(2).setValue(-10)
            pick('coilovers')
            pick('anti_roll_bars', win.cat.anti_roll_bars['parts'][0]['id'])
            win.form.itemAt(1, QtWidgets.QFormLayout.FieldRole).widget().setValue(2)
            pick('anti_roll_bars')
            pick('brake_pads', 'track')
            pick('brake_kit', 'six-four')
            pick('tyres', 'yokohama-advan-a052')
            for i, size in enumerate(('265/35 r19', '295/30R19')):
                box = win.form.itemAt(i, QtWidgets.QFormLayout.FieldRole).widget()
                box.setText(size)
                box.editingFinished.emit()
            assert win.error is None and [x['size'] for x in win.report['parts']['tyres'][0]['resized'].values()] == ['265/35R19', '295/30R19']
            pick('tyres')
            pick('weight', 'gutted')
            pick('power')
            win.power.setValue(10)
            pick('power')
            b, r = win.build, win.report
            assert (b.coilovers['part'], b.coilovers['ride_height_mm'], b.tyres, b.weight, b.power) == \
                ('clubsport', [-10, 0], ['yokohama-advan-a052'], 'gutted', 10.0), b
            assert b.coilovers['springs_n_mm'] == [130, None], b
            assert b.anti_roll_bars['holes'] == [0, 1], b
            assert (b.brake_pads, b.brake_kit) == ('track', 'six-four'), b
            assert set(r['parts']) == {'coilovers', 'anti_roll_bars', 'brakes', 'tyres', 'weight', 'power'} and win.error is None
            assert r['after']['brakes']['front'] > r['before']['brakes']['front'], 'the pads add more than the kit takes'
            assert r['after']['front']['height_mm'] == r['before']['front']['height_mm'] - 10 or \
                abs(r['after']['front']['height_mm'] - r['before']['front']['height_mm'] + 10) < 0.1
            dst = win.preview()
            assert (dst / B.SAVED).is_file()
            original, win.build = win.car, Build()
            win.open_car(dst)           # the car just built: its original opens instead, with its build
            assert win.car == original and win.build == b and win.build is not b, (win.car, win.build)
            assert f'{dst.name} was built here from {original.name}' in win.log.toPlainText()
            assert win.report['parts'] and win.report['before']['mass'] == r['before']['mass'], 'worked out from the car as it came'
            print('selftest ok:', dst)
            app.exit(0)
        except Exception:
            traceback.print_exc()
            app.exit(1)
    QtCore.QTimer.singleShot(200, go)


def run(car, build, build_dir, selftest_out=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    win = Window(build, build_dir)
    win.show()
    if car:
        win.guarded(lambda: win.open_car(car))
    else:
        QtCore.QTimer.singleShot(0, win.pick_car)
    if selftest_out:
        selftest(win, app, Path(selftest_out))
    return app.exec()
