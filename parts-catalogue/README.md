# parts-catalogue

A modding shop for Assetto Corsa cars. You pick parts from a catalogue, and the tool writes what they do into the car's data files: either as a new car folder (`<car>_tuned`) that Content Manager nests under the original, or on the car folder itself with its original files kept for undo.

The catalogue holds real-world numbers, never values for the game's files. A spring is 110 N/mm with the document it was published in; what that makes the car's wheel rate is worked out from the car when the part is fitted. That is what lets one catalogue work on any car.

Early version. Nothing has been driven in the game yet; see Known limits.

## What it fits

| Slot | Choices | Where the numbers come from |
|---|---|---|
| Coilovers | Street, Clubsport, Track | On a car the catalogue has a fitment for, a real kit's springs. On any other car, the car's own wheel rates scaled to the tier's ride frequency. Either spring can be changed. |
| Anti-roll bars | Street, Track; either end can stay stock | On a car the catalogue has a fitment for, each hole is as much stiffer than the stock bar as the real bar's maker says. On any other car, the car's own bars scaled by the tier's figures. |
| Brake pads | Fast road, Track, Race | The pad's published friction over an estimate of a road pad's. Brake torque goes up in step. |
| Big brake kit | 4-piston front and 2-piston rear; 6-piston front and 4-piston rear | On a car the catalogue has a fitment for, the kit's pistons and discs against the car's own. Otherwise it is taken to match the car's own brakes, so it changes nothing. |
| Tyres | Yokohama Advan A052, Advan Neova AD09 | The car's own nearest compound, with its grip scaled by the gap published back-to-back tests found. |
| Weight | Full interior, Clubsport (-6%), Gutted (-13%) | A flat share of the car's mass. An estimate. |
| Power | A percentage, -20 to +50 | The whole torque curve scaled. |

Three cars have real coilover springs so far, given front / rear in N/mm:

| Tier | BMW M3 E90/E92/E93 | BMW M3 E46 | Renault Megane III RS |
|---|---|---|---|
| Street | 60 / 120, Öhlins Road & Track | 70 / 110, Öhlins Road & Track | 70 / 70, Nitron R1 road |
| Clubsport | 110 / 120, KW Clubsport 2-way | 100 / 120, Nitron R3 dual purpose | 90 / 70, Nitron R1 track |
| Track | 140 / 200, Öhlins Advanced Trackday TTX | 120 / 160, Öhlins Dedicated Track | 110 / 83, Nitron R1 full race |

Under a fitted kit, the shop has a box for each spring, with the range usual for the tier beside it:

| Tier | Usual range, as a share of the kit's own spring |
|---|---|
| Street | 80% to 120% |
| Clubsport | 80% to 125% |
| Track | 80% to 130% |

A rate outside the range is fitted all the same, with a note. On a car whose motion ratios the catalogue does not have, the boxes take the rate at the wheel instead.

Anti-roll bars for the same car, as a percentage over the stock bar, hole by hole:

| Tier | Front | Rear | Taken from |
|---|---|---|---|
| Street | +36, +45, +59% | +21, +35% | 034Motorsport Dynamic+ |
| Track | +52, +73, +96, +124% | +56, +74, +92% | Hotchkis Sport |

Brake pads, on any car, against a road pad taken as 0.40:

| Tier | Friction | Brake torque | Taken from |
|---|---|---|---|
| Fast road | 0.41 | +2% | Ferodo DS2500 |
| Track | 0.46 | +15% | Ferodo DS1.11 |
| Race | 0.48 | +20% | Ferodo DSUNO |

The 6-piston front, 4-piston rear kit on the M3, with the pads left alone:

| | Stock | Kit | Brake torque |
|---|---|---|---|
| Front | 1 piston of 60 mm, 360 × 30 mm disc | 6 pistons of 27, 31.8 and 38.1 mm, 372 × 34 mm disc | -7% |
| Rear | 1 piston of 46 mm, 350 × 24 mm disc | 4 pistons of 28.6 and 34 mm, 340 × 28 mm disc | -3% |

The kit is AP Racing's Radi-CAL competition kit as Essex sells it for the car. It gives up a little torque by design: its maker sizes the pistons to stay close to the stock car. More bite comes from the pads.

The 4-piston front, 2-piston rear kit has no real kit's sizes behind it on any car yet, the M3 included. It is there for other cars' parts lists and changes nothing in the game.

Each coilover tier also gives the pit menu the damper adjusters a kit of its kind has: rebound on Street; rebound and compression on Clubsport; rebound, low-speed and high-speed compression on Track. All three add ride height.

## Use

From the repo root, after the setup in the top-level README.

Open the shop on a car:

```powershell
.venv\Scripts\python.exe -m acparts "C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\cars\bmw_m3_e92_s1"
```

Change the path to match where your game is installed.

Pick a slot on the left, a part in the middle, and read its numbers on the right. Which real product a number was taken from, where it was published and how far to trust it are in the catalogue files, not in the shop. The table underneath shows the car before and after. Then choose where the build goes (see the next section). The choices can be saved to a JSON file and loaded again, on this car or another.

Opening a car shows what is already on it:

- A car changed in place opens with the parts it carries.
- A car built as a new folder is not opened itself. Its original opens instead, with the build it was made from loaded, so a change starts from the car as it came. The original is looked for beside the built car and in the game's cars folder.

Build without the shop, from a saved file:

```powershell
.venv\Scripts\python.exe -m acparts "C:\...\content\cars\bmw_m3_e92_s1" --build --parts my_build.json
```

- Without `--install` it only builds into `parts-catalogue\build\`.
- `--install` copies the built car next to the source car. An existing folder is only replaced if this tool created it (it contains `.acparts_generated`).
- `--in-place` puts the parts on the car folder itself; `--revert` takes them off.
- `--list` prints what the catalogue holds.

A build file looks like this; anything left out stays as the car came:

```json
{
  "coilovers": {"part": "clubsport", "ride_height_mm": [-10, -10], "clicks": {"rebound": 9}},
  "anti_roll_bars": {"part": "track", "holes": [null, 2]},
  "brake_pads": "track",
  "brake_kit": "six-four",
  "tyres": ["yokohama-advan-a052"],
  "tyre_size": {"front": "265/35R19", "rear": "295/30R19"},
  "weight": "clubsport",
  "power": 5,
  "suffix": "tuned"
}
```

To fit other springs than the kit's, add `"springs_n_mm": [130, null]` to `coilovers`, front then rear; `null` keeps the kit's own. On a car whose motion ratios the catalogue does not have, use `"wheel_rates_n_mm"` instead. The tool says which one a car needs.

Anti-roll bar holes are given front then rear and counted from the softest, which is 0. `null` leaves that end with the bar the car came with.

Tests (most use a made-up car and need no game; the rest use the BMW from the game install and skip without it):

```powershell
.venv\Scripts\python.exe -m pytest parts-catalogue
```

## New car or in place

| | New car | In place |
|---|---|---|
| The original car | Not touched | Its data and showroom card are rewritten |
| Undo | Delete the new folder | "Undo modification" in the shop, or `--revert` |
| Online, and setups saved for the car | The new car is a different car | Still the same car by name, but its data no longer matches anyone else's |
| With aero-kit on the same car | The new car starts from the original, without the aero | Both stay on the car; the aero is worked out again for the car the parts leave |

Changes in place go through the backup every tool here shares (`acrhd.layers`), so the parts and an aero kit can be put on, changed and taken off in any order.

## How each part is worked out

**Order.** Weight, tyres, coilovers, anti-roll bars, brakes, power, always from the car's original files. Coilovers come after weight because ride height and damping are set for the car as it will weigh.

**Coilovers.**
- Wheel rate is spring rate × motion ratio², with the ratios from the car's profile in the catalogue.
- A car whose stock spring is progressive is read at the height it sits at, not at the spring's free length. The kit's springs are linear.
- A kit with camber top mounts (Clubsport and Track) opens the pit menu's front camber to -3.5° on a car with front struts. The camber the car starts on, a range that already reaches further, and the rear are left alone.
- The car is put back at the height it sat at, then moved by the ride-height setting.
- The stops move with the damper, and a kit whose maker publishes extra bump travel gets it.
- Each damper setting keeps the share of critical damping the car came with.
- An adjuster's clicks run in equal steps either side of that baseline, as the game's pit menu requires.

**Anti-roll bars.**
- Each bar is the car's own bar multiplied by the figure for the hole it is on.
- The pit menu gets one step per hole. It takes equal steps, so holes between the softest and the stiffest are spread evenly.
- The shop shows the front axle's share of roll stiffness, springs and bars together, before and after. That is the number to watch for balance: stiffer front springs raise it (more understeer), a stiffer rear bar lowers it.

**Brakes.**
- The game gives each front wheel the car's brake torque times its front share, and each rear wheel the rest. Pads and kit change those two numbers and nothing else.
- A pad multiplies both axles' torque by its friction over a road pad's, so the balance stays where it is.
- A kit multiplies each axle's torque by its piston area times pad radius over the stock brakes', so the balance moves a little. Pad radius is the disc's radius less half the pad's height, since no maker publishes it.
- If the car's pit menu has a brake balance entry, the new balance is put on one of its steps and the entry is moved to reach it, because the game holds the balance inside that entry.
- Brake heat is not touched. Most of the game's cars, the M3 included, have none.

**Tyres.** A new compound is added beside the car's own, so the originals stay selectable in the pits. It is a copy of the nearest compound with its grip numbers scaled, and its tables of grip against load too on a car that uses them. A tyre known to go off when hot gets its own grip-against-temperature table, and one that wears fast gets its own wear table. Each tyre gets its maker's hot pressure target and a cold pressure to match, and its stiffness follows the pressure. On a car with the patch's second heat model, a tyre core that loses heat to the air faster than the patch's own example is held to that example. On a car whose tyres are known to run cooler than real ones, which so far is the E46 M3, the new tyres make more heat (`tyre_heat` in the car's file). Tyre warmers the car sets cooler than the first new tyre's best temperature are raised to it.

**Tyre sizes.** Type any size for either end, like `265/35R18`, or `265/645R18` for a race tyre sized by its diameter. It goes on every tyre of the build, or on a copy of the car's own tyre if the build has none.
- Width, rolling radius, rim and wheel inertia follow from the size. A smaller radius lowers the car and shortens its gearing.
- A wider tyre grips as the narrower one did at a smaller load, so what it gains comes from how the tyre's own grip falls as load rises. The load is divided by the width ratio to the power 0.73, measured on 262 of the game's compounds that are wider at the rear than the front (the middle half lie between 0.44 and 1.08).
- On the E46 M3, going from 225 to 265 at the front is worth about 1.7% more grip.

**Weight.** Total mass only. Weight distribution and centre-of-gravity height are left alone.

**Power.** Every torque value in the car's power curve is scaled. The clutch limit is raised with it, so the extra torque does not make it slip.

**Showroom card.** Power, torque, weight and the two curves in `ui_car.json` are brought into line.

## Adding to the catalogue

The catalogue is the JSON in `catalogue\`:

- `coilovers.json`, `anti_roll_bars.json`, `brake_pads.json`, `brake_kit.json`, `tyres.json`, `weight.json`, `power.json`: the parts.
- `cars\<platform>.json`: what is known about a car: which folder names it goes by, its motion ratios, its stock calipers and discs, and which class of real tyre each of its compounds stands for.

Every number that can be doubted carries a `source` (a key into that file's `sources`) and a `confidence`: `high` for a maker's own document, `medium` for a dealer's listing or several owners agreeing, `low` for a single report, `estimate` for this tool's own. A file that breaks this does not load.

To give another car real coilover springs, add its platform file with its motion ratios, then a `fitments` entry under each tier in `coilovers.json`. Real anti-roll bars need only a `fitments` entry under each tier in `anti_roll_bars.json`. A real brake kit needs the car's stock calipers and discs in its platform file and a `fitments` entry under the kit in `brake_kit.json`.

## Known limits

- **Not driven yet.** The files are written the way the game's own cars write them, and the numbers are checked by tests, but no build has been loaded in the game.
- **The Megane's motion ratios are estimates.** None is published. The front (0.92) comes from the strut positions in the game's car; the rear (0.9) has nothing behind it, and at 0.8 or 1.0 the rear would be 21% softer or 23% stiffer. Its spring rates are a dealer's listing of what the maker recommends.
- **The ranges for spring rates are estimates**, not any maker's limits.
- **A derived kit can be softer than the car.** On a car with no real springs in the catalogue that is already stiff, a tier's ride frequency can be below its own. The shop says so; give it stiffer springs.
- **Motion ratios for the E9x M3 are community figures.** No BMW or vendor document was found. The rear is somewhere between 0.56 and 0.62.
- **The E9x M3's Street and Clubsport kits share a rear spring**, because both real kits use 120 N/mm there. On the already-stiffened S1 that is softer at the rear than the car as shipped.
- **Bars alone do not bring the M3's balance back after the Clubsport springs.** The S1 has 63% of its roll stiffness at the front; the Clubsport springs make that 73%, and the stiffest rear Track bar with the front left stock brings it to 68%.
- **The roll-stiffness share assumes how the game applies a bar**: its rate times the difference in height between the two wheels, pushed on each. That is how the game's physics is understood to work, not something measured here.
- **A road pad's friction is an estimate.** Every pad's gain is its friction over 0.40, and no figure is published for BMW's own pad. The three tiers are all Ferodo's so they compare with each other; Hawk's charts put its own track pads near 0.6.
- **A brake kit does little in the game.** Its real gain is heat, and most cars' brakes do not heat up there. On the M3 the 6-piston kit on its own lowers brake torque slightly; fit pads with it. On every other car, and for the 4-piston kit everywhere, a kit changes no numbers at all.
- **Whether more brake torque shortens a stop depends on the car.** It does only while the tyres have grip to spare. The shop shows the torque, not how much of it the tyres can use.
- **Damper forces are estimated.** No maker publishes force curves for these kits on this car. The baseline is the car's own damping; published plots from Öhlins and MCS dampers on other cars sit close to it.
- **What extra width is worth is an estimate.** It is the average of how the game's own cars treat wider rear tyres, which vary a lot (see How each part is worked out). Heat, wear, vertical stiffness and track width are left as they were, whether the size fits the car's rims and arches is not checked, and the wheels look the same in the game.
- **`HUB_MASS` is read as one wheel's unsprung mass.** That is how the game's race cars read; if a car means an axle pair by it, ride frequencies show about 5% high.
- **The E46 M3's tyre heat is an estimate.** It is set from temperatures read off the screen after two laps in one set of conditions, and from the range a maker gives for another semi-slick. No window is published for the A052.
- **The camber range is one maker's figure for one car.** -3.5° is what Vorshlag's plates are listed at on the E46 M3; the same is used on every car with front struts.
- **Progressive springs rest on an assumption.** Neither the game nor the Custom Shaders Patch documents how `PROGRESSIVE_SPRING_RATE` and `FIX_PROGRESSIVE_RATE` turn into force; the comments in `car.py` say how they are read here.
- **The E46 M3's figures are mixed.** Its Street springs are from the maker's own document, its Clubsport and Track springs from dealers' listings, and its motion ratios from an owners' setup sheet. The grip of its stock Kumho V730 is a low-confidence figure.
- **No telemetry in the shop.** To check a build on track, record a lap before and after and compare them with aero-kit's telemetry command.
