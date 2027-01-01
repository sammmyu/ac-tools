# aero-kit

Fits a rear wing, a front splitter, canards and a flat floor with a rear diffuser to an Assetto Corsa car and gives them matching aero physics. The parts are generated to fit the car's own bodywork, and the result is either a new car folder (`<car>_aero`) that Content Manager nests under the original the way it does the Kunos S1 cars, or the same car folder changed in place with its original files kept for undo.

Early version: built against one car (BMW M3 E92 Step1) and trial-built on a few others. Nothing has been checked in the game yet; see Known limits.

## Use

From the repo root, after the setup in the top-level README.

Open the editor on a car:

```powershell
.venv\Scripts\python.exe -m acaero "C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\cars\bmw_m3_e92_s1"
```

Change the path to match where your game is installed.

Move the sliders, watch the parts and the aero balance update, then choose where the kit goes (see the next section). Kit settings can be saved to a JSON file and loaded again.

Build without the editor:

```powershell
.venv\Scripts\python.exe -m acaero "C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\cars\bmw_m3_e92_s1" --build
```

- `--kit my_kit.json` uses saved settings instead of the defaults.
- Without `--install` it only builds into `aero-kit\build\` and renders pictures into `build\previews\`.
- `--install` copies the built car next to the source car. An existing folder is only replaced if this tool created it (it contains `.acaero_generated`).
- `--no-previews` skips the pictures. They need GPU OpenGL and are skipped automatically where it is missing, for example over Remote Desktop.
- `--update-pictures` with `--install` or `--in-place` has Content Manager redraw the car's preview pictures; see Preview pictures.

Tests (they use the BMW from the game install and skip without it; the game is found through Steam, or set `AC_ROOT` to the `assettocorsa` folder; set `ACAERO_TEST_CAR` to use another car):

```powershell
.venv\Scripts\python.exe -m pytest aero-kit
```

## New car or in place

| | New car | In place |
|---|---|---|
| Editor button | Preview build, or Install as new car | Modify this car |
| Command line | `--build`, with `--install` to put it in the game | `--build --in-place` |
| Result | `<car>_aero`, nested under the original with an AERO badge | The car folder itself, same name |
| Original car | Never modified | Changed; the replaced files are kept in `.actools_backup` inside the folder |
| Car data | Written unpacked | Stays as it was: a packed `data.acd` is repacked, an unpacked folder stays unpacked |

Use in place for a car that is already your own variant, such as an RHD conversion, so it does not become a third folder.

- Preview build makes the new car in `aero-kit\build\` only, to look at before it goes in the game; Install as new car also copies it there.
- Applying again, with the same or different settings, always starts from the backed-up originals, so kits never stack.
- Opening a car that has a kit applied shows that kit's settings.
- Undo modification in the editor, or `--revert` on the command line, restores every file and removes the backup.
- The backup is shared with the other tools here that change a car in place. Each tool's changes are kept as its own layer, and the car is made again from the originals with every layer whenever one is changed or taken off. Undoing the kit then leaves the other tool's changes on the car, and the backup stays until the last one is off.
- A car modified by an earlier version, with its backup in `.acaero_backup`, is picked up as it is.
- A changed car no longer matches other people's copies online. Steam's "verify files" puts an official car back to stock; the leftover backup is then harmless, and applying or removing the kit still works.
- Rebuilding a car with the tool that generated it (for example re-running the RHD converter with `--install`) replaces the folder and the kit with it.

## Preview pictures

Tick **Update preview pictures** before Install as new car or Modify this car, and Content Manager draws the preview of every enabled skin again once the kit is on. It is off by default.

- Content Manager does the drawing, in its built-in Kunos style, which is framed like the game's own pictures. A mod that came with pictures in a style of its own will look different. It has to have been run on this PC before; it opens if it is closed.
- It works on after this tool has finished. Let it finish before changing or undoing anything on the car.
- On a car changed in place the old pictures go into the backup first, and Undo modification puts them back. If wheels from `wheel-kit` are still on the car, the new pictures stay instead, and are drawn again if the box is ticked.

## Rear wing options

| Setting | Choices | Effect on the physics |
|---|---|---|
| Mount style | Standard (uprights under the blade) or swan neck (hung from the blade's top surface) | None |
| Mount position | Slides the feet of the uprights along the boot while the blade stays put; stops at the edge of the boot deck | None |
| Elements | Single, or dual with a flap behind the main blade (flap size and angle adjustable) | Dual makes much more downforce and drag, and moves the balance rearward |
| Endplates | Rectangular, cut corner, swept, or none | None gives slightly less downforce and more drag |

These are generic shapes, not copies of any particular product.

## Replacing the car's own wing

For a car that already has a fixed rear wing, such as the Kunos Cayman GT4. Off by default; set **Car's own wing** to "Take it off" in the Rear wing section, or put `"wing": {"replace_stock": true}` in a kit file. It only applies while the kit has a rear wing of its own.

- **Model.** The tool finds the wing itself: a wide, slim piece at the back that stands clear of the body with nothing above it, plus the uprights, brackets and bolts that reach from it down to the boot. A panel of the boot that the uprights stand on, such as a pop-up spoiler, stays. The wing is deleted from every level of detail, including the far ones that carry no kit, and the kit's wing is then fitted to the bare boot.
- **Physics.** The game's data seldom has a section for the wing alone. A Kunos car has one section for the whole rear of the body (wing, spoiler lip and tail together), so the wing's part of it has to be estimated. **Its share of the rear downforce** says how much of that section's lift and drag goes with the wing: 70% by default, 0% leaves the car's own aero untouched, 100% takes all of it. On the GT4 the section makes 38 kg at 200 km/h, so 70% leaves 11 kg and the kit's wing is added to that.
- **Setup menu.** The car's own "Rear wing" entry is removed, and the kit's wing takes its place on the AERO tab.

| The editor says | Meaning |
|---|---|
| The car has no separate rear wing to take off | Nothing was found: the car has no wing, or its wing is modelled as one piece with the body. The model and the physics are left as they are |
| Only its blade is a separate piece | The uprights are part of the body and stay as stumps |
| Lamps, glass and meshes with no joined-up pieces are never taken, so these stay | Something touching the old wing was left behind: a brake light on it (the game looks lamps up by name), or a mesh the mod exported as loose triangles, where the tool cannot tell a bracket from the boot lid |

Not handled: wings that move (active spoilers), and spoiler lips that sit directly on the boot. `python -m acaero.telemetry compare` on a run before and after is the way to check the share against how the car actually sits at speed.

## Checking the suspension in game

After every session the game writes a telemetry recording to `Documents\Assetto Corsa\aim\telemetry_dump.act`, and overwrites it next time. `acaero.telemetry` reads it and reports, per axle, how far the suspension compresses, how close it gets to its bump stops, and how much downforce the springs are carrying.

1. Drive the stock car for a few laps on a track with a long straight, exit to the menu, then keep the recording:
   ```
   python -m acaero.telemetry save stock
   ```
2. Drive the car with the kit on the same track, exit, then:
   ```
   python -m acaero.telemetry save aero
   python -m acaero.telemetry compare stock aero
   ```

`python -m acaero.telemetry show` reports on the session just driven without saving it. Saved recordings go to `build/telemetry/`.

| Row | Meaning |
|---|---|
| Travel at rest / at a steady speed | Spring compression in mm, with braking and acceleration pitch taken out |
| Most compressed, limit, share on the stops | Whether the axle runs out of travel; the limit comes from the car's `suspensions.ini` |
| Downforce at 200 km/h, springs | Worked out from how much further the springs compress as speed rises |
| Editor's estimate, with the pitch from drag | The number to compare it with: drag lifts the nose and squats the tail, and the springs feel that too |

`compare` also prints where the lap time went, when both runs are on the same track: each run's time over the stretch of track both drove, then the gain split by how fast the first car is going (under 100, 100 to 140, 140 to 180, over 180 km/h) and by ten equal sections of the lap with the slowest and fastest speed in each. A run that starts from rest is timed from its first braking point, so the launch is not counted; a flying lap in the session is used in preference.

It needs `EXPORT_ENTIRE_SESSION=1` under `[TELEMETRY]` in the game's `system/cfg/assetto_corsa.ini`, and about ten seconds above 90 km/h before it will give a downforce figure. The file format is undocumented: the layout and units were worked out from one recording, so treat the first real comparison as a check of the tool as well as of the car.

## Splitter tunnels

The splitter's "Underside" setting can make the plate ramp up ahead of each front wheel, behind the lip, like a small diffuser on each side. The lip and the outline do not change, and the tunnels cannot be seen from any normal angle.

| Underside | In a kit file | What it does |
|---|---|---|
| Plain plate | `"plain"` | Flat, as before |
| Tunnels under the bumper | `"tunnels"` | The ramps stop at the bumper's underside |
| Tunnels up inside the bumper | `"cut"` | The ramps carry on up into the hollow of the bumper, as if its undertray had been cut away |

- **Under the bumper** they only have the gap between the plate and the bumper to rise into: 1.8 cm on the BMW, worth about 4 kg at 200 km/h. They need "Lowered by" at 6 cm or more to do real work, and the air dam that closes that gap is then plainly visible.
- **Inside the bumper** they get their height with the plate tucked up where it was: 8 cm on the BMW, taking the splitter from about 45 kg to about 57 kg. A column of the plate is left flat wherever the raised part would not be roofed over and walled in ahead and to the side, so nothing shows through the grille or the brake-duct openings. The tunnels' exits open into the wheel arches, where a small step in the plate can be seen ahead of the tyre from close up.
- **Lowering the whole car does not give them more room**, because the bumper comes down with the plate. It does make the whole splitter work harder.

The numbers come from the same simple duct model as the floor's diffuser, with assumed losses.

## Floor and diffuser

Off by default; tick **Floor and diffuser** in the editor, or put `"floor": {"enabled": true}` in a kit file.

- **Floor.** A flat plate hung just under the lowest point of the car's belly, from where the deepest splitter ends back to the tail. It is as wide as the belly and narrows to pass between the wheels.
- **Diffuser.** The last stretch of the plate ramps up towards the tail, with fences under it. Length, angle, width, number of fences, and how far it reaches past the tail are adjustable.
- **Flat floor only.** Set "Rear of the floor" to "Flat, no diffuser" (`"rear": "flat"` in a kit file). The plate then stays level, ends where the body above it lifts away under the tail, and has no fences; the diffuser sliders are greyed out. On its own a flat floor only takes the edge off the car's lift: about 15 kg at 200 km/h on the BMW, against about 110 kg with the diffuser.
- **Held back automatically.** The ramp is never allowed to rise into the silencer, bumper or exhaust tips above it: a steeper angle than the car has room for is reduced, and the editor says so.
- **Physics.** One extra aero section whose downforce depends on ground clearance: it grows as the car is lowered, peaks at about 6 to 7 cm, and collapses below about 3 cm. It acts ahead of the rear axle, so it is less rear-biased than the wing, and costs far less drag.

On the BMW with default settings the estimate is about 110 kg at 200 km/h for about 90 N of drag, at 12 cm of clearance. These numbers come from a simple duct model with assumed losses, not from measurement, and are less certain than the wing's.

## How it works

- **Fit.** The car's exterior is read from its main model. The wing's uprights are cast down onto the boot deck, the splitter follows the bumper's outline seen from above, the canards are laid along the bumper skin ahead of the front wheel arch, and the floor follows a height map of the belly taken from below. A part that cannot be placed is left out with a reason.
- **Model.** The parts are added to the main model and to the lower-detail models that are detailed enough to carry them, with their own carbon or gloss-black material.
- **Physics.** Each part becomes an extra `[WING_n]` section in `aero.ini` at its real position and size, with generated lift and drag tables. The splitter's downforce depends on its height above the road. The car's existing aero sections are left as they are, unless its own wing is replaced (see above).
- **Setup menu.** On the AERO tab the rear wing's angle is adjustable, and the front splitter has a setting from 0 to 4: 2 is the plate as designed, 0 gives about a fifth less downforce and 4 a tenth more. "Pit setting" in the editor chooses where it starts. Where the car has an entry of its own with the same name, the kit's is called "Kit front splitter" or "Kit rear wing". The canards and floor are fixed.
- **Aero balance.** The editor and the build report show drag, downforce and the share of downforce on the front axle. A front share a few points below the car's static front weight share is the usual target; well above it the car oversteers in fast corners, well below it understeers.
- **Car folder.** Data is written unpacked, because a packed `data.acd` only works under the folder name it was packed for. The name gains " Aero", the sound bank follows the new folder name, and `ui/` gets the `parent` link and an AERO badge. A car that is already nested (like an S1) gains a sibling under the same parent.

## Layout

| File | Role |
|---|---|
| `acaero/kit.py` | The kit settings and their defaults |
| `acaero/physics.py` | Aero sections, lookup tables, balance estimate |
| `acaero/model.py` | Model files: materials, textures, adding meshes |
| `acaero/fit.py`, `acaero/parts.py` | Measuring the car and generating the parts |
| `acaero/stock.py` | Finding the car's own rear wing and taking it off |
| `acaero/build.py` | Building the new car folder, applying in place, undo |
| `acaero/gui.py` | The editor |
| `acaero/telemetry.py` | Reading the game's telemetry recording, suspension comparison |

Model reading, car data reading (packed or unpacked) and the preview renderer come from `rhd-converter` (`acrhd`), which this tool depends on.

## Known limits

- **Not yet seen in game.** File round trips and offscreen renders pass, but materials, shadows, the AERO setup tab and the renamed sound have not been checked in Assetto Corsa.
- **The aero numbers are estimates** from textbook wing formulas, not measurements. Use the balance readout to compare setups, not as absolute figures.
- **The floor is untested in game.** Its downforce rises as the car squats, which on soft springs could make the car bounce at speed; nothing has been driven with it yet.
- **The floor is a plate under the car, not a rebuilt underbody.** The original bumper and exhaust stay as they are above the diffuser.
- **The wing does not visibly tilt** when its angle is changed in the setup menu, and the splitter does not move with its setting; only the physics changes.
- **Carbon or black only.** Body-coloured parts would need per-skin paint handling.
- **Fit assumes a saloon or coupé with Kunos-style node names.** Hatchbacks, cars with an existing splitter, and mods with unusual naming may get a partial kit or a poor fit; `exclude_nodes` in the kit file keeps named nodes out of the measurement. A car that keeps its own wing gets the kit's wing stood on top of it: take the car's own off instead.
- **Replacing the car's own wing is tried on one car**, the Kunos Cayman GT4, and not yet seen in game. The share of the rear aero that goes with the old wing is a guess, and a shadow of the old wing may still be painted into the boot's textures.
- **Protected mod models cannot be read** and are refused.
- **Online use** needs the server to have the same car folder.
