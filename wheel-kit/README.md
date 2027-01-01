# wheel-kit

Models aftermarket wheels, 18 or 19 inch, and puts them on a car, in place. Every mesh is generated from code; no game or mod assets are in here, and the wheels carry no maker's name or logo.

| Wheel | What it is | Proportions from |
| --- | --- | --- |
| `split_mesh` | split-rim mesh: gold forged centre, polished lip, 24 perimeter bolts, open hub | BBS E88 |
| `ten_spoke` | one-piece ten spoke: anthracite, stepped rim edge | WedsSport TC105X |
| `six_spoke` | one-piece six spoke: bronze or white, hollowed hub, grooved rim edge | Volk Racing TE37 Saga S-plus |

## Use

From the repo root, with the game closed, open the window to choose wheels on a live 3D view of the car:

```powershell
.venv\Scripts\python.exe -m acwheels
```

It asks for a car folder; name a car after `acwheels` to open it straight away. A car opens as the other tools leave it, with its aero kit and parts on. Nothing is written until **Modify this car**, and **Undo modification** takes the wheels off again.

Or without the window:

```powershell
.venv\Scripts\python.exe -m acwheels mby_bmw_e46_m3_rhd --wheel split_mesh --pcd 120
.venv\Scripts\python.exe -m acwheels renault_sport_megane_rs_trophy_2012_rhd --wheel ten_spoke --pcd 114.3
.venv\Scripts\python.exe -m acwheels mby_bmw_e46_m3_rhd --revert
.venv\Scripts\python.exe -m acwheels mby_bmw_e46_m3_rhd --wheel six_spoke --finish white --pcd 120
```

The wheels are one more layer over the backup the other tools share (`<car>\.actools_backup`), so they live alongside an aero kit or parts, and `--revert` leaves the car byte for byte as it was. A car made by `rhd-converter` is replaced when it is converted again: put the wheels back on afterwards.

Tick **Update preview pictures** (or add `--update-pictures`) to have Content Manager redraw the car's preview pictures with the wheels on. Let it finish before changing the car again. The old pictures are kept in the same backup, and taking the wheels off puts them back; with an aero kit still on, the new ones stay and are redrawn if the box is ticked.

## What it does

- Reads the space each axle leaves from the car's own model: rim width and position, brake caliper, hub. The new wheel keeps the old one's width and position and stays 4 mm clear of the caliper, so the split rim's lip is as deep as the car allows.
- `--size 19` draws the spokes out an inch. Where the brakes are big, the inside of the rim is opened out to clear them; if that is not enough, the tool says so and changes nothing.
- `--finish` picks the colour of a wheel that comes in more than one: `six_spoke` in `bronze` (the default) or `white`.
- Brings in the sidewall of a tyre that was drawn for a bigger wheel; the tread, and so the rolling radius, stays put.
- Replaces the wheels in the lower levels of detail too, and the blurred disc of a car that swaps to one at speed.
- Changes looks only. The car's tyre and wheel physics are left alone.

## Limits

- The furthest model (200 m and beyond) usually has its wheels baked into the body and keeps them.
- Finishes are judged in this tool's own preview, which is close to the game's shader but not the same. Colours and reflections are in `acwheels/finish.py`.
- A car that does not swap to a blurred disc at speed does not get one.
