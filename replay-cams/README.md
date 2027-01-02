# replay-cams

Gives every layout of Fenryr's Nürburgring (`fn_nurburgring`) replay cameras that suit it. The mod ships Kunos' Nordschleife cameras in all of them, which is right for four layouts and wrong for the other eleven: a camera comes on at a fraction of the lap, so on a lap of another length, or with another start line, the wrong one is showing.

Needs Kunos' `ks_nordschleife` and `ks_nurburgring` installed, and `rhd-converter` in the virtual environment (it finds the game). No track files are in this repo.

## Use

From the repo root, with the game closed:

```powershell
.venv\Scripts\python.exe replay-cams\replaycams.py --dry-run
.venv\Scripts\python.exe replay-cams\replaycams.py
.venv\Scripts\python.exe replay-cams\replaycams.py --restore
```

The first shows how far the cameras are from the car now and after, and writes nothing. The second does it. The third puts the mod's own files back. Name one or more layouts to do only those.

Run it again after an update of the mod. It always starts from Kunos' files, so running it twice changes nothing.

## What it does

- **Nordschleife with the arena, and `touristenfahrten`:** finds where each camera comes on along Kunos' lap, and the same place on this one. The arena, which Kunos' lap skips, gets the cameras of Kunos' GP track.
- **GP and sprint layouts:** uses the cameras of Kunos' GP track, turned and shifted into place, with their crane shots and the shots at the start. Where the layouts without the arena leave that track, the Nordschleife cameras fill in.
- Moves one camera 2 m, off a post that is not there in Kunos' track (`NUDGES`).

The originals go to `fn_nurburgring\.actools_backup`. If an update has replaced a file, the new one is backed up and the older backup moves to `older\`. `--restore` leaves a file alone if something else has changed it since.

## Limits

- The place of the GP track (`GP_TURN`, `GP_SHIFT`) was fitted to the mod as of July 2026. If an update moves the track, the tool stops without changing anything.
- Cameras stand where Kunos put them. New fences and trees in the mod can be in the way of a few.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest replay-cams
```
