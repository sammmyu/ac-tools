# auto-blip

An in-game app for Assetto Corsa that blips the throttle on downshifts made with an H-pattern shifter. The game's own auto blip assist only works with the paddles.

- It opens the throttle while the clutch is down, just enough to bring the engine up to the speed of the lower gear, and shuts it when the clutch comes up.
- The game uses whichever is higher, the app or your pedal. Steering, brake, clutch and gears are left alone, and no car files are changed.
- It starts as the clutch goes down, before the lever reaches the gear. Under braking any clutch press counts as a downshift; off the brake, only if the car is not gaining speed and the lower gear would not over-rev.
- It follows the game's **Auto blip** assist, so turn that on. Sessions that do not allow the assist do not get it from here.

Known limits:

- It stays idle until you have accelerated in one gear for half a second, which is how it finds out which way the clutch reads.
- Skipping a gear blips for the next gear down first, then for the right one once the lever is in.
- Stopping with the clutch down can rev the engine for up to a second. Changing up while slowing down can blip too.

## Install

Needs Custom Shaders Patch 0.3.0-preview302 or later. Copy the `AutoBlip` folder into `assettocorsa/apps/lua/`. It loads with the session; open **Auto Blip** from the app bar to turn it off or to see the last blip.

## Checking it

`tests/replay.py` runs the blip logic over a telemetry recording and prints what it would have done on each downshift. It needs `aero-kit` and `lupa`:

```powershell
.venv\Scripts\python.exe -m pip install lupa
.venv\Scripts\python.exe auto-blip\tests\replay.py
```
