# car-volume

A small in-game app for Assetto Corsa that turns down cars that are far louder than the rest, and remembers the setting for each car.

- **Engine** covers the engine and transmission channels. **Tyres and wind** covers tyre, wind and dirt sounds.
- Each slider goes from 0 to 100% of the car's normal volume. The - / + buttons move it by 5%. Hold a button to keep going.
- Saved volumes apply when the session loads, without opening the app. They also apply to other cars of the same model on track.

It can only turn a car down. To make one louder, raise the values under `[AUDIO_VOLUME]` in the car's `extension/ext_config.ini`. The app multiplies whatever is set there and never edits the car's files.

Volumes are saved by Custom Shaders Patch in `Documents/Assetto Corsa/cfg/extension/state/lua/app/CarVolume.ini`, so updating a mod does not lose them.

## Install

Needs Custom Shaders Patch. Copy the `CarVolume` folder into `assettocorsa/apps/lua/`, then open **Car Volume** from the app bar in game.
