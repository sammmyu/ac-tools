# ffb-gain

A small in-game app for Assetto Corsa that sets the force feedback gain for the car you are in. It does the main job of the game's own Force Feedback app, whose layout is fixed in `acs.exe` and prints a long car name over the number.

- The car name has its own row, cut with an ellipsis if it is too long. Hover over it for the full name.
- The slider and the - / + buttons set the gain from 0 to 200%, in steps of 1%. Hold a button to keep going.
- The bar shows how much force the game is sending. It turns red and says CLIP when that reaches 100%.

The Slips, Road, Curbs and ABS effects are not here: CSP has no documented call for an app to set them. Use the game's own app for those.

## Install

Needs Custom Shaders Patch. Copy the `FFBGain` folder into `assettocorsa/apps/lua/`, then open **FFB Gain** from the app bar in game.
