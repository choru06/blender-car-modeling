# Hand over

Use `"verify": true` for delivery. This runs one fresh background Blender process, reopens the native LOD collections and reimports every emitted GLB, FBX and USDC. Check roundtrip.json for mesh and triangle counts, finite positions, changed bounds, pivot locations and sides, and missing or collapsed UVs when unwrapping is enabled. A 0.25 mm transform comparison threshold is a diagnostic for the file exchange. It says nothing about manufacturing tolerance. UV overlap, visible seam choices, motion clearance, material fidelity and the target renderer still need inspection.

The driver's right is +Y, left is −Y. A mirrored group takes the absolute Y of an explicit hinge and gives it the correct side. Check any downstream code that compensated for older swapped suffixes.

`asset` takes the finished car apart for use elsewhere. It models nothing.

~~~json
{"car": "car7/Car.blend", "name": "Car", "formats": ["glb", "fbx", "usd"], "levels": [2, 1, 0], "true_mm": {"length": 4300, "width": 1800},
 "groups": {
  "Door front": {"panels": "DoorF* GlassF StripF", "parts": "Handle front*|Door mirror*|Door card front*", "sides": true, "hinge": "front"},
  "Door rear": {"panels": "DoorR* GlassR StripR", "parts": "Handle rear*|Door card rear*", "sides": true, "hinge": "front"},
  "Bonnet": {"panels": "Hood*", "hinge": "rear"},
  "Tailgate": {"panels": "Gate* RearGlass Spoil*", "parts": "Rear wiper*", "hinge": "top"}},
 "wheels": {"Wheel front": ["wheel front*"], "Wheel rear": ["wheel rear*"]}}
~~~

- panels are patterns with a space between them, parts patterns with | between them. sides makes a left and a right one. only: "left" takes the panels of one side, for a fuel door. hinge is front, rear, top, bottom, centre, a point in mm, or {"at": point, "axis": direction, "opens_deg": 68}. [structure](structure.md) finds that axis, tries it against the body around it and writes groups.json, which can be taken over as it is.
- Each group hangs on an empty at its hinge. Its own Z is the hinge axis, so turning it about Z opens the door. opens_deg is written on it. Wheels turn about their centre.
- Panes are objects of their own. Every material is.
- levels are steps of subdivision, the finest first. Each becomes a LOD with the same names. On a body with light.npz (every body, unless the plan says `"light": false`) a level leaves out whole rows of squares where the metal is plain and keeps them where it bends: 0.35, 1 and 3 mm off at the most. No point moves, and both sides of a gap keep the same rows.
- The car is set on its wheels: both axles on the ground, however the frame it was drawn in leans.
- true_mm brings the body to the size of the data sheet. Wheels move along but stay round. Above 3 percent it fails, because then the cameras are wrong. The report says how much was stretched. Pass it on to the user.
- Everything is unwrapped, empty materials and building attributes are removed, faces without area are dissolved.
- report.json lists triangles, share of quads, hinges in mm and what is not clean. Open one export again and turn a door before you hand it over.

The .blend with lines and modifiers remains the source. Change the car there and run `asset` again.
