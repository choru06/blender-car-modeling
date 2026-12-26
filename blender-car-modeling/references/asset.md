# Hand over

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
- levels are steps of subdivision, the finest first. Each becomes a LOD with the same names.
- The car is set on its wheels: both axles on the ground, however the frame it was drawn in leans.
- true_mm brings the body to the size of the data sheet. Wheels move along but stay round. Above 3 percent it fails, because then the cameras are wrong. The report says how much was stretched. Pass it on to the user.
- Everything is unwrapped, empty materials and building attributes are removed, faces without area are dissolved.
- report.json lists triangles, share of quads, hinges in mm and what is not clean. Open one export again and turn a door before you hand it over.

The .blend with lines and modifiers remains the source. Change the car there and run `asset` again.
