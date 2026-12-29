# A first body without drawing a line

`seed` makes a neutral car of the right size, with every line, panel, gap and material in place. `fit` bends it as calmly as possible until it lies on the photos, and finds the cameras in the same go. What you give is a few dozen named places. Two minutes later there is a plan that [`live`](live.md) can build.

~~~powershell
python -B $T seed seed.json seed1
python -B $T fit fit.json fit1
python -B $T live fit1/live.json body1
~~~

`next` prepares both files with the photos filled in. fit1/parts.json holds the four wheels and their wells: name the body in it and run [`parts`](parts.md), and the car stands on the ground.

~~~json
{"kind": "suv", "length": 4300, "width": 1800, "height": 1600, "wheelbase": 2600, "front": 850, "tyre": 690}
~~~

kind: suv, hatch or wagon, five doors all of them. Any other body still gets its cameras and proportions from here, and its own [panels](live.md) afterwards. front: mm from the front axle to the nose. tyre: its height.

~~~json
{"seed": "../seed1", "edges": true, "lens": {"P3": 2400},
 "photos": {"P1": {"image": "../photos/a.jpg", "side": "right", "marks": {"ho": [812, 402], "wf": [640, 655], "left:hi": [300, 410]}}}}
~~~

- **side** is the side of the car, as its driver sees it, that this photo shows. In a photo of the nose the right side of the car is on the left. A place on the other side is written "left:name" or "right:name".
- **marks**: seed1/places.json says in words where each name lies, seed1/nodes.png shows them. Fifteen to thirty in every photo, near and far end, low and high, read from an enlargement. Names ending in c lie in the middle of the car. awf and awr, the highest points of the wheel arches, are worth the most of all: nothing else says how large the openings are. Leave out what is hidden or what this car does not have. A wrong click costs more than a missing one.
- **photos**: seven to eleven from all round. Both corners of the nose, both of the tail, one square side, one from higher up.
- **edges**: afterwards the lines look for their edges in all photos by themselves.
- **lens**: focal length in pixels, only where it is known.

## What it is worth

Tried on a car whose true shape was known from 163 lines drawn by hand: eleven photos, 21 to 41 marks in each, every click up to 2 or 3 px beside its place. Half of all places came out within 16 mm, nine of ten within 29. Between the places, where nobody clicked, half of the metal lies within 14 mm of the true body and nine tenths within 36. That is a draft with the right proportions. It is not yet that car: trim, creases and corners it has and the neutral one lacks are still missing.

| It says | Do |
| --- | --- |
| px of a photo above 4 | The side is wrong, or a name was given to another corner. Look at fit1/P*.jpg: yellow is your click, blue and red the lines |
| MARK_CONTRADICTS | That one click does not agree with the other photos. Read it again or drop it |
| PANEL_VANISHES | Two lines that have a hand of metal between them on the neutral car nearly touch on this one: an intake that ends on the cladding, a roof rail right above the door. Look at a photo. If there is one line, take that panel out of the plan and give both neighbours the line. Until then the two are kept 24 mm apart, and that strip is no metal the car has |
| click_next | The places that would help most, with the photo and about where |

Then run `live`, and let [`converge`](loop.md) bring the lines onto their edges. Then add what is special about this car: its creases, the shape of its grille and lamps, its cladding. Draw those with [`stroke` and `joints`](strokes.md) and write them into fit1/live.json and fit1/lines.json themselves: what these files name lies beside them, and `next` sees that the plan is newer than the body and has it built again.
