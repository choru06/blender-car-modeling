# Collect references

The more angles you have, the less you invent. Collect widely, look at everything once, then measure with the few pictures that are fit for it. Collecting is quick. Guessing the underside of a spoiler and building the wrong roof is slow.

~~~powershell
python -B $T gather gather.json seen
python -B $T frames films.json stills
~~~

## How much

- Keep going until the table of `gather` is full, not until a number is reached. Thirty front views are one view.
- As a guide: 40 or more pictures from at least ten different shoots, and five or more films. Fewer is fine for a rare car once every search in the list has been tried. Write what you tried in exhausted.
- Search in the language of the home market and in English. Use the internal model code, the previous name of the maker and the export name. The same car is often sold under two names.
- Every new source must fit the exact generation. Facelifts change lamps, bumpers and tailgates and leave doors, glass and roof alone. A picture of the wrong year is still useful for the parts that did not change. Record variant and use fits false for the rest.

## Where things show

| Source | Best for |
| --- | --- |
| Press photos and press films | Clean outline, proportions, high resolution |
| **Walkaround and review films** | One car, one light, every angle in a row. The best source for depth and for both sides. |
| **POV drives** | Hood crown and fenders over the dashboard, base and lean of the windscreen, pillars, mirrors, cabin proportions |
| Drone and parking garage films | Plan view, taper of both ends, roof, hood ribs |
| Roof rack, cross bar and roof box fitting | Rail profile, gap under the rail, feet, roof ditch, roof crown close up |
| Detailing, polishing, film wrapping | Close-ups under moving light. They show ridges, hollows and panel gaps better than any press photo. |
| Repair and parts removal | Bumpers and lamps off the car: depth, returns, hidden edges, flanges |
| Used-car inspections | Open doors, sills, hood underside, underbody, real gaps |
| Crash tests, homologation papers, patents, brochures | Straight views with little perspective, exact dimensions |
| Owners' photos | Odd angles nobody else takes |

## Stills from films

Give `frames` local files. It finds the shots, takes the sharpest frame of every new viewpoint, removes black borders and writes numbered sheets. Look at the sheets once and note in gather.json what each still shows.

~~~json
{"videos": [{"file": "walkaround.mp4", "source": "https://...", "variant": "2024 facelift, 18 inch", "kind": "walkaround", "from": 20, "to": 480}], "keep": 80}
~~~

- Save films only where the source and its terms allow it. Otherwise pause the player at the useful moment and take screenshots, or ask the user for them. Put the screenshots in the photo folder and list them the same way.
- Pause where the camera moves slowly. Choose the highest resolution offered. A 1080p still of a slow pan is usually good enough for shape and too soft for gap widths.
- Action cameras, wide phone lenses and stabilisers bend lines and change the field of view during a shot. Give every still its own focal length and never use the edge of a wide picture for measuring.
- Neighbouring frames are one viewpoint. Two frames a few steps apart on the same walk are two viewpoints and do count.

## When something is unclear during the work

Stop and look for it before you estimate it. Pass the current reports to `gather`:

~~~json
{"car": "Make model code", "names": ["Name in English", "home market name"],
 "items": [{"file": "stills/film01-shot004-0031.5s.png", "origin": "film01", "kind": "film", "variant": "2024", "shows": ["roof_rear", "rear34_left"]}],
 "reports": ["../read/report.json", "../ask/report.json", "../sharp/report.json"],
 "searched": ["..."], "exhausted": {"low": "three searches, no underbody film exists"}}
~~~

It turns open findings into things to look for: a depth conflict asks for a view along the ridge, a hollow panel asks for moving light, an unknown grille depth asks for a bumper removal. Search those first. LOOK_FOR_MORE must be answered with a source or with an entry in exhausted before the point goes on the list of estimates. Tell the user which open points were closed this way and which were not found.

shows uses: front34_left, front34_right, rear34_left, rear34_right, side, front, rear, high, low, hood, roof_side, roof_rear, face_depth, lamp_front, lamp_rear, arch, gap, open, reflection, driver, cabin, spec. Left and right mean the side of the car, not of the picture.
