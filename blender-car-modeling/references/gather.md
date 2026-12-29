# Collect references

The more angles you have, the less you invent. Collect widely, look at everything once, then measure with the few pictures that are fit for it. Collecting is quick. Guessing the underside of a spoiler and building the wrong roof is slow.

~~~powershell
python -B $T gather gather.json seen
python -B $T frames films.json stills
~~~

## How much

- Search the exact generation, facelift, body, market and trim in the local language and English. Verify carryover parts individually. Record origin, variant, viewpoint, visible part and access rights. Keep personal information out of working crops. Use public, licensed or user-supplied material. No automatic uploads.
- Start with a focused question. For example `{"car":"2024 Genesis G80 RG3 PE KR","focus":["side","front","rear","high","package"]}` generates searches. Follow with `["open","jamb","structure"]` for the closure. Other unresolved regions in supplied reports still count. Collection targets are prompts for gaps in evidence. A count cannot establish coverage.
- Use `reflection:"low"` for diffuse, unobscured body reads. Prefer overcast exteriors or a large soft light. Isolate moving highlights in another set to read curvature. Mark busy tree, floor or strip-light reflections high. Neither white paint nor a bright histogram proves glare. Items marked `fits:false` or `use:"check"` do not contribute to working coverage.
- Seek genuinely different directions. Get square side, head-on, rear, opposite quarters and a higher view. Preserve the only revealing view even with glare. Route bearings into [shortlisting](cues.md), then use [calibrated pairs](photo-workflow.md#choose-a-pair-for-one-point) at the actual part. A mirrored crop, duplicate press file or adjacent video frame adds no baseline.

| Question | Where to look first | What to guard against |
| --- | --- | --- |
| Overall outline, glazing or openings | Registered design views, patent drawings and official dimensional sheets | Confirm the production variant. Check the projection and scale from known dimensions. Patents can depict options and partial designs. |
| Trim and surface hierarchy | Manufacturer press gallery, configurator, studio side and high front or rear | Marketing composites and trim differences. Match wheel design, lighting and fascia. |
| How a plane turns | Road-test video, moving walkaround and low tracking shot | Separate changing reflections from stationary breaks. Keep timestamps and use stills with genuine translation. |
| Inner lips, hinge side and load floor | Used-car listing, inspection photos and dealer walkaround with doors and hood open | Check repairs, replacement panels, lens distortion and left versus right. |
| Mount, seal path or hidden structure | Body repair diagrams, parts catalogues, DIY removal or refit photos | Record disassembly state. Separate factory design from a repair or modification. |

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

## Places that are drawn wrong without a picture of their own

A photo of the whole car shows a dark band there, and a dark band looks like one face joined to the next. Get a close picture of each before the panels are planned, best at night with the lamps on or with the part open.

| Place | What it really is | What to look for |
| --- | --- | --- |
| Number plate below a tailgate | Two parts that do not touch. The tailgate ends in a lip whose underside runs 50 to 90 mm into the car. The floor of the recess ends lower and further in, rolls over and goes in below it. Between them is an open dark slot | The plate lamps in the slot, at night. A photo from a low place. The tailgate open |
| Upper edge of a rear bumper | A shelf that goes on below the tailgate, not an edge beside it | Tailgate open, bumper off the car |
| Bonnet at the grille and the lamps | The bonnet ends in a hem and the upper grille runs back below it | Bonnet open |
| Foot of the windscreen | Bonnet, a hollow with the wipers, then glass, at three depths | From above, wipers in service position |
| Wheel arch | The moulding turns in and a liner starts behind it | Wheel off |

Something flat of a known size in the photos is a ruler and a level. A number plate (520 by 110 mm in Europe and on most Korean cars, 335 by 170 or 335 by 155 on the short Korean ones) measured in three photos with solved cameras gives its place within 3 mm and its lean within 2 degrees. The floor behind it is 8 to 12 mm further in. Lay each photo flat on one common plane first, see `plumb`: what lies on the plane keeps its place in all of them, what lies deeper slides to the side by its depth times the tangent of the angle you look from. The two plate lamps give the depth of the slot the same way.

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
