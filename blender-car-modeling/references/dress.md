# Glass, lamps and joint strips after the cut

~~~
python -B $T dress cut.json fitted --blend cut/Trial.blend --trial
~~~

`dress` reads the same cut.json that `cut` used. It needs a cut that passed. The audited object stays in the file, hidden and unchanged, and every new part is computed from it live. Change sizes on **Fitting Controls**.

| Object | What it is | Default, mm |
| --- | --- | --- |
| Body panels | Everything that is not glass or a lamp | as cut |
| Bonded glass | Windscreen and rear glass with a black printed border | 5 thick, 1.5 below the sheet, border 25 |
| Side glass | Door and quarter windows | 4 thick, 4 below the sheet |
| Lenses, Lamp housings | Clear cover flush with the skin, 2 mm behind it a parabolic bowl | 3 thick, bowl up to 60 deep |
| Glass seals | Rubber in the gap around each glass | 1 below the glass, 5 high |
| Roof mouldings | Strip in the ditch between roof and body side | 0.8 below the sheet, 6 high |

All of these are assumed production sizes, not measurements. Read them from close-ups where possible and add them to cut.json, for example `"dress": {"pane_deep_mm": 6, "screen_deep_mm": 0, "frit_mm": 40, "screen_mm": 5, "pane_mm": 4, "lens_mm": 3, "housing_mm": 80}`. Set housing_mm to 0 for no housing.

## How a part is recognized

`seams` looks at the family of each closed line: windscreen, rear_glass, side_glass, headlamp, tail_lamp. Every piece inside such a line is glass or a lens. Check `parts` in cut.json before cutting. Correct it in seams.json with points in mm: `"parts": {"pane": [[-300, -690, 1150]], "metal": [[40, -700, 1140]]}`. Kinds are screen, pane, lamp and metal. Use metal for a pillar that stands inside one window outline.

An open line of family roof becomes a roof moulding and gets a 10 mm gap unless gap_mm says otherwise. Newer roofs that are laser brazed show no strip at all: draw a feature line, not a parting line.

## What is checked

Each part is present once and closed, has no edge without a radius, does not touch another part, and has the depth and thickness that were asked for at its middle. PARTS_COLLIDE names the pair. HOUSING_FOLDS means the lamp outline is too bent for one bowl.

Not modelled: reflectors, light units, chrome trim, wiper, door frame behind the glass, cabin. Look at the result in a render; the checks do not judge how a lamp looks.
