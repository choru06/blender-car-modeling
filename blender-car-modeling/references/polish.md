# Polish: round after round to a finished body

One run of `live` is a draft. `polish` goes on by itself: it judges the body, takes the worst places, tries cures side by side, keeps only what helps, and starts again. You, the agent, look at what it cannot solve and hand it ideas. Together this is the loop that ends with a finished car.

~~~powershell
python -B $T polish live.json round1 --minutes 40
python -B $T polish round1/best.json round2 --minutes 40 --tries tries.json
~~~

The paint comes first, with all its pieces, as glass, lamps and plastic take their borders over from it. When the paint is on target or no cure helps any more, the rounds go on with the whole car (whole_car in brief).

## What one round of the agent looks like

1. Run `polish`. brief shows score before and after, value [start, now, target] for each measure, the worst places and why it stopped.
2. Open whole.jpg first: three sides of the car, left where it waves, right how light tubes run over it. Broad red that spans several panels comes from the drawing or from one line at a wrong depth, not from the place itself. Then open worst.jpg. Each row is one place: a photo, our sheet in the light of that photo, and the wave map. Grey is calm, yellow leans half a degree, red two and more.
3. Ask for each row: is the line drawn wrong, does a line end too late, is a fold missing or too much, does the panel plan squeeze squares there, is something reflected that is no metal? Look into the photos at full size when unsure.
4. Write three to twelve ideas as tries.json. Bold ones too: they cost seconds and a bad one is only refused.
5. Run `polish` again on best.json. Go on until finished is true, or until two rounds in a row bring less than 2 percent. Then say plainly what is left.

Never stop after the first round, and never hand a body over as finished while finished is false.

~~~json
{"tries": [
  {"why": "the slope of the roof side must stop at the rail", "set": [[["folds", "RailBase"], {"radius_mm": 20}]]},
  {"why": "front corner is a strip around the wheel", "add": {"strips": ["Corner"]}},
  {"why": "trees are reflected in the door", "times": [[["trust", "Door*"], 0.3]]},
  {"why": "the crease ends earlier", "edit": [{"op": "move", "line": "Haunch", "at": 0, "by_mm": [40, 0, 5], "reach_mm": 200}]},
  {"why": "the recess is deeper", "plus": [[["paint", "known", "Recess"], -4]]}]}
~~~

A crease, border or recess that a photo plainly shows is a fact and no matter of score. Give it "must": true and name the photo in why. It goes in before the first round, and the rounds make the sheet calm around it. A broad blur in our light where the photo has a sharp edge nearly always means such a missing fold. Lines whose name starts with F_ are guesses that only divide panels: compare each of them with the photos and give it folds when there is an edge.

set writes a value, times multiplies a factor, plus adds, edit appends line commands, add extends a list. A path is the way through the live file.

## Knobs, by panel or line pattern

| Knob | More than 1 | Less than 1 |
| --- | --- | --- |
| calm | The sheet or line bends more evenly there | A real shape was ironed out, let it come back |
| hold | Stays near its first shape | May move further |
| loose | The line may leave its place in depth. In the photos it stays | The line stays put |
| trust | Light in the photos counts more | Reflections of trees, lamps or lights mislead |

Besides: folds (radius_mm, hold, fade_mm), rows {"Panel": [along, across]} with 0 for free, strips, fair, even_mm, and paint.known for the depth of whole lines.

## What is measured

| Value | Meaning | Target |
| --- | --- | --- |
| waves | Mean lean off the calm run over all paint, glass and lamps, in degrees. Between two folds a car section bends once. Round, hollow and round again without a fold is a wave | 0.12 |
| hot | Mean of the six worst places. A dent of 2 mm on a hand's breadth reads about 0.5 | 0.35 |
| wobble, crooked | Lean of the lines on the skin beyond what was drawn: all, and the worst four | 0.15, 0.6 |
| off_px | How far lines left their place in the photos, thousandths of the picture | 2 |
| light | Error of the paint brightness in the photos used, grey levels | 16 |

flat are character lines that do not turn, broken are panels with folded squares. score puts all together, 100 is on target, lower is better.

## What cannot be bought

A trial with a better score is refused when a character line loses a quarter of its angle and falls below 22 degrees, a line goes flat, lines leave the photos, the light in the photos fits worse, or squares fold. Otherwise a machine would iron the car flat and call it smooth. The photos held out in paint take no part in any round. They are asked once at the end, see proof.

## Where the calm comes from

Every sheet is first laid with the least change of bend between its lines. That alone still lets it ring, round, hollow, round, when two lines are a little off. So the last steps look for the nearest shape that bends only once between two folds and pull the sheet there, crown and lines kept. The same single bend is what the judge measures.

After shaping, every drawn line slides along the metal back to where it was drawn. Shut lines, fuel doors and borders come out as straight or round as you traced them, so a kink that is left was traced. Lines that run side by side, like the two rims of a chrome strip, are only moved together.

## Files

best.json is the live file with all accepted changes, written after every round, so a stopped run loses nothing. log.jsonl holds every trial with its reason. body/ is the full result with Live.blend. report.json lists accepted steps, agent_ideas with what each brought, and which kinds of cure helped.

If a place stays red whatever is tried, the drawing is wrong there. Trace the line again with [wire](wire.md) or change the [panel plan](live.md). A new panel plan beats a hundred turned knobs.
