# The loop

Solved cameras are the ruler of the whole project, from the first line to the last screw. `critique` puts the model back into every photo and says what is most wrong. Run it after every change, whatever was changed.

~~~powershell
python -B $T critique critique.json seen7
~~~

~~~json
{"body": "body7", "cameras": "traced/request.json", "images": "traced/request.json", "before": "seen6/report.json",
 "car": "car7/Car.blend", "true_mm": {"length": 4300, "width": 1800}, "limits": {"outline_mm": 8}}
~~~

Without car it takes under a minute and judges the body. With car it renders the finished picture too and judges the parts.

true_mm is the size from the data sheet, width without mirrors. A body more than 0.8 percent off comes before everything else: photos alone can agree with each other and still be a little short.

## Stages

A stage is open only when the one before holds. finished stays false until all hold.

| Stage | Compared | Usual cause when it fails |
| --- | --- | --- |
| outline | Rim of the car in the photo and rim of the model, mm by zone | proportions, a camera, a line at the wrong depth. What is not built yet (mirror, rack) shows here too |
| sheets | The model in the light of that photo, grey levels by panel | two surfaces in one sheet, a line at the wrong depth, a crease missing |
| lines | Distance of every line to the edge in the photos, how far it wanders from its own calm rule, and every edge nobody drew | drawn on another edge, or bent afterwards: look with `zoom` |
| parts | Tone and colour of each part | material, depth behind the glass, a part that is missing |

## The ledger of edges

What nobody drew cannot be found by looking at the drawing. So `critique` goes the other way: it takes all clear edges out of the photos, strikes out what the model explains, and carries the rest over to the other photos. An edge that sits in the same place of the car from two viewpoints belongs to the car. One that moves is a reflection. missing in the report and missing.jpg list the first kind with length, panel, photos and points in mm. Each needs one of three answers: draw it (`stroke` or `wire`), build the part it belongs to, or say what you see in the photo that makes it neither. Do not go to parts with open entries longer than 120 mm that three photos show.

## One round

1. Read stage, verdict and first. Open next.jpg: each row is one place, photo left, model right.
2. Name the cause in one sentence before touching anything. Compare with the photo at full size.
3. Change lines, sheets or parts. Run the build, then `critique` with before.
4. verdict: keep, undo, or better in sum but worse in one thing. Undo means undo. Do not stack a second change on one that did not help.
5. After about five rounds render the whole car beside the photos and look at it as the user would. Numbers miss what everybody sees.

Numbers of different kinds are weighed by what they have to reach, so 1 mm of outline and 1 grey level are not mixed up.
