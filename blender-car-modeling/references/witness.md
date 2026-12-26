# Is it really there? The photos as witnesses

A finished body is full of statements: here is a joint, it is 4 mm wide, it runs exactly here. Most of them came from a drawing, a rule or a table, not from the car. `witness` asks every photo about every line, `pull` moves the lines to where the photos saw them. Run both on every finished body, before any small detail.

~~~powershell
python -B $T witness witness.json w1     # what is there, how wide, how far beside it the line lies
python -B $T pull pull.json p1           # all lines, corners and cameras move at once
python -B $T live p1/live.json body9     # the metal again
python -B $T witness witness2.json w2    # with body9 and p1/cameras.json: off_mm must have fallen
~~~

## witness

~~~json
{"body": "body8", "cameras": "request.json", "images": "request.json",
 "model": {"P1": "render/P1.png", "P2": "render/P2.png"}, "views": ["P1", "P2"], "lines": ["Door*"], "strips": ["DoorF", "Belt"]}
~~~

body, cameras and images are enough. The photo is unrolled along each line on the metal itself, in mm, 42 mm to either side, and the dark thread is followed in it.

- **How wide.** A gap of 4 mm is often hardly a pixel wide. What counts is not how wide the dark line looks but how much light is missing: blur spreads that light, it does not change its sum. So a gap can be weighed far below a pixel. Light is taken linear, the two sides may differ in tone.
- **model** holds pictures of the finished body through the same cameras, as large as the photos. The same eye looks at them, and since the gaps of the model are known it learns what it adds itself: two round edges look dark too. Without them 2.0 mm are taken off. With them gap_mm is good to about 1 mm.
- **strips.jpg** is the best picture of all: each line laid flat from left to right through the middle, 64 mm high, photo above, model below. Read it like a feeler gauge. A photo line that leaves the middle: the drawing is wrong there. A dark band where the model has a hairline: rubber, a black rim or a shadow is missing. A bright edge beside the gap: that panel edge is rounder than yours.

| Issue | Means | Do |
| --- | --- | --- |
| LINE_BESIDE_ITSELF | line and joint lie more than 3 mm apart | pull |
| GAP_NOT_LIKE_PHOTO | drawn and seen width differ | write the width into gaps. Beside a lamp or black trim look first: its black rim counts as dark too |
| JOINT_CHANGES | one line, two joints: 10 mm wide over the doors, a hairline behind them | another part begins there. Divide the line in a corner of its own, give each piece its joint |
| JOINT_NOT_DRAWN | a dark line where the plan has none | mostly the rubber lip below a belt moulding or the shadow under an edge. Look, then build it |
| JOINT_NOT_THERE | a joint no photo shows | take it out of gaps. Two materials may still meet there |

| OUTLINE_NOT_LIKE_PHOTO | the car in the photo ends beside the model | see below |

says is joint, border (two tones, no gap), no joint, unclear or not shown. **Not shown is not confirmed**: tell the user which joints nobody has seen.

A gap whose one edge is plainly the edge of the car, like the roof above the doors, is written `{"mm": 8.5, "edge": "RoofS"}`: that panel keeps its edge on the drawn line, all of the width goes to the other side. So the edge runs on without a step where a wide joint becomes a narrow one.

## Where the car ends

A joint has a dark line. A spoiler that is black on black, a hood shoulder that is too flat, a pane that bulges too far have none, and every line around them can be right while the sheet between them is 10 mm off. Against the background they have an edge. witness follows the outline of the body in every photo, looks 18 mm to either side for the edge of the car, and tells stretches of more than 80 mm where it lies more than 4 mm beside. outline.jpg shows them: red ends the model, green the car.

- With **model** pictures it also knows where the model itself ends. Where a roof rail or a mirror stands before the sheet, nothing is said. Give pictures of all photos, not only of two or three.
- One photo may see a tree. Two photos that say the same about one panel are a finding: look at both.
- outside means the car is larger there. If the lines around are confirmed joints, the sheet between them lacks its crown: pull hands that to the sheets as surface.rim. If a crease lies there, the crease is wrong: click it again.
- A dark leaf in a pane, below a spoiler or a mirror, is no part and no line. It is a reflection, as deep as the edge above it stands out. When the model is right the same leaf shows in its picture by itself, which makes it a good check of the overhang.

## Look at how parts meet, one corner at a time

Numbers say where to look, not what it is. Cut the same square out of the photo and out of the picture of the model, side by side, 100 to 200 mm wide, at every place where three parts meet, and ask: which line ends on which? Is that end square, round, or does it run on across the gap into the next part? Which edge stands proud, and does it catch the light in a narrow band, a wide one or none? What is dark in between: air, rubber, a plate? Found this way on a car whose joints were all confirmed: a joint between quarter and tailgate that leaned the wrong way by 13 mm at its ends, a flange 10 mm wide beside the rear glass that was a soft roll of 40, a roof rail that was a ridge and is a bar with air below, a spoiler lip three times as high as drawn, a crease on the gate that goes round and on into the bumper instead of ending at the lamp.

## pull

~~~json
{"plan": "live8.json", "witness": "w1", "unseen": 4, "stay": ["Roof*"], "kinds": {"Belt": "dark", "BeltUp": "none"}}
~~~

Every joint is followed in every photo as a dark thread (dark), every border of two materials as a jump of tone (step). One system then moves all lines across the metal and in depth, lets the cameras give way a little, holds everything together that meets in a corner, and keeps the lines calm. A thread that disagrees with all others loses its voice, a line the photos cannot agree on is listed in not_used and goes with its neighbours. Creases are never pulled: light alone does not say where they are.

- **unseen is the honest number.** Each of the best photos is left out once, everything is solved without it, and only then is it asked. If it does not fit better than before, the status is FAIL: do not build that plan.
- joints_before and joints_after say how far lines lie from their threads. On a real car with 11 photos that thought itself finished it was 3.2 mm in the middle and 7 to 13 at the worst places, afterwards 1.0. In photos that had no say it halved as well. The outlines of the same car lay 5 mm off in the middle and up to 12 at hood and fender, one round later 3 mm and up to 10. A painted panel comes only part of the way in one round, because its joints and its shading hold it: go round again, and say to the user what is still off.
- The new plan holds the lines as they lay on the finished body plus their move. Its edits are empty, they are in the lines already.
- Two threads that run side by side, like the two edges of a bright strip, can both fall for the darker one. Set the weaker one to none and give it its width with bands.
- Where a joint ends on another line it may slide along that line, and only then. Short joints that lean the wrong way are cured by this.
- What the outlines say in at least two photos goes to the lines around the place and, as rim.json, to the sheet itself. outline_agreed tells how many readings were kept and how many contradicted the rest. outline false leaves all that out.
- Corners and steps keep the room the plan gave them, and the floor of a pocket is not laid deep twice.
- After it look at LINE_SWAYS in live. The photos pull a little to and fro, a car line does not.

## What the photos cannot say

Ask for photos with doors, hood and tailgate open, and for pictures of single used parts: a door on a scrapyard floor shows in one look what forty photos of the closed car do not. What to read there: which strip comes off with which part, where a black corner piece ends, how wide the flange is under the arch moulding, where the hinges sit, whether the number plate sits in the tailgate or in the bumper. Look at such pictures, name the source to the user, and do not put them into anything you deliver.
