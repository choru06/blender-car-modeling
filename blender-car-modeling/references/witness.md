# Is it really there? The photos as witnesses

A finished body is full of statements: here is a joint, it is 4 mm wide, it runs exactly here. Most of them came from a drawing, a rule or a table, not from the car. `witness` asks every photo about every line, `pull` moves the lines to where the photos saw them. Run both on every finished body, before any small detail.

~~~powershell
python -B $T shots shots.json s1         # the body through every photo camera, "whole": true
python -B $T witness witness.json w1     # what is there, how wide, how far beside it the line lies
python -B $T pull pull.json p1           # all lines, corners and cameras move at once
python -B $T live p1/live.json body9     # the metal again
python -B $T witness witness2.json w2    # with body9 and p1/cameras.json: off_mm must have fallen
~~~

[`converge`](loop.md) does all of this by itself, round after round, and keeps only what is better.

## witness

~~~json
{"body": "body8", "cameras": "request.json", "images": "request.json",
 "model": {"P1": "render/P1.png", "P2": "render/P2.png"}, "views": ["P1", "P2"], "lines": ["Door*"], "strips": ["DoorF", "Belt"]}
~~~

body, cameras and images are enough. The photo is unrolled along each line on the metal itself, in mm, 42 mm to either side, and the dark thread is followed in it.

- **How wide.** A gap of 4 mm is often hardly a pixel wide. What counts is not how wide the dark line looks but how much light is missing: blur spreads that light, it does not change its sum. So a gap can be weighed far below a pixel. Light is taken linear, the two sides may differ in tone.
- **model** holds pictures of the finished body through the same cameras, as large as the photos. The same eye looks at them, and since the gaps of the model are known it learns what it adds itself: two round edges look dark too. Without them 2.0 mm are taken off. With them gap_mm is good to about 1 mm.
- **Where a joint opens into a hollow.** The lower edge of a tailgate is a gap beside the bumper and the roof of a dark pit over the number plate. The middle of the dark is no place on the line there, and whoever follows it draws an edge that sags by a centimetre. So where the dark is much wider than the joint is elsewhere, the line is the edge that goes on from the joint, and all photos and both halves of the car vote on which of the two edges that is. pull reads it the same way.
- **Which of four edges.** A bumper step shows dark, bright, dark, bright and dark again within 15 mm, and the strongest jump is seldom the line that is meant. With model pictures the eye looks first which way the light jumps at this line on the model, then takes the nearest edge of the photo that jumps the same way, unless that one is faint.
- **strips.jpg** is the best picture of all: each line laid flat from left to right through the middle, 64 mm high, photo above, model below. Read it like a feeler gauge. A photo line that leaves the middle: the drawing is wrong there. A dark band where the model has a hairline: rubber, a black rim or a shadow is missing. A bright edge beside the gap: that panel edge is rounder than yours.

| Issue | Means | Do |
| --- | --- | --- |
| LINE_BESIDE_ITSELF | line and joint lie more than 3 mm apart | pull |
| EDGE_BESIDE_ITSELF | a ledge or bevel pressed on a tight radius, and the light jumps more than 4 mm beside it | pull. Over 15 mm: draw it anew with stroke in three photos, two of them from different sides |
| GAP_NOT_LIKE_PHOTO | drawn and seen width differ | write the width into gaps. Beside a lamp or black trim look first: its black rim counts as dark too |
| JOINT_CHANGES | one line, two joints: 10 mm wide over the doors, a hairline behind them | another part begins there. Divide the line in a corner of its own, give each piece its joint |
| JOINT_NOT_DRAWN | a dark line where the plan has none | mostly the rubber lip below a belt moulding or the shadow under an edge. Look, then build it |
| JOINT_NOT_THERE | a joint no photo shows | take it out of gaps. Two materials may still meet there |
| JOINT_OF_ANOTHER | the only joint near this line is the one of its neighbour, as far off as the strip between them is wide | glass or black plastic hides the real one. Nothing to pull, and it does not count as confirmed |

| OUTLINE_NOT_LIKE_PHOTO | the car in the photo ends beside the model | see below |

says is joint, border (two tones, no gap), no joint, unclear or not shown. **Not shown is not confirmed**: tell the user which joints nobody has seen.

A gap whose one edge is plainly the edge of the car, like the roof above the doors, is written `{"mm": 8.5, "edge": "RoofS"}`: that panel keeps its edge on the drawn line, all of the width goes to the other side. So the edge runs on without a step where a wide joint becomes a narrow one.

## Where the car ends

A joint has a dark line. A spoiler that is black on black, a hood shoulder that is too flat, a pane that bulges too far have none, and every line around them can be right while the sheet between them is 10 mm off. Against the background they have an edge. witness follows the outline of the body in every photo, looks 18 mm to either side for the edge of the car, and tells stretches of more than 80 mm where it lies more than 4 mm beside. outline.jpg shows them: red ends the model, green the car.

- **Always give model pictures, of all photos, made with `shots` and "whole": true.** They have no background, so the end of the model is known to a part of a mm, with its rails and mirrors, and nothing is said where one of those stands before the sheet. A picture with a painted background loses a black pillar before a dark wall, and half of the outline with it.
- The car ends at the **last** edge that runs along with it, not at the strongest. An A-pillar shows a thin bright edge, then black rubber, then glass, and rubber against glass is by far the stronger contrast. Whoever clicks an outline by hand falls for it too: look at it in zoom.
- Tools here count a pixel at its middle, Blender at its corner. shots takes care of it. Pictures you render yourself lie half a pixel off, 1.5 mm on a small photo, to the left on one side of the car and to the right on the other.
- The car ends where the **colour** changes too. A blue car before grey steps is no step at all in brightness and a clear one in blue, so the three colours are read apart.
- **stands: where the car stands out beyond the model.** From its own outline a photo knows only a ray, not a depth. Where the outlines of three or more photos cross beside the model there is a point of the car in space, and many of them make a curve. stands gives it: panels, how many mm off the skin, how long, from how many photos. STANDS_PROUD is never a bad camera and never a tree. It says that a **shape** is missing there: a lamp whose corner stands 15 mm out of the body, a pillar with a crown where the model has a flat strip. No line can be moved to it. Give it one: ridges in [live](live.md) takes the curve as it is and makes two panels out of one. converge does it by itself where the panel is narrow. pull gives what stands says to the sheet, stronger than any single photo.
- One photo may see a tree. Two photos that say the same about one panel are a finding: look at both.
- Outside beside a pane is never the glass. It lies in its frame, so the pillar beside it is too flat, and pull gives the reading to the pillar.
- outside means the car is larger there. If the lines around are confirmed joints, the sheet between them lacks its crown: pull hands that to the sheets as surface.rim. If a crease lies there, the crease is wrong: click it again.
- A dark leaf in a pane, below a spoiler or a mirror, is no part and no line. It is a reflection, as deep as the edge above it stands out. When the model is right the same leaf shows in its picture by itself, which makes it a good check of the overhang.

## Look at how parts meet, one corner at a time

Numbers say where to look, not what it is. Cut the same square out of the photo and out of the picture of the model, side by side, 100 to 200 mm wide, at every place where three parts meet, and ask: which line ends on which? Is that end square, round, or does it run on across the gap into the next part? Which edge stands proud, and does it catch the light in a narrow band, a wide one or none? What is dark in between: air, rubber, a plate? Found this way on a car whose joints were all confirmed: a joint between quarter and tailgate that leaned the wrong way by 13 mm at its ends, a flange 10 mm wide beside the rear glass that was a soft roll of 40, a roof rail that was a ridge and is a bar with air below, a spoiler lip three times as high as drawn, a crease on the gate that goes round and on into the bumper instead of ending at the lamp.

## pull

~~~json
{"plan": "live8.json", "witness": "w1", "unseen": 4, "share": 1.0, "stay": ["Roof*"], "kinds": {"Belt": "dark", "BeltUp": "none"}}
~~~

Every joint is followed in every photo as a dark thread (dark), every border of two materials as a jump of tone (step). One system then moves all lines across the metal and in depth, lets the cameras give way a little, holds everything together that meets in a corner, and keeps the lines calm. A thread that disagrees with all others loses its voice, a line the photos cannot agree on is listed in not_used and goes with its neighbours. Sharp edges, folds with radius_mm of 8 or less, are read as a step too: there the light jumps at the edge itself, whatever it mirrors, so three photos fix a ledge in space like a joint. Soft creases are not pulled: light alone does not say where they are.

**A ledge in the wrong depth is mush.** On a real car every joint was right to 2 mm and every outline to 4, and the raised block of the rear bumper still looked like a dent: its bevel had been drawn in one photo and lay 20 mm too deep at the corner, where neither a joint nor the outline of the car runs. Four photos put it right to 1 mm. So look at edge_mm of every ledge, bevel and frame before anything is made stronger with turn_deg: an edge that lies wrong does not get better by being sharper.

- share 0.5 goes half the way. For a plan that did not build at full length.
- Corners, and the lines that end in them, are put together again at the end (came_together), so the plan closes.
- **unseen is the honest number.** Each of the best photos is left out once, everything is solved without it, and only then is it asked. Every line is judged for itself: what came nearer in photos that had no say goes there, what went astray stays with its neighbours and is listed in astray. So lines that lie as well as the photos can tell do not hold up a ledge that is still 8 mm off. unseen counts all lines, also those. If neither joints nor edges fit better than before, the status is FAIL: do not build that plan.
- joints_before and joints_after say how far lines lie from their threads. On a real car with 11 photos that thought itself finished it was 3.2 mm in the middle and 7 to 13 at the worst places, afterwards 1.0. In photos that had no say it halved as well. The outlines of the same car lay 5 mm off in the middle and up to 12 at hood and fender, one round later 3 mm and up to 10. A painted panel comes only part of the way in one round, because its joints and its shading hold it: go round again, and say to the user what is still off.
- The new plan holds the lines as they lay on the finished body plus their move. Its edits are empty, they are in the lines already.
- Two threads that run side by side, like the two edges of a bright strip, can both fall for the darker one. Set the weaker one to none and give it its width with bands.
- Where a joint ends on another line it may slide along that line, and only then. Short joints that lean the wrong way are cured by this.
- What the outlines say in at least two photos goes to the lines around the place and, as rim.json, to the sheet itself. outline_agreed tells how many readings were kept and how many contradicted the rest. outline false leaves all that out.
- Corners and steps keep the room the plan gave them, and the floor of a pocket is not laid deep twice.
- **stay names lines whose place is known**, from three photos read by hand or from a drawing. No reading moves them. But the metal does: sheets, gaps and rolled edges take a line 2 to 4 mm to one side in every build, always the same way. So they are treated like a press tool, which is made wrong on purpose by as much as the sheet springs back: held.json keeps where the line belongs, and the next drawing gets on top what the last metal took, 6 mm at the most. Leave held in the plan, it is the only place that still knows the true line.
- **Less than a millimetre is noise.** A reading is good to a mm or so, in depth hardly that. What asks a line that was read for less than about 0.8 mm over 60 mm of its length is left alone, or lines that lay right go for a walk of a mm every round.
- **A line stays as calm as it was drawn.** The finished metal bends every line a little where nets meet, and readings differ by a mm or two from place to place. Drawn into the line, round after round, both make a worm of it: on a real car straight window edges had got kinks of 6 degrees that way, and tight corners broke. So at the end all lines move once more together, by the calmest movement that still says what was read. calmed names each line that would have got a kink, how many degrees it had in the drawing, how many the readings asked for, how many it has now, and how many mm that cost. A line there that gave more than 3 mm has a corner nobody drew: look at it.
- **The metal carries every line a little away from its drawing, and each time by the same way.** A gap gets its width, a sheet pulls the line to itself. On a real car this was 1.5 mm in the middle and 4 at the worst places, and two builds with different lines had it 92 percent alike. Whoever draws the next line where the photo saw it finds it beside that place again and wonders why nothing comes nearer than 2 mm. So the next drawing is the last drawing plus what the photos ask for, not the finished line plus that.
- **One panel is one sheet.** How far it lies from the photos may tilt and bow over the panel, but not leap. Two photos that both end at a roof rail agree with each other, and together they once raised two humps of 14 mm on a roof. All outline readings of a panel are laid on one calm field, and what stands off it by more than 6 mm belongs to something else: outline_not_this_sheet counts them.
- A joint beside black glass has a dark side and a light one. It is read as a gap between two tones, or it would come out 2 mm too far on the glass.
- Small parts that no photo reads, like the lip below a spoiler, go along as a whole with what was read around them.
- **Depth at the tail comes from the side.** Lines on a rear bumper read in three photos from behind fitted each other to half a pixel, and all of them stood 15 mm too far out: such photos are taken from 30 m away and tell what lies in front of what, not how far back it all is. In a photo from the side the same bumper is an outline. Compare it there at several heights before the lines go into the plan, and move them as one, not each by itself.
- **One sweep over the middle of the car.** The edge of a bonnet, a ledge, a bumper step runs from one side to the other as its own mirror image and is drawn with one stroke. How high it lies and how far out are even curves of 3 or 4 numbers each. Photos from far behind tell the height to half a millimetre and the depth hardly at all, so the depth wanders by a centimetre or two and nobody notices, except the sheet beside it. The simplest such curve that the photos cannot tell from the line takes its place, and its corners go along. in_one_sweep in the report names them. A line with a corner in it, or one that photos see from the side, is left alone. To draw such a line yourself, read 20 places on it in three photos and fit the curve: if it does not come within a third of a pixel, it is not one line.
- **The calmest line the photos cannot tell from this one.** A line keeps the bumps it was once drawn with, because no reading is clear enough to ask for so little, and every bump breaks the light. So each line is laid once more without them and looked at in every photo, a hand's breadth at a time. If it lies as near to the readings as before, it takes the place of the other. Corners stay, bumps that the photos show stay, and what no photo reads gives way by 1.5 mm at most. without_bumps in the report names them.
- A shut line above a dark recess, like the lower edge of a tailgate over the number plate, has shadow on one side for part of its way. As a dark thread it wanders into the shadow. Give it kinds {"GateLow": "step"}.
- After it look at LINE_SWAYS in live. The photos pull a little to and fro, a car line does not.

## What the photos cannot say

Ask for photos with doors, hood and tailgate open, and for pictures of single used parts: a door on a scrapyard floor shows in one look what forty photos of the closed car do not. What to read there: which strip comes off with which part, where a black corner piece ends, how wide the flange is under the arch moulding, where the hinges sit, whether the number plate sits in the tailgate or in the bumper. Look at such pictures, name the source to the user, and do not put them into anything you deliver.
