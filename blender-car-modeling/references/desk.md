# The desk: a line moves, the metal follows

`draw` and `sketch` read every photo, solve every sheet and forget it all again. For the first look that is right. For moving one click by three pixels it is not: whoever has to wait for each answer tries five things where fifty were needed. The desk keeps the car in memory. One order moves a click or changes a turn, only that line is read again, only the sheets around it are solved again, and one or two seconds later the metal stands beside the photo.

~~~powershell
python -B $T desk open draw.json desk1                 # once, half a minute. The process stays behind
python -B $T desk desk1 "nudge Belt P1 2 0 -3"         # a second: click 2 of Belt goes up by 3 px in photo P1
python -B $T desk desk1 "turn Belt 14; tell Belt"      # several orders with ; between them
python -B $T desk desk1 whole                          # everything anew, exactly as draw and sketch do it
python -B $T desk desk1 close
~~~

**Work here from the first complete drawing on.** Clicks and turns are tuned at the desk, and `live` is run once the faces look like the car.

| Order | What it does |
| --- | --- |
| `move LINE PHOTO CLICK X Y` | a click goes to this pixel. CLICK is its number from 0, `start` or `end`. What other lines have clicked on the same corner goes along |
| `nudge LINE PHOTO CLICK DX DY` | the same by so many pixels |
| `add LINE PHOTO CLICK X Y`, `del LINE PHOTO CLICK` | one more click behind this one, one less |
| `clicks LINE PHOTO [[x,y],..]` | all clicks of a line in one photo |
| `turn LINE DEG [DEG ..]` | how far the metal turns at a crease, from its start to its end |
| `look PHOTO x0 y0 x1 y1` | what the picture shows from now on. `look auto`: around whatever changed. `look all`: all of the car in every photo |
| `tell LINE` | its clicks, its turn and how the metal took them |
| `undo` | the last order never happened, up to thirty times |
| `say LINE {"kind": "gap", ..}`, `drop LINE` | new lines, other kinds, lines less. The cells change with them, so everything is done anew, as with `whole` |

A photo in which a line was clicked on both halves of the car is `P1.left` or `P1.right`.

## What comes back

**desk1/desk.jpg**: one row for each photo that shows the line. The photo with the line as the metal has it now, in green; the metal; the metal under hard stripes, which run on calmly over good metal and break only at a crease. Look at it after every order.

- `beside_clicks_mm` by photo: how far the line on the metal passes beside its clicks, in the middle and at the worst. When it stays large the sheets hold against it: another line nearby lies at the wrong depth, or two photos were clicked on two different edges.
- `turn_deg` asked and has, the latter at its weakest, in the middle and at its strongest.
- `sheets_miss_mm`: how far the faces on the two sides of the line miss each other. Over 3 one of them is asked for something it cannot do.
- `went_mm`: the lines that came along, and how far.
- `still_moving_mm`: over 1 the sheets farther off have not heard of it yet. They go on settling while nobody asks, and the next picture has it.

Every order is written into desk1/draw.json at once. That is the drawing. `whole` answers with the plan to give to `live`. After two hours without an order the process goes by itself, and the next order starts it again from that file. The process listens on this computer only and takes orders only from whoever can read the folder.

## How true the quick answer is

The lines come out where `draw` would put them, to 0.2 mm. The sheets around them are solved with the same equations, and the rest stay as they are. On a real car the answer of the desk and a complete run differed by half a millimetre at half of all lines and by up to 3 mm at nine out of ten. At a few far from the change it was up to 11 mm, because a complete run also decides anew how soft each sheet has to be. So end a round with `whole`.
