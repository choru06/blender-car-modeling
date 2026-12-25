# Aim: where each photo stood, and through which lens

The first step after collecting photos. `trace` refines cameras but needs cameras to start from. `aim` finds them from nothing: click five to twelve named places in each photo. No wheel ellipse, no straight steering, no order of photos. A photo from straight ahead without a wheel works, because it shares places with the others.

~~~powershell
python -B $T aim aim.json aimed
~~~

~~~json
{"images": {"P1": "photos/nose.jpg", "P2": "photos/side.jpg", "P3": "photos/tail.jpg"},
 "car": {"length": 4300, "width": 1800, "height": 1560, "wheelbase": 2640, "front_overhang": 860, "tyre": "215/50R18"},
 "clicks": {
  "P1": {"hub_front right": [748, 824], "ground_front right": [752, 931], "lamp_front_outer right": [905, 640], "lamp_front_outer left": [1312, 622],
         "plate_front middle": [1180, 805], "mirror right": [690, 470], "screen_low right": [805, 455], "screen_low left": [1130, 448]}},
 "views": {"P3": {"cropped": true}}}
~~~

## Clicking

1. Say which side of the car, as its driver sees it: left, right or middle. Not the left of the picture. In a photo of the nose the right side of the car is on the left.
2. Eight places per photo, spread over the car: near and far end, low and high. Both ends of the car matter more than many clicks close together.
3. Use the names below where you can. aim knows roughly where they are on any car. Any other name works as well when two photos show it, for instance "fuel_door_front right".
4. The same name is the same physical corner in every photo. When unsure which corner of a lamp it is, leave it out.
5. Read clicks from an enlargement. 2 px in a picture 1000 px wide is good enough here.

| Name | Place |
| --- | --- |
| hub_front, hub_rear | Middle of the wheel cap. Give the scale: at least one photo needs both on one side |
| ground_front, ground_rear | Where the tyre meets the road |
| lamp_front_outer, lamp_front_inner | Headlamp: corner farthest back on the wing, corner nearest the grille |
| lamp_rear_outer, lamp_rear_inner | Tail lamp: corner farthest forward on the side, corner nearest the plate |
| mirror | Outermost point of the housing |
| screen_low, screen_top | Lower and upper corner of the windscreen |
| rear_glass_low, rear_glass_top | The same at the back |
| badge_front, badge_rear, plate_front, plate_rear | Their centre, always middle |
| door_front_low, door_split_low | Lower end of the front door gap, and of the gap between the doors |
| bumper_front_low, bumper_rear_low | Lower outer corner of the bumper |

## Fields

| Field | Meaning |
| --- | --- |
| car | From the data sheet, in mm. Width without mirrors. front_overhang if you find it: without it the wheels are right but the box may sit a little too far forward or back. track_front, track_rear if known |
| views | cropped: true when a photo was cut after it was taken, as most press pictures are. Then the optical centre is solved too. f_px when the lens is known. seen_from (front, front right, right, ...) only when a photo is hopeless |
| points | A place of your own: {"fuel_door_front": {"about_mm": [900, 870, 800], "sure_mm": 100}} |
| hold | Clicks that take no part, written like clicks. held_px_per_1000 is their error |

## Read the result

Open aim-*.jpg first. Red is what you clicked, blue where the car says it is. Yellow is the box of the data sheet, green the wheels, blue line the middle of the car, pink the horizon. If box and wheels do not sit on the car, the camera is wrong, whatever the numbers say.

- left_out_px_per_1000 is the honest error: every click is predicted by a camera that never saw it. Below 6 is a good start for `trace`.
- unsure_px_per_1000 and lens_unsure_percent say how far the camera could be off without the clicks noticing.
- SIDES_SWAPPED: left and right were mixed up. They are exchanged for this run. Correct clicks.
- MISREAD: one click contradicts all others and was left out. Look near expected.
- CAMERA_LOOSE: a near camera with a wide lens and a far one with a long lens explain the clicks alike. Add places at the near and far end.
- CAMERA_BAD: do not go on with this photo. Another trim or year, wrong names, or a mirrored picture.
- LOOKS_CROPPED: set cropped to true and run again.
- ODD_PLACE: another corner was clicked under this name somewhere.

A camera from five clicks is not checked by anything. If one of them is wrong nobody notices.

## Go on

trace-start.json holds images, cameras and all named places with their clicks. Add lines and their clicks and give it to [trace](trace.md). `aim` is a start: lines along whole edges make the cameras more exact, most of all the doubtful ones.
