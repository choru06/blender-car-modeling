# Trace: cameras and lines in one drawing

`trace` works like a CAD sketch over all photos. A line is a chain of simple runs. Runs meet in corners, corners have a rounding. All cameras, all lines and all rough clicks are solved together, so a camera is held by thousands of edge samples and a line by every photo that shows it. A precise lens and viewpoint matter as much as the lines. Errors in one always end up in the other.

~~~powershell
python -B $T trace trace.json traced
python -B $T live live.json body
~~~

~~~json
{"images": {"P1": "photos/nose.jpg", "P2": "photos/side.jpg", "P3": "photos/tail.jpg"}, "cameras": "draft/request.json",
 "points": {"hub_front": {"start_mm": [-1300, 850, 328], "known": {"x": [-1300, 1], "z": [328, 4]}, "clicks": {"P1": [748, 824], "P2": [723, 869]}}},
 "lines": {"Fog": {"runs": [3, 3, 2, 3], "closed": true}, "DoorGap": {"runs": [4], "edge": "gap"}, "Opening": {"runs": [3, 3, 3], "across": "both"}},
 "clicks": {"P1": {"Fog.0": [[1085, 535], [1200, 520], [1400, 512]], "Fog.1 far": [[72, 505], [55, 745]], "Opening.0 both": [[310, 550], [880, 580]], "DoorGap.0 part": [[20, 80], [32, 300]]}},
 "joins": [["DoorGap@end", "Sill.0", 2], ["Trim@start", "Frame@end", 4]],
 "known": [["Skid", 0, "x", -2168, 8, "photos at eye level do not show how far it stands out"]]}
~~~

cameras come from [aim](aim.md), which needs no start. Its trace-start.json already holds images, cameras and points: add lines and clicks.

## Clicking

1. Enlarge the photo until one car detail fills the picture and lay a pixel grid over it. Read clicks there, not in the whole photo.
2. Click the straight or calm part of each run and stop before the rounding begins. Two clicks for a straight run, three or four for a bent one. `trace` moves them onto the edge.
3. Every line needs at least two photos from clearly different directions, better three or four.
4. `Fog.1` is run 1 of line Fog on the near side of the car. `far` is the other side of the same photo, `left` and `right` are the sides of the car itself and are needed for photos taken straight from the front or rear, `both` a run across the middle seen on both sides. `part` marks a run that the picture or another part cuts off, so its ends do not count.

| Field | Meaning |
| --- | --- |
| runs | Points per run. 2 is straight, 3 a gentle bow, 4 to 6 a longer calm curve, 7 to 9 a wheel arch. Start low. |
| edge | step (border of two tones), gap (dark joint), ridge (bright line), none (trust the clicks) |
| across | Which end lies in the middle of the car: start, end or both. The other half is the mirror image. |
| calm | How stiff a run is. 0.12 suits body lines, 0.6 a wheel arch. |
| joins | A line end that lies on a run of another line or on its end, with the allowed distance in mm |
| known | One coordinate of one control point with its tolerance and the reason. For depth that no photo shows. |
| points | Wheel centres and other landmarks. At least three known distances fix the scale. |
| rounding | Your own trim per corner, null where the photo decides |
| hold_cameras, previous | Solve lines only, or continue from an earlier control.json |

## Lens and crop

Press photos are often cropped after export. The focal length in EXIF is then only a lower bound, and the optical centre need not be the middle of the picture. `trace` solves focal length and centre for every photo and reports both. Use pictures without lens distortion. Road test photos in magazines are usually corrected already.

Keep one or two photos out of the drawing and compare them afterwards. The median error there is the honest one.

## Read the result

- median_px_per_1000 below 0.5 is good. LINE_OFF_EDGE names a run that leaves its edge.
- misread lists clicks that contradict all other photos. They were left out. Look at a few of them: if they were right, the others are wrong.
- CAMERA_LOST stops the work: most lines of one photo contradict all others.
- DEPTH_UNSURE names a line, the direction and the distance it could move without any photo noticing. Most often that is how far a level line stands out at nose or tail. Look for a photo from above or from the side before you use `known`.
- ONE_PHOTO_ONLY means the depth is a guess. Search for another picture.
- corners shows trim_mm on both sides of each corner, the turn and how many photos agreed. ROUNDING_ASSUMED was not visible anywhere.
- Open trace-*.jpg and look along every line. lines.json goes to `live`, request.json to the older tools. Lamp internals, trims, handles and other small lines are quicker with [wire](wire.md) once a first body exists.
