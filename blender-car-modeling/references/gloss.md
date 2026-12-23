# Gloss: does light run over the model as over the real car

Lines can fit every photo and the sheet between them can still bulge. Paint is a mirror, so the photos already show how the real sheet bends. `gloss` uses all paint pixels of one photo to work out the sky, horizon and ground around that car, then predicts how bright each pixel would be if the real car had our shape.

~~~powershell
python -B $T gloss gloss.json light
~~~

~~~json
{"cameras": "traced/request.json", "images": {"P1": "photos/side.jpg"}, "body": "body/skin.npz", "panels": "body/panels.json", "skip": ["Roof*", "Plate"]}
~~~

Skip panels that have another colour in some photos, such as a two-tone roof, and everything covered by a number plate.

## Read the result

- gloss-*.jpg shows photo, prediction and difference below each other. Blue: the real paint is brighter than our shape allows. Red: darker. Neighbouring blue and red bands along a line mean that the real fold is stronger, weaker or somewhere else.
- mean_difference is the number to bring down. Run it before and after every change of the sheet. A smoother looking body with a higher number is a worse body.
- model_wavier above 1.4: we have waves the car does not. Below 0.6: the car has a bend we lack.
- light_explained is how well the surroundings could be worked out. Below 0.45 trust the photo less.
- Mirrors, handles, badges, shadows, trees and people reflected in the paint differ as well. Judge by the picture, not by the number of one panel.

Correct the lines around the worst panel, their depth, or the radius and hold of its fold in `live`. Then compare again. gloss finds the place and changes nothing. To let the photos bend the sheet, use paint in [live](live.md), with one or two photos held out.

The idea follows shape from shading and reflection lines (Horn, Klass, Tosun and others 2007).
