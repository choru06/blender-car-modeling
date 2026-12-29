# Photo cues for an editable vehicle

Use this when an actual shape decision is unclear. Examples include whether a haunch sits outboard of the door, how a scoop rolls under, and whether a broad shoulder faces up or sideways. Make the edit yourself. Keep the colour photograph, original stations and a held-out camera. Return to [registration](aim.md) if a rim or a physical landmark disagrees.

## Pick a few views

Run `python -B <skill>/scripts/car.py cues <json> <new-folder> --compact` in host Python for each operation. All relative paths in a job use the JSON's folder. Each stage can be used separately. The tool makes no network requests.

~~~json
{"scan":"photos","hold":["P12","P28"]}
~~~

Call the destination `index`. Use filenames without extensions as IDs. The default scan makes contact sheets for up to 400 local files, groups 35 mm equivalent EXIF values and marks matching thumbnail bytes. Reserve whole shoots before scanning. Held files are hashed without decoding pixels, so re-encoded or cropped copies of a held frame can escape detection.

### Shortlist before registration

~~~json
{"scan":"photos","hold":["P12","P28"],"shortlist":4}
~~~

Or use `{"scan":"board/catalog.json","shortlist":4}` after [references](shape.md#collect-and-select). This reads only active `shape` photos and verifies their hashes. The shortlist needs no weights. It produces one ranked page for up to 16 picks. Other working frames stay in `index/catalog.json`.

Open `index/index-01.jpg`. OpenCV compares 64 × 48 colour thumbnails and local differences to group likely resized or recompressed copies. Inspect `near_copy_of` in `report.json` for missed angles. Ranking favours detail, exposure, resolution and different brightness patterns. Backgrounds can dominate. Dark, bright and soft labels are thumbnail warnings. Verify focus, identity and camera angle yourself.

After inspection, optionally pass confirmed `view_hints` by photo ID for a new shortlist.

Prefer `lighting:"studio"` with `reflection:"low"`. Other lighting values are `diffuse`, `direct`, and `unknown`. A high-glare studio view loses its lighting bonus. Set `fits:false` to exclude an incompatible trim from this shortlist. This ranking uses the supplied observations. It does not infer a studio shoot from a white background. Test the [primary lines and silhouette](primary-form.md) together before panel work.

~~~json
{"scan":"photos","shortlist":2,"view_hints":{"P1":{"azimuth_deg":42,"reflection":"high"},"P2":{"azimuth_deg":45,"elevation_deg":8,"reflection":"low"},"P3":{"azimuth_deg":90,"reflection":"high"}}}
~~~

Use camera position around the car in degrees (0 front, +90 on +Y, −90 on −Y, 180 rear, range −360 to 360). Add elevation above horizontal (−90 to 90) when known for both views. Ranking favours straight ends, near profiles and well-separated quarters over small moves. Pairs missing a bearing use thumbnail differences. Rate distracting reflections on the target panels as `low`, `medium` or `high`, even without angles. Prefer P2 over comparable P1 but keep a unique side like P3. Omit unknowns. Brightness, white paint and glass alone establish neither glare nor angle. Check supplied values in `report.json` under `views.<id>.hint`.

Edit `select` in `index/shortlist.json` to prioritise overlapping views from one `lens_groups` entry. Check crop and wheel visibility. Use this file directly with `python -B <skill>/scripts/car.py cues index/shortlist.json fast --compact` for V2, or transfer the reviewed IDs to `references` under `maps.select` when using its catalog. Bake rotation and check extreme aspect ratios before rescanning.

Choose a coherent group with the same car, trim and lens family, useful overlap, both sides where asymmetric, and some change of elevation. Keep detail crops, other focal lengths, and open or moved parts separate. Use [gather](gather.md) to find a missing angle. More copies of one angle cost compute and may give the wrong surface more weight.

## Compute once

Start with V2 Small for fast foreground order. Use DA3 Small for joint shape cues. Each runs independently. Example files beside the index folder

~~~json
{"catalog":"index/catalog.json","select":["P5","P25","P32"],"backend":"v2","show":"P5"}
~~~

~~~json
{"catalog":"index/catalog.json","select":["P5","P25","P32"],"backend":"da3","show":"P5"}
~~~

Save to new folders `fast` and `joint`. Or give an explicit image dictionary such as `{"images":{"P5":"photos/P5.jpg","P25":"photos/P25.jpg"}}`. DA3 is the default. A calibrated example uses [aim](aim.md)'s request.json with camera transforms and matching original frames

~~~json
{"rig":"aimed/request.json","select":["P5","P25","P32"],"condition":true,"backend":"da3","threads":6}
~~~

- `condition` is false by default. Enable only for a trusted multi-view rig. Poses and field of view inform DA3. Its camera encoder uses focal length, so avoid a large off-centre crop. The registered principal point is used when deriving normals. Check the aim report first. A focal discrepancy over 10% triggers a review even when the map looks plausible.
- Use upright sources. Any optional `masks` map contains file paths to source-sized single-channel 8-bit images. Values above 127 keep samples. Masks are applied after inference. Exclude glass, people and the background when appropriate. A full frame is still visible in the contact sheet. Keep all outputs private unless cleared.
- Groups support 1 to 16 frames. With DA3 use matched aspect ratios. Use `width` in multiples of 14, default 504, maximum 1008. Start modestly. Use `device` set to cpu (default), or cuda with a compatible DA3 torch installation. For a grayscale input experiment set `gray_input` to true in a separate run. Gray preview is always available.
- `view-01.jpg` contains RGB, brightness, near-bright inverse depth and, for DA3, a derived camera normal. Dark blank areas are invalid. Colour channels encode right, up and toward camera. This is a view-space estimate, unsuitable for a tangent-space material socket. Strong discontinuities and unsupported stencils are blanked. Do not treat grayscale as depth. A normal derived from estimated depth inherits its errors.
- The numerical source is each `.npz`. V2 produces relative disparity with unknown offset. DA3 produces relative optical depth. A pose-conditioned result still has no certified scale. Do not compare brightness across photos. `confidence` is a model score, not a probability. No result authorizes changing a measured gap, lip or panel thickness.

## Read a few numbers

For a stamped groove or bead, use [relief](relief.md). A groove on a crowned bonnet can sit above the straight chord. Local brightness may change with the studio reflection. Preserve that ambiguity until better evidence resolves it.

Reuse a folder without loading a network. Use pixel indices in the original photo, x right, y down. For a pair, a means the first pixel is estimated closer, b the second. Add `cross` to require the same ordering from two non-identical runs of this photo. Cross checks can still agree on the wrong order. Use a new viewpoint for verification.

~~~json
{"bundle":"joint","cross":"fast","queries":[{"label":"hubs","view":"P5","a":[2274,2142],"b":[3498,1870]}]}
~~~

For a point omit b. For a straight section include b and count. The result is departure from a straight chord in inverse depth, normalized by that single view's robust span. Positive means toward the camera. Never interpret this value as millimetres. Reject a line crossing a silhouette, reflection edge or unrelated part.

~~~python
from car_tools import Cues
c = Cues("joint")
hint = c.compare("P5",[2274,2142],[3498,1870],cross=Cues("fast"))
surface = c.point("P5",[1810,1520])
profile = c.section("P5",[1180,1510],[1730,1530])
~~~

Use the numbers only on the matching image. The Python reader requires NumPy and can run in Blender. It loads only the frame requested. For original mesh evidence, project the same points with [Shots and Skin](artist.md) and compare [focus](artist.md#one-look-at-the-decision) geometry, wire and stripes. Preserve separate creases where highlights genuinely turn. A camera observation never dictates the cage.

## Optional inference dependencies

Inference runs on the host. V2 needs onnxruntime. DA3 needs torch, safetensors and PyYAML. Both need NumPy, Pillow and OpenCV. No additional Blender package is required.

The repository excludes model weights and upstream inference modules. If you already have a trusted offline bundle, keep its `assets/cue_runtime` subtree together. Otherwise install the corresponding upstream packages in your own Python environment and give an explicit local `weights` path. See the pinned filenames and digests in `scripts/cue_models.py`. A job cannot supply Python import paths. Only run reviewed application code in a trusted environment.

- [V2 Small ONNX](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx) uses model.onnx.
- [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) uses model.safetensors. The adapter uses the inference classes of [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src) and einops, addict, OmegaConf. The inference modules were tested locally without the upstream training or web application stack.
