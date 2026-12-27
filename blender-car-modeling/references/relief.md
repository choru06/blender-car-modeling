# Recess or bead · 음각과 양각

**작업 기준**은 가공하기 전의 곡면이다. 차 밖으로 나오면 `raised` (+), 안으로 들어가면 `recessed` (−)다. 보닛 중앙이 양 끝보다 49 mm 높은 상태에서 17 mm를 눌러도 양 끝보다 32 mm 높다. 양 끝점만 연결하면 음각의 방향을 틀릴 수 있다. 밝기, 노말맵의 단일 색 채널, 국소 곡률의 부호도 각자 다른 물리량이다.

Ask one local question. Choose the evidence you already have. Keep a held angle and preserve the master. Use the CLI from host Python with `python -B <skill>/scripts/car.py relief check.json new-folder --compact`. Relative paths resolve beside the job JSON. Every mode is read-only. Each addresses one feature.

| Available | Choice | What can be claimed |
|---|---|---|
| Blender before and after | `Skin.relief` or `body` + `master` | Measured exterior-axis change on the evaluated mesh |
| One complete sheet | `body` | Estimate from unaltered flanks |
| Fixed physical landmarks | `rig` + `ties` | Registered section with fixed-camera uncertainty |
| Glossy unmarked paint | `rig` + `master` + `probe` | Conditional appearance preference |
| Saved depth sets | `bundle` and optional `cross` | Weak direction hint across views |

## Make both signs cheap

Keep the topology. Start from a single editable exterior sheet. Run on a copy in Blender. Use the scene's world coordinates in mm. Keep the subdivision level identical for both snapshots.

~~~python
from car_tools import Skin, relief_key
import bpy
obj = bpy.context.active_object
before = Skin(obj, "top")
key = relief_key(obj, "top", [-1755,0], [385,322], trial_mm=17)
for value in (-1, 1, 0):
    key.value = value
    bpy.context.view_layer.update()
    cut = Skin(obj, "top").relief([-1755,-560], [-1755,560], master=before)
    print(value, cut["sign"], cut.get("center"))
~~~

A relative key at zero leaves the mesh at its starting position. Set −1 for a recess or +1 for a bead. The smooth elliptical trial has zero height, slope and second derivative on the rim. Its sampled cage and SubD result can differ. Sculpt the key afterwards for the real section. Optional `vertices` restricts the editable control indices. Isolate overlapping sheets, preserve borders, make sure the selected region includes the falloff and keep gaps separate. The helper supports local, single-user meshes in object mode. It does not commit changes, recut topology or infer which panels are safe to move.

The drawing coordinates are XY on top, XZ on left or right, YZ on front or rear. Positive displacement points out along +Z, −Y, +Y, −X and +X respectively. These offsets measure axial change. They do not give material thickness, true normal clearance or manufacturing dimensions. For a steep return choose another view.

## Verify the evaluated profile

Use [focus](artist.md) captures of the same parts before and after the edit. A folder containing `skin.npz` is also supported for a live skin. Use `material` only with live folders.

~~~json
{"body":"after/focus.npz","master":"before/focus.npz","view":"top",
 "cuts":[{"a":[-1755,-560],"b":[-1755,560],"span":[0.2,0.8]}],
 "min_mm":0.5,"expected":"recessed"}
~~~

- Cut **across** the feature. Put the original skin at both ends and bracket the entire changed zone with `span` fractions. The midpoint of that interval is the intended feature centre. Default 0.2 to 0.8. For a long feature repeat the cut near the entrance, middle and runout. Test different features separately. Split a bead and adjacent trough where possible.
- Without a master, the robust quadratic fit excludes the central span. It is checked against a cubic and a shorter shoulder fit. Uneven support, opposite lobes, masks, steps, high noise and inconsistent cuts can force review. A fitted base can be wrong on an inflection or at an original styling break. Prefer a saved master there.
- `center_mm` is the median signed centre offset across valid cuts when a direction is resolved. `section.svg` shows the first usable trace with its chord removed and its vertical scale exaggerated. The raw chord, local offset, noise threshold and full profiles are in report.json. The tolerance defaults to 0.5 mm. Set it for the task.
- With a master and `expected`, a verified reversal fails. A weak estimate requires review. `mixed` means opposite lobes or inconsistent cuts. `flat` means within the supplied tolerance of the master. `unknown` means hold the edit. An estimate cannot certify a real car. A check against a wrong master can still pass.
- For direct arrays, `car_tools.relief_profile(z, reference=z0)` expects ordered **outward** values. Reverse the physical direction of the drawing axis first for a left or front section. Never invert the verdict to match a guess.

## Fixed landmarks

Use an [aim](aim.md) registration with actual repeated points. Tie a physical edge, factory stamp intersection or tracking mark. Reflections, shadows, travelling silhouette tangencies and pixel positions projected from a proposed shape cannot validate that shape. Check an unused photo.

~~~python
# Each entry maps registered image IDs to source [x,y] pixels of one physical mark.
# left_outer, left_inner, middle, right_inner and right_outer are the artist's picks.
check = dict(rig="aimed/request.json", master="before/focus.npz", view="top",
             ties=[left_outer,left_inner,middle,right_inner,right_outer], noise_px=1.0)
~~~

With a master, four flank anchors and a central tie are enough for a coarse test. Sample more often through the feature for a real profile. Without a master supply at least four ties per flank and five inside. About 21 to 31 well-spaced points work for the default span. Use multiple calibrated angles for each point. Ordered ties must form a straight section in drawing space. Weak parallax, high reprojection error or excessive uncertainty cause an abstention. `noise_px` describes click error. Camera and master bias are additional sources of error.

## Smooth paint with no fixed mark

~~~json
{"rig":"aimed/request.json","master":"before/focus.npz","view":"top",
 "probe":{"center":[-1755,0],"radii":[385,322],"trial_mm":17,"angle_deg":0},
 "select":["front","angle","reverse"]}
~~~

Use 2–4 clearly separated, registered angles and an aligned, **unmodified** base panel. No learned model is needed. The `rig` supplies cameras and image paths relative to that file. Use one broad shallow feature, unbroken glossy paint and clean support around it. Radii are half-widths in the drawing plane. The first axis rotates toward the second by `angle_deg`. Choose a plausible trial height for comparison. It never becomes an inferred depth.

For each photo, the tool samples nearby untouched paint and uses reflected direction, normal and incidence to estimate appearance. It intersects the same camera rays with the base and both signs at half and full trial height. The same valid pixels are scored for all five hypotheses. Lower mean RGB error is better. An edit must improve on the unchanged panel, beat the opposite sign and win across spatial blocks.

`surround` uses only unchanged paint. `held_blocks` alternately hides groups of tiles and predicts them from other regions, excluding samples that share pixels. These are correlated diagnostics. Together they supply at most one vote per photo. At least two informative angles must agree with no opposing vote. `unknown` is a useful outcome. The cutoffs are heuristics. For the underlying appearance assumptions see [Oxholm and Nishino, ECCV 2012](https://vision.ist.i.kyoto-u.ac.jp/pubs/GOxholm_ECCV12_natgeom_preprint.pdf). This small trial comparison is a separate heuristic.

This approximation assumes similar illumination across nearby paint and enough reflected directions in the surround. Judgements are conditional on the master, camera and trial shape. Close lamp panels, adjacent parts, shadows, window glass, a graphic, matte paint or an occluded surround may defeat it. Mask other materials, occlusion and shadows using `masks` keyed by view, 8-bit L, white for clean paint. The tool does not ray-test other objects. If uncertainty matters, verify again on another camera, a shifted footprint and a slightly different starting surface. Keep the competing shape keys if evidence changes.

## Depth hints

~~~json
{"bundle":"joint","cross":"fast","cuts":[
 {"view":"front","a":[886,430],"b":[369,424]},
 {"view":"angle","a":[776,440],"b":[380,343]}]}
~~~

Use [cues](cues.md) on the same visible side. Each cut is a different angle on the same feature, in original pixels. Use a cross set from the other backend. The check fits the flanks in normalized inverse depth and rejects masks, jumps and weak signals. `Cues.relief(view,a,b)` gives a single-view diagnostic. Repeat images are weak evidence. Grayscale is useful for matching reflection structure. A normal derived from a depth map shares its errors.

**마지막 확인**은 기하와 반사를 따로 한다. 원래 외판과 단면을 대조한 뒤 스트라이프를 움직여 핀칭·울렁임을 확인한다. 손잡이 포켓의 바닥, 그 둘레의 솟은 립, 날카로운 단차, 절개선은 서로 다른 구조다. 형상을 맞춘 다음 원래 패치의 흐름에 맞게 루프를 배치한다. 같은 조명과 카메라로 다시 비교하고 바뀐 부위만 평가한다.
