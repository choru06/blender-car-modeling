# Blender 자동차 모델링 스킬

## OpenCV로 설계 시작하기

사진이 많으면 [사진 선별](blender-car-modeling/references/cues.md)로 시작한다. 기준점과 초점 거리가 있으면 [카메라 등록](blender-car-modeling/references/photo-pose.md)을 하고, [대응점 찾기](blender-car-modeling/references/photo-match.md)로 같은 모서리를 확인한다. 검증용 사진은 따로 보관한다.

- 큰 외형은 [여러 시점의 마스크](blender-car-modeling/references/photo-sections.md)로 단면이 들어갈 범위를 먼저 잡는다. 보이는 윤곽은 시점마다 다른 표면을 가리킨다.
- 도어 틈처럼 같은 선이 보이면 [사진에서 선 추적](blender-car-modeling/references/photo-workflow.md)으로 짧은 구간을 따라간다. `Study.photo_rail`의 첫 두 사진이 제어점을 정하고, 추가 작업 사진은 안 맞는 선을 걸러낸다. 어두운 선만으로 홈의 깊이나 단차 방향을 정하지 않는다.
- 기존 차체는 `Study.with_contour`로 작업 사본에 윤곽을 표시한 뒤 `try_section`으로 수정 효과를 확인한다. 같은 사진은 `p = s.photo("P1")`로 한 번 열고 `p.trace(...)`를 반복한다.

## 사진 두 장에서 한 부위씩 좁히기

`s = Study("given.json")`을 만들면 메시 없이도 `g = s.guides(width=1800)`으로 작업용 카메라를 부를 수 있다. 전체 사진을 1800픽셀 너비로 표시한 예다. [공통 모서리](blender-car-modeling/references/photo-guides.md#start-without-a-mesh)를 같은 순서로 찍고, 가려진 곳은 `None`으로 둔다.

~~~python
corners = g.anchors({"P5": [[1281, 490], [1465, 540]],
                     "P32": [[555, 496], [790, 575]]}, noise_px=2.5)
~~~

한 사진에 좌우 유리 끝이 함께 보이면 `g.mirror_trace("P32", near, far)`로 대칭 가설을 시험한다. 원근 때문에 반대편의 대응점이 같은 높이에 놓이지 않을 수 있다. 실차 사진 수를 셀 때는 한 장으로 유지한다.

작업 사진에 윤곽 표식이 없다면 [`s.mark`](blender-car-modeling/references/mesh-study.md#start-from-unmarked-photos)로 표시한다. 예를 들어 `s.mark("P5", "roof", "up", clicks, width=1800)`은 잘리지 않은 전체 사진을 1800픽셀 너비로 축소해 읽은 좌표를 원본으로 변환한다. 미리보기의 일부를 잘랐다면 잘라낸 위치를 먼저 더한다.

서로 다른 시점에서 보이는 유리와 어깨선을 따로 확인한다. `scripts`를 Python 경로에 추가하고 카메라를 등록한 작업용 사진을 쓴다. 아래 수치는 예시이며 차종마다 다시 정한다.

~~~python
from photo_plane import plane

guide = plane("given.json", ["P5", "P32"], "glass.jpg",
              x=[-740, 1350], y=-640, z=[600, 1400], feature="window canopy")
print(guide["views"]["P5"]["trace_mm"])
~~~

1. [공통 눈금](blender-car-modeling/references/photo-plane.md)은 지정한 위치에 평면을 두고 원본을 펼친다. 수프라 사진에서 유리 윗선 뒤쪽의 두 표식은 Y가 −730 mm일 때 X가 756과 1109 mm, −640 mm일 때 947과 964 mm였다. 표시한 곳이 서로 다른 지점일 수 있다. 이 수치는 설계 가설이다. 창문 아래쪽과 도어 바깥 면은 별도 평면에서 다시 본다.
2. 차체를 그린 뒤 `s.diagnose(2)`로 오차가 큰 곳을 찾는다. [원본 확대](blender-car-modeling/references/mark-evidence.md)에서 `s.evidence("P4", "liftgate", 2, "edge.png")`처럼 표식 번호를 지정한다. 아이오닉 5 후면에서는 투영 위치 근처의 1201행과 표식 근처의 1239행에 각각 명암 경계가 보였다. 유리 하단과 차체 외곽을 섞어 측정했는지 먼저 확인한다.
3. [곡선](blender-car-modeling/references/section-rails.md)에는 고정점을 두고, 주변 외판과 함께 움직일 때는 [국부 보정](blender-car-modeling/references/section-trial.md)을 쓴다. `candidate, r = s.try_section("P2", "rear arch", axes="XZ", radius=[300,285,300], max_mm=12)`가 보류되면 `r["reason"]`과 `r.get("inspect")`를 읽는다. 검증 사진이나 허용치를 바꿔 오차를 숨기지 않는다.
4. 윤곽은 맞지만 반사가 꺾이면 `candidate, r = s.reflow("Fender", max_move_mm=8)`로 [안쪽 정점만 정리](blender-car-modeling/references/panel-flow.md)한다. 의도한 캐릭터 라인은 `sharp`, 장착점은 `fixed`로 지정한다. 작업용 사진과 반사띠, 이웃 부품의 간격을 보고 에이전트가 적용 여부를 결정한다.
5. [양쪽 도어 끝단](blender-car-modeling/references/panel-returns.md)에 각각 다른 소유자를 지정하고, `s.save_blend("Body.blend", uv="charts")`로 [메시별 UV](blender-car-modeling/references/study-uv.md)를 확인한다. 미러는 UV를 공유한다. 차량 전체를 한 번에 베이크할 때는 별도의 아틀라스가 필요하다.

**반사 개선 뒤 트림이 사라지는 경우**에는 [방향별 간격](blender-car-modeling/references/panel-standoff.md)을 확인한다. 오른쪽 외판 위에 있는 선이라면 `s.standoff("Quarter", "Trim", [0,1,0])`의 `minimum_mm`과 두 면 번호를 본다. `s.reflow(..., clearance=[("Trim", [0,1,0], 0.6)])`처럼 한계를 정할 수 있다. 서로 접하는 부품과 의도적으로 들어간 홈에는 다른 값이 필요하다.

**고정된 모서리**가 문제라면 `locked_corner`를 확인한다. 앞 휠 아치 끝과 도어 모서리가 한 점으로 모이면 안쪽 정점을 정리해도 그 각도는 바뀌지 않는다. `coincident`에 나온 부품을 함께 살펴본다. 원본에 폭이 보이면 아치와 문 사이에 짧은 면을 만들고 아래 몰딩에도 같은 구간을 이어 준다. 실제로 뾰족하게 만난다면 그 형태를 보존하고 검토 사유를 남긴다.

## 차체부터 맞추는 기본 경로

번호판이나 엠블럼 모서리에 핀치가 모이면 [둥근 사각판](blender-car-modeling/references/rounded-panel.md)의 `rounded_panel(520, 110, 10)`처럼 폭·높이·반경을 직접 지정한다. 반환된 외곽 인덱스로 측면을 연결한다. `s.patches("owner:Trim")`으로 대상 부품을 찾고 [`s.with_nets`](blender-car-modeling/references/mesh-study.md#replace-the-topology-of-one-part)로 원본을 유지한 채 재질과 미러를 물려받은 새 후보를 만든다.

반복 작업은 [`s.look`](blender-car-modeling/references/study-look.md)과 [`probe.linearize`](blender-car-modeling/references/study-linearize.md)를 먼저 쓴다. 전자는 내보내기에 쓸 색상과 사진 위의 경계를 바로 보여준다. 후자는 같은 윤곽을 지지하는 모서리가 유지될 때 조정값들의 영향을 한 번에 근사한다. 실제 후보는 다시 투영하고 가려진 점과 바뀐 모서리를 확인한다.

사진 보정이 끝나 있고 에이전트가 직접 Python으로 모델링한다면 [대응점과 대칭](blender-car-modeling/references/photo-guides.md), [배열 미리보기와 저장](blender-car-modeling/references/mesh-study.md)부터 본다. `Guides`가 해상도와 좌표계를 맞추고 `Study`가 이미 작성한 정점과 쿼드를 그대로 받는다. 사진 겹침과 와이어, 불량 면 위치를 작업 중에 확인하고 `save_blend`로 새 편집 파일을 저장한다. 동일한 기능을 위해 임시 변환 스크립트와 별도 렌더러를 다시 만들 필요가 없다.

큰 외형을 맞춘 뒤에도 램프와 범퍼가 달라 보이면 소등 상태에서 검은 띠의 끝점, 번호판 윗면과 아랫면, 슬롯 두께를 확인한다. 사진에서 지정한 센서나 몰딩 위치는 `Guides.pick(view, pixels, sheet)`으로 선택한 외판에 옮겨 본다. 빗나간 점을 가장자리로 밀어 넣지 않는다. 다른 각도에서도 같은 부품에 놓이는지 확인하고, 좌우가 다른 충전구와 덮개처럼 움직이는 곳은 장식까지 붙인 뒤 다시 열어 본다.

앞뒤 아치나 유리선만 다듬을 때는 [RailResidual](blender-car-modeling/references/rail-residual.md)에 직접 고른 선을 넣는다. 바퀴 중심과 아치 양끝을 고정하고 꼭대기 높이, 어깨 폭 등 소수의 변수만 조절한다. 직접 설정한 최적화로 작업용 사진 한 장을 따라가면 그 사진에는 잘 맞아도 앞 아치의 다른 각도 오차가 늘었다. 같은 입력에서 `propose()`는 이 수정을 보류했다. 두 시점의 뒤 아치에서는 어깨가 최대 3.37mm 움직였고, 별도 사진 두 장의 15개 지점에서 P95가 8.57에서 8.11로 줄었다. 단위는 사진 폭 1,000px 기준이며 한 부위의 사례다.

`Study.diagnose(2)`는 전체 가이드 점수와 먼저 살펴볼 두 지점을 돌려준다. 부품명, 소유 그룹, 입력 패치 내부의 정점 번호, 화면상 수정 방향을 확인한다. 개별 샘플이 필요할 때만 `samples=True`를 추가한다. 좌표계를 다시 짜거나 판정용 렌더를 매번 띄우지 않아도 된다.

### 반복 수정에서 시간을 아끼는 방법

- 보닛과 테두리만 손본다면 `p = study.probe("Hood", "Rim")`으로 고정된 나머지 차체의 투영을 한 번 계산한다. 패치 이름은 작업자가 붙인 이름을 쓴다. `p.points.copy()`에서 허용한 위치만 바꾸고 `p.residuals(points)`로 가이드 오차를 반복 측정한다. 교차점이 없을 때의 NaN은 누락이다. 마지막에는 `candidate, report = p.review(points)`로 전체 가이드와 수정한 패치의 접힘을 다시 검사한다. 원래 모델은 바뀌지 않는다.
- 선의 방향을 직접 정할 수 있으면 `RailResidual.propose()`에 허용한 변형과 이동 한도를 준다. 독립적인 작업 시점이 부족하거나 각도별 제안이 충돌하면 입력 선을 유지한다. 수동으로 그린 선은 관측이 약해도 그대로 둘 수 있다.
- `shape --previous`는 같은 기준점의 누락, 회복, 오차 증가를 구분한다. 전체 중앙값이나 P95가 낮아져도 `FORM_REGRESSION`이 있으면 해당 지점과 원인 부품을 먼저 확인한다. `blocked_controls`는 외형 제한 때문에 일부 수정에서 제외된 제어점이다. 다른 부위를 수정할 수 있어도 원래 치수 위반은 유지된다.
- `pull`과 `converge`의 `--compact` 결과에서 `unread`와 `never_read`를 확인한다. 반복 횟수를 늘리기 전에 그 선이 실제 틈인지 프레스 굴곡인지 여러 사진에서 다시 판독한다.

처음부터 상세한 메시를 만들면 잘못 잡은 유리와 펜더를 수정할 때 부품 전부를 다시 작업하게 된다. [사진과 차체 경로](blender-car-modeling/references/shape.md)를 먼저 쓴다. 기존 자산은 `shape --blend` 검사부터 바로 시작할 수 있다.

1. 세대와 시장, 휠 규격, 윤거와 오버행을 확정한다. `references`의 `search.json`은 부족한 시점의 검색어를 제시한다. 웹에서 사진을 골라 출처와 이용 조건을 확인한다. 명시한 Commons 파일만 `--fetch`로 가져올 수 있다. `check` 사진은 따로 보관하고 깊이 추정 입력에서 뺀다.
2. 휠 중심과 여러 각도에서 공통으로 보이는 지점을 확인한다. 앞이 −X이고 우측이 +Y다. 차축 사이 중앙을 원점으로 쓴다. `aim`이 만든 전장 중심 카메라는 `camera_frame:"bounds"`로 변환한다. 전장 중심의 메시에는 `geometry_frame:"bounds"`를 별도로 지정한다. 두 축 기준을 섞으면 이 사례에서 27.5 mm가 어긋난다.
3. 보닛과 앞유리 접점, 창 상단과 하단, 지붕 정점, 필러, 앞뒤 단면, 아치 외곽을 따로 그린다. `mark`의 색상 표시를 원본과 대조하고 모호한 표시는 수동으로 결정한다. 같은 지점인지 확실할 때만 여러 각도에서 교차 측정한다.
4. 직접 만든 외판이나 `Sketch`를 `shape`로 검사한다. 검증용 각도는 보정식에 넣지 않는다. 전체 윤곽이 한 방향으로 밀리면 카메라와 원점을 먼저 점검한다. `moves`는 제안일 뿐이다. 원본을 유지하고 다음 각도에서 나빠진 영역을 확인한다.
5. [설계 판단](blender-car-modeling/references/form-decisions.md)에 따라 주름, 창문, 게이트와 차체에 걸친 램프를 구분하고 [접합 경계](blender-car-modeling/references/shape-joints.md)를 검사한다. 문을 연 실차 사진에서 따라 움직이는 곳을 확인한다. 틈, 리턴과 씰, 탑승 공간, 하부, 충전구와 유리 구조를 따로 만든다.

검증용 사진에서 문제를 발견해 모양을 바꾸면 이미 작업자가 확인한 각도다. 독립적인 검증에는 새 사진을 쓴다. 깊이와 여기서 계산한 법선은 서로 독립적인 근거가 아니다. 같은 단면에서 서로 다른 모델의 판단이 엇갈리면 단차 방향을 미정으로 두고 두 가설을 원본에서 비교한다.

## OpenCV로 수정 전후를 한 장에 비교하기

첫 외형을 만든 직후와 가장 큰 문제를 한 번 고친 뒤에 각각 한 장씩 본다. 작업용 두 시점과 검증용 두세 시점을 구분한다. 카메라 위치, 화각, 조명, 원본 해상도와 관측점을 바꾸지 않는다. [명령과 마스크 설정](blender-car-modeling/references/image-review.md)

1. Blender 파일을 열어 뒀다면 별도 사본을 저장하고 `shape given.json q1 --blend First.blend --sheet --compact`를 쓴다. NumPy 패치를 다루는 에이전트는 `s.review_sheet("q1")`로 바로 검사한다. 수정한 뒤 `--previous q1` 또는 `candidate.review_sheet("q2", previous="q1", cache=False)`로 비교한다.
2. `sheet.jpg`에서 실차와 외곽을 본다. 직접 표시한 마스크 기준으로 주황색은 초과, 청록색은 부족, 회색은 확인에서 제외한 영역이다. 마스크가 없으면 메시 실루엣과 변경량만 보여 준다. 자동 분할에 다른 차나 노면이 들어가면 마스크를 다시 표시하고 기준본부터 재측정한다.
3. 확대 컷에서 수정 전후의 깊이를 같은 명암 범위로 본다. 빨강은 카메라 쪽으로, 파랑은 반대로 이동한 화면 깊이다. 한 픽셀이 가리키는 부품이 바뀔 수도 있다. `SEAMS`의 빨강과 노랑은 인접 부품의 화면 깊이 차이다. 실제 틈과 관통은 단면과 조립 검사로 확인한다.
4. `sheet.json`의 `recheck`와 `focus`를 함께 본다. 대표적인 오류가 줄어도 다른 각도에서 지붕이나 범퍼가 더 어긋나면 그 수정을 보류한다. 촬영된 다른 각도와 새로운 조명에서 마지막 확인을 한다. 검토 이미지는 사진을 포함하므로 작업 폴더에 보관한다.

시트를 만들면 짧은 요약의 측정점 수, 오차와 윤곽 수정 위치는 화면에 나온 사진만 대상으로 한다. `sheet_scope.unshown`은 표시하지 않은 시점 수다. 전체 판정과 오류 코드는 입력에 포함된 모든 사진을 반영한다. 마지막까지 보지 않을 자료는 검증 단계에 따로 넣는다.

## 실제 형상 재검사

- 사진 일치도가 좋아져도 외판이 실제 차폭을 넘을 수 있다. `envelope`에 대상 부품과 허용치를 지정한다. 앞뒤 타이어가 다르면 `rear_diameter`, `rear_section`, `rear_hub_height`를 분리한다.
- `audit`에서 `"evaluated":true,"uv":"shared"`를 지정하면 렌더 설정에 맞춘 메시의 잘못된 사각형과 면적이 0인 UV 삼각형을 검사한다. 원본 제어점에서 문제가 없어도 Solidify와 Subdivision 뒤를 다시 본다. UV 중첩과 텍셀 밀도는 별도 항목이다.

- 사진을 맞춘 뒤 `fit`의 마지막 카메라와 `landmarks.json`을 함께 확인한다. `pull`이 `PULL_LAYOUT`을 보고하면 해당 끝점과 이어지는 패널부터 확인한다.
- `folds` 안에서 양각은 `"turn_kind": "ridge"`, 음각은 `"turn_kind": "hollow"`로 쓴다. 이때 `turn_deg`는 0 이상의 크기다. 부호 각도도 지원한다. `turn_kind` 없이 `"turn_deg": -7`을 쓰면 7도 음각이다. `auto`는 최초 케이지의 휨을 참고한다. `strength`가 보류한 방향은 다른 각도와 부위 단면을 보고 직접 판단한다. 완성한 뒤 `signed_sections`에서 반대 방향으로 찍혔는지 점검한다.
- `live`의 `SHEET_CROSS`는 도장 외판의 서로 관통하는 삼각형을 찾은 것이다. `report.json`의 `crossings.locations`에서 패널과 Body 면 번호를 확인한다. 분할 해상도에 따라 쌍 수가 달라진다.
- 해치백의 뒤 유리가 게이트와 함께 움직이는 경우 `structure`에 `"follows": {"RearGlass":"gate"}`를 지정한다. 실차 구조에 맞춰 선택한다. 기존 좌우 이름을 사용하는 리그는 차량 우측이 +Y인지 확인한다.
- 조립과 내보내기에서 구조 실패가 유지된다. 명시적 힌지를 사용하면 기본적으로 다시 불러와 회전 검사를 한다. `asset`의 `"verify": true`로 직접 요청할 수도 있다. 중간 각도와 안쪽 프레임을 확인한다. 실패한 파일은 진단용으로만 쓴다. [검사 범위와 한계](blender-car-modeling/references/verification.md)를 참고한다.

## 먼저 필요한 도구만 고른다

에이전트가 차의 특징과 부위별 단면을 판단하고, 모델링 방법을 고른다. 도구는 작업 중 생기는 질문에 답한다. 한 부품을 점검하는데 차량 전체를 다시 만들 필요는 없다.

| 지금 궁금한 것 | 바로 쓸 도구 |
|---|---|
| 홈인가, 솟은 비드인가 | [relief](blender-car-modeling/references/relief.md)로 원래 곡면과 비교한다. 매끈한 도장면은 카메라를 맞춘 뒤 반사 패턴도 비교한다. `relief_key`의 −1, 0, +1로 형태를 미리 보고 세분화 결과를 검사한다. |
| 이미지가 많거나 깊이 관계가 모호한가 | [cues](blender-car-modeling/references/cues.md)로 각도와 렌즈를 확인한 뒤 후보 사진을 고른다. 뎁스는 앞뒤 순서, 유도 노말은 큰 면의 방향을 추정하는 데 쓴다. 원본 색과 사진별 대응점을 보존한다. |
| 사진 두 장의 모서리가 3D 어디에 있나 | [aim](blender-car-modeling/references/aim.md)으로 카메라를 구한 뒤 [Shots.tie](blender-car-modeling/references/artist.md)를 쓴다. 한 장만 보이면 가정한 평면에 투영하고 추정으로 남긴다. |
| 휠 아치와 도어의 줄을 어디서 정리하나 | [부위별 선택](blender-car-modeling/references/routing.md)과 [작업 사례](blender-car-modeling/references/wire-studies.md)를 참조한다. 직접 만든 메시도 `focus`에 넘길 수 있다. |
| 펜더 아래쪽이 접히거나 옆판에 틈이 생기나 | [arch_rows](blender-car-modeling/references/artist.md#route-a-wheel-opening)로 아치에서 앞·위·뒤로 줄을 배분한다. 두 부위가 한 장의 철판이면 [stitch](blender-car-modeling/references/artist.md#share-only-intended-boundaries)에 지정한 경계를 공유시킨다. `level=(1,2)`로 뷰포트 비용을 낮추고 렌더 단계에서 다시 본다. |
| 어느 모서리가 반사를 망치나 | `focus`로 원본 케이지, 평가된 형상, 반사띠를 함께 본다. 해당 오브젝트와 면 번호를 먼저 확인한다. |
| 저장한 파일에 미세한 틈이나 UV 겹침이 있나 | [audit](blender-car-modeling/references/production.md#inspect-a-saved-scene)으로 분리된 근접 정점, 평가 후 극소 삼각형, 활성 UV의 겹침을 검사한다. 겹쳐도 되는 좌우 대칭과 반복 부품은 따로 판단한다. |
| 도어 틈을 바꾼 뒤 철판이 울었나 | [기존 곡면 위에 틈 배치](blender-car-modeling/references/infer.md) 후 [delta](blender-car-modeling/references/production.md)로 깊이와 법선 변화를 비교한다. 직접 작업한 모델도 `focus.npz` 두 개로 비교할 수 있다. |
| 이미 만든 범퍼에 트림을 어떻게 맞추나 | [Skin](blender-car-modeling/references/artist.md#put-a-loop-on-an-existing-panel)에 원본 메시와 방향을 주면 실제 곡면에 맞춰 새 루프를 만든다. 원본을 그대로 두고 메시에 원하는 폭과 단차를 지정할 수 있다. |
| 다시 계산해야 하나 | 채팅에는 `--compact`를 쓴다. `live --cage-only`는 Blender를 띄우지 않는다. 동일한 예측은 `--previous`로 재사용한다. 최종 형상은 전체 실행에서 확인한다. |
| 다른 툴에서 열어도 되나 | [asset](blender-car-modeling/references/asset.md)의 `verify`를 켜서 형식별로 다시 읽고, 실제 사용 툴에서 UV, 재질과 움직임도 본다. |

~~~powershell
$T = "$HOME/.codex/skills/blender-car-modeling/scripts/car.py"
python -B $T atlas "도어 손잡이" --compact
python -B $T study ./quarter-test --compact
~~~

예제의 측정 대상은 합성 외판이다. `PASS`는 해당 항목만 통과했다는 뜻이다. `REVIEW`는 추가 관찰이 필요하다. `finished=false`인 상태로 도구 검사가 성공할 수 있다. 실패한 검증 사진을 빼거나 한계를 완화해서 좋은 결과로 보고하지 않는다.

## 사용법

사진을 첨부한 뒤 아래처럼 요청한다.

> $blender-car-modeling 이 차 만들어줘.

에이전트가 자료 정리, 제원 조사, 카메라 정합, 차량 전체의 주요 3D 선 초안과 일괄 검수를 맡는다. 매번 부품을 열거할 필요가 없다. 판단에 필요한 사진이 부족하다면 공개된 보완 자료를 먼저 찾고, 확인되지 않은 부분은 미확정으로 남긴다. 차종이나 개인 차량 사진을 외부 서비스에 업로드하지 않는다.

## 사용자가 확인하는 단계

기본 길(사진으로 만드는 차)은 중간 승인을 기다리지 않는다. 에이전트가 사진과 모델을 나란히 놓은 그림과 남은 문제 목록을 보여 주고, 사용자는 보이는 대로 말하면 된다. 아래 확인 단계는 승인된 선으로 차체를 고정해 패널을 자르는 [예전 방식](blender-car-modeling/references/frozen.md)에만 해당한다.

- 검토 화면에서 3D 선을 돌려 보고 좌우·앞·뒤·위와 사진별 투영을 확인한다. 방향 필터로 가까운 쪽과 양쪽 전체를 전환한다. 점선은 해당 사진에서 직접 확인하지 않은 가이드다. 실제 차체에 가려질 부분도 보일 수 있다.
- 선 농도, 규격 바퀴와 제원 박스를 켜서 비율을 본다. 검증점과 모서리 후보를 고르면 해당 위치가 확대된다. 기본 렌더는 첫 번째 뷰 레이어만 사용한다. 반대편과 전체 가이드는 다른 뷰 레이어에서 확인한다.
- 수정할 선을 누르면 이름과 좌표가 표시된다. 선택 지점을 의견에 추가하고 채팅에 전달한다. 선이 달라지면 수정본을 다시 확인한다.
- 사진만으로 확인할 수 없는 깊이와 가려진 부분은 추정 목록으로 보여준다. 목록을 보고 채팅으로 허락하면 추정을 포함해 면 작업으로 넘어간다. 결과물에는 추정이 포함됐다는 표시가 남는다. 전체 크기, 좌우, 검증 사진이 크게 어긋난 상태는 허락으로 넘길 수 없다.
- 실측 검사까지 모두 통과한 경우에는 해당 버전을 승인하면 바로 면 작업으로 넘어간다. 검토 버튼은 문구만 준비한다. 승인 기록은 에이전트가 실제 답변으로 작성하는 작업 기록이며, 사용자 신원을 인증하는 시스템은 아니다.
- 승인 뒤에도 외곽·곡면·중간 단면·반사 흐름을 검증하기 전에는 패널을 자르지 않는다. 원본, 가이드, 절단 작업물과 검사용 오브젝트를 분리한다.

## 핵심 도구

| 명령 | 기능 |
|---|---|
| critique | 고칠 때마다 모델을 모든 사진의 같은 시점에 겹쳐 외곽, 면, 선, 부품 순서로 채점한다. 가장 틀린 곳을 사진과 나란히 보여 주고, 이번 수정이 나아졌는지 되돌려야 하는지 말해 준다. [반복 작업](blender-car-modeling/references/loop.md) |
| critique의 누락 장부 | 사진에 보이는 뚜렷한 경계 가운데 모델이 설명하지 못하는 것을 찾는다. 다른 시점에서도 차의 같은 자리에 있으면 빠진 선이고, 움직이면 반사다 |
| outline | 모든 사진에서 차를 배경과 갈라 윤곽을 딴 뒤 모델 윤곽과 겹쳐 본다. 화각이 틀렸는지, 깊이가 틀렸는지, 볼록함이 모자란지 한눈에 드러난다. [맞추기](blender-car-modeling/references/settle.md) |
| settle | 선, 카메라, 면이 서로를 고치게 한다. 면을 얹어 보고 의심스러운 선을 찾고, 모든 사진과 윤곽에 맞춰 선과 카메라를 함께 고친 뒤 다시 면을 얹는다. 면이 이상하면 면을 다듬지 않고 선을 다시 읽는다. [맞추기](blender-car-modeling/references/settle.md) |
| zoom | 사진을 눈금과 함께 확대한다. 딴 선은 빨강, 만들어진 선은 초록으로 겹쳐 어디서 틀어졌는지 보여 준다 |
| stroke | 사진 두 장 이상에서 읽은 점으로 3D 선을 만든다. 사진끼리 점을 맞출 필요가 없다. 결과는 직선, 완만한 곡선, 둥근 모서리로만 저장된다. [선 따기](blender-car-modeling/references/strokes.md) |
| joints | 범퍼, 그릴, 램프처럼 각진 곳을 꼭짓점부터 푼다. 눈높이 사진에서 수평선만으로는 깊이를 알 수 없지만 꼭짓점은 사진 두 장이면 정해진다. 한 장으로 눌린 면은 한 면으로 묶는다. [선 따기](blender-car-modeling/references/strokes.md) |
| critique의 세기 검사 | 캐릭터라인을 가로지르는 명암 변화를 사진과 모델에서 비교해, 어느 선이 몇 도 덜 꺾였는지 구간별로 알려 준다. live의 turn_deg와 step_mm으로 그만큼 각을 세운다 |
| strength | 캐릭터라인의 강약을 사진에서 읽는다. 선을 11cm씩 나눠 구간마다 몇 도 꺾여야 하는지 구하고, 범퍼 턱이나 베벨처럼 선이 나란히 붙은 곳은 옆 선의 빛이 섞이지 않게 제 면만 보고, 그 값이 들어간 새 설정을 써 준다. [마감](blender-car-modeling/references/finish.md) |
| live의 마감 | 면을 다려 우글거림을 없애고, 파팅라인 양쪽 가장자리를 한 선에서 같은 거리로 놓는다. 깊이가 틀린 선은 면이 밀어낸 만큼 보고한다. 캐릭터라인 옆이나 귀퉁이에서 격자가 접혀 쥐파먹은 듯 보이는 곳은 그 자리만 다시 깔고, 각진 선 여럿이 한 점에 몰려 그래도 안 되면 실차 금형처럼 서로 녹아들게 한다. 남으면 위치를 알려 준다. 우글거리는 면이 남으면 FAIL이며 asset이 받지 않는다. [마감](blender-car-modeling/references/finish.md) |
| flow | 섭디비전 전 격자를 파트가 분리되고 파팅라인이 실제 폭으로 벌어진 상태로 보여 준다. 찌그러진 사각형, 폴, 맞은편에 짝이 없는 점을 표시한다. [격자 규칙](blender-car-modeling/references/topology.md) |
| peek | 단면과 격자 흐름을 2초 만에 그려 왜 지저분하거나 밋밋한지 보여 준다. [반복 작업](blender-car-modeling/references/loop.md) |
| live의 surface | 차체를 크고 차분한 면 몇 장으로 만든다. 면과 선을 함께 풀되 사진에 보이는 선 위치는 지키고 깊이만 움직인다. [면 만들기](blender-car-modeling/references/sheets.md) |
| live의 anatomy | 패널마다 자동차의 어느 부품인지 정한다. 이름만으로 대부분 알아맞힌다. 두 부품이 만나는 곳마다 실차에 맞는 틈 폭, 단차, 모서리, 깊이를 표에서 가져오고, 선이 빠진 경계에는 선을 그려 넣는다. 통짜 철판을 가로지르는 틈이나 붙어 버린 부품처럼 실차에 없는 구조도 알려 준다. [구조](blender-car-modeling/references/structure.md) |
| live의 net | 앞서 만든 차체의 폴리곤 배치를 그대로 쓰고 선만 따라가게 한다. 깨끗하던 곳이 다시 깨지지 않고 빌드도 빨라진다. 부품마다 따로 판단해서, 펜더 계획만 바꾸면 펜더만 새로 나누고 문과 보닛은 그대로 둔다. 접힌 부품은 그 전 차체의 배치를 가져온다. 새로 나누다가 접힌 부품은 칸 수를 바꿔 가며 다시 나누고, 가장 깨끗한 것을 쓴다. [live](blender-car-modeling/references/live.md) |
| live의 crown | 지붕과 유리는 하나의 볼록한 면으로 지킨다. 윤곽을 잘못 읽어도 가운데가 꺼지지 않는다. 그래도 꺼진 곳은 SHEET_HOLLOW로 알려 준다 |
| live의 seats | 앞유리와 뒷유리는 몰딩 선에 끼워 넣지 않고 그 뒤에 놓는다. 몰딩은 올라가고 꺾여도 유리는 한 장의 볼록한 면으로 그 밑을 지나가고, 몰딩 벽이 유리까지 내려간다. 귀퉁이가 꺼지던 문제가 여기서 없어진다. [live](blender-car-modeling/references/live.md) |
| live의 ridges | 필러나 램프처럼 좁은 부품이 실차에서는 볼록한데 모델에서는 납작할 때 가운데 선을 한 줄 넣는다. 사진 윤곽이 만난 3차원 곡선을 그대로 쓰고, 패널을 둘로 나누고 이웃 패널의 귀퉁이까지 맞춘다. converge는 이 일을 알아서 한다. [live](blender-car-modeling/references/live.md) 이미 맞는다고 말하는 사진도 표를 갖는다. 볼록선은 뚝 끊기지 않고 400mm에 걸쳐 완만하게 옮겨져 지붕에 혹이 생기지 않는다. |
| live의 proud | 헤드램프 렌즈처럼 차체보다 튀어나온 부품을 모서리마다 정한 mm만큼 내민다. 이음선은 철판에 그린 자리에 그대로 둔다. [live](blender-car-modeling/references/live.md) |
| live의 pockets | 번호판 자리나 손잡이 안쪽처럼 움푹 들어간 바닥을 모양 그대로 밀어 넣는다. 벽은 자연스럽게 기울어 이어진다 |
| structure | 이음 종류마다 단면을 잘라 틈과 단차를 잰다. 문, 보닛, 테일게이트가 돌 수 있는 경첩 자리를 찾아 끝까지 열어 보고 어디에 부딪히는지 알려 준다. 문 안쪽 패널, 필러, 문턱, 고무 몰딩도 만든다. [구조](blender-car-modeling/references/structure.md) |
| witness | 만든 구조가 실차와 맞는지 사진에 묻는다. 선마다 사진 속에 정말 이음이 있는지, 폭이 몇 mm인지, 그린 선이 몇 mm 빗나갔는지 재고, 차 윤곽이 사진 속 윤곽과 어긋난 곳도 mm로 찾는다. 사진과 모델의 틈을 납작하게 펴서 위아래로 보여 준다. 범퍼 턱이나 베벨처럼 각진 모서리도 빛이 꺾이는 자리를 재서, 깊이가 틀려 뭉개진 턱을 찾아낸다. 사진 세 장 이상의 윤곽선이 모델 바깥에서 만나면 그 자리에 빠진 입체(튀어나온 램프, 볼록한 필러)가 있다고 3차원 곡선으로 알려 준다. 윤곽은 밝기만이 아니라 색으로도 찾는다. 트렁크 아래 끝처럼 틈이 번호판 자리의 넓은 어둠으로 열리는 곳에서는, 어둠의 가운데가 아니라 이음에서 이어지는 모서리를 선으로 읽는다. [사진 증인](blender-car-modeling/references/witness.md) 같은 눈으로 모델 그림도 읽어서 둘의 차이만 오차로 치므로, 홈이 한쪽으로 치우치거나 단차가 있어도 헷갈리지 않는다. 보닛과 앞유리 사이처럼 20mm까지 넓은 홈도 읽는다. 어깨선이나 뒷문 위 볼륨처럼 둥글게 꺾인 캐릭터라인도 32mm 안에서 찾아, 사진 세 장 이상이 같은 자리를 말할 때만 몇 mm 빗나갔는지 적는다(CREASE_ELSEWHERE). 이음의 흔적만 희미하게 보이면 진짜 선은 더 멀리 있다고 알려 준다(LINE_LOST). 모델의 면이 내려가다 다시 위를 보는데 실차 사진에서는 빛이 계속 어두워지면, 실차에 없는 꺼진 자리라고 짚는다(SHEET_BENDS_BACK). |
| pull | witness가 찾은 자리로 모든 선, 귀퉁이, 카메라를 한꺼번에 옮긴다. 이음뿐 아니라 각진 턱과 베벨도 사진 여러 장으로 깊이까지 맞춘다. 이음은 자기가 닿는 선을 따라 미끄러지고, 여러 사진이 같이 말하는 윤곽은 면이 따라가게 한다. 선마다 요철을 뺀 모양을 다시 놓아 보고 사진으로 구별되지 않으면 매끈한 쪽을 남기고, 차 가운데를 가로지르는 선은 좌우가 같은 한 획으로 다시 긋는다. 자리를 확인해 고정한 선(stay)은 철판 금형의 스프링백 보정처럼, 면이 끌고 간 만큼 다음 선을 반대로 미리 옮겨 그려 완성된 면이 제자리에 오게 한다. 루프랙처럼 앞을 가린 물건의 윤곽은 지붕으로 착각하지 않는다. 계산에 넣지 않은 사진에서도 나아졌는지 확인하고, 아니면 불합격으로 멈춘다. 둥근 캐릭터라인도 사진 세 장이 같은 자리를 말하는 구간은 그리로 옮긴다. 사진으로 알 수 없는 깊이는 그린 그대로 두고, 램프 끝처럼 틈 두 개가 만나는 귀퉁이가 판마다 깎여 들어가지 않게 한다. 실차에 없는 꺼진 자리는 한쪽으로만 휘게(surface.bowls) 다음 차체에 알려 준다. 어느 사진으로도 고쳐진 적이 없는 선은 never_read에 이유와 함께 적는다. 이런 선은 몇 번을 돌려도 그린 자리에 그대로 있으니 가장 먼저 크게 확대해서 따야 한다. |
| shots | 만든 차를 사진과 똑같은 카메라로 그려 사진 옆에 나란히 놓는다. 사진이 가장 불만인 자리는 같은 크기로 잘라 확대해 준다. 이전 그림을 주면 사진, 이전, 지금 세 칸이 된다. 휠과 램프까지 단 완성차도 그린다. [반복](blender-car-modeling/references/loop.md) |
| converge | 만들기, 그리기, 재기, 고치기를 혼자 반복한다. 선, 윤곽, 꺾임, 면, 문 열림을 매번 같은 자로 재고, 차 전체가 좋아졌을 때만 남긴다. 폴리곤 배치는 그대로 두고 선만 옮기며, 새로 깨진 자리는 그 자리 선만 되돌린다. 전체로는 나아지지 않은 판에서도 사진에 가까워진 선만 골라 남기고 나머지는 되돌려 한 번 더 만든다. 안 만들어지는 안은 절반만 옮겨 다시 해 본다. 같은 계획이면 몇 번을 만들어도 똑같은 차가 나오므로, 무엇을 바꿔서 좋아졌는지 알 수 있다. 판마다 숫자와 이유를 표로 남긴다. [반복](blender-car-modeling/references/loop.md) |
| parts | 휠, 램프 속, 그릴, 미러, 손잡이, 와이퍼, 실내를 실제 형상으로 붙인다. [부품](blender-car-modeling/references/parts.md) |
| asset | 문, 보닛, 트렁크를 경첩이 있는 별도 물체로 나누고 UV와 단계별 밀도를 만들어 glb, fbx, usd로 내보낸다. [납품](blender-car-modeling/references/asset.md) |
| start | 중복 촬영본과 카탈로그 여백을 찾고, 휠 중심 후보와 확대 이미지를 모아 보여준다. |
| gather | 모은 자료를 각도별로 세고, 빠진 각도와 애매한 부분에 필요한 자료를 검색어와 함께 알려준다. 자료는 많을수록 좋다. 같은 사진을 여러 장으로 자른 것은 하나로 센다. |
| frames | 시승기, 워크어라운드, 정비 영상에서 시점이 달라지는 선명한 장면만 뽑아 한 장에 모은다. 검은 테두리는 잘라낸다. |
| hunt | 사진에 뚜렷하지만 아직 어떤 선으로도 설명되지 않은 경계에 번호를 붙인다. 캐릭터라인 23종을 하나씩 땄는지, 없는지 확인한다. 빈칸이 있으면 승인 단계로 넘어가지 못한다. |
| snap | 대충 찍은 점에서 3D 선을 만들고 모든 사진의 실제 경계에 동시에 붙인다. 가장 단순한 곡선부터 시작하고 가로선은 좌우 대칭으로 맞춘다. 사진 한 장을 빼고 맞춘 뒤 그 사진으로 오차를 잰다. |
| iterate | 입력 한 묶음으로 초안 생성, 접점·좌우·섭디·오차 검사를 실행한다. 바뀌지 않은 결과를 재사용하고 우선 검토할 세 그룹을 출력한다. |
| preflight · firstpass | 측정값 형식과 트림 차이를 검사하고 정밀 정합 전에 전체 3D 선과 불확실한 지점을 확인한다. |
| ortho | 키프리스 등에서 받은 정투상도 PDF나 이미지를 분리한다. 에이전트가 지정한 방향과 기준점에서 축척과 위치를 구한 뒤 독립 치수로 검증한다. |
| corners | 3D 실측 단면 또는 물리적으로 확인된 틈에서 각, 원호, 평평한 챔퍼를 비교한다. 구분되지 않으면 보류한다. |
| spotcheck | 검증용 사진에 지정한 3D 선을 투영하고 큰 오차부터 표시한다. 점을 다시 찍은 효과와 형상 수정 효과를 분리한다. |
| clicks | 찍은 점을 확대해 한 장에 모은다. 경계가 없는 곳을 찍은 점을 먼저 표시한다. `iterate`와 `spotcheck`는 다른 사진이나 같은 선의 다른 점과 어긋나는 클릭도 골라 재확인 목록 맨 위에 올린다. 우연히 맞아 보이는 오클릭은 직접 봐야 한다. |
| estimate | 고칠 오류와 사용자가 허락할 추정을 나눈다. 고칠 오류가 없으면 확인용 질문을 만든다. [추정 경로](blender-car-modeling/references/estimate.md) |
| network | 앞뒤로 이어지는 줄 이름 몇 개만 주면 면 배치를 자동으로 짜고, 차체를 만들기에 빠진 선을 알려준다. 면은 만들지 않아서 승인 전에 쓴다. |
| seams | 승인된 파팅라인을 완성된 차체 표면에 붙이고 절단 입력을 준비한다. 앞뒤 문, 보닛, 트렁크, 범퍼를 한 번에 넣을 수 있고, 다른 선 근처에서 끝나는 선은 그 틈 한가운데에 맞춰 잇는다. 패널 귀퉁이와 모서리는 모두 둥글게 하고, 부품마다 찍어낼 수 있는 모양인지와 실차에서 쓰는 틈 폭을 확인한다. 자르기 전에 차체 격자를 문선에서 비켜 정렬해 얇은 찌꺼기 면을 막고, 그래도 남으면 간격을 바꿔 다섯 번까지 다시 자른다. 검사를 통과하지 못하면 결과를 저장하지 않는다. |
| cut | 두께가 있는 철판으로 만들고 패널을 나눈다. 휠아치 끝은 실차처럼 안쪽으로 15mm 접는다. 접힘은 범퍼 이음선 가까이에서 서서히 펴진다. |
| dress | 절단을 통과한 차체에서 유리, 램프, 지붕 몰딩을 실제 부품처럼 나눈다. 유리는 두께와 검은 테두리를 갖고 차체보다 조금 안쪽에 앉으며, 틈은 고무로 막힌다. 램프는 투명 커버와 안쪽 하우징으로 만든다. 치수는 실차 관행에서 가져온 추정값이라 사진으로 확인한 값이 있으면 그 값을 쓴다. [부품 끼우기](blender-car-modeling/references/dress.md) |
| aim | 사진마다 휠 중심, 램프 모서리, 미러 같은 점을 5~12개 찍으면 모든 사진의 촬영 위치와 화각을 처음부터 함께 구한다. 바퀴가 안 보이는 정면 사진이나 잘라낸 사진도 된다. 좌우를 바꿔 찍은 사진과 잘못 찍은 점을 찾아낸다. [구도 잡기](blender-car-modeling/references/aim.md) |
| trace | 사진 전체의 카메라와 선을 함께 푼다. 선은 곧거나 완만한 구간이 둥근 모서리에서 만나는 방식으로 그린다. 잘못 읽은 클릭은 빼고 이름을 알려 준다. [선 그리기](blender-car-modeling/references/trace.md) |
| wire | 사진 한 장에 두 번에서 네 번 찍어 선 하나를 딴다. 경계 추적과 깊이 계산은 자동이다. [빠른 선 따기](blender-car-modeling/references/wire.md) |
| gloss | 사진 속 반사와 모델 위 반사를 비교해 면 굴곡이 다른 패널을 알려 준다. [반사 비교](blender-car-modeling/references/gloss.md) |
| live의 paint | 사진 속 도장 반사로 면 굴곡과 모호한 선 깊이를 맞춘다. 빼 둔 사진에서 나아지지 않으면 결과를 버린다. [면 맞추기](blender-car-modeling/references/live.md) |
| live의 folds, gaps | 캐릭터라인은 선마다 반경을 정해 실제 면으로 베벨을 깎고, 파팅라인은 노드로 실제 틈을 판다. 텍스처는 쓰지 않는다 |
| polish | 스스로 채점하고 가장 나쁜 곳을 골라 여러 처방을 시험해 좋아진 것만 남기는 일을 반복한다. 에이전트가 그림을 보고 처방을 더할 수 있다. [반복 개선](blender-car-modeling/references/polish.md) |
| live의 missing | [항상 지킬 것](blender-car-modeling/references/agreed.md) 가운데 빠진 것을 말로 알려 준다. 남아 있으면 완성이 아니다 |
| live의 look | 재질과 색이 다른 부분은 메쉬를 따로 만든다. 경계선만 함께 쓰고 점은 공유하지 않는다 |
| live의 even_mm | 폴리곤 크기를 고르게 하고, 줄이 패널을 끝까지 지나가게 한다 |
| live | AI 에이전트용 캐드. 선으로 차체를 만들고 명령으로 고친다. 떠 있는 선 끝을 찾아 준다. 승인을 기다리지 않는다. [명령식 작업](blender-car-modeling/references/live.md) |
| cage | 승인된 선을 실제 엣지로 이어 폴리곤 차체를 만든다. 5도어 해치백·SUV용 칸 배치가 들어 있어 이름만 맞추면 시작할 수 있다. 모서리가 셋, 다섯, 여섯인 칸은 자동으로 나눈다. 서서히 사라지는 능선을 만들 수 있다. 움푹하거나 뜯긴 자국이 하나라도 남으면 불합격이다. [폴리곤 차체](blender-car-modeling/references/cage.md) |
| shell | 승인된 선에서 차체 전체를 끊김 없는 한 덩어리로 만든다. 휠아치 둘레 흐름, 좌우 대칭, 중간 단면, 검증용 선을 함께 처리한다. 격자를 더 촘촘하게 해도 모양이 변하지 않을 때만 통과한다. [차체 만들기](blender-car-modeling/references/shell.md) |
| rimhint · photos | 휠 캡, 림과 카메라의 오차 민감도를 확인한다. 바퀴가 없는 정면·후면·상단 사진은 고정된 3D 기준점으로 보조 등록한다. |
| draft | 여러 부위의 제어점을 한꺼번에 3D 선으로 만든다. 불확실한 범위를 별도로 기록한다. |
| seamfit | 실제 틈을 다각도로 관측한 경우에만 3D 제어점의 이동 후보를 계산한다. 밝은 띠만 보이는 지점은 이동에 사용하지 않는다. |
| lines · confirm | 큰 경계 누락, 선 끊김, 덕트 깊이, 면 꺾임, 좌우와 섭디 검증을 확인하고 해당 버전에 대한 결정만 기록한다. |
| bodycheck · bodyfit | 홀로 떨어진 면, 좌우, 치수, 섭디 전후 거리, 사진 투영과 독립 깊이 측정을 확인한다. 넓은 영역 보정은 고정점과 이동 한도를 지킨다. |

전체 작업 순서는 [스킬](blender-car-modeling/SKILL.md), [에이전트 절차](blender-car-modeling/references/workflow.md), [명령 목록](blender-car-modeling/references/tools.md)에 있다. 새 폴더를 사용하고, 주요 변경점만 보는 반복 실행에는 이전 결과 경로를 --previous로 넘긴다. 결과의 간략본은 result.json, 측정 자료는 report.json 또는 audit.json이다. 전체 배열과 이미지를 매번 에이전트 대화에 올릴 필요가 없다.

## 반복 작업

사진은 `start`를 한 번 실행한다. 에이전트가 `survey.json`에 사용할 사진과 실측 근거, 대응점, 선 순서를 채운다. 이후에는 `iterate intake/project.json runs` 하나로 갱신한다. 입력과 결과가 그대로면 새 폴더를 만들지 않는다. 처음에는 출력 요약과 검토 화면만 확인하고, 자세한 수치는 문제가 있는 구간만 연다. [사진 작업 예시](blender-car-modeling/references/first-pass.md)

도면은 `ortho vehicle.pdf sheets`로 시작한다. 에이전트가 사시도와 부분 확대도를 제외하고 정면·측면·평면의 축 방향과 기준점을 지정한다. `ortho sheets/ortho.json aligned`로 등록한 뒤 독립 치수와 겹친 선을 확인한다. 정투상 도면에 원근 사진용 화각을 적용하지 않는다. [도면 작업 예시](blender-car-modeling/references/ortho.md)

카메라 정합이 두 번 실패하면 전체 선 초안부터 만들도록 멈춘다. 새 초안이 나오면 다시 두 번까지 시도할 수 있다. 작업 폴더 하나에는 차량 한 대만 둔다.

## 재현

Windows의 Blender 5.3.1과 Python 3.14에서 시험했다. 아래는 저장소 루트에서 실행한다. 새 폴더에 결과를 남긴다.

~~~powershell
python -m pip install -r requirements-dev.txt
python -B ./blender-car-modeling/scripts/car.py doctor
python -B run_suite.py --lean regression-clean
~~~

`--lean`은 단계별 임시 파일을 지우고 로그와 소요 시간을 보존한다. 생성한 모든 예제가 필요하면 이 옵션을 뺀다. 회귀 검사는 정답이 알려진 수치·블렌더 예제와 고의 오류를 포함한다. 실제 자동차의 제조 공차, 모든 반사 오인, 완전 자동 3D 복원, G2·G3 전역 연속성을 보증하지 않는다. 리뷰 HTML은 사진을 포함하므로 공유할 때 주의한다.
