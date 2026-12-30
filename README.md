# Blender Car Modeling

사진과 도면을 보고 AI 에이전트가 차종 고유의 비례와 단면을 설계하도록 돕는 Blender 스킬이다. [한국어 작업 가이드](Guide.ko.md) · [설치](#설치) · [명령 목록](blender-car-modeling/references/tools.md)

A Codex skill for building and checking editable vehicles in Blender. [Agent instructions](blender-car-modeling/SKILL.md) · [Photo workflow](blender-car-modeling/references/shape.md) · [CLI](blender-car-modeling/references/tools.md)

**어디서 시작할지 고를 필요가 없다.** 차 한 대에 폴더 하나를 만들고 `car.py next 폴더`를 부르면 다음에 할 일과 입력 파일을 준비해 준다. [단계 표](Guide.ko.md#시작은-한-줄) 사진 위에 선만 그으면 면은 저절로 나뉘고, 1분 30초 뒤에 실차 사진 옆에서 면을 볼 수 있다. [선 그리기](blender-car-modeling/references/draw.md)

사진을 첨부하고 다음처럼 요청한다.

> $blender-car-modeling 이 차의 큰 외형을 먼저 잡아줘. 원본과 같은 각도에서 겹쳐 보고, 불확실한 부위와 다음 수정 지점을 보여줘.

## 사진에서 편집 가능한 차체까지

**새 차의 기준은 그 차의 구조다.** [차량 제작 순서](blender-car-modeling/references/vehicle-build.md)에 따라 휠 중심·바닥·카울·필러와 실내 공간부터 정한다. 큰 면이 맞으면 [패널 원본과 치수 제어](blender-car-modeling/references/panel-plan.md)로 외판을 실제로 분리한다. Blender의 `Panel dimensions`에서 간격과 접힘 깊이를 조절하고, 원본 그리드는 `Panel construction.json` 텍스트에 보존한다. `panel`은 두 가장자리 사이를 가리는 돌출 형상까지 검사한다.

**메시를 만들기 전에도** [OpenCV로 차체 설계](blender-car-modeling/references/photo-workflow.md)를 시작할 수 있다. 비슷한 사진을 추리고 카메라를 맞춘 뒤, 실루엣으로 차체 단면의 한계를 구한다. 두 사진에서 같은 도어 틈이나 캐릭터 라인을 짚으면 3D 제어점 후보를 얻는다. 추가 시점이 이 선과 맞지 않으면 수정을 보류한다.

**직접 스크립트로 그릴 때** [두 시점의 대응점](blender-car-modeling/references/photo-guides.md)과 [NumPy 패치 미리보기](blender-car-modeling/references/mesh-study.md)를 먼저 쓴다. `Study.add`로 입력한 쿼드에서 즉시 사진 겹침과 와이어를 확인하고 `Study.save_blend`로 Y축 미러, 소유 그룹, 가이드 카메라가 있는 새 Blender 파일을 저장한다.

첫 목표는 **고정한 실차 사진에서 차종을 알아볼 수 있는 큰 외형**이다. 에이전트가 휠 간격, 유리 개구부, 지붕, 앞뒤 모서리와 대표적인 굴곡을 정한다. [차체 설계 가이드](blender-car-modeling/references/shape.md)에서 필요한 부분만 읽는다.

| 작업 | 명령 | 판단 |
|---|---|---|
| 사진 수집과 선별 | `references` | 연식과 트림을 구분하고 검증 사진을 따로 둔다. 선택한 사진만 흑백·깊이·법선으로 확인한다. |
| 관측 고정 | `aim`, `mark` | 카메라와 확대 전 원본의 픽셀을 확인하고 기준을 고정한다. |
| 단면과 경계 | [공통 눈금](blender-car-modeling/references/photo-plane.md), [원본 명암](blender-car-modeling/references/mark-evidence.md) | 같은 평면에서 두 사진을 펼쳐 보고 유리 끝과 차체 외곽, 몰딩 안팎을 구분한다. |
| 큰 외형 수정 | `shape` | 직접 설계한 패치나 기존 Blender 모델을 같은 각도에서 비교한다. 형상 보정은 허용한 방향과 범위에서만 제안한다. |
| 빠른 국부 수정 | [`Study.probe`](blender-car-modeling/references/mesh-study.md#try-one-region-repeatedly), [`RailResidual.propose`](blender-car-modeling/references/rail-residual.md) | 고정된 부분은 재사용하고 지정한 패치나 선의 변화만 시험한다. 검증 사진은 수정에 쓰지 않는다. |
| 수정 전후 비교 | [`shape --sheet`](blender-car-modeling/references/image-review.md) | 고정 카메라의 실루엣, 깊이 변화, 경계와 문제 부위 확대를 한 장에 모은다. |
| 구조와 표면 확인 | [경계](blender-car-modeling/references/shape-joints.md), `relief`, `structure`, `audit` | 연결부와 실제 틈, 음각·양각, 이동 범위와 셰이딩을 따로 확인한다. |
| 외판과 마감 | [면 흐름](blender-car-modeling/references/panel-flow.md), [도어 단면](blender-car-modeling/references/panel-returns.md), [UV](blender-car-modeling/references/study-uv.md) | 경계를 고정하고 반사를 정리한다. 각 문의 끝을 안으로 접고, 쿼드의 실제 길이를 반영해 UV를 편다. |

빠른 반복에는 `"preview":false,"storage":"report"`를 쓴다. `shape --previous`는 이전 결과와 같은 점을 대조한다. 전체 오차가 줄어도 새로 틀어진 점이나 사라진 점부터 확인한다. `finished=false`는 가려진 단면, 유리 두께, 반사와 개폐 간섭 같은 판단이 남아 있다는 뜻이다.

## 실차와 모델을 한 장에서 검토하기

모델링 중에는 `s.look("P1", "match.jpg", palette=palette, edges=True)`로 [재질 미리보기와 사진 위 부품 경계](blender-car-modeling/references/study-look.md)를 바로 확인한다. 좌우에 있는 같은 유리 끝이 한 사진에 보일 때는 [대칭 곡선 추정](blender-car-modeling/references/photo-guides.md#a-physical-mirror-edge-in-a-single-photo)을 쓴다. 좌우가 다른 부품은 제외한다.

카메라와 제원이 있는 [기준 파일](blender-car-modeling/references/shape.md#freeze-the-drawing)을 쓰면 별도 렌더 장면 없이 검사할 수 있다. 작업 사진과 마지막으로 확인할 사진은 서로 다른 파일에 둔다.

~~~powershell
$T = './blender-car-modeling/scripts/car.py'
python -B $T shape given.json before --blend First.blend --sheet --compact
python -B $T shape given.json after --blend Body.blend --sheet --previous before --compact
~~~

`after/sheet.jpg`에서 이전에 지적된 부위와 현재 가장 큰 오류를 확인한다. 범퍼가 끝난 다음 측정선이 휠 아치를 가리키면 `FORM_SUPPORT_JUMP`가 두 부품을 알려 준다. 부품의 끝점과 가려진 영역부터 확인한다. 직접 그린 실루엣, 외부 마스크, GrabCut 자동 분할을 쓸 수 있다. 자동 분할은 자동차 밑 그림자까지 잡을 수 있어 보조 자료로만 표시한다. [같은 각도와 크기로 비교하는 방법](Guide.ko.md#opencv로-수정-전후를-한-장에-비교하기)

## 작업에 맞는 경로 고르기

- **이미 만든 모델**은 [`focus`](blender-car-modeling/references/artist.md)로 와이어와 반사부터 확인하고 `shape --blend`로 실차와 겹친다. [휠 아치와 경계](blender-car-modeling/references/artist.md#route-a-wheel-opening), [부위별 루프 선택](blender-car-modeling/references/routing.md), [와이어 사례 28개](blender-car-modeling/references/wire-studies.md)를 필요한 만큼 참고한다.
- **사진에서 외판을 설계할 때**는 아래의 라이브 차체 경로를 쓴다. 직접 작성한 패치만 고치려면 위 표의 국부 수정부터 시작한다.
- **정투상 도면**은 [`ortho`](blender-car-modeling/references/ortho.md), 디자인권 도면은 [`partline`과 `seat`](blender-car-modeling/references/designs.md)를 쓴다. 승인된 선을 고정해 패널을 자르는 [별도 경로](blender-car-modeling/references/frozen.md)도 있다.

### 라이브 차체에서 먼저 결정할 것

1. **차종과 시점** · [자료 수집](blender-car-modeling/references/gather.md)에서 부족한 각도를 찾는다. 영상은 `frames`로 고른다. [디자인 기준](blender-car-modeling/references/design.md)에 따라 차축에서 앞유리까지 거리, 지붕 정점, 어깨 너비, 뒤로 좁아지는 정도를 읽는다. [`aim`](blender-car-modeling/references/aim.md)과 [`trace`](blender-car-modeling/references/trace.md)로 기준점과 카메라를 맞춘다.
2. **큰 면과 윤곽** · [몇 장의 외판](blender-car-modeling/references/sheets.md)으로 전체를 세우고 [`outline`과 `settle`](blender-car-modeling/references/settle.md)로 윤곽을 비교한다. 필러와 바퀴 중심이 한쪽으로 밀리면 면을 깎기 전에 원점과 화각부터 확인한다.
3. **파팅라인과 캐릭터라인** · [확대 사진](blender-car-modeling/references/strokes.md)에서 틈과 연속된 굴곡을 구분한다. [음각·양각](blender-car-modeling/references/relief.md)은 주변 외판을 기준으로 판단한다. [`cues`](blender-car-modeling/references/cues.md)의 흑백·상대 깊이·유도 법선은 보조 자료다. 깊이와 그 깊이에서 만든 법선을 독립된 두 표로 세지 않는다. 추정 모델 가중치는 선택 사항이다.
4. **반복과 검토** · [`converge`](blender-car-modeling/references/loop.md)로 반복한 뒤 `never_read`에 남은 선과 [`strength`](blender-car-modeling/references/finish.md)가 판단을 보류한 구간을 본다. `critique`가 지목한 부위를 원본과 비교하고 `signed_sections`에서 실제 면의 꺾임 방향을 확인한다. 검증 사진을 보고 수정했다면 새 각도를 따로 확보한다.
5. **이음과 움직임** · [`structure`](blender-car-modeling/references/structure.md)로 틈, 단차와 패널 소유 관계를 확인하고 [`witness`와 `pull`](blender-car-modeling/references/witness.md)로 사진과 비교한다. [부품](blender-car-modeling/references/parts.md)을 붙인 뒤 문, 보닛, 게이트를 중간 각도까지 열어 본다.
6. **납품** · [표면 마감](blender-car-modeling/references/finish.md)에서 반사 줄무늬와 모서리 단면을 확인한다. [`asset`](blender-car-modeling/references/asset.md)으로 내보낸 뒤 [검증 절차](blender-car-modeling/references/verification.md)에 따라 재가져온 메시와 경첩 움직임을 다시 확인한다.

## 설치

Windows에서 Blender 실행 파일을 PATH에 추가하거나 `BLENDER_EXE`에 지정한다. 아래 예시는 PowerShell에서 저장소 루트를 기준으로 실행한다. 호스트 Python은 3.11 이상을 권장한다. Blender 안에 패키지를 설치할 필요는 없다.

~~~powershell
python -m pip install -r requirements.txt
python -B ./blender-car-modeling/scripts/car.py doctor

$skills = Join-Path $HOME '.codex/skills'
$target = Join-Path $skills 'blender-car-modeling'
if (Test-Path -LiteralPath $target) { throw 'Existing skill detected. Back it up before updating.' }
New-Item -ItemType Directory -Path $skills -Force | Out-Null
Copy-Item -LiteralPath ./blender-car-modeling -Destination $target -Recurse
~~~

Codex를 다시 시작해 설치한 스킬을 불러온다. 최신 [main ZIP](https://github.com/choru06/blender-car-modeling/archive/refs/heads/main.zip)을 쓰면 먼저 압축을 풀고 `requirements.txt`가 있는 폴더에서 위 명령을 실행한다. 설치 대상은 그 안의 `blender-car-modeling` 폴더다.

## 로컬에서 시험하기

아래 예제는 의도적으로 깊이가 틀린 도어 경계를 같은 외판에 배치하는 두 방법을 비교한다. 실제 차체의 정확도는 별도로 검증해야 한다. 설치 의존성을 준비한 뒤 저장소 루트에서 실행한다.

~~~powershell
$T = './blender-car-modeling/scripts/car.py'
python -B $T atlas "휠 아치" --compact
python -B $T study ./quarter-test --compact
~~~

로컬에서 `quarter-test/comparison/compare.html`을 열고 조명 각도와 단면 위치를 바꾼다. `retain/Live.blend`는 수정 가능한 외판, `guides/Proposals.blend`는 추정한 선과 아치 루프, `delivery/roundtrip.json`은 재가져오기 결과다. 전체 예제는 선택 사항이다. [실무 안내](Guide.ko.md)

### 사진과 도면으로 시작하기

아래 명령은 포함된 합성 사진과 도면으로 카메라 정합과 3D 가이드 생성을 시험한다. `iterate`는 같은 경로에서 반복한다. 다른 명령은 새 출력 경로를 지정한다. 초안 단계의 `REVIEW`는 정상적인 검토 대기 상태이며 종료 코드는 2다.

~~~powershell
$S = './blender-car-modeling'
python -B "$S/scripts/car.py" iterate "$S/references/iterate.json" ./work/runs
python -B "$S/scripts/car.py" ortho "$S/references/ortho.json" ./work/sheets
python -B "$S/scripts/car.py" photos "$S/assets/fixture/case.json" ./work/demo
python -B "$S/scripts/car.py" recheck ./work/demo/controls.json ./work/check --blend ./work/demo/Guides.blend
~~~

- `work/runs/r00001/review.html`과 `work/sheets/draft/review.html`에서 첫 초안과 정투상 투영을 본다. 같은 입력으로 `iterate`를 반복하면 기존 검토본을 재사용한다.
- `work/demo/review.html`에서 정밀 정합 결과를 확인한다.
- `work/demo/Guides.blend`에서 편집 가능한 3D 선과 섭디 경계를 확인한다.
- [패널 예제](blender-car-modeling/assets/CompoundDemo.blend)와 [Geometry Nodes 라이브러리](blender-car-modeling/assets/VehicleNodes.blend)를 사용할 때는 [절단 가이드](blender-car-modeling/references/cutting.md)를 참고한다.

## 검증과 한계

~~~powershell
python -m pip install -r requirements-dev.txt
python -B run_suite.py --lean regression-local
~~~

테스트 환경은 Windows, Blender 5.3.1, Python 3.14다. 회귀 검사는 합성 입력, 의도적으로 틀린 측정값, 승인 전 작업 차단을 포함한다. `PASS`는 해당 검사 범위에서만 유효하다. 실제 차량의 제조 공차나 전역 G2·G3 연속성을 보증하지 않는다.

사진에서 가려진 경계와 깊이는 추가 자료가 필요할 수 있다. 관측점 선정과 차량 식별은 에이전트가 담당하며, CLI만으로 임의의 사진을 완성차로 자동 변환하지 않는다. 실제 사진과 검토 HTML은 개인 작업 폴더에 보관한다. 사진이 포함된 결과물을 공개하기 전에 반드시 내용을 확인한다.
