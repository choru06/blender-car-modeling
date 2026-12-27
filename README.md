# Blender Car Modeling

사진과 도면을 보고 AI 에이전트가 차종 고유의 비례와 단면을 설계하도록 돕는 Blender 스킬이다. [한국어 작업 가이드](Guide.ko.md) · [설치](#설치) · [명령 목록](blender-car-modeling/references/tools.md)

## 사진에서 편집 가능한 차체까지

**직접 스크립트로 그릴 때** [두 시점의 대응점](blender-car-modeling/references/photo-guides.md)과 [NumPy 패치 미리보기](blender-car-modeling/references/mesh-study.md)를 먼저 쓴다. `Study.add`로 입력한 쿼드에서 즉시 사진 겹침과 와이어를 확인하고 `Study.save_blend`로 Y축 미러, 소유 그룹, 가이드 카메라가 있는 새 Blender 파일을 저장한다.

첫 목표는 **고정한 실차 사진에서 차종을 알아볼 수 있는 큰 외형**이다. 에이전트가 휠 간격, 유리 개구부, 지붕, 앞뒤 모서리와 대표적인 굴곡을 정한다. [차체 설계 가이드](blender-car-modeling/references/shape.md)에서 필요한 부분만 읽는다.

| 작업 | 명령 | 판단 |
|---|---|---|
| 사진 수집과 선별 | `references` | 연식과 트림을 구분하고 검증 사진을 따로 둔다. 선택한 사진만 흑백·깊이·법선으로 확인한다. |
| 관측 고정 | `aim`, `mark` | 카메라와 확대 전 원본의 픽셀을 확인하고 기준을 고정한다. |
| 큰 외형 수정 | `shape` | 직접 설계한 패치나 기존 Blender 모델을 같은 각도에서 비교한다. 형상 보정은 허용한 방향과 범위에서만 제안한다. |
| 빠른 국부 수정 | [`Study.probe`](blender-car-modeling/references/mesh-study.md#try-one-region-repeatedly), [`RailResidual.propose`](blender-car-modeling/references/rail-residual.md) | 고정된 부분은 재사용하고 지정한 패치나 선의 변화만 시험한다. 검증 사진은 수정에 쓰지 않는다. |
| 구조와 표면 확인 | [경계](blender-car-modeling/references/shape-joints.md), `relief`, `structure`, `audit` | 연결부와 실제 틈, 음각·양각, 이동 범위와 셰이딩을 따로 확인한다. |

새 형상 검사 결과에서 `finished`는 항상 거짓이다. 관측점 오차가 작아도 보이지 않는 지붕 평면, 유리 두께, 내부 구조와 실제 개폐 간섭은 별도 확인이 필요하다. 빠른 반복에는 `"preview":false,"storage":"report"`를 쓴다. 테스트는 `python -B run_suite.py --lean <새 폴더>`로 실행하면 로그를 남기고 중간 파일을 정리한다.

[검증 절차](blender-car-modeling/references/verification.md)에서 사진 보정 후 오차, 접힘 방향, 외판 관통, 개폐 그룹과 재가져오기 검사를 확인한다. 스킬을 쓰면 특정 실차의 형상이 정확해진다는 보장은 없다. 작업자가 판단한 단면과 부품 구조를 기록하고 완성 메시에서 다시 확인한다.

[음각과 양각](blender-car-modeling/references/relief.md)은 외판의 원래 곡면에서 얼마나 벗어났는지로 판단한다. 카메라가 맞는 사진에서는 고정된 대응점이나 주변 도장의 반사 패턴을 이용해 두 가설을 비교한다. Blender의 상대 셰이프 키로 방향을 확인하고 실제 세분화 표면에서 다시 측정한다.

[다중 사진 보조 도구](blender-car-modeling/references/cues.md)로 사진 목록을 살펴보고, 필요한 각도만 골라 흑백·상대 깊이·유도 법선을 계산한다. 폴더 정리와 저장한 결과 조회에는 모델을 로드하지 않는다. 선택한 부위의 앞뒤 관계가 모호하면 서로 다른 두 추정기를 비교하거나 판단을 보류할 수 있다. 모델 가중치는 선택 사항이며 저장소에 포함하지 않는다.

AI 에이전트가 사진을 해석하고 직접 모델링할 때 필요한 도구를 고른다. 기존 Blender 모델은 `focus`로 바로 점검하고, 직접 작성하는 Blender 스크립트에는 [카메라와 패치 함수](blender-car-modeling/references/artist.md)를 가져온다. [부위별 토폴로지 선택](blender-car-modeling/references/routing.md)과 [와이어 사례 28개](blender-car-modeling/references/wire-studies.md)를 필요할 때만 읽는다.

아래 예제는 의도적으로 깊이가 틀린 도어 경계를 같은 외판에 배치하는 두 방법을 비교한다. 실제 차체의 정확도는 별도로 검증해야 한다. 설치 의존성을 준비한 뒤 저장소 루트에서 실행한다.

~~~powershell
$T = './blender-car-modeling/scripts/car.py'
python -B $T atlas "휠 아치" --compact
python -B $T study ./quarter-test --compact
~~~

로컬에서 `quarter-test/comparison/compare.html`을 열고 조명 각도와 단면 위치를 바꾼다. `retain/Live.blend`는 수정 가능한 외판, `guides/Proposals.blend`는 추정한 선과 아치 루프, `delivery/roundtrip.json`은 재가져오기 결과다. 전체 예제는 선택 사항이다. [실무 안내](Guide.ko.md)

A Codex skill and local Blender tools for an agent modelling vehicles from photographs and drawings. Choose direct authoring, a live curve-driven body or an approved frozen master.

사진과 도면에서 자동차의 주요 경계를 3D로 잡고, 사진별로 비율을 검토한 뒤 Blender에서 편집 가능한 차체를 만드는 Codex 스킬이다. 사진을 첨부하고 아래처럼 요청한다.

> $blender-car-modeling 이 차 만들어줘.

[한국어 사용 가이드](Guide.ko.md) · [스킬 지침](blender-car-modeling/SKILL.md) · [Agent workflow](blender-car-modeling/references/workflow.md) · [CLI reference](blender-car-modeling/references/tools.md)

## 작업 순서

차체는 큰 비례부터 국부 단면과 작은 부품 순으로 만든다. 단계마다 [`critique`](blender-car-modeling/references/loop.md)가 모델을 모든 사진의 같은 시점에 다시 겹쳐 보고, 가장 틀린 곳과 지금 해야 할 단계를 알려 준다. 앞 단계가 맞지 않으면 다음 단계로 넘어가지 않는다.

직접 만든 메시에는 [펜더와 경계 연결](blender-car-modeling/references/artist.md#route-a-wheel-opening)이나 부품 검사를 바로 쓸 수 있다. 아래는 사진에서 차체 전체를 잡는 `live` 작업 예시다. [`critique`](blender-car-modeling/references/loop.md)가 모델을 사진의 같은 시점에 다시 겹쳐 보고 차이가 큰 곳을 알려 준다. 에이전트가 확인할 부위와 다음 작업을 결정한다.

1. **자료와 차 읽기** — 여러 각도의 사진과 제원을 모으고, 비율·덩어리·선의 역할을 [디자인 기준](blender-car-modeling/references/design.md)으로 먼저 읽는다. [`gather`](blender-car-modeling/references/gather.md)가 빠진 각도를 알려 주고 `frames`가 영상에서 쓸 장면을 고른다.
2. **화각과 구도** — [`aim`](blender-car-modeling/references/aim.md)이 사진마다 이름 붙은 점 몇 개로 모든 사진의 위치와 렌즈를 처음부터 구한다. 이어서 [`trace`](blender-car-modeling/references/trace.md)가 모든 사진의 카메라와 첫 선을 함께 푼다. 이 카메라는 선을 딸 때만이 아니라 면, 부품, 재질을 만질 때도 계속 기준이 된다.
3. **초안** — 큰 선 몇 개로 차 전체를 먼저 세운다. 카메라가 풀린 뒤 15분 안에 거칠어도 전체 모습을 보는 것이 목표다.
4. **큰 덩어리** — 외곽선과 큰 면부터 맞춘다. [`outline`과 `settle`](blender-car-modeling/references/settle.md)이 차 윤곽, 선, 카메라, 면을 서로 대조해 함께 고친다. 면이 울면 다듬지 않고 어느 선이 틀렸는지 찾아 다시 딴다. 차체는 크고 차분한 [면 몇 장](blender-car-modeling/references/sheets.md)이 선에서 만나는 구조다.
5. **선** — 눈금이 있는 확대 사진에서 읽은 점으로 [선을 딴다](blender-car-modeling/references/strokes.md). 범퍼나 램프처럼 각진 곳은 `joints`로 꼭짓점부터 푼다. 선은 직선, 완만한 곡선, 둥근 모서리라는 규칙으로만 저장되므로 손떨림이 남지 않는다. 사진에는 있는데 아무도 따지 않은 선은 누락 장부가 찾아낸다. 반사는 시점마다 움직이므로 걸러진다.
   디자인권으로 공개된 부품 도면이 있으면 [`partline`](blender-car-modeling/references/designs.md)이 범퍼, 램프, 그릴의 선을 도면에서 읽고 `seat`가 사진 카메라와 함께 차체 위 제자리에 놓는다. 이렇게 확정된 선은 면을 만들 때 밀려나지 않는다.
   캐릭터라인마다 꺾이는 세기를 사진의 명암과 비교한다. [`strength`](blender-car-modeling/references/finish.md)가 선을 11cm 단위로 나눠 어디서 살아나고 어디서 스러지는지 각도로 읽어 그대로 반영한다.
   여기까지의 "재고 → 고치고 → 다시 만들고 → 다시 재기"는 [`converge`](blender-car-modeling/references/loop.md)가 혼자 돈다. 선, 윤곽, 꺾임, 면, 문 열림을 매번 같은 자로 재고 차 전체가 좋아진 판만 남긴다. 끝나면 한 번도 사진으로 고쳐지지 않은 선(never_read)을 이유와 함께 알려 준다. 선이 몇 mm 움직여도 폴리곤 배치는 그대로 따라가고, 새로 깨진 자리는 그 자리 선만 되돌려 나머지 개선을 살린다. 결과는 판마다 숫자가 적힌 표와 사진 | 처음 | 지금 비교 그림이다.
6. **구조** — 패널마다 역할(문, 펜더, 범퍼, 유리…)을 정하면 [이음 표](blender-car-modeling/references/structure.md)가 틈 폭, 단차, 모서리 둥글기, 깊이를 실차처럼 정한다. 움직이는 부품은 벌어지고, 고정된 부품은 바짝 붙고, 몰딩은 얹히고, 유리는 틀보다 낮게 앉는다. `structure`가 이음마다 단면을 잘라 보여 주고 문, 보닛, 테일게이트를 실제로 열어 부딪히는 곳을 찾는다. 안쪽 패널과 문틀도 만든다. 다 만든 차체는 [`witness`와 `pull`](blender-car-modeling/references/witness.md)로 사진에 다시 묻는다. 그 이음이 실차에 정말 있는지, 폭과 자리가 맞는지, 차 윤곽이 사진과 같은 곳에서 끝나는지 mm로 재고, 틀린 선을 한꺼번에 옮긴 뒤 계산에 넣지 않은 사진으로 나아졌는지 확인한다.
7. **부품** — 램프 속, 휠, 미러, 그릴, 손잡이, 실내를 실제 형상으로 [붙인다](blender-car-modeling/references/parts.md).
8. **납품** — [`asset`](blender-car-modeling/references/asset.md)이 문, 보닛, 트렁크를 경첩에 달린 별도 물체로 나누고 바퀴 축, UV, 단계별 밀도를 만들어 glb, fbx, usd로 내보낸다.

면 마감은 [별도 도구](blender-car-modeling/references/finish.md)가 맡는다. 면을 다려 빛이 고르게 흐르게 하고, 틈 양쪽 가장자리를 한 선에서 같은 거리로 놓아 폭이 흔들리지 않게 한다. 빛이 4도 넘게 일렁이는 면이 하나라도 남으면 실패로 처리하고 납품 단계로 넘기지 않는다.

파팅라인은 실제로 벌어진 틈이고 캐릭터라인은 실제 면으로 깎은 베벨이다. 텍스처로 흉내 내지 않는다. 재질이 다르면 메쉬도 다르다. 폴리곤과 섭디비전으로 만들며 스컬핑은 쓰지 않는다.

정투상 도면은 [`ortho`](blender-car-modeling/references/ortho.md)에서 시작한다. 승인된 선으로 고정한 차체에서 패널을 자르는 예전 방식은 [별도 문서](blender-car-modeling/references/frozen.md)에 있다.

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

Codex를 다시 시작해 설치한 스킬을 불러온다. ZIP으로 설치하려면 [Releases](https://github.com/choru06/blender-car-modeling/releases)에서 스킬 압축 파일을 받아 `blender-car-modeling/SKILL.md`가 스킬 폴더 아래에 오도록 풀면 된다.

## 로컬에서 시험하기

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
