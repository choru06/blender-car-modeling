# Blender Car Modeling

A Codex skill and local Blender tools for reconstructing car proportions from photographs and drawings. Review the full vehicle as editable 3D curves before building the surface.

사진과 도면에서 자동차의 주요 경계를 3D로 잡고, 사진별로 비율을 검토한 뒤 Blender에서 편집 가능한 차체를 만드는 Codex 스킬이다. 사진을 첨부하고 아래처럼 요청한다.

> $blender-car-modeling 이 차 만들어줘.

[한국어 사용 가이드](Guide.ko.md) · [스킬 지침](blender-car-modeling/SKILL.md) · [Agent workflow](blender-car-modeling/references/workflow.md) · [CLI reference](blender-car-modeling/references/tools.md)

## 작업 순서

버전 2.20은 입력에 따라 두 경로를 제공한다. [사진](blender-car-modeling/references/first-pass.md)은 바퀴 후보와 공통 기준점으로 전체 비율부터 확인한다. [정투상 도면](blender-car-modeling/references/ortho.md)은 키프리스 등에서 받은 PDF나 이미지의 기준점으로 축척과 위치를 계산한다. [모서리 및 사진 검증](blender-car-modeling/references/corner-review.md)은 형상 수정과 측정점 변경을 따로 평가한다.

1. **사진 정합** — 휠베이스, 윤거, 림, 타이어와 독립 기준점으로 사진마다 카메라를 추정한다. 크롭, 왜곡, 트림과 조향 상태를 점검한다.
2. **차 읽기와 전체 선 초안** — 선을 따기 전에 비율, 덩어리, 선의 역할과 서열을 [디자인 기준](blender-car-modeling/references/design.md)으로 적는다. 선끼리 깊이가 어긋난 곳도 여기서 찾는다. 보닛, 도어, 유리, 램프 조립 경계, 흡기구의 입구와 안쪽 턱을 구분한다. 반사띠를 실제 능선으로 오인하지 않도록 여러 시점과 단면을 대조한다.
   선은 [캐릭터라인 규칙](blender-car-modeling/references/lines.md)을 따른다. 직선이나 완만한 곡선에서 시작하고 좌우 대칭으로 만들며, `hunt`로 사진에 보이지만 아직 따지 않은 경계를 찾고 `snap`으로 실제 경계에 붙인다. 물결치거나 뜯긴 선은 통과하지 못한다. 자료가 부족하면 `gather`가 다음에 찾을 각도와 검색어를 알려 주고, `frames`가 시승기나 워크어라운드 영상에서 쓸 만한 장면을 골라낸다. [자료 찾기](blender-car-modeling/references/gather.md)
3. **사용자 검토** — 로컬 HTML에서 선을 돌려 보고 사진에 투영한다. 선을 선택하면 이름과 3D 좌표로 수정 의견을 남길 수 있다. 사진으로 확인할 수 없는 부분은 [추정 목록](blender-car-modeling/references/estimate.md)으로 공개한다. `live` 차체는 선이 계속 열려 있어 승인이 필요 없다. 패널을 실제로 나누려고 형태를 고정할 때만 같은 버전에 대한 명시적인 승인을 받는다.
4. **선을 고치면 따라오는 차체** — [`trace`](blender-car-modeling/references/trace.md)가 모든 사진의 화각·구도와 선을 한꺼번에 맞춘다. 재질과 색이 바뀌는 곳, 조금이라도 각이 진 곳은 전부 선이고, 둥근 ㄱ자는 모서리마다 라운딩을 따로 잰다. [`live`](blender-car-modeling/references/live.md)가 그 선으로 차체를 만들고 선에 묶어 둔다. `live`는 AI 에이전트용 캐드다. 에이전트가 선 잇기, 옮기기, 자르기를 명령으로 내리면 숫자와 여섯 방향 그림이 돌아온다. 떠 있는 선 끝은 전부 찾아서 알려 준다. 폴리곤은 건드리지 않고, 사람이 핸들을 만질 일도 없으며, 면을 만들기 전에 승인을 기다리지 않는다.
   캐릭터라인마다 반경(mm)과 세기를 따로 정하고, 파팅라인은 면을 만들 때 노드로 함께 벌어진다. [`gloss`](blender-car-modeling/references/gloss.md)는 사진 속 도장 반사와 모델의 반사를 패널별로 비교해 굴곡이 다른 곳을 짚는다. `live`의 paint는 그 반사로 면을 실제로 맞추고, 맞추는 데 쓰지 않은 사진으로 결과를 검증한다. [`polish`](blender-car-modeling/references/polish.md)는 물결과 선을 채점하고 처방을 시험해 좋아진 것만 남기는 일을 완성 기준에 닿을 때까지 반복한다.
   나머지 세부 선은 [`wire`](blender-car-modeling/references/wire.md)로 딴다. 사진 한 장에 두 번에서 네 번만 찍으면 경계를 따라가고, 깊이는 지금 차체에서 얻어 다른 사진으로 바로잡는다. 아직 따지 않은 선도 사진들에서 찾아 후보로 올린다.
5. **차체와 패널** — [`cage`](blender-car-modeling/references/cage.md)가 승인된 선을 실제 엣지로 이어 폴리곤 케이지를 만들고 섭디비전을 얹는다. 능선이 없는 단순한 형태는 [`shell`](blender-car-modeling/references/shell.md)로도 만든다. 작은 흠집은 번호를 붙인 확대 사진으로 보여 준다. 통짜 차체의 기본 제어망과 Catmull–Clark 결과를 비교한다. 중간 단면과 노말을 검증한 뒤 마지막에 패널을 분리하고, 유리·램프·지붕 몰딩을 [끼워 넣는다](blender-car-modeling/references/dress.md).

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
python -B run_suite.py regression-local
~~~

테스트 환경은 Windows, Blender 5.3.1, Python 3.14다. 회귀 검사는 합성 입력, 의도적으로 틀린 측정값, 승인 전 작업 차단을 포함한다. `PASS`는 해당 검사 범위에서만 유효하다. 실제 차량의 제조 공차나 전역 G2·G3 연속성을 보증하지 않는다.

사진에서 가려진 경계와 깊이는 추가 자료가 필요할 수 있다. 관측점 선정과 차량 식별은 에이전트가 담당하며, CLI만으로 임의의 사진을 완성차로 자동 변환하지 않는다. 실제 사진과 검토 HTML은 개인 작업 폴더에 보관한다. 사진이 포함된 결과물을 공개하기 전에 반드시 내용을 확인한다.
