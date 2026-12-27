# 13 / 폴과 밀도 전환

**문제는 폴 자체인가, 급격한 간격 변화나 잘못된 단면인가?**

![폴과 밀도 전환 연결 도해](pole.png)

주황 점의 숫자는 내부 정점 차수다 · 밀도 전환의 위치를 비교한다

**관찰**  Ebal은 큰 면에서 국소 형상으로 넘어갈 때 행이 방향을 바꾼다. Blender Artists의 보닛 사례는 코너 음영 문제를, Frank Polygon은 곡면 안의 개구부를 단계별로 보여 준다. 후자는 일반 하드서피스 예시다.

**설계**  경계가 아닌 정점에서 연결 엣지를 센다. 3·5 전환 후보를 저곡률 구간으로 한 행 옮긴 안과 원안을 같은 세분화 단계로 비교한다.

**실패 신호**  모든 폴을 없애려고 광택이 긴 면을 가로질러 줄을 추가하지 않는다. 폴 수만으로 품질을 판정하지 않는다.

**검증**  와이어를 끈 상태에서 반사띠를 두 방향으로 움직여 점 모양 찌그러짐을 찾는다. 아래 도해는 독립적으로 계산한 연결 예시다.

[topology](../topology.md) · [polish](../polish.md) · [gloss](../gloss.md)

## 원작 이미지와 연습망

- [Ebal Studios · Fender & bumper](https://www.ebalstudios.com/blog/modeling-cars-polygons) · [이미지 직접 보기](https://images.squarespace-cdn.com/content/v1/586b5c5b29687fbf8b601a98/1484124355675-1LAHXEH7TYNS7T56RB9P/Final%2BMesh%2BWire)
- [Blender Artists · pole shading discussion](https://blenderartists.org/t/topology-poles-bad/689315) · [이미지 직접 보기](https://blenderartists.org/uploads/default/original/4X/2/6/f/26f6d24d2b2f8ab4b8df6ec96b123504d7f2f3ba.jpg)
- [Frank Polygon · opening study](https://polycount.com/discussion/221392/sketchbook-frank-polygon/p2) · [이미지 직접 보기](https://us.v-cdn.net/5021068/uploads/SS23O2DDQ9KC/front.jpg)

[직접 설계한 쿼드 패치](pole.obj) · [색인](index.md)

오렌지색 숫자는 경계를 제외한 차수다. 3과 5가 각각 두 개다. 그림과 OBJ는 작가의 원본 메시가 아니다. 공개 와이어만으로 섭디 단계, 정점의 실제 연결, 숨은 구조를 확정하지 않는다.
