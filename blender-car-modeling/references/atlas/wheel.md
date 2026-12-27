# 15 / 휠과 스포크

**몇 개의 독립된 팔이 반복되며 갈림은 허브에 가까운가, 림에 가까운가?**

![휠과 스포크 연결 도해](wheel.png)

반복 구간 끝의 정점을 대응시킨다 · 림과 허브 사이의 연결을 확인한다

**관찰**  BBS LM-R 자료는 베이스 메시로 표시돼 있고, RE-V7은 허브 쪽으로 갈라지는 팔이 보인다. Volk Rays 와이어에서는 림의 원주 방향과 배럴 깊이 방향이 구분된다.

**설계**  제원으로 축과 타이어 단면을 맞춘 뒤 한 반복 구간에서 루트·갈림·림 연결부를 만든다. 반복 경계의 정점 수와 각도를 맞춘 다음 복제한다.

**실패 신호**  원주 세그먼트를 볼트 구멍까지 그대로 흘려 넣지 않는다. 림과 타이어의 회전축이 같은지 확인한다.

**검증**  정면에서 이음새를 점검하고 비스듬히 돌려 배럴과 캘리퍼가 겹치지 않는지 본다. 도해는 한 구간의 배치를 나타낸다.

[parts](../parts.md) · [asset](../asset.md) · [photos](../photos.md)

## 원작 이미지와 연습망

- [BBS LM-R · base mesh](https://www.cgtrader.com/3d-models/car/sport-car/bbs-lm-r-rim-3d-model) · [이미지 직접 보기](https://img-new.cgtrader.com/items/4206495/54d406b17c/bbs-lm-r-rim-3d-model-3d-model-54d406b17c.jpg)
- [BBS RE-V7 · Superhive](https://superhivemarket.com/products/bbs-re-v7-forged-wheel) · [이미지 직접 보기](https://assets.superhivemarket.com/store/productimage/888334/image/xlarge-60c0c76a8e375402078cad53e392f049.jpg)
- [impulse99 · Volk Rays 21A](https://www.renderhub.com/impulse99/volk-rays-21a) · [이미지 직접 보기](https://cdn.renderhub.com/impulse99/volk-rays-21a/volk-rays-21a-12.jpg)

[직접 설계한 쿼드 패치](wheel.obj) · [색인](index.md)

림·허브와 스포크는 구조 설명용으로 분리한 상태다. 일체형 주조 휠은 반복 경계와 접합부를 다시 설계한다. 그림과 OBJ는 작가의 원본 메시가 아니다. 공개 와이어만으로 섭디 단계, 정점의 실제 연결, 숨은 구조를 확정하지 않는다.
