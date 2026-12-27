# 16 / 사이드미러

**유리 둘레와 뒷덮개 분할선이 같은 선인가?**

![사이드미러 연결 도해](mirror.png)

유리 테두리에서 지지선을 닫는다 · 스템은 별도 단면으로 연결한다

**관찰**  같은 미러의 앞·뒤 와이어를 보면 유리 테두리 안에는 넓은 격자가 있고 뒤 셸은 목 부분으로 좁아진다. ViperJr3D 예시는 프레임과 스템의 분리를 보여 준다.

**설계**  유리를 바라보는 각도에서 개구부를 정하고 위에서 셸 깊이를 잡는다. 스템의 단면 수는 셸 둘레와 별도로 정한다.

**실패 신호**  유리 쪽의 가는 지지 루프를 스템까지 연장하면 목이 꺾인다. 조립 경계가 있으면 나누고 일체형이면 완만한 면에서 전환한다.

**검증**  정면과 후면에서 실루엣을 뒤집어 확인한다. 접힘축과 유리 가장자리 틈이 보이는 낮은 시점을 추가한다.

[parts](../parts.md) · [wire](../wire.md) · [making](../making.md)

## 원작 이미지와 연습망

- [Passenger mirror · face](https://www.turbosquid.com/3d-models/3d-car-passenger-side-mirror-black-1969602) · [이미지 직접 보기](https://p.turbosquid.com/ts-thumb/lr/EMHact/wo/car_passenger_side_mirror_black_361/jpg/1665143815/1920x1080/turn_fit_q99/62d20c90c544ef34079bf2d5ee52a9ad96213450/car_passenger_side_mirror_black_361-1.jpg)
- [Passenger mirror · shell](https://www.turbosquid.com/3d-models/3d-car-passenger-side-mirror-black-1969602) · [이미지 직접 보기](https://p.turbosquid.com/ts-thumb/lr/EMHact/Y4/carpassengersidemirrorblackvray3dmodel025/jpg/1665144101/1920x1080/fit_q87/b2e6b70741c22f849edd0e9dd79a5d7960dd7581/carpassengersidemirrorblackvray3dmodel025.jpg)
- [ViperJr3D · Mirror 04](https://www.renderhub.com/viperjr3d/car-mirror-04) · [이미지 직접 보기](https://cdn.renderhub.com/viperjr3d/car-mirror-04/car-mirror-04-04.jpg)

[직접 설계한 쿼드 패치](mirror.obj) · [색인](index.md)

예제는 개구부 패치만 포함한다. 스템 형상은 원작 앞뒤 이미지를 대조한다. 그림과 OBJ는 작가의 원본 메시가 아니다. 공개 와이어만으로 섭디 단계, 정점의 실제 연결, 숨은 구조를 확정하지 않는다.
