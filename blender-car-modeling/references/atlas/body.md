# 01 / 차체 기본망

**한 줄을 움직였을 때 어느 덩어리가 따라와야 하는가?**

![차체 기본망 연결 도해](body.png)

긴 행은 큰 면을 조절한다 · 기본망과 반사 검사는 한 쌍이다

**관찰**  Ebal의 1단계에서는 옆유리 자리와 아치가 이미 비어 있고 측면에 긴 행이 남는다. 다음 단계는 같은 차의 반사를 보여 준다. Alias 예시에서도 후드와 측면의 행 방향이 다르다.

**설계**  먼저 바퀴 중심·카울·루프 정점·리어 끝을 맞춘다. 문손잡이와 그릴을 가린 뒤 단면으로 볼륨을 결정한다.

**실패 신호**  차량 전후가 함께 부풀면 국소 오차를 고치기 전에 평면도 폭 변화를 다시 본다.

**검증**  섭디 전과 후에 같은 앞·옆·뒤 사선으로 보고, 실루엣이 맞아도 도어 중앙 반사띠가 역전되면 단면을 수정한다.

[design](../design.md) · [sheets](../sheets.md) · [cage](../cage.md)

## 원작 이미지와 연습망

- [Ebal Studios · Base mesh](https://www.ebalstudios.com/blog/modeling-cars-polygons) · [이미지 직접 보기](https://images.squarespace-cdn.com/content/v1/586b5c5b29687fbf8b601a98/1484124247531-FFIPZUUH4J21TYIWB4JR/Base%2BMesh)
- [Ebal Studios · Subdivision / reflection](https://www.ebalstudios.com/blog/modeling-cars-polygons) · [이미지 직접 보기](https://images.squarespace-cdn.com/content/v1/586b5c5b29687fbf8b601a98/1484124309391-6AKFH5E8SWZT6DHC5VF0/Subdivided%2BMesh)
- [Alias Sub-D · Behance](https://www.behance.net/gallery/241179567/ALIAS-SUB-D-MODELING) · [이미지 직접 보기](https://mir-s3-cdn-cf.behance.net/project_modules/1400_webp/a6e74f241179567.6950efb358857.jpg)

[직접 설계한 쿼드 패치](body.obj) · [색인](index.md)

민트색은 검토할 행이다. 선 간격과 개수는 실측값이 아니다. 그림과 OBJ는 작가의 원본 메시가 아니다. 공개 와이어만으로 섭디 단계, 정점의 실제 연결, 숨은 구조를 확정하지 않는다.
