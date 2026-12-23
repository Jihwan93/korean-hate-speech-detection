<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/banner_mobile_dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/banner_mobile_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner_wide_dark.svg">
  <img src="docs/images/banner_wide_light.svg" width="100%" alt="(null)hate: 이미지 속 사람 유무를 반영한 한국어 SNS 혐오표현 탐지">
</picture>

# (null)hate: 이미지 속 사람 유무를 반영한 한국어 SNS 혐오표현 탐지

| | |
|---|---|
| **문제** | 댓글만 보면 평범하지만, 인물 사진과 함께 보면 여성을 대상화하는 표현은 텍스트 필터가 놓치기 쉬움 |
| **본인 역할** | 5인 팀 팀장, 3차 필터(이미지 + 댓글, 여성 대상화 탐지) 담당 |
| **핵심 결과** | **3차 필터 단독 Weighted F1 0.873 (n=110)**, 혐오 66건 중 58건 탐지 |
| **수상** | K-디지털 트레이닝 실무프로젝트 발표회 대상 |

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/kpi_mobile_dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/kpi_mobile_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/kpi_wide_dark.svg">
  <img src="docs/images/kpi_wide_light.svg" width="100%" alt="핵심 결과. Weighted F1: 0.873 (3차 필터 단독, n=110). 혐오 댓글 탐지: 58건 (3차 필터 단독, 혐오 66건 중). F1의 95% 신뢰구간: 0.81~0.93 (3차 필터 단독, n=110)">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/stage3_pipeline_mobile_dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/stage3_pipeline_mobile_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/stage3_pipeline_wide_dark.svg">
  <img src="docs/images/stage3_pipeline_wide_light.svg" width="100%" alt="3차 필터 구조: YOLOv8n이 판별한 사람 유무를 문구로 바꿔 댓글과 합치고, 언어모델 6개와 Random Forest로 판정">
</picture>

## 문제 정의
- "맛있겠다"처럼 같은 댓글도 음식 사진이면 정상, 인물 사진이면 혐오가 될 수 있음
- 목표: 이미지에 사람이 있는지를 문구로 바꿔 댓글과 함께 분류하고, 사진 종류에 따라 다르게 판정

## 데이터와 분석 과정

| 구분 | 건수 | 용도 |
|---|---:|---|
| 학습 | 3,490 | LLM 합성 + 직접 수집, 여성 대상화 10개 카테고리 |
| 검증 | 157 | 앙상블 방법과 파라미터 탐색 |
| 평가 | 110 | 최종 성능 측정 (혐오 66, 정상 44) |

1. 검증에서 틀린 유형을 보강하며 학습 데이터 확장 (2,327 → 3,490건)
2. 댓글 앞에 사진 종류 문구(`[사람사진]`, `[사물사진]`)를 붙여 입력 구성
3. 언어모델 10개를 비교해 6개 선정
4. 앙상블 6가지 방법을 Optuna로 탐색해 Random Forest 스태킹 채택
5. 사람 사진 0.8, 사물 사진 0.5로 판정 임계값 분리

### 실제 추론 흐름 (`05_inference.py` 기준)
1. **사람 유무 판별:** YOLOv8n이 이미지에서 사람을 하나라도 찾으면 `[사람사진]`, 아니면 `[사물사진]`
2. **입력 구성:** `[사람사진] 댓글`처럼 문구와 댓글을 이어 붙인 텍스트 생성
3. **분류:** 언어모델 6개가 각각 혐오 확률 계산, Temperature 0.8로 보정
4. **결합:** Random Forest가 6개 확률을 최종 확률로 결합
5. **판정:** 사람 사진은 0.8 이상, 사물 사진은 0.5 이상이면 혐오

- **이미지가 분류에 쓰이는 방식:** 픽셀이나 이미지 특징은 분류 모델에 들어가지 않음. 전달되는 정보는 사람 유무 하나이며, 앞에 붙는 문구와 임계값에만 반영
- **BLIP의 역할:** 이미지 설명을 만들어 콘솔에 출력하는 용도. **분류 입력이 아니며**, 웹 화면에도 전달되지 않음

## 주요 결과
아래 수치는 전체 시스템이 아닌 **3차 필터 단독 성능(n=110)** 입니다.

| Weighted F1 | Accuracy | 혐오 Precision | 혐오 Recall |
|---:|---:|---:|---:|
| **0.873** | 0.873 | 0.906 | 0.879 |

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/confusion_matrix_mobile_dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/confusion_matrix_mobile_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/confusion_matrix_wide_dark.svg">
  <img src="docs/images/confusion_matrix_wide_light.svg" width="420" alt="혼동행렬: 정상 38건, 혐오 58건을 맞히고 오탐 6건, 미탐 8건">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/error_types_mobile_dark.svg">
  <source media="(max-width: 600px)" srcset="docs/images/error_types_mobile_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/error_types_wide_dark.svg">
  <img src="docs/images/error_types_wide_light.svg" width="100%" alt="오분류 유형: 미탐 8건 중 4건이 완곡한 신체 묘사, 오탐은 6건">
</picture>

- 미탐 8건 중 4건이 돌려 말한 신체 묘사: 직접적인 단어가 없는 표현에 취약
- 95% 신뢰구간은 0.81~0.93으로, 표본이 작아 폭이 넓음
- [성능 재검증 대시보드 (Tableau)](https://public.tableau.com/app/profile/.40993409/viz/3n110/1)

## 담당 역할

| 본인 | 팀원 |
|---|---|
| 팀장, 3차 필터 카테고리 설계와 데이터 생성 | 1차 필터 (욕설·우회표현) |
| 검증 방법 비교, 오답 보강, 앙상블 | 2차 필터 (KcELECTRA 기반 텍스트 분류) |
| 시스템 통합, 시연 영상 | 관리자·베타테스터 화면 |
| 사용자 화면 (공동) | 사용자 화면 (공동) |

이 저장소에는 본인이 담당한 3차 필터 코드만 있습니다. KcELECTRA는 2차 필터 모델이며 3차 앙상블에는 쓰이지 않습니다.

## 한계와 개선점
- **작은 평가셋:** 110건이라 신뢰구간이 넓음 → 평가 데이터 확대
- **데이터 중복:** 검증셋 157건 중 댓글 7건이 학습셋과 겹침 (평가셋은 중복 0건) → 분할 전 중복 제거
- **앙상블 과적합 가능성:** 스태킹이 학습에 쓴 데이터의 예측 확률로 학습됨 → 교차검증 예측값으로 재학습
- **제한적인 이미지 정보:** 사람 유무만 반영해, 사람이 음식을 먹는 사진처럼 장면 해석이 필요한 경우는 구분하기 어려움 → 이미지 설명이나 이미지 특징을 분류 입력에 추가해 비교
- **평가와 운영의 차이:** 평가에서는 글로 적힌 이미지 맥락의 키워드로 사람 유무를 정했고, 운영에서는 YOLO로 판별. 0.873에는 YOLO의 판별 오류가 반영되지 않음 → 실제 이미지로 재평가
- **실제 비율에서의 정밀도:** 평가셋은 혐오가 60%. 실제 비율을 14%로 가정하면 차단한 댓글 중 혐오는 약 51%로 추정

### 실행 상태
- **3차 모델은 현재 실행할 수 없음:** 학습된 가중치가 남아 있지 않음
- `06_similarity.py`, `07_evaluate.py`: 비공개 데이터로 실행해 결과 재현 확인
- 나머지 스크립트: 경로 정리 후 실행 미검증

## 폴더 구조와 기술 스택
```
├── data/          데이터 설명, 가상 예시
├── docs/images/   결과 그림
└── src/stage3/    01 검증 방법 비교 → 02 앙상블 탐색 → 03·04 학습 → 05 추론 → 06·07 평가
```
Python, PyTorch, Hugging Face Transformers, scikit-learn, Optuna, YOLOv8, BLIP, pandas, Tableau

## 라이선스
이 저장소의 코드는 [AGPL-3.0](LICENSE)을 따릅니다. 사람 유무 판별에 쓰는 YOLOv8(ultralytics)이 AGPL-3.0이기 때문입니다. 언어모델과 데이터는 포함하지 않으며, 각각의 라이선스를 따릅니다.
