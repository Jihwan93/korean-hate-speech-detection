# 데이터

원본은 SNS 댓글과 재배포가 제한될 수 있는 말뭉치를 포함하므로 공개하지 않습니다.

| 파일 | 건수 | 내용 |
|---|---|---|
| `final_data_v2.csv` | 3,490 | 3차 필터 학습 데이터 (LLM 합성 + 직접 수집) |
| `test.xlsx` | 157 | 파라미터 탐색용 검증셋 |
| `test2.xlsx` | 110 | 최종 평가셋 |

`01_validation_method.py`가 읽는 `data.csv`는 남아 있지 않습니다.

## 컬럼
- 학습: `category`, `image_desc`(이미지 설명), `comment`, `model_input`(prefix + 댓글), `label`(1 혐오, 0 정상)
- 평가: `contexts`(이미지 맥락, 비어 있으면 윗행과 같음), `comments`, `labels`, `prods`(모델 예측)

`sample/`은 구조 설명용으로 새로 만든 가상 예시이며, 혐오 표현은 생략했습니다.
