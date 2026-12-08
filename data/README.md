# LG AIMERS 4기 입력 데이터

| 파일 | 필요한 내용 | 역할 |
| --- | --- | --- |
| `train.csv` | MQL 특성, 전환 라벨 `is_converted` | EDA, 모델 학습, 검증 |
| `submission.csv` | 같은 MQL 특성, 제출 시 채울 `is_converted` | 학습된 모델의 예측 입력과 제출 양식 |

`customer_country`, `business_unit`, `product_category`, `inquiry_type` 등 MQL 입력 컬럼을 검사합니다. `customer_idx`는 고객 단위의 코호트 분할에 사용합니다. 학습 라벨은 `True`·`False` 또는 `1`·`0`을 읽습니다.

제출 파일은 `runs/<번호_모델>/submission.csv`에 생성됩니다. 기존 특성 값, 열 순서, 행 순서는 입력 CSV에서 가져오며, 전환 예측은 `True`·`False`로 기록됩니다. 원본 CSV는 각 참가자가 보관한 파일을 사용합니다.
