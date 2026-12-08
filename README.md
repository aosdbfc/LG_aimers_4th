# LG AIMERS 4기 | MQL 영업 전환 예측

MQL(Marketing Qualified Lead) 단계에서 수집된 고객 및 문의 정보로 B2B 영업 전환 여부 `is_converted`를 예측합니다. 사업부별 데이터 구성을 살펴보고, 각 EDA 관측을 파생변수와 검증 실험으로 연결했습니다. [LG AIMERS 공식 과제 소개](https://www.lg.co.kr/media/release/27525)

## 노트북

각 노트북을 위에서부터 실행하면 데이터 확인, 학습, F1 평가, 제출 파일 생성까지 진행됩니다. 모델별 설정은 상단 셀에서 확인할 수 있습니다.

| 순서 | 노트북 | 분석 및 모델링 |
| --- | --- | --- |
| 00 | [EDA](notebooks/00_eda.ipynb) | 클래스 비율, 고객 중복, 결측, 사업부별 전환율, 파생변수 근거 |
| 01 | [Random Forest 베이스라인](notebooks/01_random_forest.ipynb) | 원본 피처, 학습 데이터 기준 결측 대체와 One-Hot Encoding |
| 02 | [CatBoost와 파생변수](notebooks/02_catboost_features.ipynb) | 원본·전체 파생변수·블록별 제거 비교 |
| 03 | [LightGBM](notebooks/03_lightgbm.ipynb) | 범주형 특성을 활용한 부스팅 |
| 04 | [CatBoostClassifier + Optuna](notebooks/04_catboost_optuna.ipynb) | 고객 단위 내부 교차검증과 F1 기반 하이퍼파라미터 탐색 |
| 05 | [Embedding MLP](notebooks/05_mlp.ipynb) | 수치 특성과 학습 가능한 범주 임베딩 |
| 06 | [TabNetClassifier](notebooks/06_tabnet.ipynb) | 범주 임베딩과 단계별 sparse attention |

## EDA에서 모델링까지

| 살펴볼 관측 | 파생변수 | 확인할 실험 |
| --- | --- | --- |
| `customer_country`의 위치 경로가 여러 표기로 나뉘는 빈도 | 마지막 위치 토큰 | 원본 대비 토큰 추가 효과 |
| 같은 사업부 안에서 문의 항목 입력 여부에 따른 전환율 | 입력 여부와 입력 항목 수 | 특정 사업부에만 관측되는 개선인지 확인 |
| 접점 횟수와 문의 길이의 0, 결측, 양수 상위 구간 | `log1p`와 결측 표시 | 카운트 블록의 추가 기여 |
| 사업부와 제품군, 사업 영역과 고객 유형 조합별 표본 수 | 두 범주의 교차 변수 | 교차 블록의 추가 기여 |

표본 수와 양성 건수를 전환율과 같이 봅니다. 학습 코호트에서 만든 가설은 CatBoost 블록별 제거 실험으로 확인합니다. [EDA 해석과 피처 설계 기록](docs/eda_to_features.md)

## 검증과 제출

- `customer_idx`가 있으면 고객 단위로 학습, 임계값 보정, 최종 검증 데이터를 약 60:20:20으로 나눕니다. EDA의 레이블 분석과 Optuna 내부 교차검증은 학습 코호트에서 수행합니다.
- 임계값은 보정 코호트에서 양성 클래스 기준 F1이 가장 높은 값으로 정합니다. 최종 코호트에서는 F1, Precision, Recall, Average Precision과 오탐·미탐 건수를 계산합니다. 임계값 0.5의 F1도 기록합니다.
- 각 노트북에서 선택한 설정으로 전체 `train.csv`를 다시 학습합니다. `submission.csv`의 고객 특성으로 예측하고, 입력 열과 행 순서에 맞춰 `is_converted`를 채웁니다.

## 실행

Python 3.10 또는 3.11 환경에서 설치합니다.

```bash
python -m pip install -r requirements.txt
```

공식 `train.csv`와 특성 열이 포함된 `submission.csv`를 `data/`에 둡니다. 저장소 루트나 `notebooks/`에서 노트북을 열고 해당 Python 커널로 실행합니다. [입력 스키마](data/README.md)

| 결과 | 위치 |
| --- | --- |
| 컬럼 품질, 고객군별 집계, 피처 후보 관측 | `runs/00_eda/` |
| 모델별 평가와 제출 결과 | `runs/<번호_모델>/validation.csv`, `submission.csv` |
| Optuna trial별 F1과 탐색 설정 | `runs/04_catboost_optuna/optuna_trials.csv` |

EDA 수치와 검증 점수는 공식 CSV로 해당 노트북을 실행하면 생성됩니다.

## 참고 자료

- 과제 배경과 목표. [LG AIMERS 해커톤](https://www.lg.co.kr/media/release/27525)
- MQL 특성 구성과 예선 접근. [LG AIMERS 4기 참가 기록](https://secundo.tistory.com/97)
- 파라미터 탐색 방법. [Optuna 문서](https://optuna.readthedocs.io/en/stable/)
- 표 형식 데이터의 단계별 특성 선택. [TabNet 논문](https://arxiv.org/abs/1908.07442)
