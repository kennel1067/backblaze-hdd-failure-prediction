# 관련 연구 정리 (HDD 고장 예측)

갱신일: 2026-12-06 (본문 확인 결과 반영)

**확인 수준**
- **본문**: 본문을 직접 읽고 데이터·방법·평가 방식을 확인함
- **부분**: 본문 일부만 읽음
- **초록**: 초록·서지 정보만 확인함 (본문 접근 불가)

**자주 쓰는 약어**
- **FDR / TPR**: 실제 고장 중 맞힌 비율 (재현율과 같음)
- **FAR / FPR**: 정상 디스크 중 고장으로 잘못 경보한 비율 (오경보율)
- **RUL**: 남은 수명 (일수)

---

## 0. 한눈에 보기: 평가 방식

우리 차별점과 직결되는 표입니다.

| 평가 방식 | 논문 |
|---|---|
| 무작위 분할 / 교차검증 | Botezatu 2016, Lu 2020, Mahdisoltani 2017 (75/25), Ahmad 2020 (3-fold), Wang 2023 (7:3), Chhetri 2022 (70/30), DFPoLD 2025 (층화 무작위) |
| 1:1 균형 맞춘 테스트셋 | McLean 2025, Pinciroli 2021 |
| 디스크(시리얼) 단위 분할 | Pinciroli 2021, Amram 2021, Coursey 2021 |
| **시간 순서 분할** | Rincón 2017 (연 단위), **Xu 2018** (10월 학습→11월 테스트), **Han 2019** (3개월 학습→1개월 테스트, 슬라이딩), TFBEST 2023 (2013–19 학습 / 2020 검증 / 2021~ 테스트), Lyu 2023 (기간별 재학습), Amer & Long 2026 (연 단위 롤링) |
| **실제 고장 비율 그대로 평가** | Xu 2018 (정상:고장 ≈ 10,000:3), Barelli 2021, Han 2019 (고정 FPR 기준) |
| **순위 / 상위 N대 기준** | **Xu 2018** (상위 r개 디스크의 오분류 비용 최소화) |

**핵심 관찰**
1. **Xu 2018은 무작위 교차검증에서는 좋던 변수가 시간 순서 분할에서는 성능이 나빠진다는 걸 직접 보였습니다.** 우리가 시간 순서 검증을 하는 가장 강한 근거입니다.
2. **실제 비율로 평가하면 정밀도가 급락합니다.** Barelli 2021의 XGBoost 기준선은 재현율 0.818인데 정밀도가 0.0024였습니다(경보 3,779건 중 정답 9건). 정확도·F1 대신 "상위 N대 점검 시 포착률"을 써야 하는 근거입니다.
3. 정확도 100%(Chhetri 2022), TPR 99.46%(DFPoLD 2025)처럼 매우 높은 수치는 모두 **무작위 분할**이나 **고장 직전 표본만 뽑은 설정**에서 나왔습니다. 시간 순서 분할 + 실제 비율 설정에서는 TPR 41%(FPR 0.1%, Xu 2018), 감도 약 50%(오경보 약 10%, Amram 2021) 수준입니다.

---

## 1. 초기 연구 · 대규모 현장 분석

### 1. Murray, Hughes & Kreutz-Delgado (2005) — 본문
*Machine Learning Methods for Predicting Failures in Hard Drives: A Multiple-Instance Application.* JMLR 6, 783–816.
- **데이터:** 한 제조사의 단일 모델 369대 (정상 178, 고장 191). 정상은 제조사 신뢰성 시험, 고장은 사용자 반품 → 두 집단의 환경이 달라 편향 가능성이 있다고 저자가 직접 언급. SMART 속성 61개, 고장 전 마지막 600시간
- **방법:** mi-NB(직접 제안), SVM, 순위합 검정, reverse arrangements 검정, 비지도 군집
- **평가:** 교차검증, 탐지율 vs 오경보율
- **결과:** SVM이 **탐지율 50.6% / 오경보 0%**로 최고. 드라이브 내장 임계값 방식은 탐지율 3–10% / 오경보 0.1–0.3%
- **우리와의 연결:** "현장 규칙 vs ML" 비교 구도의 원조

### 2. Pinheiro, Weber & Barroso (2007) — 본문
*Failure Trends in a Large Disk Drive Population.* USENIX FAST '07, pp. 17–28 (Google).
- **데이터:** Google 디스크 10만 대 이상, 9개 이상 모델. 상세 관측은 2005.12–2006.8 (9개월). 고장 = 수리 절차로 교체된 경우
- **방법:** 예측 모델 없음. 변수별 고장률(AFR), 생존 곡선, 60일 내 고장 확률 배수 비교
- **결과:**
  - 첫 스캔 오류 후 60일 내 고장 확률 39배, 첫 재할당 후 14배, 첫 오프라인 재할당 후 21배, 첫 probational count 후 16배
  - **고장 디스크의 56% 이상은 가장 강한 4개 신호가 전부 0**, 온도를 뺀 모든 SMART를 봐도 36% 이상은 신호가 없음
  - 온도·사용률과 고장의 상관은 예상보다 약함
- **우리와의 연결:** "SMART로 잡을 수 없는 고장이 상당수 존재한다" → 한계점과 "신호 없는 고장 분석"의 근거

## 2. Backblaze 등 머신러닝 분류

### 3. Botezatu et al. (2016) — 본문 (이전 세션)
*Predicting Disk Replacement towards Reliable Data Centers.* KDD.
- Backblaze, RGF가 최고. K-means로 정상 디스크 언더샘플링, **무작위 80/20 분할**

### 4. Rincón et al. (2017) — 본문 (이전 세션)
*Disk Failure Prediction in Heterogeneous Environments.* SPECTS.
- Backblaze **2015년 학습 → 2016년 평가** (시간 순서). 결정트리
- Backblaze 5지표 규칙은 정답 1건당 오경보 4.5건

### 5. Mahdisoltani, Stefanovici & Schroeder (2017) — 부분
*Proactive Error Prediction to Improve Storage System Reliability.* USENIX ATC '17, pp. 391–402. (토론토대 + Microsoft Research)
- **문제:** 고장이 아니라 **섹터 오류**(SMART 5 증가)를 7일 전에 예측
- **데이터:** 대규모 운영 환경의 HDD 여러 모델 + SSD
- **방법:** 여러 ML 비교 → **랜덤포레스트가 가장 정확한 축**. 한 모델로 학습해 다른 모델에 적용해도 견고
- **평가:** 75% 학습 / 25% 테스트, FPR·FNR
- **결과 예:** SSD에서 FPR 10%일 때 오류의 50–70% 포착

### 6. Lu et al. (2020) — 본문 (이전 세션)
*Making Disk Failure Predictions SMARTer!* USENIX FAST '20.
- SMART + 성능 지표 + 위치 정보, CNN-LSTM, 무작위 5-fold

### 7. Pinciroli, Yang, Alter & Smirni (2020 arXiv / 2021 IEEE TDSC) — 본문 (이전 세션)
arXiv판: *The Life and Death of SSDs and HDDs: Similarities, Differences, and Prediction Models* (2012.12373). 저널판: *Lifespan and Failures of SSDs and HDDs: Similarities, Differences, and Prediction Models.* → **보고서에는 저널판으로 인용**
- Backblaze HDD 약 10만 대 + Google SSD 약 3만 대, 6년
- LR, RF, XGB 등 비교 → RF≈XGB 최고, LR 최하. 1:1 언더샘플링, **디스크 ID 단위 fold**
- 무작위 분할은 미래 정보 누수라고 비판. HDD는 SMART 240(헤드 비행 시간)으로 나눠 학습하면 정확도 향상

### 8. Amram, Dunn, Toledano & Zhuo (2021) — 본문
*Interpretable Predictive Maintenance for Hard Drives.* **Machine Learning with Applications 6, 100042** (arXiv 2102.06509)
- **데이터:** Backblaze ST12000NM0007 한 모델. 단기 분석 2019 Q2–2020 Q1
- **전처리:** 누적형 SMART(4, 9, 12, 192, 193, 240, 241, 242) 제거
- **방법:** 최적 분류 트리(OCT), 최적 생존 트리(OST) — 해석 가능한 단일 트리
- **평가:** **디스크 시리얼 단위로 학습/테스트 분리**, 고장 확률 5% 기준
- **결과:** OCT 30일 — AUC 0.724, 감도 0.547, 오경보율 0.119. OST 30/60/90일 모두 감도 약 45–50%, 오경보 약 10%
- **우리와의 연결:** 현실적인 분할에서는 성능이 이 정도라는 기준점

### 9. Xu et al. (2018) — 본문
*Improving Service Availability of Cloud Systems by Predicting Disk Error.* USENIX ATC '18, pp. 481–494. (Microsoft Azure)
- **데이터:** Microsoft 클라우드 운영 데이터, **정상:고장 ≈ 10,000:3**. SMART + OS 이벤트 등 시스템 신호
- **방법(CDEF):** 안정적인 변수만 고르는 특성 선택 + **비용 민감 순위 모델**(FastTree). 비용 = Cost1 × (상위 r개 중 오경보 수) + Cost2 × (놓친 고장 수). 전체를 분류하지 않고 **가장 위험한 상위 r개만 고르는 방식으로 극단적 불균형을 우회**
- **평가:** **2017년 10월 학습 → 11월 테스트** (시간 순서). 저자들은 무작위 교차검증에서 좋던 변수가 시간 순서 평가에서는 나빠진다고 지적
- **결과:** Dataset 2에서 FPR 0.1%일 때 TPR 41.09% (가중 분류 27.91%, SMOTE 27.94%), AUC 88.75%. 평균 비용은 RF 대비 크게 감소
- **우리와의 연결:** ⭐ "상위 N대 점검" 평가 + 시간 순서 검증의 가장 직접적인 근거

### 10. Ahmad, Khan, Kim & Kim (2020) — 부분
*Feature Selection for Improving Failure Detection in Hard Disk Drives Using a Genetic Algorithm and Significance Scores.* Applied Sciences 10(9), 3200. (울산대)
- **데이터:** Backblaze 2015 Q1–Q3
- **방법:** 유전 알고리즘으로 SMART 변수 선택 → 유의성 점수로 2차 필터 → 나이브 베이즈 / SVM
- **평가:** 3-fold 교차검증 (무작위)
- **결과:** NB 평균 정확도 92.0%, FAR 0.92%. SVM 83.3%, FAR 0.26%

### 11. Zhang, Ge, Tang & Liu (2023) — 부분
*Hard Disk Failure Prediction Based on Blending Ensemble Learning.* Applied Sciences 13(5), 3288. (중국해양대)
- **데이터:** Backblaze ST4000DM000, 2016–2022. **고장 표본 + 고장 14일 전 표본만** 사용 → 정상:고장 = 14:1
- **방법:** RF, GBDT, XGBoost 등 + 신경망을 블렌딩. 평가 지표로 MCC
- **결과:** 단일 모델보다 MCC가 높고 BP 신경망보다 학습이 빠름 (수치 미확인)

### 12. Wang, Zhuge, Sha, Xu & Song (2023) — 부분
*Optimizing Efficiency of ML Based Hard Disk Failure Prediction by Two-Layer Classification-Based Feature Selection.* Applied Sciences 13(13), 7544. (화동사범대)
- **데이터:** Backblaze ST4000DM000, ST12000NM0007, 2020년
- **불균형:** 고장 전부 + 정상 무작위 추출, **정상:고장 = 10:1** (1:1–20:1 실험 후 선택)
- **방법:** 1층 — 트리의 Gini/엔트로피 중요도로 변수 제거. 2층 — **Pearson/Spearman 상관계수로 변수를 묶어 중복 제거**. NB, RF, SVM, GBDT, CNN, LSTM 비교
- **평가:** **7:3 무작위 분할**, 정밀도·재현율·F1
- **결과:** 학습 시간 최대 75%, 예측 시간 83% 단축. RF와 LSTM에서 가장 좋음
- **우리와의 연결:** "변수 중요도 + 상관계수로 변수 정리"는 과제 양식의 EDA와 같은 도구

### 13. Chhetri, Kurteva, Adigun & Fensel (2022) — 본문
*Knowledge Graph Based Hard Drive Failure Prediction.* Sensors 22(3), 985.
- **데이터:** Backblaze 2020 Q3, 표본 13,553,809개, 고장 367대. SMART 9개(5, 10, 187, 188, 189, 190, 197, 198, 199)
- **방법:** 지식 그래프 + 관계형 그래프 신경망(RGCN). 기준선은 H2O AutoML
- **평가:** 70/30 무작위 분할
- **결과:** 정확도·정밀도·재현율 **100%**. 저자도 과적합을 언급 → **비현실적 평가의 예시**로 쓸 수 있음

### 14. Ahmed & Green (2022) — 서지
*Predicting Severely Imbalanced Data Disk Drive Failures with Machine Learning Models.* **Machine Learning with Applications** 9, 100361.
- (이전 표의 "MLwA 2022 불균형 논문"이 이 논문입니다. 본문은 ScienceDirect 봇 차단으로 읽지 못함)

### 15. Ahmed & Green (2024/2025) — 부분
*Leveraging Survival Analysis in Cost-Aware Deepnet for Efficient Hard Drive Failure Prediction.* Neural Computing and Applications 37, 1089–1104 (2025, 온라인 2024).
- **데이터:** Backblaze ST4000DM000, 2013–2022 (10년). SMART 21개
- **방법:** 1D CNN + 가중 교차엔트로피 / 수정 focal loss. 비교: SMOTE+LR, 가중 LR. 별도로 Cox 생존분석
- **결과:** 최고 G-mean 0.692 (1D CNN, 가중 CE). 가중 LR은 FDR 0.746인데 FAR 0.454. Cox c-index 0.958

### 16. McLean & Sterritt (2025) — 본문
*Hard Disk Drive Reliability: A Comparative Study of Supervised Machine Learning Algorithms for Predicting Drive Failure.* ICAS 2025, pp. 8–14.
- **데이터:** Backblaze 2014–2023 (10년)
- **불균형:** 정상 디스크를 언더샘플링해 **1:1로 맞춘 학습·테스트셋**
- **방법:** DT, k-NN, LR, MLP, RF, XGB. 하이퍼파라미터는 5-fold CV
- **평가:** **80/20 무작위 분할**, AUROC. 예측 기간을 0–24시간 전부터 여러 단계로 바꿔 가며 비교
- **결과:** 가장 짧은 기간에서 RF AUROC 0.9185, XGB 0.9162. 중요 변수 SMART 5, 187, 197, 198
- **우리와의 연결:** 예측 기간 비교는 이 논문이 이미 했음. 다만 균형 맞춘 테스트셋이라 실제 운영 성능과는 다름

### 17. 하석현 (2018) — 서지 (DBpia 원문 유료)
「LSTM 기반 PC 하드웨어 고장 예측 기술」. 한국통신학회 동계종합학술발표회 논문집, 1023–1024. (서울대)
- DBpia AI 요약 기준: Backblaze 2015–2016년 SMART로 LSTM 예측

## 3. 남은 수명(RUL) 예측 · 이상탐지

※ 17~20번(Basak, Coursey, Mohapatra ×2)은 모두 Sengupta 그룹의 연속 연구이고, 대부분 ST4000DM000 한 모델만 씁니다.

### 18. Basak, Sengupta & Dubey (2018/2019) — 부분
*Mechanisms for Integrated Feature Normalization and RUL Estimation Using LSTMs Applied to Hard-Disks.* IEEE SMARTCOMP 2019 (arXiv 1810.08985)
- Backblaze 2017, ST4000DM000. SMART 7, 9, 240, 241, 242 (상관계수·Fisher score로 선택). 디스크별 min-max 정규화, 25일 시퀀스
- 2층 LSTM. **10일 안 고장 분류**로 평가: 정밀도 0.8435, 재현율 0.72, F1 0.77

### 19. Coursey, Nath, Prabhu & Sengupta (2021) — 부분
*Remaining Useful Life Estimation of Hard Disk Drives using Bidirectional LSTM Networks.* IEEE BigData 2021 (arXiv 2109.05351)
- Backblaze 2019 Q4–2020 Q2, ST4000DM000. **고장 디스크만** 사용(학습 78대). SMART 7, 9, 240, 241, 242
- Bi-LSTM vs LSTM vs RF. 테스트 디스크는 학습 디스크와 분리
- 60일 테스트: Bi-LSTM 정확도 0.964, RF 0.667. 120일로 늘리면 Bi-LSTM 0.497로 급락

### 20. Mohapatra, Coursey & Sengupta (2023) — 부분
*Large-scale End-of-Life Prediction of Hard Disks in Distributed Datacenters.* IEEE SMARTCOMP 2023 (arXiv 2303.08955)
- Backblaze 2013–2022, 주로 ST4000DM000. XGBoost로 변수 선택
- 인코더-디코더 LSTM. RMSE 학습 0.83 / 테스트 0.86. 다른 모델로 일반화: ST12000NM0007 R² 0.87, ST3000DM001 R² 0.51 (고장이 적은 모델일수록 일반화가 약함)

### 21. Mohapatra & Sengupta (2023) — 부분
*TFBEST: Dual-Aspect Transformer with Learnable Positional Encoding for Failure Prediction.* arXiv 2309.02641
- Backblaze ST4000DM000. **시간 순서 분할: 학습 2013–2019, 검증 2020, 테스트 2021~**
- Transformer. 테스트 RMSE 9.54 (인코더-디코더 LSTM 15.25, DAST 13.1)

### 22. Barelli & Ottaviani (2021) — 본문
*Unsupervised Anomaly Detection for Hard Drives.* PHM Society European Conference 6(1). DOI 10.36001/phme.2021.v6i1.2795
- **데이터:** Backblaze Hitachi HDS5C3030ALA630, 2013.5–2014.12, 2,625,514 레코드, **고장 53건**, 약 5,000대
- **방법:** Isolation Forest로 이상 점수 → 점수 변화 감지. 기준선은 XGBoost
- **결과:** XGBoost 기준선은 **재현율 0.818인데 정밀도 0.0024**, 오경보율 0.0067 (경보 3,779건 중 정답 9건)
- **우리와의 연결:** ⭐ 실제 비율에서는 정밀도가 극단적으로 낮다는 걸 보여 주는 예시

## 4. 데이터 품질 · 불균형 · 시간 변화

### 23. Han, Wu, Xu, He, Lee et al. (2019) — 본문
*Robust Data Preprocessing for Machine-Learning-Based Disk Failure Prediction in Cloud Production Environments.* arXiv 1912.09722 (홍콩중문대 + Alibaba)
- **데이터:** Alibaba 300만 대 이상(2017.7–2018.6) + Backblaze 두 모델(H1: 4,586대 중 고장 133, S1: 32,320대 중 고장 2,688)
- **전처리(RODMAN):** 고장 유형 필터링, 스플라인 결측 보간, 고장 직전 구간 자동 역추적
- **평가:** Backblaze는 **3개월 학습 → 1개월 테스트, 한 달씩 밀며 반복** (시간 순서). 고정 FPR(Backblaze 4%)에서의 TPR
- **결과:** Backblaze에서 FPR 4%일 때 최대 TPR 82.4%. 전처리로 6.2–23.7% 향상
- **Backblaze 관련 지적:** 고장 유형 정보가 없고, 멈춤형 고장만 양성으로 라벨링됨

### 24. Wei, Lu, Yang, Tu, Guo, Sun & Feng (2025) — 부분
*DFPoLD: A Hard Disk Failure Prediction on Low-Quality Datasets.* Informatics 12(3), 73.
- Backblaze ST4000DM000, 2022–2023. 고장 1,193 / 정상 35,656 (1:29). 데이터를 10–99% 일부러 삭제
- LightGBM + Optuna, class_weight로 불균형 처리, **층화 무작위 분할**. 1차 차분 절댓값 합 같은 시계열 특징 추가
- 80% 데이터 손실에서도 TPR 99.46%, AUC 0.9971, FPR 0.04% 미만

### 25. Yuan, Wu, Chen & Li (2023) — 부분
*A Survey of Methods for Handling Disk Data Imbalance.* arXiv 2310.08867
- Backblaze의 심한 불균형을 전제로, 처리 방법을 데이터 수준·알고리즘 수준·혼합으로 분류해 정리

### 26. Lyu, Li, Jiang & Hassan (2023/2024) — 부분
*On the Model Update Strategies for Supervised Learning in AIOps Solutions.* arXiv 2311.03213
- Backblaze 2015–2017 (SMART 구성이 고정된 기간). **라벨이 "1주 내 섹터 오류 증가"라서 우리 고장 라벨과 다름**
- 고정 모델 / 주기적 재학습 / 변화 감지 후 재학습 / 온라인 학습 비교 (LR, CART, RF, NN, GBDT)
- 재학습하면 고정 모델 대비 AUC 3.8–25.4% 향상. 변화 감지 방식은 재학습 횟수를 64.7–82.3% 줄이면서 비슷한 성능
- **우리와의 연결:** 고장 패턴이 시간에 따라 변하니 주기적 재학습이 필요 → 실행 제언의 근거

## 5. 리뷰 · 데이터 · 기타

### 27. Chakraborttii & Tiwari (2026) — 초록
*Failure Prediction in Cloud-based Storage Systems: A Survey.* ACM Transactions on Storage. DOI 10.1145/3794843
- 150편 이상 리뷰. 불균형, 느린 성능 저하, **시간에 따라 변하는 고장 패턴**을 주요 과제로 제시. 표준 벤치마크와 해석 가능성 부족을 연구 공백으로 지적

### 28. Amer & Long (2026) — 부분
*Drive Failure and Lifetime Simulation in the Backblaze Drive Statistics Corpus, 2013–2026.* arXiv 2611.27122 (Santa Clara Univ. 기술보고서)
- Backblaze 전체: 일별 파일 4,830개, 고유 드라이브 512,600대, 데이터 HDD 99개 모델, 고장 31,899건
- **스키마 변화:** SMART 속성 40개(2013) → 93개(2024–2026). **2023년 7월부터 데이터센터·볼트·포드 등 위치 컬럼 추가.** 미보고 속성은 0이 아니라 빈칸
- SMART 경고가 있는 드라이브의 연 고장률 16.3%, 없는 드라이브 0.40%
- 연 단위 롤링 평가(매년 학습 → 다음 해 예측)
- **우리와의 연결:** 데이터 전처리(컬럼 변화, 결측)의 공식 근거

### 29. Shim et al. (2026) — 초록
*Multiple Instance Learning for SSD Failure Prediction Under Customer Failure-Biased Labels.* Computers & Industrial Engineering. (서울과기대)
- SSD. 고객 신고 라벨이 부정확한 문제를 다중 인스턴스 학습 + TCN으로 해결

## 6. 국내 논문 (KCI · DBpia)

| # | 논문 | 내용 | 확인 |
|---|---|---|---|
| 30 | 조의현, 박정규, 이민우 외 (2014). PC 사용 환경에 기반한 2.5 인치 하드 디스크의 수명주기 예측에 대한 연구. 디지털콘텐츠학회논문지 15(2), 301–308 | 반품 HDD 309대 + 가속 수명시험으로 연간 고장률 예측 (통계). 실사용과 75–94% 일치 | 초록 |
| 31 | PACS 환경에서 하드디스크의 가속 수명시험. 디지털콘텐츠학회논문지 | 와이블-아레니우스 모형 (통계). 30℃ 특성수명 약 24,600시간 | 초록 |
| 32 | 고장 유형 분류를 위한 예지정비용 머신러닝 모델 성능 비교. 해양환경안전학회지 | UCI AI4I 1만 건, SMOTE, XGB가 F1 0.958 (HDD 아님) | 초록 |
| 33 | 제조 설비 이상탐지를 위한 지도학습 및 비지도학습 모델 설계에 관한 연구 (KCI) | 유압 센서, LightGBM 정확도 97% (HDD 아님) | 초록 |
| 34 | 이상진, 손용석 (2024). 머신러닝을 활용한 스토리지 시스템 신뢰성 향상 연구 동향. 정보과학회지 42(11), 44–50 | 국내 동향 리뷰 | 서지 (DBpia 원문 유료) |

## ⚠️ 인용 금지

| 논문 | 사유 |
|---|---|
| Shi, Du, Ren, Li, Zou & Zhang (2022). Convolution-LSTM-Based Mechanical Hard Disk Failure Prediction by Sensoring S.M.A.R.T. Indicators. Journal of Sensors, 7832117 | **2023-12-13 철회.** 철회 공지 DOI 10.1155/2023/9756794 |

## 본문을 못 읽은 논문과 이유

| 논문 | 이유 |
|---|---|
| Ahmed & Green 2022 (MLwA) | ScienceDirect 봇 차단 |
| Chakraborttii & Tiwari 2026 (ACM TOS) | ACM 봇 차단 (초록은 확인) |
| 하석현 2018, 이상진·손용석 2024 | DBpia 유료 원문 |
| 국내 30–33번 | 초록에 핵심 수치가 있어 원문은 생략 |

## 기타 출처

- Backblaze Drive Stats 데이터: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
- Backblaze 블로그: SMART 5지표 규칙(5, 187, 188, 197, 198), "고장 디스크의 23.3%는 5지표 신호 없음"
