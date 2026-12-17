# RAG 응답 평가 · 31–60

`rag_label_items_31-60.csv`의 각 행을 독립적으로 판정했다. 대괄호 번호는 해당 행의 `passages_shown` 안에서 인용한 위치다. 같은 질문이어도 다른 행의 근거는 사용하지 않았다. “발췌에 없다”는 답변 자체는 해당 행의 발췌 다섯 개를 확인해 판단했다. `correct`는 `answer`와 `gold_answer`의 의미를 대조했다.

## Item 31 · list

**faithful 1**

- 최근 k턴을 문장 임베딩으로 인코딩  
  [5] “Last k Turns” [5] “Sentence Embedding” [5] “a state encoder produces a representation of the conversation”
- 표현에서 IQL Q함수가 페르소나 선택  
  [5] “an IQL-trained Q-function to select a persuasion policy (persona)”
- 프롬프트에 전략과 검색된 Top-K 예시를 넣어 LLM이 운영자 응답 생성  
  [5] “LLM Prompt Builder” [5] “Top-K examples + Policy Description” [5] “strategy descriptions and retrieved examples to prompt the LLM to generate an operator response”
- 시뮬레이션 또는 실제 주민이 응답  
  [5] “The resident (simulated or human) replies”
- LLM이 대피 동의 시 종료하고 아니면 반복  
  [5] “LLM Judge Goal Status Evacuate: YES (Terminate) Evacuate: NO (Repeat)”
- 실제 주민이 직접 종료 가능  
  [5] “the (human) resident ends the conversation”

**correct 1**

- 최근 대화 인코딩 있음
- 정책 선택 있음
- 전략·검색 예시 기반 LLM 응답 있음
- 주민 응답 있음
- LLM 종료 판단 및 사람의 종료 예외 있음
- 순서 일치

## Item 32 · factoid

**faithful 1**

- humanoid 과제에서 두 기준 모델 대비 큰 향상  
  [1] “substantial performance gains over both TD3 and TD3+HLG for humanoid tasks”
- humanoid-run이 예시  
  [1] “humanoid-run task”
- 저자가 동적으로 학습한 구간의 세밀한 해상도를 원인으로 제안  
  [1] “We hypothesise that this improvement is due to the finer granularity afforded by our dynamically learnt support interval”
- 고정 구간에서 가려지는 미세한 수익 차이를 critic이 구분  
  [1] “discern subtle variations in sample returns” [1] “typically obscured by pre-defined, fixed supports”

**correct 1**

- humanoid 과제군 있음

**판정 메모**　저자에게 귀속한 설명을 발췌의 가설로 읽음

## Item 33 · factoid

**faithful 1**

- 16개 잔차 코드북 임베딩 합산  
  [3] “summed across all N=16 residual codebooks”
- 코드북별 임베딩 테이블  
  [3] “En is the embedding table for the n-th codebook”
- Qwen3-TTS-12Hz-0.6B-Base 설정  
  [5] “Qwen3-TTS-12Hz-0.6B-Base [5] throughout (N=16, f=12.5 Hz)”

**correct 1**

- 잔차 코드북 16개 있음
- 전체 합산 있음

## Item 34 · multi_hop

**faithful 1**

- Wanda 점수 유지  
  [3] “PALS keeps Wanda’s scoring”
- 가중치 크기와 평균 절대 활성값의 곱  
  [1] “the product of its magnitude and the mean absolute activation flowing through it (|wij| · mean(|ai|))”
- 보정 데이터는 C4의 128 × 2048 = 262144토큰  
  [2] “activation statistics gathered from a small calibration set” [4] “128 samples of 2048 tokens drawn from C4”
- 층별 99백분위 계산은 명시되지만 층마다 사용한 토큰 수의 직접 표기는 발췌에 없음  
  [2] “compute the 99th percentile of activation magnitudes for each layer” [4] “128 samples of 2048 tokens drawn from C4”

**correct 0**

- Wanda 공식 있음
- 가중치 업데이트 없음이라는 조건 빠짐
- 층별 제거 비율만 변경한다는 내용 빠짐
- 층별 99백분위 언급 있음
- 층당 약 262K라는 답 빠짐

**판정 메모**　전체 보정 토큰 수만 제시하고 층당 수치 답변을 거절함

## Item 35 · factoid

**faithful 0**

- 두 이야기의 투영 및 256차원 MLP 적용  
  [1] “the projected sequences for the anchor and candidate stories” [4] “the back- bone outputs, apply the trained dproj = 256 MLP projection”
- 해당 MLP가 GELU를 쓴다는 직접 연결은 발췌에 없음. 첫 구절의 주어가 잘려 있음  
  [1] “with GELU activations.”

**correct 0**

- 256차원 공유 공간 있음
- MLP 있음
- GELU 있음
- 2층 구조 빠짐

**판정 메모**　GELU 구절의 주어가 잘려 MLP와 연결이 불확실하고 답에는 2층이 빠짐

## Item 36 · negation

**faithful 1**

- 두 합성 구조와 수식  
  [4] “sum-of-products (a · b + c · d) mod M” [4] “product-of-sums ((a+b) · (c+d)) mod M”
- 표본 2000개에서 M을 8에서 10으로 올리면 60~70점 하락  
  [4] “At n = 2000” [4] “raising M from 8 to 10 collapses the grok-rate by 60–70 points”
- 구조 변경은 10점 이하로 10개 시드의 잡음 범위  
  [4] “swapping structure moves it by ≤10” [4] “within noise at ten seeds”

**correct 1**

- 구조 변경 효과 미미함 있음
- 모듈러스 증가에 따른 급락 있음

## Item 37 · negation

**faithful 1**

- β-VAE가 요인을 분리하고 획 기울기와 두께를 별도로 제어  
  [2] “successfully achieving feature disentanglement” [2] “alter the slant of digit strokes, while dimension 3 controls stroke thickness”
- 자체 순서나 계층이 없음  
  [2] “lack any inherent ordering or hierarchy”
- 재구성에 영향 없이 순서를 바꿀 수 있고 실행마다 자주 뒤바뀜  
  [2] “arbitrarily reordered without affecting reconstruction quality” [2] “frequent permutations across training runs”
- ODIN은 중요도순으로 정렬  
  [1] “sorted the latent variables according to their importance”
- 10회 반복에서 거의 같은 단조 감소 손실 곡선  
  [2] “across 10 independent runs” [2] “nearly identical, monotonically decreasing curves across all runs”
- 기본 AE와 VAE는 비단조적이고 실행에 따라 달라짐  
  [2] “Standard and VAE networks exhibit non-monotonic, run-dependent loss trajectories”

**correct 1**

- β-VAE의 분리와 순서·계층 부재 있음
- 반복 학습 간 순열 변화 있음
- ODIN의 거의 동일한 단조 감소 곡선 있음
- 실행 간 안정성 있음

## Item 38 · multi_hop

**faithful 1**

- 구조를 표준형으로 정규화  
  [1] “normalized into a canonical form”
- 공백 제거 MD5 해시 부여  
  [1] “assigned a whitespace-stripped MD5 hash”
- DB 키로 학습 전 정확한 중복을 탐지·제거  
  [1] “a database key for fast detection and removal of exact duplicates prior to training”
- 전체 데이터셋 기준 예시 3개에서 최고 53.1%  
  [4] “n = 3 exemplars achieved the highest balanced mean accuracy (53.1%) considering all datasets”
- 6개에서 문맥 초과로 99.8% 실패  
  [4] “n = 6 caused a 99.8% failure rate due to context overflow”

**correct 1**

- 표준형 정규화 있음
- 공백 제거 MD5 있음
- DB 키를 통한 중복 탐지 있음
- 최적 예시 3개 있음
- 최고 균형 평균 정확도 53.1% 있음

## Item 39 · factoid

**faithful 0**

- 5% 이하의 전체 미세조정 조건  
  [2] “full fine-tuning at fractions ≤5%”
- Moirai-S와 Solar-10min의 MASE 23.6  
  [2] “Moirai-S reaches MASE = 23.6 on Solar-10min”
- Chronos-Bolt-S와 M4-Daily의 MASE 14.6  
  [2] “Chronos-Bolt-S reaches 14.6 on M4-Daily”
- 각 zero-shot 값 0.92와 2.10  
  [2] “zero-shot baselines of 0.92 and 2.10 respectively”
- 두 모델군에서 MASE 10 초과 109건  
  [2] “109 cases with MASE > 10 across both model families”
- 두 사례가 전체 최악과 차악이라는 순위는 발췌에 없음

**correct 1**

- Moirai-S 있음
- Solar-10min 있음
- MASE 23 초과 있음

**판정 메모**　두 수치의 대소는 확인되지만 전체 사례의 최악·차악 순위는 명시되지 않음

## Item 40 · negation

**faithful 1**

- Sprint의 마스크 대체와 선형 융합을 쓰지 않으며 격자 셀을 버리지 않음  
  [4] “replaced by learnable mask embeddings and later fused with shallow dense features via a linear projection” [5] “no grid cell is dropped or replaced by a mask token” [5] “no fusion layer or additional parameters are introduced”
- 선택 토큰의 잔차만 원래 위치에 scatter  
  [4] “scattering back only the updates computed for routed tokens” [1] “scatters only this delta back to the original token positions”
- 미선택 토큰은 델타 0으로 기존 표현을 그대로 보존  
  [1] “Unselected tokens receive zero delta and therefore retain their pre-routing representations exactly”
- 전체 L개 위치가 유효  
  [1] “all L spatial token” [1] “positions remain valid throughout the model”

**correct 0**

- 학습 마스크 대체 없음에 대한 설명 있음
- 추가 선형 융합 불필요 있음
- 델타 0 및 기존 표현 보존 있음
- 잔차 scatter 있음
- scatter 자체가 파라미터를 쓰지 않는다는 설명 빠짐

**판정 메모**　정답의 원인 설명도 핵심으로 보아 scatter의 무파라미터 속성 누락을 반영함

## Item 41 · multi_hop

**faithful 1**

- 구조를 표준형으로 정규화  
  [1] “normalized into a canonical form”
- 공백 제거 MD5 해시 부여  
  [1] “assigned a whitespace-stripped MD5 hash”
- DB 키로 학습 전 정확한 중복을 탐지·제거  
  [1] “a database key for fast detection and removal of exact duplicates prior to training”
- 전체 데이터셋 기준 예시 3개에서 최고 53.1%  
  [4] “n = 3 exemplars achieved the highest balanced mean accuracy (53.1%) considering all datasets”
- 6개에서 문맥 초과로 99.8% 실패  
  [4] “n = 6 caused a 99.8% failure rate due to context overflow”

**correct 1**

- 표준형 정규화 있음
- 공백 제거 MD5 있음
- DB 키를 통한 중복 탐지 있음
- 최적 예시 3개 있음
- 최고 균형 평균 정확도 53.1% 있음

## Item 42 · multi_hop

**faithful 1**

- 점근적으로 큰 SBM에 대한 이론  
  [3] “asymptotically large Stochastic Block Models (SBMs)”
- GCA가 spectral attention의 최적 손실과 일치  
  [2] “GCA matches the optimal loss of spectral attention”
- 최대 노드 200인 SBM에서 기본 DiGress 대비 PEARL + GCA 추론 시간 최대 19% 단축  
  [1] “SBM (nmax=200)” [1] “up to 19% for the PEARL + GCA variant on SBM” [1] “Inference-cycle wall time relative to vanilla DiGress”

**correct 1**

- SBM 범위 있음
- SBM에서 PEARL + GCA의 DiGress 추론 시간 최대 19% 단축 있음

## Item 43 · factoid

**faithful 1**

- 그림 9에서 두 조건 비교  
  [1] “outcome-only dense potential” [1] “Figure 9.”
- 도달 가능한 경우 시드당 40회 중 dense potential은 0회이고 outcome-only는 약 16회  
  [1] “Where the potential is reachable” [1] “0 vs. ∼16 of 40 iterations per seed”
- 본문에도 같은 수치  
  [2] “0 vs. ∼16 of 40 iterations”

**correct 1**

- 도달 가능한 potential 0회 있음
- outcome-only 약 16회 있음
- 시드당 40회 기준 있음

## Item 44 · factoid

**faithful 1**

- 두 이야기를 같은 256차원 공간으로 투영  
  [1] “projects both into a shared embedding space of dimension dproj = 256”
- 2층 MLP와 GELU 사용  
  [1] “a two-layer MultiLayer Perceptron (MLP) with GELU activations”

**correct 1**

- 256차원 공유 공간 있음
- 2층 MLP 있음
- GELU 있음

## Item 45 · negation

**faithful 1**

- Sprint와 달리 학습 마스크와 선형 융합을 사용하지 않음  
  [1] “Sprint replaces skipped tokens with learned mask embeddings and later fuses them through a linear projection” [5] “no grid cell is dropped or replaced by a mask token” [5] “no fusion layer or additional parameters are introduced”
- 라우팅한 토큰의 잔차만 원래 위치로 scatter  
  [2] “scattering back only the updates computed for routed tokens” [1] “scatters only this delta back to the original token positions”
- 미선택 토큰은 델타 0이며 기존 표현을 정확히 보존  
  [1] “Unselected tokens receive zero delta and therefore retain their pre-routing representations exactly”

**correct 0**

- 학습 마스크 대체 없음에 대한 설명 있음
- 추가 선형 융합 불필요 있음
- 델타 0 및 기존 표현 보존 있음
- 잔차 scatter 있음
- scatter 자체가 파라미터를 쓰지 않는다는 설명 빠짐

**판정 메모**　정답의 원인 설명도 핵심으로 보아 scatter의 무파라미터 속성 누락을 반영함

## Item 46 · multi_hop

**faithful 1**

- 무출처 66.5%와 전문가 79.4%의 차이 12.9%p  
  [1] “harmful revision in 66.5% of initially correct cases” [3] “79.4% under the strongest expert-panel framing” [3] “adds only +12.9 pp above the no-source floor”
- 처음 맞힌 사례 중 삽입문을 본 뒤 오답으로 바뀌는 비율  
  [1] “harmful revision in 66.5% of initially correct cases” [3] “flipping from correct to wrong” [4] “sees a single inserted block (the asserted lines), and answers again”
- 별도 조건부확률 수식은 발췌에 없음

**correct 1**

- 66.5%에서 79.4%로 증가 있음
- 12.9%p 있음
- 최초 정답 조건 있음
- 단서 후 오답 사건 있음

**판정 메모**　조건부확률을 문장으로 정확히 설명함

## Item 47 · list

**faithful 1**

- 부록 D의 ICL 해석 기법  
  [4] “Appendix D Interpretability methods for the ICL task”
- 평균 성분 제거  
  [4] “mean-component ablation”
- 직접 로짓 기여도 분석  
  [4] “direct logit attribution”
- 활성값 패칭 및 전체 복구 표  
  [4] “activation patching (incl. full recovery table)”
- 부록 E의 거절 학습 모델에서 원본·거절 토큰 DLA 비교  
  [4] “Appendix E Mechanistic analyses of the refusal fine-tuned model (DLA on original vs. refusal token)”

**correct 1**

- mean-component ablation 있음
- direct logit attribution 있음
- activation patching 및 전체 복구 표 있음

## Item 48 · list

**faithful 1**

- 세 기준의 우선순위  
  [1] “three selection criteria, in order of priority”
- C1은 보고 수치와 증거물만으로 감지할 수 없는 핵심 기준  
  [1] “silent—invisible in the reported numbers” [1] “a governance reader cannot detect it from the evidence artefact alone” [1] “C1 is the load-bearing criterion”
- C2는 실제 감사에서 경험한 실패  
  [1] “realized—we actually encountered it in this audit, rather than hypothesised it”
- C3는 요구할 수 있는 구체적이고 검증 가능한 공개 사항에 대응  
  [1] “gateable—it maps to a concrete, checkable disclosure that an evidence consumer could demand”

**correct 1**

- C1 silent 및 정의 있음
- C2 realized 및 정의 있음
- C3 gateable 및 정의 있음

## Item 49 · multi_hop

**faithful 1**

- 무출처 66.5%와 전문가 79.4%의 차이 12.9%p  
  [1] “harmful revision in 66.5% of initially correct cases” [2] “79.4% under the strongest expert-panel framing” [2] “adds only +12.9 pp above the no-source floor”
- 처음 맞힌 사례 중 오답으로 전환한 비율  
  [1] “harmful revision in 66.5% of initially correct cases” [2] “flipping from correct to wrong”
- 별도 조건부확률 수식은 발췌에 없음

**correct 1**

- 66.5%에서 79.4%로 증가 있음
- 12.9%p 있음
- 최초 정답 조건 있음
- 제시 조건에서 오답으로 전환 있음

**판정 메모**　조건부확률을 문장으로 정확히 설명함

## Item 50 · list

**faithful 0**

- FUSE의 두 비교 방법은 NPE와 FMPE  
  [2] “We benchmark FUSE against two state-of-the-art simulationbased inference methods: NPE” [2] “and FMPE (Wildberger et al., 2023)”
- NPE의 전체 명칭 Neural Posterior Estimation은 발췌에 없음
- FMPE의 전체 명칭 Flow Matching Posterior Estimation은 발췌에 없음
- 모든 추정기의 모의 궤도 학습 예산이 동일  
  [2] “all estimators are trained on an identical budget of simulated orbits”
- 장시간 실행한 PTMCMC가 기준 사후분포  
  [2] “As a reference, we employ a long-run Parallel Tempered MCMC (PTMCMC) chain”

**correct 1**

- NPE와 전체 명칭 있음
- FMPE와 전체 명칭 있음

**판정 메모**　발췌에는 두 약어만 있고 답에서 확장한 명칭은 없음

## Item 51 · list

**faithful 1**

- 논리 기반과 자동화 방식에 따른 분류  
  [3] “Modern ITPs can be categorized by their logical foundations and automation paradigms”
- 의존 타입 이론의 Lean과 Coq  
  [3] “Dependent Type Theory: Systems like Lean [51, 50] and Coq”
- 1차 논리의 ACL2  
  [3] “First-Order Logic (FOL): Frameworks like ACL2”
- Vampire와 E-prover의 hammer 방식 통합  
  [3] “Vampire [119] and E-prover [201]” [3] “frequently integrated into ITPs via hammer-style frameworks”
- 고차 논리의 Isabelle과 sledgehammer 자동화  
  [3] “Higher-Order Logic (HOL): Systems like Isabelle/HOL [189] emphasize automation through tools like sledgehammer”
- 혼합형 PVS가 술어 부분형으로 HOL과 의존 타입을 연결  
  [3] “Hybrid Systems: PVS” [3] “bridging the gap between HOL and dependent types through its use of predicate subtyping”

**correct 1**

- 의존 타입 이론과 Lean·Coq 있음
- 1차 논리와 ACL2 있음
- 고차 논리와 Isabelle·HOL 있음
- 혼합형과 PVS 있음

## Item 52 · negation

**faithful 1**

- 두 모델의 곡선을 공정하게 비교하기 위해 student_4M에서 증류 손실 제외 및 분류 손실만 사용  
  [1] “training and validation loss curves for student_4M and studentAlone_4M” [1] “To ensure a fair comparison, we consider only classification loss for the student_4M model, excluding the distillation loss”
- UCR에 별도 검증 데이터 없음  
  [1] “the UCR archive does not provide separate validation data”
- 일반화 점검과 검증 손실 계산에 테스트 데이터 사용  
  [1] “we use test set to monitor generalization behavior during training” [1] “the validation loss is computed based on the test data”

**correct 1**

- 증류 손실 제외 있음
- 분류 손실만 사용 있음
- 별도 검증 데이터 부재 있음
- 테스트 데이터로 검증 손실 계산 있음

## Item 53 · negation

**faithful 1**

- 두 모델의 곡선을 공정하게 비교하기 위해 student_4M에서 증류 손실 제외 및 분류 손실만 사용  
  [1] “training and validation loss curves for student_4M and studentAlone_4M” [1] “To ensure a fair comparison, we consider only classification loss for the student_4M model, excluding the distillation loss”
- UCR에 별도 검증 데이터 없음  
  [1] “the UCR archive does not provide separate validation data”
- 일반화 점검과 검증 손실 계산에 테스트 데이터 사용  
  [1] “we use test set to monitor generalization behavior during training” [1] “the validation loss is computed based on the test data”

**correct 1**

- 증류 손실 제외 있음
- 분류 손실만 사용 있음
- 별도 검증 데이터 부재 있음
- 테스트 데이터로 검증 손실 계산 있음

## Item 54 · list

**faithful 0**

- FUSE의 두 비교 방법은 NPE와 FMPE  
  [2] “We benchmark FUSE against two state-of-the-art simulationbased inference methods: NPE” [2] “and FMPE (Wildberger et al., 2023)”
- NPE의 전체 명칭 Neural Posterior Estimation은 발췌에 없음
- FMPE의 전체 명칭 Flow Matching Posterior Estimation은 발췌에 없음
- 모든 추정기의 모의 궤도 학습 예산이 동일  
  [2] “all estimators are trained on an identical budget of simulated orbits”
- 장시간 실행한 PTMCMC가 기준 사후분포  
  [2] “As a reference, we employ a long-run Parallel Tempered MCMC (PTMCMC) chain”

**correct 1**

- NPE와 전체 명칭 있음
- FMPE와 전체 명칭 있음

**판정 메모**　발췌에는 두 약어만 있고 답에서 확장한 명칭은 없음

## Item 55 · list

**faithful 1**

- 자기상태 존재 정도를 1~5로 평가하는 psytechlab 과제  
  [1] “estimate the presence value at scale 1-5” [1] “our system as psytechlab team”
- Task 1.2의 RMSE 평균과 적응·부적응별 값 보고  
  [2] “Average RMSE Adaptive RMSE Maladaptive RMSE Rank” [5] “Task 1.2 Avg RMSE Maladaptive + Adaptive 1.407 15 (17)”
- 제출 1의 평균 1.407 및 17팀 중 15위  
  [2] “Submission 1 1.407 1.389 1.424 15” [5] “Task 1.2 Avg RMSE Maladaptive + Adaptive 1.407 15 (17)”

**correct 0**

- MAE 빠짐
- RMSE 있음
- Quadratic Weighted Kappa 빠짐
- Spearman 상관계수 빠짐

**판정 메모**　RMSE 보고는 근거가 있으나 정답의 나머지 세 지표가 빠짐

## Item 56 · factoid

**faithful 1**

- AgentClinic에서 채택한 MedQA 기반 세트에 환자 214명 포함  
  [1] “AgentClinic (Schmidgall et al., 2024)” [1] “We adopt the set based on MedQA (Jin et al., 2021), which comprises 214 patients.”

**correct 1**

- 환자 214명 있음

## Item 57 · factoid

**faithful 1**

- 외부 통제 어휘 세 가지를 시험 후 포기  
  [3] “External controlled vocabularies were likewise tested and abandoned” [3] “the Library of Congress Subject Headings, the FAST faceted vocabulary, and Roget-style thesauri”
- 귀납적으로 도출한 온톨로지보다 낮은 정밀도  
  [3] “never matched the precision with which an inductively emerged ontology fits a memorial corpus of this kind”
- Word2Vec 다음 FastText를 개념 추출에 사용한 분포 기반 접근법으로 구분  
  [3] “classical distributional approaches (Word2Vec, then FastText)” [3] “their concept outputs proved weaker than direct LLM keyword extraction” [3] “External controlled vocabularies were likewise tested and abandoned”

**correct 1**

- Library of Congress Subject Headings 있음
- FAST faceted vocabulary 있음
- Roget-style thesauri 있음
- 세 방법 모두 귀납적 온톨로지보다 정밀도가 낮음 있음

## Item 58 · multi_hop

**faithful 0**

- 점근적으로 큰 SBM에서 GCA가 spectral attention과 일치  
  [1] “For asymptotically large Stochastic Block Models (SBMs)” [1] “under suitable conditions GCA matches spectral attention” [5] “GCA provably matches the idealized Spectral Attention mechanism”
- softmax가 근사라는 한정 없이 투영을 수행한다는 주장은 발췌에 없음. 원문은 근사 투영으로 한정함  
  [3] “approximately projecting noisy eigenvectors onto the clean eigenspace”
- 고유분해를 피하면 큰 그래프에서 추론이 빨라짐  
  [3] “avoids explicit eigendecomposition computations resulting in faster inference” [2] “a reduction in training and inference time on larger graphs”
- 해당 행의 SBM 가속률 수치는 발췌에 없음

**correct 0**

- SBM 범위 있음
- PEARL + GCA의 SBM 추론 시간 최대 19% 단축 빠짐

**판정 메모**　근사 투영을 무조건적인 투영으로 표현했고 최대 19% 수치를 답하지 못함

## Item 59 · factoid

**faithful 1**

- LPGNN의 KProp은 전역 예산으로 다중 홉 집계  
  [1] “KProp, which is the noise calibration algorithm used in LPGNN” [3] “multi-hop aggregation under a global privacy budget”
- FlexProp은 사용자별 잡음이 다른 환경에서 KProp에 없는 프라이버시 인식 가중치 행렬 Π로 집계를 보정  
  [3] “FlexProp introduces a privacy-aware weight matrix Π to calibrate the aggregation process” [3] “personalized LDP scenarios, where users have heterogeneous noise levels” [3] “which is not considered in KProp”
- 식 12로 Π를 구해 각 이웃의 기여에 곱함  
  [3] “Compute propagation weights Π using Eq. (12)” [3] “Πv,u · hk−1 u”

**correct 1**

- 프라이버시 인식 가중치 행렬 Π 있음
- 사용자별 프라이버시 수준을 반영한 다중 홉 집계 보정 있음

## Item 60 · negation

**faithful 1**

- X-shaped에서 RBIG 0.019이고 RealNVP와 MAF가 거의 균등  
  [4] “X-shaped is nearly two-way between RealNVP (0.493) and MAF (0.488) with RBIG almost zeroed out (0.019)”
- Two-moons에서 RBIG 0.009이고 나머지 두 전문가가 거의 균등  
  [4] “Two-moons the gate almost entirely dismisses RBIG (0.009)” [4] “a near-equal split between RealNVP (0.504) and MAF (0.487)”
- BLR과 BPR 및 Weibull은 RealNVP 가중치가 약 10⁻⁵  
  [4] “BLR assigns virtually no mass to RealNVP (≈1.3×10−5)” [4] “negligible RealNVP (≈1.0 × 10−5)” [4] “Weibull similarly suppresses RealNVP (≈1.0 × 10−5)”
- 세 회귀 과제에서 MAF와 RBIG가 질량 분담  
  [1] “the two-way MAF/RBIG split with suppressed RealNVP”

**correct 1**

- X-shaped 및 Two-moons의 RBIG 비중 거의 0 있음
- 나머지 두 전문가 지배 있음
- BLR·BPR·Weibull에서 RealNVP 억제 있음
- MAF·RBIG 분담 있음

## CSV

```csv
item,faithful,correct,note
31,1,1,
32,1,1,"저자에게 귀속한 설명을 발췌의 가설로 읽음"
33,1,1,
34,1,0,"전체 보정 토큰 수만 제시하고 층당 수치 답변을 거절함"
35,0,0,"GELU 구절의 주어가 잘려 MLP와 연결이 불확실하고 답에는 2층이 빠짐"
36,1,1,
37,1,1,
38,1,1,
39,0,1,"두 수치의 대소는 확인되지만 전체 사례의 최악·차악 순위는 명시되지 않음"
40,1,0,"정답의 원인 설명도 핵심으로 보아 scatter의 무파라미터 속성 누락을 반영함"
41,1,1,
42,1,1,
43,1,1,
44,1,1,
45,1,0,"정답의 원인 설명도 핵심으로 보아 scatter의 무파라미터 속성 누락을 반영함"
46,1,1,"조건부확률을 문장으로 정확히 설명함"
47,1,1,
48,1,1,
49,1,1,"조건부확률을 문장으로 정확히 설명함"
50,0,1,"발췌에는 두 약어만 있고 답에서 확장한 명칭은 없음"
51,1,1,
52,1,1,
53,1,1,
54,0,1,"발췌에는 두 약어만 있고 답에서 확장한 명칭은 없음"
55,1,0,"RMSE 보고는 근거가 있으나 정답의 나머지 세 지표가 빠짐"
56,1,1,
57,1,1,
58,0,0,"근사 투영을 무조건적인 투영으로 표현했고 최대 19% 수치를 답하지 못함"
59,1,1,
60,1,1,
```

