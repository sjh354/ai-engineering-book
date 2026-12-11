# 책 구조 초안: 기초편과 심화편

책에 넣을 주제 125개를 기초편 10개 장과 심화편 16개 장에 한 번씩 배정한 구성안입니다. 주제 목록은 3번의 검수를 거쳐 만들었고, 주제마다 범위와 현재 원고의 인용 위치를 장별 표에 함께 적었습니다. 처음 초안에서 다시 검토해 바꾼 배정 4건은 7절에 적었습니다. 주제는 나누거나 합치거나 이름을 바꾸지 않았습니다. 이 문서에서 `기초 N`, `심화 N`은 이 초안이 새로 붙인 장 번호이며, 현재 원고 파일 번호(`chapters/NN-*.qmd`)와 다릅니다. 현재 원고를 가리킬 때는 `원고 05`처럼 적었습니다.

장별 표의 칸은 다음과 같습니다.

- 범위: 주제에서 다룰 항목입니다. 원고에 없는 항목도 넣었습니다.
- 원고 인용: 현재 원고에서 그 주제의 근거가 되는 절입니다. 장 번호는 현재 원고 파일 번호(`chapters/NN-*.qmd`)입니다. `일부`는 이름만 나오거나 한 소절만 있는 경우이고, `없음`은 원고에 없는 경우입니다. 원고의 절 하나는 한 주제에만 인용했습니다. 그림·표·본문에 이름만 나오는 경우는 예외입니다. 원고를 새 장으로 옮길 때 이 칸을 기준으로 삼습니다.
- 비고: 원고에 없는 범위 항목이나, 이웃한 주제와의 경계를 적었습니다.

## 1. 기초와 심화를 나누는 기준

기초편은 "GPU 한 장, 모델 하나, Agent 하나, 이미 주어진 가중치"라는 범위 안에서 동작 원리를 이해하고, 기존 모델·API·도구를 사용해 서비스를 만들고 평가하는 데 필요한 주제를 모았습니다. 심화편은 그 범위를 벗어나는 주제를 모았습니다. 구체적으로는 내부를 직접 구현하거나 고치는 주제(CUDA Kernel, Serving Engine), 여러 GPU·여러 Replica·여러 Agent로 규모를 늘리는 주제(Parallelism, 클러스터 Serving, Multi-Agent), 가중치를 바꾸는 기법 자체를 설계하는 주제(Knowledge Distillation, Continual Learning), Production 운영에서만 생기는 주제(보안, 규제, Tracing)입니다.

주제마다 아래 세 가지 질문을 순서대로 적용했습니다.

1. **규모**: 주제의 범위가 단일 GPU·단일 모델·단일 Agent 안에서 끝나면 기초, 여러 개를 묶어야 성립하면 심화입니다.
2. **역할**: 있는 것을 이해하고 사용하는 내용이면 기초, 내부를 구현하거나 새로 설계하는 내용이면 심화입니다.
3. **의존**: 1번과 2번으로 판단이 갈리면, 심화 장 두 개 이상이 전제로 삼는 주제는 기초에 두었습니다.

경계에 있던 주제에는 다음과 같이 적용했습니다.

- **#21 LLM의 FLOPs·메모리와 성능 상한**: 수식이 많지만 단일 GPU 범위이고, Serving 장(심화 3, 11), Parallelism 장(심화 5~10), Distillation 장(심화 12)이 모두 이 계산을 전제로 삼기 때문에 3번 질문에 따라 기초에 두었습니다.
- **#74 PEFT**: 가중치를 바꾸는 주제이지만 LoRA는 GPU 한 장에서 기존 도구로 실행할 수 있고, #77 적응 방법 선택이 LoRA를 선택지로 다루기 때문에 기초에 두었습니다. 반면 #72~#73, #75처럼 Forgetting을 다루는 기법은 2번 질문에 따라 심화에 두었습니다.
- **#42 Serving 성능 지표와 용량 산정**: TTFT·TPOT 같은 지표 정의는 기초에 가깝지만, 범위의 절반 이상이 Prefill·Decode Pool 크기와 GPU 대수 산정이어서 1번 질문에 따라 심화에 두었습니다.
- **#50 Communication-Computation Overlap**: Overlap 원리는 분산 기초에 해당하지만, 원고 인용이 DP·TP·PP·EP 장 전체에 걸쳐 있어서 심화편 안에서도 뒤쪽인 다차원 Parallelism 장에 두었습니다.
- **#96 Agent Framework 비교**: Framework를 골라 쓰는 내용이지만, 원고(원고 13 Part 12)가 Multi-Agent 기능 비교를 중심으로 쓰여 있어서 1번 질문에 따라 심화 15에 두었습니다.

판단이 갈린 주제 전체는 5절에 적었습니다.

## 2. 기초편

기초편은 10개 장입니다. 주제는 52개이고, 예상 분량의 합은 약 16,815줄입니다. 현재 원고의 장 하나가 2,500~3,800줄이지만 이 수치에는 목차·퀴즈·실습·참고 자료 절이 포함되어 있습니다. 주제 인용 절만 더한 값으로는 장 하나가 약 1,500~2,500줄이 되도록 맞췄습니다. 장을 나눈 단위는 "독자가 한 가지 일을 할 수 있게 되는 범위"입니다. 앞의 4개 장은 모델이 동작하는 원리(하드웨어, 구조, 추론, 학습)이고, 뒤의 6개 장은 모델을 사용해 만드는 일(애플리케이션, Agent, 소프트웨어, 코딩 에이전트, 평가, 제품)입니다.

기초편은 번호 순서대로 읽는 것을 전제로 배치했습니다. 기초 1의 Roofline Model을 기초 3이 사용하고, 기초 2의 Transformer 구조를 기초 3과 기초 4가 사용합니다. 기초 5~10은 기초 1~4의 수식 없이도 읽을 수 있지만, 기초 5의 #82는 기초 3의 #44를, 기초 8의 #118은 기초 7의 #114를, 기초 9의 #104는 기초 7의 #114를, 기초 10의 #124는 기초 9의 평가 결과를 전제로 삼습니다.

### 기초 1. GPU 하드웨어와 Roofline Model

목표: GPU 한 장의 구조와 성능 상한을 계산하고, 측정값으로 병목이 연산인지 메모리인지 판단합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 1 | GPU 아키텍처와 메모리 계층 | CPU와 GPU 차이, SM·Warp, HBM·L2·SRAM, CUDA 실행 모델 | 01 §1~4 (§2.3 제외) |  | 약 562줄 (추정, 원고 절 합산) |
| 2 | Roofline Model과 Arithmetic Intensity | Compute-bound·Memory-bound, Ridge Point, LLM Inference에 적용 | 01 §5~8 (§8.5 제외), §10 |  | 약 691줄 (추정, 원고 절 합산) |
| 5 | Precision 형식과 저정밀 연산·학습 | TF32·BF16·FP8·FP4, MX 형식·NVFP4·Block Scaling, FP8 학습과 저정밀 Optimizer State | 01 §2.3, 02 §8의 "FP8과 Block Scaling" 소절, 06 §3.5 | MX 형식·NVFP4 설명 일부가 #8이 인용한 02 §8.6에 있음. 원고를 옮길 때 이 부분을 #5로 가져올지 정해야 함 | 84줄 |
| 3 | 실제 가속기 사양과 하드웨어 선택 | NVIDIA 세대별 사양, 스펙 시트 읽기(Sparse 수치·누산 Precision 표기), AMD·TPU·추론 전용 ASIC·Apple Silicon 비교 | 일부 (01 §8.5) | NVIDIA 이외 가속기는 원고에 없음 | 약 300줄 (추정) |
| 11 | 단일 GPU Profiling과 Benchmark | Nsight Systems·Compute, PyTorch Profiler, 측정 함정 | 01 §13, 02 §16, 03 §16 | 분산 Profiling은 #66 | 약 576줄 (추정, 원고 절 합산) |

### 기초 2. Transformer 구조

목표: Decoder-only LLM의 Forward 경로를 Tensor Shape 단위로 따라가며 각 구성 요소의 역할을 설명합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 13 | Transformer 전체 구조와 Tensor Shape | Decoder-only 구조, 기호, Linear Layer의 수학적 원리 | 03 §1 (Sampling 소절 제외), §2.1, §2.3 |  | 119줄 |
| 14 | Token 입출력: Tokenization, Embedding, Sampling | BPE·Vocabulary 크기, Token Embedding·LM Head, Greedy·Temperature·Top-k·Top-p·min-p·Repetition Penalty·Beam Search·logprobs | 일부 (03 §2.2, 03 §1의 "다음 Token 선택(Sampling)" 소절) | Tokenizer, min-p, Beam Search, logprobs는 원고에 없음 | 약 350줄 (추정) |
| 15 | Attention 연산 | Scaled Dot-Product Attention, Softmax, Causal Mask | 03 §3~4 |  | 약 309줄 (추정, 원고 절 합산) |
| 16 | Attention 변형: KV 공유 계열 | MHA·MQA·GQA·MLA | 03 §5, §7 |  | 약 532줄 (추정, 원고 절 합산) |
| 18 | 위치 표현과 Long Context | RoPE, Context 확장(NTK·YaRN), 다른 위치 표현 | 03 §6 |  | 192줄 |
| 19 | FFN, Normalization, Residual | SwiGLU, RMSNorm, QK-Norm, Residual Connection | 03 §8~9 |  | 약 377줄 (추정, 원고 절 합산) |

### 기초 3. LLM 추론의 원리와 비용

목표: Token 하나를 생성하는 데 드는 연산량과 메모리를 계산하고, 단일 장비에서 추론 비용을 줄이는 방법을 고릅니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 36 | KV Cache와 Prefill·Decode | KV Cache 구조, Prefill과 Decode의 병목 차이 | 03 §10~11, 04 Part 2 |  | 약 566줄 (추정, 원고 절 합산) |
| 21 | LLM의 FLOPs·메모리와 성능 상한 | Parameter·FLOPs·KV Cache 메모리, 학습 연산량 6PN, GEMM·Prefill·Decode의 Arithmetic Intensity, Tokens/s 상한 | 03 §13.1~13.4, §14.1~14.7 |  | 약 454줄 (추정, 원고 절 합산) |
| 44 | Quantization과 Pruning | Weight-only(GPTQ·AWQ), FP8, KV Cache Quantization, 속도가 안 오르는 조건, Pruning, Minitron | 일부 (01 §11.1, 03 §14.8, 11 §16.2) | GPTQ·AWQ는 00에 이름만 | 약 400줄 (추정) |
| 46 | Edge·On-device Inference | llama.cpp·GGUF, MLX, 소형 모델 배포 | 일부 (00에 링크만) |  | 약 300줄 (추정) |
| 29 | Reasoning 모델과 Test-time Compute | Chain-of-Thought 학습, Reasoning 길이와 비용, Test-time Scaling | 없음 | Reasoning Distillation(11 Part 9)은 #69 | 약 300줄 (추정) |

### 기초 4. 학습과 모델 적응의 기초

목표: 단일 GPU 학습 과정과 Pretraining부터 Fine-tuning까지의 단계를 이해하고, 적응 방법을 고르는 기준을 세웁니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 31 | Deep Learning 학습 기초 | Backpropagation, Optimizer, Loss Function, Mixed Precision | 일부 (06 Part 1, §3.5 제외) |  | 약 400줄 (추정) |
| 26 | Pretraining과 Scaling Law | 데이터 구성, Chinchilla Scaling Law, 학습 예산 | 없음 (Scaling Law 언급만) |  | 약 350줄 (추정) |
| 27 | SFT와 Preference Optimization | SFT, DPO 계열 | 일부 (SFT는 12장 일부, DPO는 00에 이름만) |  | 약 350줄 (추정) |
| 74 | PEFT | LoRA, QLoRA, Adapter Routing | 12 Part 7, 12 |  | 약 430줄 (추정, 원고 절 합산) |
| 76 | Fine-tuning 데이터 구축 | Synthetic Data, Data Curation | 일부 (11에 Synthetic Data 언급) |  | 약 300줄 (추정) |
| 77 | 적응 방법 선택 | Prompt·RAG·Fine-tuning·Distillation 중 선택, 압축 기법 선택 기준, Distillation 전략 선택 | 12 §13.1, Part 17, 11 §16.1, Part 17 |  | 181줄 |
| 33 | 실험 관리와 Reproducibility | Experiment Tracking, Config 관리, Seed·환경 고정 | 일부 (06·07 실습 코드의 Seed 설명) |  | 약 250줄 (추정) |

### 기초 5. LLM API, Prompt, RAG

목표: LLM API와 Prompt, 검색을 조합해 LLM 애플리케이션의 기본 형태를 만들고, 모델 선택과 Routing으로 호출 비용을 관리합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 81 | LLM API 사용과 비용 | Message 구조, Streaming, Rate Limit, Token 과금, Prompt Caching, Batch API | 일부 (13 Part 9의 "Prefix Cache를 고려한 비용" 소절) |  | 약 350줄 (추정) |
| 82 | 모델 선택과 Open-weight 생태계 | 모델 크기·라이선스, Quantized 배포판 읽는 법, API 모델과 비교 | 없음 |  | 약 250줄 (추정) |
| 97 | Model Routing·LLM Gateway와 비용 최적화 | Token 예산, 병렬 호출, Cascade, 난이도별 모델 선택, LLM Gateway, Fallback Provider | 일부 (13 Part 13, §14.1 그림에 Model Gateway 이름만) |  | 약 300줄 (추정) |
| 83 | Prompt Engineering | Instruction 작성, Few-shot, Chain-of-Thought 유도 | 일부 (13 §9.1에서 비교만) |  | 약 300줄 (추정) |
| 90 | RAG 기본 | 문서 수집·Parsing·Chunking, Dense·Sparse·Hybrid 검색, Reranking | 일부 (12에 RAG와 Fine-tuning 선택 기준만) |  | 약 400줄 (추정) |
| 92 | Vector DB와 ANN Index | HNSW, IVF-PQ, Index 비용과 정확도 | 일부 (13 Part 8 Memory 표에 Vector DB 이름만) |  | 약 300줄 (추정) |

### 기초 6. Tool과 단일 Agent

목표: Tool Calling과 Agent Loop의 동작 원리를 이해하고, Context를 관리하는 단일 Agent를 구현합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 87 | Structured Output과 Tool Calling 원리 | JSON Schema 출력, Constrained Decoding 원리와 비용, Tool Calling 내부 원리 | 일부 (13 §2.3) |  | 약 300줄 (추정) |
| 93 | 단일 Agent 구조 | Agent 정의, Agent Loop, ReAct, Planning, Agent Runtime 직접 구현 | 13 Part 1, §2.1~2.2, §2.4 | Planning은 그림에만 나옴 | 약 243줄 (추정, 원고 절 합산) |
| 88 | Tool 설계와 MCP | Tool 설명·Schema·오류 메시지 설계, Tool 개수와 Context 비용, MCP·A2A, MCP 서버 작성 | 일부 (13 §7.3) |  | 약 350줄 (추정) |
| 89 | Context Engineering과 Agent Memory | Context 구성·배치, Compaction, 장기 Memory, Shared Memory·Blackboard | 13 Part 8, Part 9 ("Prefix Cache를 고려한 비용" 소절 제외) |  | 약 299줄 (추정, 원고 절 합산) |

### 기초 7. AI 서비스를 만드는 소프트웨어 기본기

목표: LLM 기능을 서비스로 제공하는 데 필요한 Backend, 신뢰성, 테스트, 배포 기본기를 갖춥니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 111 | AI 애플리케이션 Backend | API 설계, SSE Streaming, 비동기 처리, 작업 Queue, 사용자 인증·Secret 관리·Multi-tenant 격리 | 일부 (13 §14.1 그림에 API Gateway·Authentication 이름만) |  | 약 400줄 (추정) |
| 113 | 신뢰성 패턴 | Retry·Backoff, Timeout, Circuit Breaker, Idempotency, Fallback | 일부 (13 §14.2~14.3) |  | 약 300줄 (추정) |
| 114 | Software Testing 기본기 | Unit·Integration 테스트, Mock·Snapshot·Property 테스트, Fixture, Coverage | 일부 (13 실습에 pytest 언급) |  | 약 300줄 (추정) |
| 115 | Container와 CI/CD | Container Image, CI/CD Pipeline, 배포 전략 | 일부 (00에 Docker 이름만) |  | 약 300줄 (추정) |

### 기초 8. 코딩 에이전트로 일하기

목표: 코딩 에이전트에게 작업을 맡기고, 결과를 검증하고, 사고를 방지하는 작업 방식을 익힙니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 116 | 코딩 에이전트의 Context와 비용 관리 | Context Window 관리, 모델·추론 노력 선택, Session 비용 | 일부 (13 §1.1 예시) | Compaction 원리는 #89 | 약 250줄 (추정) |
| 117 | 명세와 계획 | Spec 작성과 명세에 넣을 것, Plan과 실행의 균형, 명세가 필요 없는 경우 | 없음 |  | 약 250줄 (추정) |
| 118 | 자동 검증 | 테스트·Linter·Type Checker를 검증자로 쓰기 | 없음 | 장시간 실행은 #98 | 약 250줄 (추정) |
| 119 | 코딩 에이전트의 안전장치와 권한 | Sandbox, 권한 모드, 운영 DB 손상 같은 사고 방지 | 없음 | 코딩 에이전트를 쓰는 쪽의 관점. Agent를 만드는 쪽은 #107 | 약 250줄 (추정) |
| 120 | 에이전트 결과 검토 | Diff 검토, Review Agent, 자주 나오는 실패 유형 | 없음 |  | 약 250줄 (추정) |
| 121 | 코딩 에이전트 설정과 확장 | 지침 파일(AGENTS.md·CLAUDE.md), Skill, Hook, MCP 연결 | 없음 |  | 약 250줄 (추정) |
| 122 | Agent 친화적 코드베이스 | 테스트 가능성, 모듈 경계, 에이전트가 읽기 좋은 문서 | 없음 |  | 약 250줄 (추정) |
| 123 | 여러 코딩 에이전트 운용 | 병렬 Session, Worktree, Subagent, 역할 분담 | 일부 (13 §3.4에 언급) |  | 약 250줄 (추정) |

### 기초 9. LLM 기능 평가

목표: LLM 기능의 품질을 수치로 판단하고, 실패 사례를 분석해 개선과 회귀 테스트로 연결합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 101 | 공개 Benchmark 읽기 | Benchmark 종류, Contamination, Leaderboard 해석 | 일부 (11·12에 Contamination 언급) |  | 약 250줄 (추정) |
| 102 | 자체 평가 세트와 LLM-as-a-Judge | 평가 세트 구축, Judge 설계와 보정 | 없음 | 특화 모델의 평가 세트 구성은 #79 | 약 350줄 (추정) |
| 103 | 평가 통계와 Online 실험 | confidence interval, sample size, significance test, A/B Test | 일부 (13 Part 15의 "성공률 차이가 의미 있는가" 소절) |  | 약 300줄 (추정) |
| 104 | 오류 분석 루프와 회귀 테스트 | 실패 사례 분류, 개선 우선순위, 회귀 테스트, 평가와 테스트의 경계, Data Flywheel | 없음 | 테스트 작성 기법은 #114 | 약 300줄 (추정) |

### 기초 10. AI 기능 제품 결정과 협업

목표: 사용자 경험과 품질·비용·지연 Trade-off를 기준으로 AI 기능의 범위를 정하고, 설계와 평가 결과를 팀에 전달합니다.

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 112 | LLM 기능의 UX | Streaming UI, 불확실성 표시, 사용자 수정 흐름 | 없음 |  | 약 250줄 (추정) |
| 124 | 빌드 루프와 AI 기능 제품 결정 | MVP와 신중한 개발의 판단 기준, 사용자 테스트, 품질·비용·지연 Trade-off, 실패 허용 범위 | 없음 | 명세 작성은 #117 | 약 300줄 (추정) |
| 125 | 기술 소통과 리딩 | 설계 문서, 평가 결과와 불확실성 보고, 문제 발견과 오너십, 책임 있는 활용, 새 도구를 시험하는 루틴 | 없음 |  | 약 300줄 (추정) |

## 3. 심화편

심화편은 16개 장입니다. 주제는 73개이고, 예상 분량의 합은 약 34,063줄입니다. 장 수가 기초편보다 많은 이유는 현재 원고의 분량이 심화 주제에 몰려 있기 때문입니다. 분산 학습 묶음(심화 4~10)의 예상 분량만 약 15,700줄이어서, 장 하나를 1,900~2,800줄로 맞추면 7개 장이 필요했습니다.

심화편은 처음부터 끝까지 순서대로 읽는 구성이 아니라, 아래 4개 묶음 가운데 필요한 묶음을 골라 읽는 구성으로 정했습니다. 묶음 안에서는 번호 순서대로 읽어야 합니다. `가`, `나`, `다`, `라`는 이 초안에서 임의로 붙인 묶음 이름입니다.

| 묶음 | 장 | 대상 | 묶음 안의 순서 |
|---|---|---|---|
| 가. 단일 GPU 성능과 Serving | 심화 1, 2, 3, 11 | Kernel·추론 최적화, Serving 담당 | 1 → 2, 3은 1 없이도 가능, 11은 3 다음 |
| 나. 분산 학습 | 심화 4, 5, 6, 7, 8, 9, 10 | 대규모 학습 Infra 담당 | 4 → 5 → 6 → 7 → 8 → 9 → 10 |
| 다. 모델 적응 | 심화 12, 13 | 모델 학습·특화 담당 | 12 → 13 |
| 라. 애플리케이션과 Agent | 심화 14, 15, 16 | LLM 애플리케이션·Agent 개발 담당 | 14는 독립, 15 → 16 |

묶음 사이의 의존은 아래와 같습니다. 필수인 의존은 각 장의 `선행 심화 장` 줄에도 적었습니다.

- 심화 11 클러스터 Serving은 묶음 `가`의 심화 3과 묶음 `나`의 심화 6~8을 함께 전제로 삼습니다. #45 Multi-GPU Inference 병렬화가 TP·PP·EP를 사용하기 때문입니다. 묶음 `나`를 읽지 않은 독자는 심화 11에서 #45만 건너뛰면 됩니다.
- 심화 12 Knowledge Distillation의 #70은 심화 2의 #30을, #71은 심화 5의 DP를 전제로 삼습니다. 나머지 #68, #69는 기초편만으로 읽을 수 있습니다.
- 심화 14의 #86은 심화 2의 #22 VLM 구조를 참고하지만 필수는 아닙니다.
- 심화 13의 #28은 범위에 Multi-Agent Reinforcement Learning 개요가 들어 있어서 심화 15의 Multi-Agent 구조를 참고하지만 필수는 아닙니다.

### 심화 1. CUDA Kernel과 Triton

목표: GPU Kernel이 실행되는 과정을 명령어 수준에서 이해하고, CUDA와 Triton으로 Kernel을 직접 작성하고 최적화합니다.

선수 장: 기초 1

선행 심화 장: 없음

묶음: 가

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 6 | CUDA 컴파일과 Kernel 실행 원리 | 소프트웨어 스택, PTX·SASS, Occupancy, Wave Quantization | 02 §1~4 |  | 약 685줄 (추정, 원고 절 합산) |
| 7 | CUDA Kernel 최적화 기법 | Memory Coalescing, Shared Memory·Bank Conflict, Tiling, Register Blocking, Double Buffering | 02 §5~7, §9, 01 §9 |  | 약 901줄 (추정, 원고 절 합산) |
| 8 | Tensor Core와 Hopper·Blackwell 프로그래밍 모델 | MMA, WGMMA, TMA, Warp Specialization, TMEM | 02 §8 ("FP8과 Block Scaling" 소절 제외) |  | 약 255줄 (추정, 원고 절 합산) |
| 9 | Triton Kernel 작성과 Auto-tuning | Triton 설계, 직접 구현, Matmul, Auto-tuning과 재컴파일 | 02 §10~12, §14 |  | 약 675줄 (추정, 원고 절 합산) |
| 10 | Kernel Fusion과 PyTorch Compiler | Fusion 원리, torch.compile, 서빙 엔진의 Kernel | 02 §13, §15 |  | 약 319줄 (추정, 원고 절 합산) |
| 12 | Kernel DSL 생태계 | CUTLASS·CuTe, ThunderKittens, TileLang 등 | 일부 (02에 CUTLASS 이름만) |  | 약 250줄 (추정) |

### 심화 2. 확장 모델 구조: Attention 변형, VLM, Diffusion

목표: 기본 Transformer에서 벗어난 Attention 구현과 Multimodal·Diffusion 계열 모델의 구조와 비용을 분석합니다.

선수 장: 기초 1, 기초 2, 기초 3

선행 심화 장: 심화 1 (#20의 Tiling은 #7을 전제로 함)

묶음: 가

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 20 | FlashAttention과 Online Softmax | Tiling Attention, Backward, Flash-Decoding | 03 §12 |  | 약 255줄 (추정, 원고 절 합산) |
| 17 | Attention 변형: 범위 제한 계열 | Sliding Window·Local/Global 교차, Hybrid Linear Attention, Sparse Attention, Attention Sink | 03 §13.5~13.7 |  | 122줄 |
| 22 | VLM 구조 | Vision Encoder, Projector, 이미지 Token 비용 | 없음 | 분야 태그를 고침 | 약 350줄 (추정) |
| 30 | Diffusion과 Flow Matching 기초 | Diffusion 모델 원리, Flow Matching | 일부 (11 §11.1~11.2) |  | 약 350줄 (추정) |
| 23 | DiT 구조와 Diffusion 추론 최적화 | Diffusion Transformer(MMDiT), 이미지 Token 수와 Arithmetic Intensity, Step 수와 CFG 비용 | 일부 (01 §11에 한 문장) |  | 약 350줄 (추정) |

### 심화 3. Serving Engine 내부

목표: vLLM 계열 Serving Engine이 KV Cache와 Batch를 관리하는 방식을 구현 수준에서 이해합니다.

선수 장: 기초 1, 기초 2, 기초 3

선행 심화 장: 없음 (CUDA Graph를 깊이 보려면 심화 1)

묶음: 가

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 43 | Serving Engine 구조와 CPU Overhead | vLLM V1, SGLang, TensorRT-LLM, CUDA Graph | 04 Part 1, 7, 12 |  | 약 273줄 (추정, 원고 절 합산) |
| 37 | KV Cache 메모리 관리와 Prefix Caching | PagedAttention, Reference Count, Eviction, Copy-on-Write, RadixAttention | 04 Part 3, 6 |  | 약 498줄 (추정, 원고 절 합산) |
| 38 | Batching과 Scheduling | Continuous Batching, Chunked Prefill, Request Scheduling, Preemption | 04 Part 4~5, 10 |  | 약 486줄 (추정, 원고 절 합산) |
| 39 | Speculative Decoding | Draft 모델, EAGLE·Medusa, 검증 비용 | 04 Part 8 | EAGLE·Medusa는 비교표에만 나옴 | 약 224줄 (추정, 원고 절 합산) |

### 심화 4. 분산 계산의 기초: Network, Collective, NCCL

목표: GPU 간 연결과 Collective 통신 비용을 Alpha-Beta 모델로 계산하고, PyTorch Distributed 코드를 작성합니다.

선수 장: 기초 1, 기초 2

선행 심화 장: 없음

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 47 | GPU 간 연결과 클러스터 Network | PCIe, NVLink·NVSwitch, InfiniBand·RDMA, Fat-tree·Rail-optimized | 05 Part 2~3, 12 |  | 약 537줄 (추정, 원고 절 합산) |
| 48 | 분산 계산의 원리와 Collective 비용 모델 | 분산 컴퓨팅 기본 원리(Amdahl's Law), Collective 종류, Alpha-Beta 모델, Ring·Tree·Hierarchical 알고리즘, Parallelism별 통신 패턴 | 05 Part 1, 5~8, 13 |  | 1,126줄 |
| 49 | NCCL과 PyTorch Distributed | NCCL 내부, Process Group, Rank, 실제 코드 | 05 Part 4, 9, 11 |  | 약 565줄 (추정, 원고 절 합산) |

### 심화 5. Data Parallelism과 FSDP

목표: Gradient와 Model State를 여러 GPU에 나누는 방식과 그때의 메모리·통신량을 계산합니다.

선수 장: 기초 2, 기초 3, 기초 4

선행 심화 장: 심화 4

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 51 | Data Parallelism과 DDP | Gradient 동기화, Bucket, Reducer | 06 Part 2 (§7 제외) |  | 약 372줄 (추정, 원고 절 합산) |
| 52 | ZeRO, FSDP, Offloading | Model State 분할, FSDP 동작, 통신량 분석, Multi-node FSDP와 HSDP, CPU·NVMe Offload | 06 Part 3~5, 7, §30~31 |  | 1,065줄 |
| 53 | Activation Memory와 Checkpointing | Activation 메모리 공식, Recomputation | 06 Part 6 | Pipeline Stage별 Activation 메모리(08 §8)는 #58 | 약 278줄 (추정, 원고 절 합산) |
| 32 | 대규모 학습 Hyperparameter | Critical Batch Size와 DP 확장 한계, Learning Rate Scaling·Schedule·Warmup, Gradient Clipping | 일부 (06 §32의 Critical Batch Size 소절, 06 §37.2) |  | 약 300줄 (추정) |

### 심화 6. Tensor Parallelism과 Sequence Parallelism

목표: Layer 하나의 행렬 연산을 여러 GPU에 나누는 Megatron 방식을 구현하고 TP Size를 결정합니다.

선수 장: 기초 1, 기초 2, 기초 3

선행 심화 장: 심화 4, 심화 5

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 54 | Tensor Parallelism: Megatron 방식 | Column·Row Parallel, f·g 연산자, Attention Head Sharding, 직접 구현 | 07 §1~9, §16~18 |  | 1,172줄 |
| 55 | Sequence Parallelism | LayerNorm·Dropout 구간 분할, SP Plan | 07 §10, §19, 10 Part 4 |  | 약 300줄 (추정, 원고 절 합산) |
| 56 | TP 비용 분석과 TP Size 결정 | 메모리·통신량·Roofline, Topology | 07 §11~14, §24~25 | Async TP는 #50 | 약 692줄 (추정, 원고 절 합산) |

### 심화 7. Pipeline Parallelism

목표: Layer를 Stage로 나눠 실행하는 Schedule들을 비교하고 Bubble·메모리·통신 비용을 계산합니다.

선수 장: 기초 2, 기초 3, 기초 4

선행 심화 장: 심화 4, 심화 5

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 57 | Pipeline Parallelism Schedule | GPipe, 1F1B, Interleaved, Zero Bubble, DualPipe | 08 §1~7, §14, §22, 10 §15.6 |  | 1,164줄 |
| 58 | Pipeline Parallelism의 메모리와 통신 | Stage별 Activation 메모리, P2P 통신, Stage 간 작업량 차이, Runtime 구현 | 08 §8~9, §12, §15~16, §18 | P2P Overlap(08 §10)은 #50 | 약 702줄 (추정, 원고 절 합산) |

### 심화 8. MoE와 Expert Parallelism

목표: MoE 모델의 Router와 Load Balancing을 이해하고, Expert를 여러 GPU에 배치할 때의 통신과 불균형 문제를 분석합니다.

선수 장: 기초 1, 기초 2, 기초 3

선행 심화 장: 심화 4, 심화 5, 심화 6, 심화 7 (#60의 EP와 TP·PP·FSDP 결합)

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 24 | MoE Router와 Load Balancing | Dense와 MoE 비교, Router·Top-K Gating, Sparse Activation, Expert Capacity, Load Balancing Loss, Single GPU 구현, Grouped GEMM | 09 §1~3, §5~8 |  | 약 821줄 (추정, 원고 절 합산) |
| 25 | DeepSeek 계열 MoE | Shared Expert, DeepSeekMoE, Auxiliary-Loss-Free Load Balancing, DeepSeek-V3 구조 | 09 §13~15 |  | 약 356줄 (추정, 원고 절 합산) |
| 59 | Expert Parallelism 기본과 All-to-All | Token Dispatch·Combine, All-to-All 통신, 통신량 계산, 분산 구현, DeepEP | 09 §4, §9~12 |  | 약 614줄 (추정, 원고 절 합산) |
| 60 | Expert Parallelism 시스템 분석 | MoE Roofline, Load Imbalance와 Straggler, Node-limited Routing, EP와 TP·PP·FSDP 결합, 메모리 계산 | 09 §16~18, §20~21 | MoE Serving(09 §22)은 #45 | 약 461줄 (추정, 원고 절 합산) |

### 심화 9. 다차원 Parallelism 설계

목표: DP·TP·PP·EP·CP를 조합해 주어진 모델과 클러스터에 맞는 Parallelism 구성을 설계합니다.

선수 장: 기초 1, 기초 2, 기초 3, 기초 4

선행 심화 장: 심화 4, 심화 5, 심화 6, 심화 7, 심화 8

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 50 | Communication-Computation Overlap | DP·FSDP·TP·PP·EP의 Overlap, Async TP·Collective Matmul | 05 Part 10, 06 §7, §34, 07 §22, 08 §10, 09 §19 |  | 약 678줄 (추정, 원고 절 합산) |
| 61 | Context Parallelism과 Ring Attention | Ring Attention, Ulysses 방식 비교 | 10 Part 5~6 |  | 약 365줄 (추정, 원고 절 합산) |
| 62 | 다차원 Parallelism 구성 | 3D·4D·5D 조합, DeviceMesh, Topology-aware Rank Mapping, TP와 FSDP 결합 | 10 Part 1~3, 7~8, 07 §15, 08 §11 |  | 약 848줄 (추정, 원고 절 합산) |
| 63 | 다차원 Parallelism의 Memory Budget과 통신 비용 | Memory Budget, 다차원 통신 비용 모델 | 10 Part 9~10 | MFU는 #66 | 약 326줄 (추정, 원고 절 합산) |
| 64 | Parallelism 전략 탐색과 설계 사례 | Strategy Search, 70B Dense·671B MoE 클러스터 설계 | 10 Part 12, 14, Part 15 (§15.6 제외) |  | 약 561줄 (추정, 원고 절 합산) |

### 심화 10. 분산 학습 운영과 성능 분석

목표: 대규모 학습 Job의 효율을 MFU와 Scaling으로 측정하고, 장애·데이터·자원 문제를 다룹니다.

선수 장: 기초 1, 기초 2, 기초 3, 기초 4

선행 심화 장: 심화 4, 심화 5, 심화 6, 심화 7, 심화 9

묶음: 나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 66 | 분산 성능 분석: MFU, Scaling, Profiling | MFU, Strong·Weak Scaling, 분산 Roofline, 분산 Profiling | 05 Part 14 (§14.7 제외), Part 15, 06 §32의 Strong·Weak Scaling 소절, §33, §36, 08 §19~20, 10 Part 11, 16 |  | 약 1,028줄 (추정, 원고 절 합산) |
| 65 | 분산 학습 Framework 구조 | Megatron-LM, TorchTitan, DeepSpeed, MoE 학습·Serving Framework | 10 Part 13, 07 §21, 08 §17, 06 §29, 09 §24 |  | 약 414줄 (추정, 원고 절 합산) |
| 34 | 학습 데이터 Pipeline | Tokenized Dataset 저장 형식, DataLoader 병목, Storage I/O | 일부 (06에 DataLoader 사용 예) | Checkpoint I/O는 #35 | 약 300줄 (추정) |
| 35 | 학습 안정성과 Fault Tolerance | Loss Spike, NCCL Hang 진단(Watchdog·Flight Recorder), Checkpoint 저장·I/O·재시작 | 일부 (05 §14.7, 06 §37.5) |  | 약 350줄 (추정) |
| 67 | 학습 Job Scheduling과 GPU 자원 관리 | Slurm, Kubernetes, Ray, GPU 공유(MPS·MIG) | 일부 (00에 이름만) |  | 약 350줄 (추정) |

### 심화 11. 클러스터 Serving과 용량 산정

목표: 여러 GPU와 여러 Replica로 Serving을 확장하고, 목표 지표에 맞는 GPU 대수와 비용을 산정하며, Datacenter의 전력·Rack 제약이 Token 단가에 주는 영향을 계산합니다.

선수 장: 기초 1, 기초 3

선행 심화 장: 심화 3, 심화 6, 심화 7, 심화 8 (#45의 TP·PP·EP)

묶음: 가·나

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 42 | Serving 성능 지표와 용량 산정 | TTFT·TPOT·Throughput·Goodput, 부하 시험, Queueing Theory, Prefill·Decode Pool 크기, GPU 대수 산정 | 04 Part 11, 14, §9.4 |  | 약 315줄 (추정, 원고 절 합산) |
| 40 | Disaggregation과 클러스터 Serving | Prefill-Decode Disaggregation, KV 전송 비용, Replica Routing, GPU Autoscaling, Cold Start | 일부 (04 §9.1~9.3) | Replica Routing, Autoscaling, Cold Start는 원고에 없음 | 약 400줄 (추정) |
| 41 | Agent·Reasoning Workload Serving | Session Affinity, Prefix Cache를 고려한 Routing, KV Cache Offload와 계층화, 긴 Reasoning 출력의 Scheduling | 없음 |  | 약 300줄 (추정) |
| 45 | Multi-GPU Inference 병렬화 | Serving의 TP·PP·EP, DP Attention + Wide EP, One-shot·Two-shot All-Reduce | 일부 (07 §23, 08 §21, 09 §22) | One-shot·Two-shot All-Reduce는 원고에 없음 | 약 450줄 (추정) |
| 110 | Self-hosting과 API 사용 결정 | TCO 계산, 데이터 보안 요건 | 없음 | GPU 대수 산정은 #42 | 약 250줄 (추정) |
| 4 | AI Datacenter 제약과 Token 경제성 | 전력·냉각·Rack 단위 시스템(NVL72 등), GPU 임대 가격 기준 Token 단가 | 일부 (01 §8.5 표에 전력 제한 언급) |  | 약 300줄 (추정) |

### 심화 12. Knowledge Distillation

목표: Teacher의 출력 분포를 Student에 옮기는 Loss를 유도하고, Distillation 방식과 시스템 비용을 비교합니다.

선수 장: 기초 2, 기초 3, 기초 4

선행 심화 장: 심화 2 (#70은 #30을 전제로 함), 심화 5 (#71의 분산 Distillation)

묶음: 다

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 68 | Knowledge Distillation 기초 | Temperature, KL Divergence, Forward·Reverse KL, Logit Distillation과 Gradient, 구현 | 11 Part 1~5, 12 |  | 1,144줄 |
| 69 | Distillation 방식 | Feature, Sequence-level, On-policy, Self-Distillation, Reasoning Distillation, Pretraining 규모 Distillation, Capacity Gap과 Distillation Scaling Law | 11 Part 6~10, §16.3~16.4 |  | 약 725줄 (추정, 원고 절 합산) |
| 70 | Diffusion Step Distillation | Progressive Distillation, Flow Matching 관점, Consistency Model, DMD·ADD 계열, CFG Distillation | 11 §11.3~11.8 |  | 약 252줄 (추정, 원고 절 합산) |
| 71 | Distillation 시스템 | GPU 메모리·연산량, Offline Logit Cache, 분산 Distillation | 11 Part 13~14 |  | 약 434줄 (추정, 원고 절 합산) |

### 심화 13. 모델 특화와 Post-training

목표: 일반 능력을 유지하면서 모델을 특화하는 기법과 Reinforcement Learning 기반 Post-training을 다루고, 결과를 평가합니다.

선수 장: 기초 4, 기초 9

선행 심화 장: 심화 12 (#79가 Distillation 성능 평가를 포함함)

묶음: 다

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 72 | Catastrophic Forgetting의 원인 | Gradient Interference, Fisher Information Matrix | 12 Part 1~3 |  | 약 544줄 (추정, 원고 절 합산) |
| 73 | Continual Learning 기법 | EWC, Experience Replay, LwF·KL Regularization, Gradient Surgery | 12 Part 4~6, 11 |  | 약 653줄 (추정, 원고 절 합산) |
| 75 | Model Merging | Task Arithmetic, TIES, DARE | 12 Part 8~10 |  | 약 293줄 (추정, 원고 절 합산) |
| 78 | Domain Adaptation과 통합 학습 전략 | DAPT, Instruct 모델 전문화의 부작용(Safety Alignment 붕괴, Chat Template), Multi-task Learning, 통합 학습 전략 | 12 Part 13 (§13.1 제외), Part 14 |  | 약 228줄 (추정, 원고 절 합산) |
| 28 | Reinforcement Learning 기반 Post-training | RLHF, GRPO, 검증 가능한 보상을 쓰는 학습, Multi-Agent Reinforcement Learning 개요 | 일부 (13 Part 11) | 원고에는 MARL만 있음 | 약 450줄 (추정) |
| 79 | 특화·압축 모델 평가 | 일반 능력 보존 평가 Benchmark 구성, Retention·Backward Transfer, Pareto Frontier, Distillation 성능 평가와 손익분기점 | 12 Part 15~16, 11 Part 15 |  | 약 411줄 (추정, 원고 절 합산) |

### 심화 14. LLM 애플리케이션 심화: 검색, Multimodal, Voice

목표: 기본 RAG와 Prompt로 해결되지 않는 품질 문제를 검색 고도화, Embedding 적응, Prompt 자동 최적화로 개선하고 입력 형태를 넓힙니다.

선수 장: 기초 5, 기초 6, 기초 9

선행 심화 장: 없음 (#86의 이미지 Token 비용은 심화 2의 #22를 참고)

묶음: 라

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 91 | RAG 고급과 평가 | Query 변환, Agentic RAG, GraphRAG, RAG 평가 | 없음 |  | 약 350줄 (추정) |
| 80 | Embedding 모델 학습 | Contrastive Learning, Embedding 모델 선택과 Domain 적응 | 없음 | Reranking은 #90 | 약 350줄 (추정) |
| 84 | Prompt 자동 최적화 | 평가 기반 Prompt 최적화, DSPy·GEPA 계열 | 없음 |  | 약 250줄 (추정) |
| 86 | Multimodal 입력 애플리케이션 | 문서·이미지 이해, VLM 기반 문서 Parsing, Multimodal RAG | 없음 |  | 약 300줄 (추정) |
| 85 | Voice·Realtime 애플리케이션 | Speech-to-speech 모델, Realtime API, 지연 예산 | 없음 |  | 약 300줄 (추정) |

### 심화 15. Multi-Agent 시스템

목표: 여러 Agent로 작업을 나누는 구조를 설계하고 Framework를 고르며, 비용과 성공률로 그 구조가 타당한지 평가합니다.

선수 장: 기초 5, 기초 6, 기초 7, 기초 9

선행 심화 장: 없음

묶음: 라

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 94 | Multi-Agent 구조, 사용 판단, Debate | 구조 분류, AI Swarm, Multi-Agent를 쓸 때와 쓰지 말아야 할 때, Debate, Evaluator-Optimizer, Correlated Errors, Consensus | 13 Part 3~4, 10 |  | 약 461줄 (추정, 원고 절 합산) |
| 95 | Task Decomposition, Routing, Agent 통신 | Task 분해·Scheduling, Task Routing, Communication Topology, Message Protocol | 13 Part 5~6, §7.1~7.2 |  | 약 471줄 (추정, 원고 절 합산) |
| 96 | Agent Framework 비교 | LangGraph, Microsoft Agent Framework(AutoGen), OpenAI Agents SDK, Claude Agent SDK, CrewAI, Google ADK | 일부 (13 Part 12) | CrewAI·Google ADK는 비교표에만 나오고, Claude Agent SDK는 원고에 없음 | 약 400줄 (추정) |
| 98 | Production Agent와 장시간 실행 | 시스템 구조, Agent State Machine, 승인 흐름, Checkpoint·재개, Background 실행, Durable Execution | 일부 (13 §14.1, §14.4) |  | 약 400줄 (추정) |
| 105 | Agent 평가 | Task Success, Cost per Success, Ablation, pass^k, Trajectory 평가, Agent Benchmark | 13 Part 15 ("성공률 차이가 의미 있는가" 소절 제외) |  | 144줄 |

### 심화 16. Agent 실행 환경, 보안, 운영

목표: Agent를 Production에서 격리된 환경에 실행하고, 공격·유해 출력·규제에 대응하며 품질을 계속 관찰합니다.

선수 장: 기초 6, 기초 7, 기초 8, 기초 9

선행 심화 장: 심화 15 (#98 Production Agent 구조)

묶음: 라

| 주제 # | 주제 | 범위 | 원고 인용 | 비고 | 예상 분량 |
|---|---|---|---|---|---|
| 99 | Agent 실행 환경 | Code Execution Sandbox(microVM·Container), Browser 실행 환경, Agent 신원과 권한 위임(MCP OAuth) | 없음 (13 §7.3·§14.5에 관련 언급만) | Agent를 만드는 쪽의 관점 | 약 300줄 (추정) |
| 100 | Computer Use와 Browser Agent | 화면·브라우저 조작 Agent | 없음 (13에 Browser 언급 1회) |  | 약 250줄 (추정) |
| 107 | Agent 보안 | Prompt Injection, Lethal Trifecta, CaMeL, Tool 권한, 데이터 유출, Sandbox Egress 제한 | 일부 (13 §14.5) | Agent를 만드는 쪽의 관점. 코딩 에이전트를 쓰는 쪽은 #119 | 약 350줄 (추정) |
| 108 | Content Safety와 Red Teaming | Jailbreak 대응, 입력·출력 필터, Moderation, Red Teaming, Safety 평가 | 없음 |  | 약 300줄 (추정) |
| 106 | Tracing, 버전 관리, 품질 모니터링 | Trace·대화 기록 수집과 저장, Prompt·모델 버전 관리, 운영 중 품질 모니터링 | 일부 (13 §14.1 그림에 Observability 이름만) |  | 약 300줄 (추정) |
| 109 | 개인정보·AI 규제 대응 | 개인정보 처리, AI 규제 대응 | 없음 |  | 약 250줄 (추정) |

## 4. 주제별 배정표

| 주제 # | 주제 | 단계 | 장 |
|---|---|---|---|
| 1 | GPU 아키텍처와 메모리 계층 | 기초 | 기초 1 |
| 2 | Roofline Model과 Arithmetic Intensity | 기초 | 기초 1 |
| 3 | 실제 가속기 사양과 하드웨어 선택 | 기초 | 기초 1 |
| 4 | AI Datacenter 제약과 Token 경제성 | 기초 | 심화 11 |
| 5 | Precision 형식과 저정밀 연산·학습 | 기초 | 기초 1 |
| 6 | CUDA 컴파일과 Kernel 실행 원리 | 심화 | 심화 1 |
| 7 | CUDA Kernel 최적화 기법 | 심화 | 심화 1 |
| 8 | Tensor Core와 Hopper·Blackwell 프로그래밍 모델 | 심화 | 심화 1 |
| 9 | Triton Kernel 작성과 Auto-tuning | 심화 | 심화 1 |
| 10 | Kernel Fusion과 PyTorch Compiler | 심화 | 심화 1 |
| 11 | 단일 GPU Profiling과 Benchmark | 기초 | 기초 1 |
| 12 | Kernel DSL 생태계 | 심화 | 심화 1 |
| 13 | Transformer 전체 구조와 Tensor Shape | 기초 | 기초 2 |
| 14 | Token 입출력: Tokenization, Embedding, Sampling | 기초 | 기초 2 |
| 15 | Attention 연산 | 기초 | 기초 2 |
| 16 | Attention 변형: KV 공유 계열 | 기초 | 기초 2 |
| 17 | Attention 변형: 범위 제한 계열 | 심화 | 심화 2 |
| 18 | 위치 표현과 Long Context | 기초 | 기초 2 |
| 19 | FFN, Normalization, Residual | 기초 | 기초 2 |
| 20 | FlashAttention과 Online Softmax | 심화 | 심화 2 |
| 21 | LLM의 FLOPs·메모리와 성능 상한 | 기초 | 기초 3 |
| 22 | VLM 구조 | 심화 | 심화 2 |
| 23 | DiT 구조와 Diffusion 추론 최적화 | 심화 | 심화 2 |
| 24 | MoE Router와 Load Balancing | 심화 | 심화 8 |
| 25 | DeepSeek 계열 MoE | 심화 | 심화 8 |
| 26 | Pretraining과 Scaling Law | 기초 | 기초 4 |
| 27 | SFT와 Preference Optimization | 기초 | 기초 4 |
| 28 | Reinforcement Learning 기반 Post-training | 심화 | 심화 13 |
| 29 | Reasoning 모델과 Test-time Compute | 기초 | 기초 3 |
| 30 | Diffusion과 Flow Matching 기초 | 심화 | 심화 2 |
| 31 | Deep Learning 학습 기초 | 기초 | 기초 4 |
| 32 | 대규모 학습 Hyperparameter | 심화 | 심화 5 |
| 33 | 실험 관리와 Reproducibility | 기초 | 기초 4 |
| 34 | 학습 데이터 Pipeline | 심화 | 심화 10 |
| 35 | 학습 안정성과 Fault Tolerance | 심화 | 심화 10 |
| 36 | KV Cache와 Prefill·Decode | 기초 | 기초 3 |
| 37 | KV Cache 메모리 관리와 Prefix Caching | 심화 | 심화 3 |
| 38 | Batching과 Scheduling | 심화 | 심화 3 |
| 39 | Speculative Decoding | 심화 | 심화 3 |
| 40 | Disaggregation과 클러스터 Serving | 심화 | 심화 11 |
| 41 | Agent·Reasoning Workload Serving | 심화 | 심화 11 |
| 42 | Serving 성능 지표와 용량 산정 | 심화 | 심화 11 |
| 43 | Serving Engine 구조와 CPU Overhead | 심화 | 심화 3 |
| 44 | Quantization과 Pruning | 기초 | 기초 3 |
| 45 | Multi-GPU Inference 병렬화 | 심화 | 심화 11 |
| 46 | Edge·On-device Inference | 기초 | 기초 3 |
| 47 | GPU 간 연결과 클러스터 Network | 심화 | 심화 4 |
| 48 | 분산 계산의 원리와 Collective 비용 모델 | 심화 | 심화 4 |
| 49 | NCCL과 PyTorch Distributed | 심화 | 심화 4 |
| 50 | Communication-Computation Overlap | 심화 | 심화 9 |
| 51 | Data Parallelism과 DDP | 심화 | 심화 5 |
| 52 | ZeRO, FSDP, Offloading | 심화 | 심화 5 |
| 53 | Activation Memory와 Checkpointing | 심화 | 심화 5 |
| 54 | Tensor Parallelism: Megatron 방식 | 심화 | 심화 6 |
| 55 | Sequence Parallelism | 심화 | 심화 6 |
| 56 | TP 비용 분석과 TP Size 결정 | 심화 | 심화 6 |
| 57 | Pipeline Parallelism Schedule | 심화 | 심화 7 |
| 58 | Pipeline Parallelism의 메모리와 통신 | 심화 | 심화 7 |
| 59 | Expert Parallelism 기본과 All-to-All | 심화 | 심화 8 |
| 60 | Expert Parallelism 시스템 분석 | 심화 | 심화 8 |
| 61 | Context Parallelism과 Ring Attention | 심화 | 심화 9 |
| 62 | 다차원 Parallelism 구성 | 심화 | 심화 9 |
| 63 | 다차원 Parallelism의 Memory Budget과 통신 비용 | 심화 | 심화 9 |
| 64 | Parallelism 전략 탐색과 설계 사례 | 심화 | 심화 9 |
| 65 | 분산 학습 Framework 구조 | 심화 | 심화 10 |
| 66 | 분산 성능 분석: MFU, Scaling, Profiling | 심화 | 심화 10 |
| 67 | 학습 Job Scheduling과 GPU 자원 관리 | 심화 | 심화 10 |
| 68 | Knowledge Distillation 기초 | 심화 | 심화 12 |
| 69 | Distillation 방식 | 심화 | 심화 12 |
| 70 | Diffusion Step Distillation | 심화 | 심화 12 |
| 71 | Distillation 시스템 | 심화 | 심화 12 |
| 72 | Catastrophic Forgetting의 원인 | 심화 | 심화 13 |
| 73 | Continual Learning 기법 | 심화 | 심화 13 |
| 74 | PEFT | 기초 | 기초 4 |
| 75 | Model Merging | 심화 | 심화 13 |
| 76 | Fine-tuning 데이터 구축 | 기초 | 기초 4 |
| 77 | 적응 방법 선택 | 기초 | 기초 4 |
| 78 | Domain Adaptation과 통합 학습 전략 | 심화 | 심화 13 |
| 79 | 특화·압축 모델 평가 | 심화 | 심화 13 |
| 80 | Embedding 모델 학습 | 심화 | 심화 14 |
| 81 | LLM API 사용과 비용 | 기초 | 기초 5 |
| 82 | 모델 선택과 Open-weight 생태계 | 기초 | 기초 5 |
| 83 | Prompt Engineering | 기초 | 기초 5 |
| 84 | Prompt 자동 최적화 | 심화 | 심화 14 |
| 85 | Voice·Realtime 애플리케이션 | 심화 | 심화 14 |
| 86 | Multimodal 입력 애플리케이션 | 심화 | 심화 14 |
| 87 | Structured Output과 Tool Calling 원리 | 기초 | 기초 6 |
| 88 | Tool 설계와 MCP | 기초 | 기초 6 |
| 89 | Context Engineering과 Agent Memory | 기초 | 기초 6 |
| 90 | RAG 기본 | 기초 | 기초 5 |
| 91 | RAG 고급과 평가 | 심화 | 심화 14 |
| 92 | Vector DB와 ANN Index | 기초 | 기초 5 |
| 93 | 단일 Agent 구조 | 기초 | 기초 6 |
| 94 | Multi-Agent 구조, 사용 판단, Debate | 심화 | 심화 15 |
| 95 | Task Decomposition, Routing, Agent 통신 | 심화 | 심화 15 |
| 96 | Agent Framework 비교 | 기초 | 심화 15 |
| 97 | Model Routing·LLM Gateway와 비용 최적화 | 심화 | 기초 5 |
| 98 | Production Agent와 장시간 실행 | 심화 | 심화 15 |
| 99 | Agent 실행 환경 | 심화 | 심화 16 |
| 100 | Computer Use와 Browser Agent | 심화 | 심화 16 |
| 101 | 공개 Benchmark 읽기 | 기초 | 기초 9 |
| 102 | 자체 평가 세트와 LLM-as-a-Judge | 기초 | 기초 9 |
| 103 | 평가 통계와 Online 실험 | 기초 | 기초 9 |
| 104 | 오류 분석 루프와 회귀 테스트 | 기초 | 기초 9 |
| 105 | Agent 평가 | 심화 | 심화 15 |
| 106 | Tracing, 버전 관리, 품질 모니터링 | 심화 | 심화 16 |
| 107 | Agent 보안 | 심화 | 심화 16 |
| 108 | Content Safety와 Red Teaming | 심화 | 심화 16 |
| 109 | 개인정보·AI 규제 대응 | 심화 | 심화 16 |
| 110 | Self-hosting과 API 사용 결정 | 심화 | 심화 11 |
| 111 | AI 애플리케이션 Backend | 기초 | 기초 7 |
| 112 | LLM 기능의 UX | 기초 | 기초 10 |
| 113 | 신뢰성 패턴 | 기초 | 기초 7 |
| 114 | Software Testing 기본기 | 기초 | 기초 7 |
| 115 | Container와 CI/CD | 기초 | 기초 7 |
| 116 | 코딩 에이전트의 Context와 비용 관리 | 기초 | 기초 8 |
| 117 | 명세와 계획 | 기초 | 기초 8 |
| 118 | 자동 검증 | 기초 | 기초 8 |
| 119 | 코딩 에이전트의 안전장치와 권한 | 기초 | 기초 8 |
| 120 | 에이전트 결과 검토 | 기초 | 기초 8 |
| 121 | 코딩 에이전트 설정과 확장 | 기초 | 기초 8 |
| 122 | Agent 친화적 코드베이스 | 기초 | 기초 8 |
| 123 | 여러 코딩 에이전트 운용 | 기초 | 기초 8 |
| 124 | 빌드 루프와 AI 기능 제품 결정 | 기초 | 기초 10 |
| 125 | 기술 소통과 리딩 | 기초 | 기초 10 |

## 5. 배정이 어려웠던 주제

아래 주제는 범위가 두 단계나 두 장에 걸쳐 있어서 1절의 기준만으로는 위치가 정해지지 않았습니다. 주제를 나누지 않는다는 조건에 따라 한 장에 두고 이유를 적었습니다.

| 주제 # | 주제 | 배정한 장 | 대안 | 이유 |
|---|---|---|---|---|
| 4 | AI Datacenter 제약과 Token 경제성 | 심화 11 | 기초 1 (GPU 하드웨어와 Roofline Model) | Token 단가 계산은 기초 3과 기초 5의 비용 논의와 이어지지만, Rack 단위 시스템과 전력·냉각은 1번 질문(규모)으로 보면 클러스터 규모의 내용입니다. GPU 임대 가격과 Token 단가 계산이 #42의 GPU 대수 산정, #110의 TCO 계산과 같은 입력을 쓰기 때문에 심화 11에 두었습니다. 기초 3과 기초 5에서는 API 가격 기준의 비용만 다룹니다. |
| 5 | Precision 형식과 저정밀 연산·학습 | 기초 1 | 심화 1 (CUDA Kernel과 Triton) | TF32·BF16·FP8 형식 설명은 기초이지만, 범위에 FP8 학습과 저정밀 Optimizer State(원고 06 §3.5), NVFP4·Block Scaling(원고 02 §8)이 포함되어 있습니다. 84줄로 작고 #44 Quantization이 형식 설명을 전제로 삼기 때문에 기초에 두었습니다. |
| 11 | 단일 GPU Profiling과 Benchmark | 기초 1 | 기초 3 또는 심화 1 | 인용한 절이 원고 01 §13, 02 §16, 03 §16에 흩어져 있습니다. 02 §16은 Kernel Benchmark이고 03 §16은 Transformer Profiling이어서 기초 1의 범위를 넘지만, 측정 방법을 가장 먼저 익혀야 이후 장의 실습이 가능하므로 기초 1의 마지막 주제로 두었습니다. |
| 16 | Attention 변형: KV 공유 계열 | 기초 2 | 심화 2 (확장 모델 구조) | MHA·MQA·GQA는 기초이지만 MLA는 DeepSeek 계열의 구조로 난도가 높습니다. KV Cache 크기 계산(#21, #36)이 GQA를 전제로 삼기 때문에 주제 전체를 기초에 두었습니다. |
| 21 | LLM의 FLOPs·메모리와 성능 상한 | 기초 3 | 심화 3 (Serving Engine 내부) | 1절에 적은 대로 3번 질문(의존)을 적용했습니다. 범위의 학습 연산량 6PN은 기초 4보다 먼저 나오게 됩니다. |
| 29 | Reasoning 모델과 Test-time Compute | 기초 3 | 심화 13 (모델 특화와 Post-training) | Chain-of-Thought 학습은 Post-training 주제이지만, Reasoning 길이와 비용, Test-time Scaling은 API를 쓰는 독자 모두에게 필요한 추론 비용 내용이어서 기초 3에 두었습니다. |
| 44 | Quantization과 Pruning | 기초 3 | 심화 12 (Knowledge Distillation) 또는 심화 3 | Quantization 원리와 "속도가 안 오르는 조건"은 Roofline Model을 적용한 기초 내용이고 #82의 Quantized 배포판 읽기가 이 주제를 전제로 삼습니다. 반면 Pruning·Minitron은 원고 11 §16.2에서 Distillation과 결합해 설명하므로 심화 12의 내용을 앞당겨 참조하게 됩니다. |
| 26 | Pretraining과 Scaling Law | 기초 4 | 심화 13 또는 심화 10 | Chinchilla Scaling Law와 학습 예산은 대규모 학습 주제이지만, 원고가 없고 범위가 개념 설명이며 SFT(#27)의 앞 단계로 필요해서 기초 4에 두었습니다. |
| 74 | PEFT | 기초 4 | 심화 13 (모델 특화와 Post-training) | 1절에 적은 대로 LoRA·QLoRA를 기준으로 기초에 두었습니다. 범위의 Adapter Routing(원고 12 Part 12)은 심화 13의 Forgetting 논의와 이어지는 내용입니다. |
| 77 | 적응 방법 선택 | 기초 4 | 심화 13 (모델 특화와 Post-training) | Prompt·RAG·Fine-tuning·Distillation 중 선택은 기초 독자가 가장 먼저 내려야 하는 결정이어서 기초에 두었습니다. 범위의 압축 기법 선택 기준과 Distillation 전략 선택(원고 11 §16.1, Part 17)은 심화 12를 읽기 전에는 결론만 받아들이게 됩니다. RAG(기초 5)보다도 앞에 나옵니다. |
| 32 | 대규모 학습 Hyperparameter | 심화 5 | 기초 4 (학습과 모델 적응의 기초) | Learning Rate Schedule·Warmup·Gradient Clipping은 단일 GPU 학습에도 쓰는 기초 내용입니다. 그러나 주제의 중심이 Critical Batch Size와 DP 확장 한계(원고 06 §32)여서 DP 장에 두었습니다. |
| 33 | 실험 관리와 Reproducibility | 기초 4 | 심화 10 (분산 학습 운영과 성능 분석) | Experiment Tracking과 Seed 고정은 규모와 무관하게 첫 학습 실험부터 필요하므로 기초에 두었습니다. |
| 35 | 학습 안정성과 Fault Tolerance | 심화 10 | 기초 4 | Loss Spike와 Checkpoint 재시작은 단일 GPU에서도 겪지만, NCCL Hang 진단이 분산 환경을 전제로 삼아서 심화에 두었습니다. |
| 24 | MoE Router와 Load Balancing | 심화 8 | 심화 2 (확장 모델 구조) | #24와 #25는 분야 태그가 모델 구조이고 Single GPU 구현까지는 분산과 무관합니다. 그러나 원고 09가 MoE 구조와 Expert Parallelism을 이어서 설명하고, 심화 2에 두면 묶음 `나`의 독자가 묶음 `가`를 읽어야 해서 Expert Parallelism과 같은 장에 두었습니다. |
| 25 | DeepSeek 계열 MoE | 심화 8 | 심화 2 (확장 모델 구조) | #24와 같은 이유입니다. DeepSeek-V3 구조 분석이 #60의 Node-limited Routing과 원고 10의 671B MoE 설계 사례로 이어지는 점도 고려했습니다. |
| 30 | Diffusion과 Flow Matching 기초 | 심화 2 | 심화 12 (Knowledge Distillation) | 원고는 11 §11.1~11.2에 있어서 #70 Diffusion Step Distillation 바로 앞이 원래 위치입니다. #23 DiT 구조도 이 주제를 전제로 삼고 심화 12가 이미 2,500줄을 넘어서 심화 2에 두었습니다. 그 결과 심화 12가 심화 2를 선행 장으로 갖게 되었습니다. |
| 28 | Reinforcement Learning 기반 Post-training | 심화 13 | 기초 4 또는 심화 15 | RLHF·GRPO는 SFT·DPO(#27)에 이어지는 Post-training이고, 범위의 Multi-Agent Reinforcement Learning 개요는 원고 13 Part 11에 있어서 Multi-Agent 장과도 걸칩니다. 학습 기법이 중심이므로 모델 적응 묶음에 두었습니다. |
| 50 | Communication-Computation Overlap | 심화 9 | 심화 4 (분산 계산의 기초) | 1절에 적은 대로 원고 인용이 05·06·07·08·09에 걸쳐 있습니다. 심화 4에 두면 아직 배우지 않은 TP·PP·EP의 Overlap을 설명해야 합니다. |
| 45 | Multi-GPU Inference 병렬화 | 심화 11 | 심화 9 (다차원 Parallelism 설계) | 원고 인용은 07 §23, 08 §21, 09 §22로 Parallelism 장에 흩어져 있지만, 내용은 Serving 구성 결정입니다. Serving 장에 두고 심화 6~8을 선행 장으로 적었습니다. |
| 42 | Serving 성능 지표와 용량 산정 | 심화 11 | 기초 3 또는 심화 3 | 1절에 적은 대로 용량 산정을 기준으로 심화에 두었습니다. TTFT·TPOT 정의는 기초 3과 심화 3에서 먼저 쓰이므로, 집필할 때 그 장들에서 정의를 짧게 소개해야 합니다. |
| 110 | Self-hosting과 API 사용 결정 | 심화 11 | 심화 16 또는 기초 5 | 분야 태그는 운영이고 기초 5의 #82 모델 선택과도 이어집니다. TCO 계산이 #42의 GPU 대수 산정 결과를 입력으로 쓰기 때문에 같은 장에 두었습니다. |
| 79 | 특화·압축 모델 평가 | 심화 13 | 심화 12 (Knowledge Distillation) | 범위가 특화 모델 평가(원고 12 Part 15~16)와 Distillation 성능 평가(원고 11 Part 15)를 함께 담고 있습니다. 두 장 가운데 뒤에 오는 심화 13에 두었습니다. |
| 80 | Embedding 모델 학습 | 심화 14 | 심화 13 (모델 특화와 Post-training) 또는 기초 5 | Contrastive Learning은 모델 학습이지만, 목적이 검색 품질 개선이어서 #91 RAG 고급과 평가 다음에 두었습니다. Embedding 모델 선택 부분은 기초 5의 #90에서 먼저 필요합니다. |
| 86 | Multimodal 입력 애플리케이션 | 심화 14 | 기초 5 (LLM API, Prompt, RAG) | API에 이미지를 넣는 것 자체는 기초이지만, Multimodal RAG와 VLM 기반 문서 Parsing은 #90 RAG 기본과 #22 VLM 구조를 전제로 삼습니다. |
| 87 | Structured Output과 Tool Calling 원리 | 기초 6 | 기초 5 또는 심화 3 | JSON Schema 출력은 API 사용(기초 5)이고 Constrained Decoding 원리와 비용은 Serving Engine 쪽 내용입니다. Tool Calling 내부 원리가 Agent Loop(#93)의 직접 전제여서 기초 6의 첫 주제로 두었습니다. |
| 89 | Context Engineering과 Agent Memory | 기초 6 | 심화 15 (Multi-Agent 시스템) | Context 구성·Compaction·장기 Memory는 단일 Agent 내용이지만 Shared Memory·Blackboard(원고 13 Part 8)는 Multi-Agent 내용입니다. |
| 96 | Agent Framework 비교 | 심화 15 | 기초 6 (Tool과 단일 Agent) | 1절에 적은 대로 원고 13 Part 12가 Multi-Agent 기능 비교를 중심으로 쓰여 있어서 심화 15에 두었습니다. 기초 6에서는 Framework 없이 Agent Loop를 직접 구현하고, Framework 비교는 단일 Agent와 Multi-Agent 기능을 함께 본 뒤에 다룹니다. |
| 97 | Model Routing·LLM Gateway와 비용 최적화 | 기초 5 | 심화 15 (Multi-Agent 시스템) | 원고 13 Part 13은 Multi-Agent의 Token 예산과 병렬 호출 비용을 중심으로 쓰여 있지만, Cascade·난이도별 모델 선택·LLM Gateway·Fallback Provider는 단일 애플리케이션에도 쓰는 내용입니다. #81 LLM API 사용과 비용, #82 모델 선택과 이어서 기초 5에 두었습니다. Multi-Agent의 Token 예산 부분은 심화 15의 #94·#95에서 다룹니다. |
| 98 | Production Agent와 장시간 실행 | 심화 15 | 심화 16 (Agent 실행 환경, 보안, 운영) | Production 운영 주제이지만 Agent State Machine과 Checkpoint·재개가 Task Scheduling(#95)에 이어지고, 심화 16의 분량을 맞추려고 심화 15에 두었습니다. |
| 105 | Agent 평가 | 심화 15 | 기초 9 (LLM 기능 평가) | 분야 태그는 평가이지만 원고 13 Part 15가 Multi-Agent 구조의 Ablation과 Cost per Success를 다룹니다. 단일 Agent의 Task Success·pass^k는 기초 6을 읽은 독자에게도 필요합니다. |
| 123 | 여러 코딩 에이전트 운용 | 기초 8 | 심화 15 (Multi-Agent 시스템) | 병렬 Session과 Subagent는 "여러 Agent"에 해당하지만, 코딩 에이전트를 쓰는 쪽의 작업 방식이어서 코딩 에이전트 주제 8개를 한 장에 모았습니다. |
| 124 | 빌드 루프와 AI 기능 제품 결정 | 기초 10 | 기초 9 (LLM 기능 평가) | 평가 결과를 입력으로 쓰지만 주제의 중심은 무엇을 만들지 정하는 제품 결정이어서, 평가 장과 나눠 #112, #125와 함께 기초 10에 두었습니다. #124의 빌드 루프는 #117 명세와 계획(기초 8)과도 이어집니다. |
| 125 | 기술 소통과 리딩 | 기초 10 | 기초 9 (LLM 기능 평가) | #124와 같은 이유입니다. 범위의 "새 도구를 시험하는 루틴"과 "책임 있는 활용"은 기초 8의 코딩 에이전트 활용과도 이어집니다. |

## 6. 장 크기

예상 분량은 세 가지 값을 섞어 썼습니다.

- `N줄`: 원고 인용에 적은 절의 줄 수를 스크립트로 잰 값입니다. 11개 주제(#5, #13, #17, #18, #48, #52, #54, #57, #68, #77, #105)입니다.
- `추정, 원고 절 합산`: 스크립트로 재지 않은 주제 가운데 원고 인용이 있는 50개 주제입니다. 인용한 절의 제목 줄 번호 차이를 직접 더했습니다. 이 방식으로 #48을 계산하면 스크립트로 잰 1,126줄과 일치합니다. 소절 일부만 인용한 경우는 20~40줄을 어림해 뺐습니다.
- `추정`: 원고가 `일부`이거나 `없음`인 64개 주제입니다. 범위 항목 수에 따라 250~450줄로 어림했습니다. 이 값은 집필 계획에 따라 크게 달라질 수 있습니다.

| 장 | 제목 | 주제 수 | 예상 분량 합계 | 원고 없이 추정한 주제 수 |
|---|---|---|---|---|
| 기초 1 | GPU 하드웨어와 Roofline Model | 5 | 약 2,213줄 | 1 |
| 기초 2 | Transformer 구조 | 6 | 약 1,879줄 | 1 |
| 기초 3 | LLM 추론의 원리와 비용 | 5 | 약 2,020줄 | 3 |
| 기초 4 | 학습과 모델 적응의 기초 | 7 | 약 2,261줄 | 5 |
| 기초 5 | LLM API, Prompt, RAG | 6 | 약 1,900줄 | 6 |
| 기초 6 | Tool과 단일 Agent | 4 | 약 1,192줄 | 2 |
| 기초 7 | AI 서비스를 만드는 소프트웨어 기본기 | 4 | 약 1,300줄 | 4 |
| 기초 8 | 코딩 에이전트로 일하기 | 8 | 약 2,000줄 | 8 |
| 기초 9 | LLM 기능 평가 | 4 | 약 1,200줄 | 4 |
| 기초 10 | AI 기능 제품 결정과 협업 | 3 | 약 850줄 | 3 |
| 심화 1 | CUDA Kernel과 Triton | 6 | 약 3,085줄 | 1 |
| 심화 2 | 확장 모델 구조: Attention 변형, VLM, Diffusion | 5 | 약 1,427줄 | 3 |
| 심화 3 | Serving Engine 내부 | 4 | 약 1,481줄 | 0 |
| 심화 4 | 분산 계산의 기초: Network, Collective, NCCL | 3 | 약 2,228줄 | 0 |
| 심화 5 | Data Parallelism과 FSDP | 4 | 약 2,015줄 | 1 |
| 심화 6 | Tensor Parallelism과 Sequence Parallelism | 3 | 약 2,164줄 | 0 |
| 심화 7 | Pipeline Parallelism | 2 | 약 1,866줄 | 0 |
| 심화 8 | MoE와 Expert Parallelism | 4 | 약 2,252줄 | 0 |
| 심화 9 | 다차원 Parallelism 설계 | 5 | 약 2,778줄 | 0 |
| 심화 10 | 분산 학습 운영과 성능 분석 | 5 | 약 2,442줄 | 3 |
| 심화 11 | 클러스터 Serving과 용량 산정 | 6 | 약 2,015줄 | 5 |
| 심화 12 | Knowledge Distillation | 4 | 약 2,555줄 | 0 |
| 심화 13 | 모델 특화와 Post-training | 6 | 약 2,579줄 | 1 |
| 심화 14 | LLM 애플리케이션 심화: 검색, Multimodal, Voice | 5 | 약 1,550줄 | 5 |
| 심화 15 | Multi-Agent 시스템 | 5 | 약 1,876줄 | 2 |
| 심화 16 | Agent 실행 환경, 보안, 운영 | 6 | 약 1,750줄 | 6 |
| 기초편 합계 | | 52 | 약 16,815줄 | |
| 심화편 합계 | | 73 | 약 34,063줄 | |
| 전체 | | 125 | 약 50,878줄 | |

- 가장 작은 장은 기초 10 AI 기능 제품 결정과 협업(약 850줄)이고, 가장 큰 장은 심화 1 CUDA Kernel과 Triton(약 3,085줄)입니다. 두 장의 차이는 약 3.6배입니다. 심화편 안에서는 가장 작은 장이 심화 2(약 1,427줄)입니다.
- 기초편 안에서는 가장 작은 장이 기초 10(약 850줄), 가장 큰 장이 기초 1(약 2,213줄)입니다.
- 7절의 배정을 바꾸면서 기초 6(약 1,192줄), 기초 9(약 1,200줄), 기초 10(약 850줄)이 처음 초안의 장보다 작아졌습니다. 세 장은 원고 없이 추정한 주제가 대부분이어서, 집필 계획을 세운 뒤 다른 장과 합칠지 다시 정해야 합니다.
- 심화 1이 큰 이유는 원고 02의 본문 대부분(§1~15)에 원고 01 §9가 더해졌기 때문입니다. 주제 6개가 한 흐름이어서 나누지 않았습니다.
- 심화 2와 심화 3이 작은 이유는 묶음 `나`의 독자가 읽지 않아도 되도록 MoE(#24, #25)와 Multi-GPU Inference(#45)를 다른 장으로 보냈기 때문입니다. 심화 2는 주제 5개 중 3개가 원고 없는 추정값이어서 실제로는 더 커질 수 있습니다.
- 모든 주제가 원고 없이 추정한 값인 장은 기초 5, 기초 7, 기초 8, 기초 9, 기초 10, 심화 14, 심화 16입니다. 이 장들의 합계는 신뢰도가 낮습니다.
- 이 합계에는 현재 원고의 목차, 이해도 테스트, 실습 프로젝트, 참고 자료, 핵심 정리 절과 8절의 실습 목록이 들어 있지 않습니다. 현재 원고 41,124줄 가운데 `일부`가 아닌 61개 주제가 인용한 분량은 약 30,828줄입니다.

## 7. 처음 초안에서 바꾼 배정

처음 초안을 검토하면서 아래 4건의 배정을 바꿨습니다. 각 주제를 둔 이유는 5절에 적었습니다.

| 바꾼 내용 | 처음 배정 | 바꾼 배정 | 바꾼 이유 |
|---|---|---|---|
| #4 AI Datacenter 제약과 Token 경제성 | 기초 1 | 심화 11 | Rack 단위 시스템과 전력·냉각은 1절의 "GPU 한 장" 기준으로 보면 심화 범위입니다. |
| #96 Agent Framework 비교 | 기초 6 | 심화 15 | 원고 13 Part 12가 Multi-Agent 기능 비교를 중심으로 쓰여 있습니다. |
| #97 Model Routing·LLM Gateway와 비용 최적화 | 심화 15 | 기초 5 | Cascade, LLM Gateway, Fallback Provider는 단일 애플리케이션에도 쓰입니다. |
| 기초 9를 평가 장과 제품 장으로 나눔 | 기초 9 평가와 제품 결정 (#101~#104, #124, #125) | 기초 9 LLM 기능 평가 (#101~#104), 기초 10 AI 기능 제품 결정과 협업 (#112, #124, #125) | 평가 주제와 제품·소통 주제가 한 장에 섞여 있었습니다. 기초 10의 분량을 늘리려고 #112 LLM 기능의 UX를 기초 7에서 함께 옮겼습니다. |

## 8. 실습 목록

주제와 따로 관리합니다.

| 실습 | 범위 | 원고 인용 |
|---|---|---|
| End-to-end 종합 프로젝트 | 특화 모델 → Serving → Agent → 평가 → 운영을 한 서비스로 연결 | 00 §8, §11, 13 "종합 실습 프로젝트" |

현재 원고는 1~13장 끝마다 실습 프로젝트 절이 있습니다. 이 절들도 원고를 새 장으로 옮길 때 이 목록으로 모으거나 해당 장에 나눠 둘 수 있습니다.

