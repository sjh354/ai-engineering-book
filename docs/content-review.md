# 교재 내용 보강 분석

이 문서는 `chapters/` 아래 14개 챕터(Chapter 0~13)를 처음부터 끝까지 읽고, 설명이 부족한 곳과 더 알면 좋을 내용을 정리한 검토 결과입니다. 문체와 링크 형식은 검토 대상에서 제외했습니다.

## 검토 방법과 한계

- 챕터마다 Claude Opus 서브에이전트 1개가 해당 `.qmd` 파일 전체(본문, 표, 퀴즈, OJS 시뮬레이터, 코드)를 읽고 6가지 관점으로 분석했습니다.
  1. 설명 부족: 논리 비약, 정의 없이 쓰인 용어, 생략된 유도, 가정 없이 나온 수치
  2. 사실 오류·오래된 정보 의심: 2026년 12월 기준
  3. 빠진 주제
  4. 예시·그림·시뮬레이터·실습 보강
  5. 챕터 간 연결과 불일치
  6. 독자 관점: 선수 지식, 난이도 급변, 본문으로 답할 수 없는 퀴즈
- 웹 검색은 하지 않았습니다. 사실 관계는 모델이 알고 있는 지식으로 판단했으며, 항목마다 확신도(높음·중간·낮음)를 붙였습니다. 확신도가 낮음인 항목은 고치기 전에 원문을 확인해야 합니다.
- 서브에이전트가 보고한 내용 가운데 아래 항목은 본문과 직접 대조해 맞는 것을 확인했습니다. 나머지 항목은 대조하지 않았습니다.
  - Chapter 10 14.2절 D 전략의 Model State: 70B, TP4·PP4 기준으로 GPU당 Parameter는 4.375B입니다. Optimizer State(12 Bytes/Param)를 DP=2로만 나누면 43.8GB이고, DP×CP=4로 나누면 30.6GB입니다. 본문 시뮬레이터에는 43.8이 들어 있습니다.
  - Chapter 10 15.6절(`chapters/10-multidimensional-parallelism.qmd:2050`): "1F1B Pipeline은 … Pipeline bubble을 줄인다"고 서술합니다. Chapter 8은 1F1B가 Bubble이 아니라 Activation 메모리를 줄인다고 설명합니다.
  - Chapter 2 14.2절 Auto-tuning 시뮬레이터: M=2048, N=K=4096 GEMM을 41 μs에 끝낸다고 가정하면 약 1,680 TFLOPS가 되어 RTX 3090의 상한을 크게 넘습니다.
  - Chapter 1·3의 140~142 TFLOPS: RTX 3090의 FP16 입력·FP16 누산 Tensor Core 수치입니다. PyTorch의 FP16/BF16 행렬 곱은 FP32로 누산하므로 실제 상한은 약 71 TFLOPS입니다.

## 전체 통계

| 챕터 | 상 | 중 | 하 | 합계 |
|---|---:|---:|---:|---:|
| 0. 학습 과정 개요 | 3 | 12 | 10 | 25 |
| 1. GPU 아키텍처와 Roofline Model | 6 | 12 | 7 | 25 |
| 2. CUDA와 Triton | 5 | 15 | 5 | 25 |
| 3. Transformer와 LLM 내부 연산 | 5 | 12 | 7 | 24 |
| 4. Model Serving Engine | 6 | 12 | 7 | 25 |
| 5. Distributed Computing & NCCL | 4 | 9 | 10 | 23 |
| 6. Data Parallelism, DDP, FSDP, ZeRO | 6 | 8 | 10 | 24 |
| 7. Tensor Parallelism | 6 | 12 | 7 | 25 |
| 8. Pipeline Parallelism | 5 | 13 | 9 | 27 |
| 9. MoE와 Expert Parallelism | 5 | 9 | 9 | 23 |
| 10. 다차원 Parallelism 설계 | 7 | 11 | 6 | 24 |
| 11. Knowledge Distillation | 4 | 15 | 6 | 25 |
| 12. Model Specialization과 Catastrophic Forgetting | 3 | 17 | 6 | 26 |
| 13. Multi-Agent Systems | 7 | 14 | 6 | 27 |
| **합계** | **72** | **171** | **105** | **348** |

## 여러 챕터에 걸친 보강 주제

개별 챕터 보고서에서 같은 문제가 여러 번 나온 것을 묶었습니다. 한 곳에서 제대로 설명하고 나머지 챕터에서는 그 절을 참조하게 하면 수정량이 줄어듭니다.

### 1. 기준 하드웨어 수치를 통일해야 합니다

- Chapter 1의 가상 GPU(140 TFLOPS)와 Chapter 3의 Roofline 시뮬레이터(142 TFLOPS)는 FP16 누산 수치입니다. 책 전체가 BF16과 PyTorch(FP32 누산)를 가정하므로 Compute 상한과 Ridge Point가 2배로 잡혀 있습니다. Chapter 3 14.4절은 71 TFLOPS를 이미 언급하고 있어 두 챕터가 서로 어긋납니다.
- Chapter 7, 9, 10은 NVLink 도메인이 "서버 1대의 8 GPU"라고 가정합니다. GB200/GB300 NVL72처럼 72 GPU가 하나의 NVLink 도메인을 이루는 구성을 반영해야 TP 크기, EP 배치, Topology 매핑 설명이 최신 상태가 됩니다.
- Chapter 2는 Hopper·Blackwell의 WGMMA, TMA, Warp Specialization, TMEM을 이름만 언급합니다. 그런데 Chapter 9는 이 용어들을 이미 설명된 것으로 보고 씁니다.
- 제안: Chapter 1에 실제 GPU 사양표(A100, H100, B200, RTX 3090/4090의 BF16 Dense TFLOPS, HBM 대역폭, L2 용량, Ridge Point)와 스펙 시트 읽는 법(Sparse 수치, 누산 정밀도)을 넣고, 다른 챕터는 이 표를 참조하게 합니다.

### 2. Decode의 Roofline 분석을 한 번 제대로 유도해야 합니다

- Chapter 1은 Batch Size B에서 I ≈ 2B/b_w라는 식과 임계 Batch Size를 유도하지 않습니다. 또한 KV Cache 트래픽을 계산에서 빼서 "Batch를 키우면 Compute-bound가 된다"는 인상을 줍니다.
- Chapter 3은 Decode Attention의 Arithmetic Intensity가 Batch와 무관하다는 점을 명시하지 않습니다.
- Chapter 2는 M=1 GEMM이 GEMV가 되는 이유와 Split-K를 다루지 않습니다.
- Chapter 4는 Speculative Decoding 검증 비용, Chunked Prefill의 Token Budget, Disaggregation 판단을 Roofline으로 설명하지 않습니다.
- 제안: Chapter 1 10절에서 Linear(가중치 읽기)와 Attention(KV 읽기)을 나눠 유도하고, Chapter 2~4는 그 결과를 인용합니다.

### 3. Activation 메모리 공식이 책 어디에도 없습니다

- Chapter 6, 7, 8, 10이 모두 Activation 메모리를 다루지만 Korthikanti et al.(2022)의 Layer당 공식 `sbh(34 + 5as/h)`를 유도하는 곳이 없습니다. Chapter 10 12.4절 탐색 코드는 이 공식과 "1F1B 첫 Stage가 Microbatch p개분의 Activation을 저장한다"는 사실을 전제로 계산합니다.
- 제안: Chapter 6 Part 6에서 공식을 유도하고, Chapter 7(TP·SP로 나눠지는 항), Chapter 8(첫 Stage의 in-flight Activation), Chapter 10(전략 탐색)에서 확장합니다.

### 4. DP만으로 확장할 수 없는 이유가 메모리 하나로만 설명됩니다

- Chapter 6과 Chapter 10 모두 Critical Batch Size를 다루지 않습니다. Global Batch에 상한이 있으면 GPU 수를 늘릴 때 GPU당 Batch가 줄어 통신을 숨길 수 없게 되고, 그래서 TP·PP·CP가 필요해집니다.
- Chapter 6은 DP 통신이 Backward에 숨겨지는 조건(GPU당 Token 수 하한)도 유도하지 않습니다.

### 5. Chapter 5의 통신 비용식이 다른 챕터가 인용하는 범위를 다 덮지 못합니다

- Chapter 6과 Chapter 9는 All-Gather, Reduce-Scatter, All-to-All의 시간식을 "Chapter 5에서 배운" 식으로 인용합니다. 그런데 Chapter 5는 All-Reduce의 시간식만 유도합니다.
- Ring 시간식의 B를 "가장 느린 링크의 단방향 대역폭"으로 정의하지 않아서, Multi-node Ring과 Hierarchical All-Reduce가 왜 필요한지 정량적으로 연결되지 않습니다.
- 제안: Chapter 5에 Collective별 α-β 비용 요약표를 추가합니다.

### 6. 실습 코드에 그대로 따라 하면 틀리는 곳이 있습니다

| 위치 | 문제 |
|---|---|
| Chapter 4 4.4절, 13.5절 `prepare_inputs` | Decode 토큰이 섞인 경우와 요청별 `seq_lens`가 빠짐 |
| Chapter 5 실험 | 서버 1대에서 `NCCL_ALGO=Tree`로는 8.2절의 Tree 동작을 재현할 수 없음 |
| Chapter 6 `train.py` | 모든 Rank가 같은 Seed로 같은 Synthetic Batch를 생성해 실제로는 DP가 아님 |
| Chapter 7 16.1절 직접 구현 TP Linear | 모든 Rank가 같은 기본 Seed로 Weight Shard를 초기화해 Shard가 서로 같아짐 |
| Chapter 9 12절 EP 코드 | Expert Gradient는 합, Router Gradient는 평균이라 EP 크기만큼 스케일이 다름 |
| Chapter 9 14.2절 | Auxiliary-Loss-Free Routing Bias를 Rank 사이에서 동기화하지 않음 |
| Chapter 12 Gradient Projection | `torch.autograd.grad`를 써서 DDP Gradient 동기화가 일어나지 않음 |

### 7. 시뮬레이터 수치가 본문이나 물리적 한계와 맞지 않는 곳이 있습니다

- Chapter 0 3D Parallelism 계산기: 가중치(2 Bytes/Param)만 계산합니다. 학습에 필요한 16 Bytes/Param을 반영하지 않아 "70B 학습이 GPU 8개에서 메모리 22%만 쓴다"는 결과가 나옵니다.
- Chapter 2 14.2절 Auto-tuning 시뮬레이터: 가상 측정값이 Roofline 하한을 10배 이상 위반합니다.
- Chapter 4 4.3절 그래프: A100 80GB의 KV Cache 용량을 넘는 Batch 256까지 그립니다.
- Chapter 5: 13.3절은 Collective당 10 μs, 15.2절 시뮬레이터는 TP=4에서 30 μs로 가정이 다릅니다.
- Chapter 8 Interleaved 효율 시뮬레이터: m < p일 때 틀린 값을 보여 줍니다.
- Chapter 10 14.2절: D 전략 Model State가 43.8GB로 과대 계산되었습니다(올바른 값 30.6GB).

### 8. 퀴즈가 1문항뿐인 챕터가 있습니다

Chapter 8, 9, 11은 퀴즈가 1문항이고, 다른 챕터는 7~15문항입니다. 각 챕터 보고서에 본문으로 답할 수 있는 문항 예시가 들어 있습니다.

### 9. 2025~2026년 기준으로 갱신이 필요한 주제

| 챕터 | 갱신이 필요한 내용 |
|---|---|
| 3 | Sliding Window·Local/Global 교차, Hybrid Linear Attention, DeepSeek Sparse Attention, QK-Norm, Attention Sink |
| 4 | vLLM V1 구조와 Swap Preemption 제거, TensorRT-LLM의 PyTorch 기본 경로, Serving용 양자화 |
| 5 | NVLS, SHARP/CollNet, Rail-optimized Topology, One-shot/Two-shot All-Reduce, Symmetric Memory |
| 7 | Async TP, Collective Matmul, Transformer Engine TP Overlap |
| 9 | DP Attention + Wide EP, EPLB, DeepEP Low-latency 모드 |
| 10 | Ulysses·All-Gather 방식 CP 비교, DualPipe의 실제 원리 |
| 11 | Pretraining 규모 Distillation(Gemma 2·3, Llama 3.2), Minitron, Distillation Scaling Law, DMD·ADD·LADD |
| 12 | Fine-tuning 이후 Safety Alignment 붕괴, Chat Template 손실, WiSE-FT, Chat Vector |
| 13 | MCP·A2A, Prompt Injection 방어(Lethal Trifecta, CaMeL), Multi-Agent를 쓰지 말아야 할 때, pass^k 평가, AutoGen 현황 |

### 10. 챕터 사이에서 서로 어긋나는 서술

| 위치 | 불일치 |
|---|---|
| Chapter 0 ↔ Chapter 11 | 증류 손실 기호가 α·T와 λ·τ로 다름 |
| Chapter 0 ↔ Chapter 13 | Multi-Agent 구조 분류가 4개와 6개로 다름. Chapter 0이 공부하라고 한 CrewAI를 Chapter 13은 다루지 않음 |
| Chapter 1 ↔ Chapter 3 | 기준 TFLOPS가 140(FP16 누산)과 71(FP32 누산)로 다름 |
| Chapter 2 → Chapter 9 | Chapter 9가 Chapter 2에서 정의하지 않은 WGMMA·TMA를 이미 아는 용어로 씀 |
| Chapter 5 → Chapter 6, 9 | Chapter 6, 9가 Chapter 5에 없는 Collective 시간식을 인용함 |
| Chapter 8 ↔ Chapter 10 | Chapter 10 15.6절이 "1F1B가 Bubble을 줄인다"고 서술함 |
| Chapter 8 ↔ Chapter 10 | Chapter 8은 FSDP(ZeRO-3)+PP를 기본 구성처럼 제시하지만, Chapter 10과 실제 프레임워크는 ZeRO-1 계열을 씀 |
| Chapter 3 → Chapter 10 | Chapter 10 3.1절은 "128K 이상에서 CP가 필요하다"고 하면서 14.3절은 8K Sequence에 CP=2를 권장함 |

## 우선 손볼 순서 제안

1. 실습 코드 버그 7건(위 6번 표): 학습자가 그대로 실행하면 조용히 틀린 결과를 얻습니다.
2. 수치 오류와 챕터 간 불일치(위 1번, 7번, 10번): 수정 범위가 작고 독자를 직접 오도합니다.
3. 공통 유도 3개(Decode Roofline, Activation 메모리 공식, Collective 비용 요약표): 한 번 쓰면 여러 챕터가 참조할 수 있습니다.
4. 퀴즈 보강(Chapter 8, 9, 11)
5. 최신 주제 추가(위 9번 표)

## 반영 현황 (2026-12-10)

우선순위 상 72건은 모두 처리했습니다. 71건은 본문에 반영했고, Chapter 10 15.2절 Expert 메모리 공식 1건은 지적이 틀린 것으로 확인했습니다. 원래 식에 PP degree $P$가 이미 들어 있었으므로, 곱셈 기호와 기호 정의만 보강했습니다. 아래 챕터별 보고서에서는 각 항목 제목 앞에 `[반영함]` 또는 `[지적 오류]`를 붙였습니다.

당시에는 우선순위 상이 아닌 항목 가운데 아래 항목도 함께 고쳤습니다. 이후 기존 0~13장의 중·하 항목을 대조한 결과는 [중·하 보강 항목 처리 보고](content-review-followup.md)에 기록되어 있습니다. 이 보고는 이전 장 구성 기준이며 새 1~26장에 이관된 상태를 뜻하지 않습니다.

- 위 6번 표의 실습 코드 버그 7건
- 위 7번의 시뮬레이터 수치 6건
- 위 10번 표의 챕터 간 불일치 8건 중 7건. Chapter 0이 CrewAI를 공부 대상으로 제시하지만 Chapter 13이 다루지 않는 문제는 남아 있습니다.

반영하면서 지킨 원칙은 다음과 같습니다.

- 공통 유도는 한 챕터에만 둡니다. Decode Arithmetic Intensity와 KV Cache 트래픽은 Chapter 1, Hopper·Blackwell 용어는 Chapter 2, Collective 비용 요약표는 Chapter 5, Activation 메모리 공식과 Critical Batch Size는 Chapter 6, NVL72는 Chapter 7, 1F1B 첫 Stage의 Activation은 Chapter 8에 있습니다. 다른 챕터는 챕터 번호와 절 이름으로 참조합니다.
- 새로 넣은 수치는 Python으로 다시 계산한 값입니다. GPU 코드(Chapter 1 실험 C, Chapter 2 16.1절, Chapter 3 16.1절)는 RTX 3060에서 실행했습니다.
- 2025~2026년 정보는 웹에서 원문을 확인한 뒤 출처 링크를 달았습니다.

## 챕터별 상세 보고서

아래는 챕터별 서브에이전트 보고서 원문입니다. 줄 번호는 2026-12-10 기준 파일 상태(논문 제목 링크 변경 반영 후)를 가리킵니다.

## Chapter 0 보강 분석

### 요약

- 0장은 "책 전체의 학습 지도"를 표방하지만, 책의 토대인 1~3장(GPU·Roofline, CUDA·Triton, Transformer 연산)과 5장(NCCL·통신 비용 모델)에 해당하는 절이 없고, 본문 절 순서(증류 → 특화 → 서빙 → 병렬화 → Agent)도 책의 bottom-up 순서와 반대입니다. 각 절에서 해당 장으로 넘어가는 안내도 전혀 없어서 지도 역할이 약합니다.
- 3D Parallelism 구성 계산기는 BF16 가중치(2 Bytes/Param)만 계산하므로, 학습에 필요한 16 Bytes/Param(6장 기준)을 모르는 독자는 "70B 학습이 GPU 8개에 22%만 쓰고 들어간다"고 오해할 수 있습니다.
- 8절의 통합 파이프라인은 Distributed Training을 증류·특화 뒤의 별도 단계로 그려서, 분산 학습이 증류·특화를 수행하는 수단이라는 관계를 흐립니다.
- 개별 절에서는 핵심 "왜?"가 빠진 곳이 많습니다. T²를 곱하는 이유, Gradient Interference의 정의, Column→Row 짝짓기로 All-Gather를 없애는 TP의 핵심, Pipeline Bubble 비율 공식, MoE의 총 파라미터와 활성 파라미터 구분이 대표적입니다.
- 기호와 구조 수가 다른 장과 어긋나는 곳(증류 손실의 α·T와 11장의 λ·τ, Multi-Agent 구조 4개와 13장의 6개)이 있습니다.

### 발견 사항

#### [반영함] [우선순위 상] [빠진 주제] 지도에서 1~3장·5장(하드웨어·커널·Transformer·통신) 계층이 빠져 있고, 장 연결 안내가 없음
- 위치: `chapters/00-overview.qmd:8-47` (1. 전체 학습 지도), 2~7절 전체
- 현재 내용: 1절의 계층도는 Foundation Model → 모델 학습 및 특화 → 분산 컴퓨팅 → Model Serving → AI Swarm → Production 6개 band로 구성되고, "해결하려는 문제" 표도 Distillation부터 AI Swarm까지 9개 행만 있습니다. 본문 2~7절도 증류, 특화, 서빙, 병렬화, Agent 순서입니다. GPU·Roofline은 9절 기반 지식 표(`:866-868`)와 "가장 먼저 익혀야 할 것"(`:875`)에서만 언급됩니다.
- 문제·부족한 점: 서문(`index.qmd`)은 "GPU 하드웨어에서 출발해 … 아래 계층에서 위 계층으로 쌓아 올리는 순서"라고 설명하는데, 0장 지도에는 책 분량의 큰 부분인 1장(GPU 아키텍처·Roofline), 2장(CUDA·Triton), 3장(Attention·GQA·MLA·RoPE·KV Cache), 5장(NVLink·InfiniBand·Ring All-Reduce·NCCL)에 해당하는 band나 절이 없습니다. 또 본문 절 순서가 책의 장 순서와 거의 반대라서, 독자가 0장을 읽은 순서대로 1장 이후를 기대하면 어긋납니다. 각 절 끝에 "→ N장에서 자세히" 같은 연결이 하나도 없어서 지도로서 장을 찾아가는 기능이 없습니다.
- 보강 제안:
  - 계층도 맨 아래에 "GPU 하드웨어·커널(1~2장)", 그 위에 "Transformer 연산(3장)", 분산 컴퓨팅 band 아래에 "GPU 간 통신(5장)" band를 추가하고, 각 band 이름 옆에 장 번호를 표시합니다.
  - "해결하려는 문제" 표에 "GPU·Roofline: 이 연산은 왜 느린가?", "CUDA·Triton: 병목 연산을 직접 빠르게 만들려면?", "Transformer 연산: 모델 한 층은 어떤 연산과 메모리를 쓰는가?", "Collective Communication: GPU 간 데이터를 얼마나 빨리 주고받을 수 있는가?" 행을 추가하고, 마지막 열로 "해당 장"을 넣습니다.
  - 짧은 "1~3장 미리보기" 절을 하나 넣어 Arithmetic Intensity와 Roofline의 한 줄 정의, Prefill/Decode가 왜 서로 다른 병목인지를 먼저 보여 주면, 4절의 "Compute-bound/Memory-bound" 언급이 갑자기 나오지 않습니다.
  - 본문 절 순서를 책 순서(서빙 → 통신·병렬화 → 증류 → 특화 → Agent)로 바꾸거나, 순서를 유지한다면 "0장은 목표에서 출발해 거꾸로 내려가며 소개하고, 본문은 아래에서 위로 쌓는다"는 의도를 1절에 명시합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] 3D Parallelism 계산기가 가중치만 계산해 학습 메모리를 크게 과소평가하게 만듦
- 위치: `chapters/00-overview.qmd:658-683` (6.1 GPU 병렬화 구성 실험)
- 현재 내용: `perGpu = (par_model * 2) / (par_tp * par_pp)`로 BF16 가중치만 계산하고, 기본값(70B, TP=4, PP=2)에서 "GPU당 가중치 메모리 17.50 GB, 80GB GPU 대비 21.9%"를 보여 줍니다. 한계는 작은 글씨 캡션(`:679`)으로만 적었습니다.
- 문제·부족한 점: 6절은 "실제 대규모 학습"(`:615`)을 다루는 절인데, Mixed Precision Adam 학습은 가중치·Gradient·Optimizer State를 합해 약 16 Bytes/Param(6장 `06-data-parallelism.qmd:257`, `:3087`의 기준)이 필요합니다. 같은 70B·8 GPU 구성이면 GPU당 약 140GB로 80GB를 넘습니다. 계산기 결과만 보면 "8 GPU면 70B 학습이 여유 있게 들어간다"는 잘못된 직관이 생깁니다. 또 "DP를 늘려도 GPU당 메모리가 줄지 않는다"(`:681`)는 문장 바로 다음 6.3절에서 ZeRO·FSDP가 나오는데, 계산기에서 그 차이를 확인할 방법이 없습니다.
- 보강 제안:
  - "용도" 선택지(추론 BF16 2 B/param, 학습 Mixed Precision Adam 16 B/param)를 추가하고, 학습일 때 Bytes/Param 구성(BF16 가중치 2 + BF16 Gradient 2 + FP32 Master 4 + Adam m 4 + v 4)을 카드로 보여 줍니다.
  - "ZeRO Stage" 선택지(없음/1/2/3)를 추가해, ZeRO-1은 Optimizer State 12 B를 DP로 나누고 ZeRO-3는 16 B 전체를 DP로 나눈다는 것을 계산식 `(2+2+12/DP)`, `16/DP` 형태로 보여 주면 6.3절 표와 직접 연결됩니다.
  - Activation이 빠져 있다는 점과, 6장·10장에서 Activation Memory를 다룬다는 안내를 캡션에 덧붙입니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] 8절 통합 파이프라인이 Distributed Training을 독립 단계로 그려 단계 간 관계를 왜곡함
- 위치: `chapters/00-overview.qmd:837-855` (8. 이 모든 기술을 사용한다면?)
- 현재 내용: 01 Foundation Model → 02 Knowledge Distillation(70B → 7B) → 03 Domain Specialization → 04 Distributed Training → 05 Evaluation → … 의 일직선 흐름입니다.
- 문제·부족한 점: 분산 학습은 02(Teacher 추론과 Student 학습)와 03(특화 학습)을 수행하기 위한 수단이지, 특화가 끝난 뒤에 따로 수행하는 단계가 아닙니다. 지금 그림은 "특화 모델을 만든 다음 분산 학습을 한다"로 읽힙니다. 또 증류를 먼저 하고 특화하는 순서와, 70B를 먼저 특화한 뒤 특화 Teacher로 증류하는 순서는 실제로 갈리는 설계 선택인데 그 이유가 없습니다. 7B 모델 학습에 PP·EP가 필요한지도 설명이 없어서, "필요시 EP"가 어떤 경우인지 알 수 없습니다.
- 보강 제안:
  - 04 Distributed Training을 일직선에서 빼고, 02·03 옆에 "이 단계들을 실행하는 인프라(5~10장)"로 세로 band를 두는 그림으로 바꿉니다. 06·07(추론 최적화·서빙) 옆에도 "추론용 TP·EP(4장, 7장, 9장)"를 같은 방식으로 붙입니다.
  - "증류 → 특화"와 "특화 → 증류" 두 순서의 장단점을 2~3줄로 비교합니다(예: 특화 Teacher로 증류하면 Student가 도메인 지식을 Teacher 분포에서 직접 배우지만 Teacher 특화 비용이 큼).
  - 각 단계 노드에 해당 장 번호를 붙입니다.
- 확신도: 높음

#### [우선순위 중] [챕터 간 연결] 증류 손실의 기호가 11장과 다르고, T²를 곱하는 이유가 없음
- 위치: `chapters/00-overview.qmd:112-121` (2.1 Hard Label vs Soft Label)
- 현재 내용: $\mathcal L = (1-\alpha)\mathcal L_{\text{CE}} +\alpha T^2 D_{\text{KL}}(p_t^T\|p_s^T)$ 와 "Temperature를 높이면 확률 분포가 부드러워진다"는 설명만 있습니다.
- 문제·부족한 점: 11장은 같은 식을 $(1-\lambda)\mathcal L_{\text{CE}} +\lambda\tau^2\mathcal L_{\text{KD}}$, $D_{KL}(p^{(\tau)}\|q^{(\tau)})$ 로 씁니다(`11-knowledge-distillation.qmd:534`, `:542`). 0장을 읽고 11장으로 넘어간 독자는 α→λ, T→τ, $p_t, p_s$ → $p, q$로 기호가 모두 바뀌어 같은 식인지 다시 확인해야 합니다. 또 $p^T$가 $\mathrm{softmax}(z/T)$라는 정의가 없고, T²를 곱하는 이유(KL 항의 Gradient가 $1/T^2$로 작아지므로 CE 항과 크기를 맞추려고 보정, 11장 `:651`)도 없어서 식의 절반이 설명되지 않은 상태입니다.
- 보강 제안: 기호를 11장과 통일하고, 식 아래에 $p_i^{(\tau)}=\exp(z_i/\tau)/\sum_j\exp(z_j/\tau)$ 정의와 "τ²는 KL 항의 Gradient가 $1/\tau^2$배로 줄어드는 것을 보정한다(11장 참고)"는 한 줄을 추가합니다. Hard/Soft Label 그림에 τ 슬라이더를 붙여 τ=1, 2, 4에서 분포가 평평해지는 모습을 보여 주면 "부드러워진다"는 말이 구체화됩니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] TP 그림이 Column Parallel마다 All-Gather가 필요한 것처럼 보이고, Column→Row 짝짓기라는 핵심이 빠짐
- 위치: `chapters/00-overview.qmd:455-485` (5.2 TP, Column Parallel Linear)
- 현재 내용: Column Parallel 그림 캡션과 노드가 "Y = [Y₁, Y₂] (All-Gather)", Row Parallel은 "(All-Reduce)"로 각각 독립적으로 그려져 있습니다. 소제목은 "Column Parallel Linear"인데 Row Parallel까지 함께 다룹니다.
- 문제·부족한 점: Megatron-LM TP의 핵심은 첫 Linear를 Column Parallel, 두 번째 Linear를 Row Parallel로 짝지어 중간 Activation을 All-Gather하지 않고, MLP 블록과 Attention 블록마다 Forward All-Reduce를 한 번씩만 한다는 점입니다(7장 `07-tensor-parallelism.qmd:395-423`, `:731`). 0장만 읽으면 Linear마다 통신이 생긴다고 이해하게 되어, "통신 비용이 많이 발생할 수 있다"(`:481`)의 규모도 짐작할 수 없습니다.
- 보강 제안: 두 그림 아래에 세 번째 그림 "MLP 블록: X → Column(W₁) → GELU → Row(W₂) → All-Reduce"를 추가하고, "Layer당 Forward All-Reduce 2회(Attention 1, MLP 1), Backward 2회, 각 크기 B×S×h"라는 통신량을 한 줄로 씁니다. 이 통신은 다음 연산의 입력이라 계산과 겹치기 어렵기 때문에 NVLink 영역 안에 TP를 둔다는 이유도 함께 쓰면 `:483`의 문장이 근거를 갖습니다. 소제목은 "Column Parallel과 Row Parallel"로 바꿉니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Pipeline 절의 설명 순서가 그림과 어긋나고, Bubble 비율과 스케줄별 개선 대상이 없음
- 위치: `chapters/00-overview.qmd:498-534` (5.3 PP, Pipeline 실행 과정)
- 현재 내용: 그림은 이미 M1~M4 Micro-batch를 쓰는데, 그림 다음 문장이 "GPU 0이 연산하는 동안 GPU 1, 2, 3은 기다려야 한다. 이를 해결하기 위해 데이터를 Micro-batch로 분할한다"입니다. 마지막에 "GPipe, 1F1B, Interleaved 1F1B 등이 있다"로 끝납니다.
- 문제·부족한 점: 문제(Micro-batch 없는 순차 실행)를 그림보다 뒤에 설명해서 그림이 무엇의 해결책인지 알기 어렵습니다. 그림에서 바로 계산할 수 있는 Bubble 비율(4 GPU × 7단계 = 28칸 중 12칸이 빈칸, $(p-1)/(m+p-1)=3/7\approx43\%$)을 쓰지 않아 8장의 공식(`08-pipeline-parallelism.qmd:263`)과 연결되지 않습니다. 스케줄 이름만 나열해서, 1F1B가 Bubble이 아니라 Activation Memory를 줄인다는 점(8장 `:407`)과 Interleaved·Zero Bubble이 Bubble을 줄인다는 점을 구분할 수 없습니다. 서문은 8장 내용으로 Zero Bubble을 소개하는데 0장에는 없습니다.
- 보강 제안: "Micro-batch 없음(m=1)"과 "m=4"를 토글로 비교하는 그림으로 바꾸고, Bubble 비율 $(p-1)/(m+p-1)$을 카드로 표시합니다(m 슬라이더를 두면 m을 키울수록 Bubble이 줄지만 Activation 메모리가 늘어나는 Trade-off를 보여 줄 수 있습니다). 스케줄은 "GPipe: 기준 / 1F1B: Activation Memory 감소 / Interleaved 1F1B: Bubble을 1/v로 감소 / Zero Bubble: Backward를 나눠 Bubble 제거"처럼 개선 대상을 한 열로 붙인 표로 바꿉니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] MoE를 쓰는 이유(총 파라미터와 활성 파라미터)와 식의 기호 정의가 빠짐
- 위치: `chapters/00-overview.qmd:536-600` (5.4 EP)
- 현재 내용: "Router가 토큰마다 사용할 Expert를 선택한다"와 $y=\sum_{i\in\text{TopK}(G(x))} g_i(x)E_i(x)$ 가 있고, 부하 불균형 해결책으로 "Load Balancing Loss, Expert Capacity 관리, Token Dispatch 최적화"를 나열합니다.
- 문제·부족한 점:
  - MoE가 왜 필요한지(토큰당 연산량은 활성 Expert 수에 비례하고, 저장할 파라미터는 전체 Expert 수에 비례한다)가 없습니다. 예를 들어 DeepSeek-V3는 총 671B 파라미터 중 토큰당 약 37B만 활성화합니다. 이 구분이 있어야 "왜 Expert를 여러 GPU에 나눠 저장해야 하는가"(EP의 동기)와 서빙에서 MoE의 메모리 부담이 설명됩니다.
  - $G(x)$(Router logit, $W_g x$)와 $g_i(x)$(Top-K 안에서 다시 정규화한 가중치)가 정의되지 않았습니다.
  - 시뮬레이터는 Expert 하나를 GPU 하나에 배치하는데, 실제로는 GPU 하나에 여러 Expert를 두는 경우가 일반적이라는 설명이 없습니다.
  - All-to-All이 Dispatch와 Combine으로 레이어마다 두 번 일어난다는 점이 명시되지 않았습니다.
  - 부하 균형 기법으로 9장(`09-expert-parallelism.qmd:601`)이 다루는 DeepSeek-V3의 Auxiliary-Loss-Free Load Balancing이 빠져 있습니다.
- 보강 제안: 절 첫머리에 "총 파라미터 vs 활성 파라미터" 비교 표(Dense 70B vs MoE 예시)를 넣고, 식 아래에 $G(x)=W_gx$, $g_i=\mathrm{softmax}$(Top-K logit) 정의를 추가합니다. 시뮬레이터 카드에 "Dispatch All-to-All → Expert 연산 → Combine All-to-All" 단계를 표시하고, 부하 균형 기법 나열에 Auxiliary-Loss-Free 방식을 추가합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Decode가 Memory-bound인 이유가 수치 없이 서술되고, Batch를 키워도 Attention은 Memory-bound로 남는다는 점이 빠짐
- 위치: `chapters/00-overview.qmd:332-334` (4.1 Prefill과 Decode)
- 현재 내용: "Prefill은 Compute-bound가 되기 쉽고, 작은 Batch의 Decode는 가중치를 반복해서 읽어야 하므로 Memory-bandwidth-bound가 되기 쉽다."
- 문제·부족한 점: 0장에서 Roofline과 Arithmetic Intensity를 정의하지 않은 상태에서 결론만 제시합니다. 또 "작은 Batch"라는 조건 때문에 독자는 Batch를 키우면 Decode 전체가 Compute-bound가 된다고 이해할 수 있습니다. 실제로는 Linear(GEMM) 부분만 Batch를 키우면 Arithmetic Intensity가 올라가고, Attention 부분은 각 Sequence가 자기 KV Cache를 읽어야 하므로 Batch를 키워도 Memory-bound로 남습니다. 이 점이 Long Context 서빙에서 KV Cache 크기와 대역폭이 병목이 되는 이유이고, 바로 다음 4.2절(KV Cache)의 동기입니다.
- 보강 제안: "Batch 1 Decode에서는 파라미터 하나당 약 2 FLOP 연산에 2 Byte(BF16) 읽기가 필요해 Arithmetic Intensity가 약 1 FLOP/Byte이고, H100의 Ridge Point(약 989 TFLOPS ÷ 3.35 TB/s ≈ 295 FLOP/Byte)보다 훨씬 낮다"는 계산 한 단계를 넣고, 1장 Roofline 절로 연결합니다. 이어서 "Batch를 키우면 Linear 부분의 Intensity는 Batch에 비례해 오르지만 Attention의 KV Cache 읽기는 Sequence별로 따로 일어나므로 줄지 않는다"는 문장을 추가합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] Collective Communication의 비용과 관계(Ring All-Reduce, All-Reduce = Reduce-Scatter + All-Gather)가 빠짐
- 위치: `chapters/00-overview.qmd:712-766` (6.4 GPU 통신 방식)
- 현재 내용: All-Reduce, All-Gather, Reduce-Scatter, All-to-All의 입출력만 그림으로 보여 주고 "이것들을 알아야 Megatron-LM이나 DeepSpeed 코드를 이해할 수 있다"로 끝납니다.
- 문제·부족한 점: 서문은 "6~10장은 5장의 통신 비용 모델을 계속 사용한다"고 안내하는데, 0장에는 그 비용 모델(Alpha-Beta 모델 $T=\alpha+\beta M$, 5장 `05-distributed.qmd:829`)이나 Ring All-Reduce의 통신량 $2(N-1)/N\cdot M$이 전혀 나오지 않습니다. 또 All-Reduce가 Reduce-Scatter와 All-Gather로 분해된다는 사실은 ZeRO·FSDP가 "통신량을 거의 늘리지 않고 메모리를 나눌 수 있는 이유"의 핵심인데 빠져 있습니다. 그림은 중앙 "합산" 노드로 모이는 형태라서 Parameter Server 구조로 오해할 수 있습니다. PP가 쓰는 Send/Recv(P2P)도 네 가지 목록에 없습니다.
- 보강 제안: 그림 아래에 "그림은 결과의 의미만 나타내며, NCCL은 Ring·Tree 알고리즘으로 중앙 노드 없이 수행한다(5장)"는 문장을 넣습니다. "All-Reduce = Reduce-Scatter → All-Gather" 그림을 하나 추가하고, Ring All-Reduce의 GPU당 송신량 $2(N-1)/N\cdot M$과 Alpha-Beta 모델을 한 줄씩 소개합니다. 5.5절 비교 표의 "주요 통신" 행과 이 그림을 연결해 "DP=All-Reduce(또는 ZeRO의 RS+AG), TP=All-Reduce, PP=Send/Recv, EP=All-to-All"로 정리하면 지도 역할이 좋아집니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Gradient Interference를 이름만 언급하고 정의하지 않음
- 위치: `chapters/00-overview.qmd:196-206` (3.1 왜 기존 능력이 떨어질까?)
- 현재 내용: 업데이트 식을 보인 뒤 "Domain Loss를 낮추는 방향이 반드시 General Loss를 낮추는 방향과 일치하지는 않는다", "이를 Gradient Interference 관점에서도 이해할 수 있다"로 끝납니다.
- 문제·부족한 점: 업데이트 식에서 "General 성능이 왜 떨어지는가"로 넘어가는 한 단계가 빠져 있습니다. 3.2절 표의 Gradient Surgery("서로 충돌하는 Gradient를 조정")도 이 정의 없이는 이해되지 않습니다.
- 보강 제안: 1차 Taylor 전개 한 줄을 추가합니다. $\Delta\mathcal L_{\text{general}}\approx-\eta\,\nabla\mathcal L_{\text{general}}\cdot\nabla\mathcal L_{\text{domain}}$ 이므로 두 Gradient의 내적(코사인 유사도)이 음수이면 Domain 학습 한 step이 General Loss를 올린다는 설명입니다. 2차원 화살표 그림(두 Gradient 벡터와 그 사이 각도, 각도를 바꾸면 General Loss 변화의 부호가 바뀌는 작은 시뮬레이터)을 붙이면 12장 Part 2로 자연스럽게 이어집니다.
- 확신도: 높음

#### [우선순위 중] [챕터 간 연결] Multi-Agent 구조 종류가 13장과 다르고, Agent 통신 프로토콜·Context Engineering·근거 자료가 빠짐
- 위치: `chapters/00-overview.qmd:768-835` (7. AI Swarm, 7.1 Multi-Agent 구조의 종류)
- 현재 내용: Hierarchical, Sequential, Decentralized, Blackboard 4가지 구조를 보여 줍니다. 7.2절은 어려운 점을 나열하고 프레임워크 목록으로 끝나며, 다른 절과 달리 "관련 논문" 목록이 없습니다.
- 문제·부족한 점: 13장은 "대표적인 여섯 가지 구조"로 Sequential, Parallel, Supervisor, Hierarchical, Decentralized Swarm, Blackboard를 다룹니다(`13-multi-agent-systems.qmd:400-580`). 0장에는 Parallel과 Supervisor가 없어 개수와 분류가 어긋납니다. 서문이 13장 내용으로 꼽은 Context Engineering, Agent 간 통신(13장 Part 7의 MCP와 A2A), Multi-Agent Debate가 0장에 나오지 않습니다. 또 "Agent 수를 늘렸는데 비용만 증가하고 성능은 오히려 떨어질 수도 있다"(`:829`)는 주장에 근거가 없습니다.
- 보강 제안: 7.1절을 13장의 6가지 구조와 같은 분류로 맞춥니다. 7.2절 표에 "MCP: Agent와 Tool 사이 프로토콜, A2A: Agent 사이 프로토콜" 행과 Context Engineering 한 줄 정의를 추가합니다. 근거 자료로 Multi-Agent 실패 유형을 분류한 "Why Do Multi-Agent LLM Systems Fail?"(Cemri et al., 2025)과 Multi-Agent Debate 논문(Du et al., 2023)을 관련 논문으로 넣습니다. Agent 구조를 "단일 Agent 대비 토큰 사용량 배수"로 비교하는 간단한 비용 계산 예시를 넣으면 7.2절의 "동일 예산 비교"가 구체화됩니다.
- 확신도: 높음(13장과의 불일치), 중간(인용 논문의 연도·저자)

#### [우선순위 중] [챕터 간 연결] Quantization을 핵심 기술로 내세우지만 전담 장이 없고, 9절의 예시 현상이 설명되지 않음
- 위치: `chapters/00-overview.qmd:24` (Model Serving band의 Quantization), `:384` (4.3 표), `:877` (9절), `:902` (로드맵 "Quantization별 성능 비교")
- 현재 내용: Quantization이 서빙 band의 첫 chip이고, 로드맵 실습 항목에도 있으며, 9절은 "양자화로 가중치를 줄였는데도 추론 시간이 줄지 않는 현상"을 Roofline으로 설명할 수 있다고 예고합니다.
- 문제·부족한 점: 책에서 양자화는 1장 11절("Quantization과 FlashAttention")과 4장 일부에만 있고 전담 장이 없습니다. 지도만 보면 양자화를 별도로 깊게 다룰 것으로 기대하게 됩니다. 9절의 예시는 이유(예: Batch가 커서 Compute-bound인 구간에서는 Weight-only 양자화가 읽기 바이트만 줄이고 연산량은 줄이지 않으며, 역양자화 비용이 추가됨)를 한 줄도 쓰지 않아서 독자가 결론을 확인할 수 없습니다.
- 보강 제안: 지도나 4절에 "양자화의 원리는 1장 11절과 4장에서 다루며, GPTQ·AWQ 같은 기법 자체는 이 책의 범위 밖"처럼 범위를 명시합니다. 9절 예시 뒤에 "Decode(Memory-bound)에서는 W4가 읽기량을 1/4로 줄여 빨라지지만, Prefill이나 큰 Batch(Compute-bound)에서는 연산량이 그대로이므로 효과가 작다"는 한 문장을 추가합니다. 4.3절 표에 Weight-only(W4A16)·W8A8·FP8 KV Cache를 구분하는 열을 넣는 것도 좋습니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] DP·TP·PP·EP 비교 표의 "모델 복제" 행과 "주요 목적" 행이 모호함
- 위치: `chapters/00-overview.qmd:602-611` (5.5 DP, TP, PP, EP 비교)
- 현재 내용: 모델 복제 행이 "DP 기본적으로 전체 / TP 일부 / PP 일부 / EP Expert 분산", 주요 목적 행이 "처리량 증가 / 레이어 분산 / 모델 분산 / MoE 확장"입니다.
- 문제·부족한 점: TP와 PP는 모델을 복제하지 않고 분할하므로 "일부"를 "복제한다"로 읽으면 틀린 이해가 됩니다. EP에서도 Attention 같은 비-Expert 부분은 보통 복제(또는 DP·TP로 처리)된다는 점이 빠져 있습니다. "레이어 분산"과 "모델 분산"은 사실상 같은 말이라 TP와 PP의 차이를 드러내지 못합니다. 실제 배치 결정에 필요한 "통신 빈도·크기"와 "권장 배치 위치(노드 내/노드 간)" 행이 없어서 6.2절의 "TP는 서버 내부, PP·DP는 서버 간" 주장과 연결되지 않습니다.
- 보강 제안: "GPU당 보유하는 가중치" 행으로 바꿔 "전체 / 각 레이어의 1/TP / 전체 레이어의 1/PP / 비-Expert 전체 + Expert의 1/EP"로 씁니다. "주요 목적"은 "처리량 / 레이어 하나가 너무 큰 문제 / 레이어 수가 많은 문제 / Expert 수가 많은 문제"로 구분합니다. "통신 빈도"(DP: step당 1회, TP: 레이어당 여러 번, PP: Micro-batch마다 경계에서, EP: MoE 레이어당 2회)와 "권장 배치" 행을 추가합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] 지도에 포함된 사전학습·Post-training(SFT·DPO·RLHF·GRPO)이 책 범위 밖이라는 안내가 없음
- 위치: `chapters/00-overview.qmd:12` (Foundation Model band의 "사전학습"), `:16` (Fine-tuning), `:871` (9절 모델 학습 행)
- 현재 내용: 계층도 최상단 band에 "사전학습" chip이 있고, 9절은 SFT, CPT, DPO, RLHF, GRPO, PEFT를 "필수 학습 내용"으로 나열합니다.
- 문제·부족한 점: 책 목차에는 사전학습(데이터 파이프라인, Scaling Law, 학습 안정성)이나 Preference·RL 기반 Post-training을 다루는 장이 없습니다(grep 결과 DPO·GRPO·RLHF는 0장에만 나옵니다). 지도만 보면 이 주제들을 책에서 배울 수 있다고 기대하게 됩니다. 특히 2025년 이후 추론 모델의 특화는 RL(GRPO 계열)이 중심인데, 12장의 특화 기법 목록과의 관계가 설명되지 않습니다.
- 보강 제안: 1절 지도에서 책이 다루는 band와 다루지 않는 band를 색으로 구분하고, 9절 표에 "이 책에서 다루는 장 / 별도 학습 필요" 열을 추가합니다. 범위 밖 항목에는 추천 자료(예: Hugging Face의 Ultra-Scale Playbook은 7장에서 이미 인용, Post-training은 TRL 문서나 DeepSeek-R1 논문)를 한 줄씩 연결합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] 왜 병렬화가 필요한지 보여 주는 학습 연산량 추정(6ND)과 MFU가 없음
- 위치: `chapters/00-overview.qmd:407-413` (5. Parallelism 도입부), `:685-695` (6.2)
- 현재 내용: "GPU 한 개로 감당할 수 없는 데이터, 파라미터, 연산량을 여러 GPU로 분산하는 기술"이라는 정의만 있습니다.
- 문제·부족한 점: "감당할 수 없다"의 규모가 수치로 나오지 않아 병렬화의 동기가 약합니다. 10장은 MFU와 Dense Transformer 학습 FLOPs 근사를 다루는데(`10-multidimensional-parallelism.qmd:1246-1254`), 0장에는 성능 평가 기준이 서빙 지표(4.4절)만 있고 학습 쪽 지표가 없습니다.
- 보강 제안: 5절 도입부에 "학습 FLOPs ≈ 6 × 파라미터 수 × 토큰 수" 예시 계산을 넣습니다. 예를 들어 70B 모델을 15T 토큰으로 학습하면 약 $6.3\times10^{24}$ FLOPs이고, H100 한 장(BF16 Dense 약 989 TFLOPS, MFU 40% 가정)으로는 약 500년이 걸린다는 계산입니다. 메모리(16 B/param)와 연산 시간이라는 두 가지 이유가 각각 어떤 병렬화로 해결되는지 연결하고, MFU를 "학습 쪽 핵심 지표"로 한 줄 소개합니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] 증류 절에서 Logit 증류의 실무 제약과 On-policy·Reverse KL 방향이 빠짐
- 위치: `chapters/00-overview.qmd:123-150` (2.2 증류의 종류, 관련 논문)
- 현재 내용: 7가지 증류 방식 표와 "Teacher의 logits에 접근하지 못해도 가능하다"는 Sequence 증류 설명, MiniLLM 논문 링크가 있습니다.
- 문제·부족한 점: Logit 증류는 Teacher와 Student가 같은 Tokenizer(Vocabulary)를 써야 한다는 제약이 있는데 언급이 없어서, 서로 다른 계열 모델끼리 증류할 때 왜 Sequence 증류를 쓰는지 이유가 빠져 있습니다. MiniLLM 논문을 링크하면서 그 핵심(Forward KL 대신 Reverse KL, Student가 생성한 Sequence로 학습하는 On-policy 증류)을 설명하지 않습니다. 서문이 11장 내용으로 꼽는 On-policy·Reasoning Distillation에 대한 미리보기가 0장에 없고, 대표 사례인 DeepSeek-R1 증류 모델도 언급되지 않습니다.
- 보강 제안: 2.2절 표 아래에 "Logit 증류는 Vocabulary가 같아야 하고, 다르면 Sequence 증류를 쓴다"는 한 줄과, "Forward KL(Teacher 분포를 넓게 덮음) vs Reverse KL(Teacher의 주요 모드에 집중)"의 차이를 그림 한 장으로 추가합니다. 관련 논문에 GKD(On-Policy Distillation, Agarwal et al.)와 DeepSeek-R1(2025)을 추가합니다.
- 확신도: 높음(Vocabulary 제약), 중간(논문 연도 표기)

#### [우선순위 하] [사실 오류·오래된 정보 의심] FLUX.2 Klein을 Step Distillation 사례로 든 부분은 버전·근거를 밝히는 편이 안전함
- 위치: `chapters/00-overview.qmd:137` (2.2)
- 현재 내용: "FLUX.2 Klein처럼 적은 step으로 이미지를 생성하는 모델도 증류라는 관점에서 이해할 수 있다."
- 문제·부족한 점: FLUX.2 [klein]은 Black Forest Labs가 2026년 초에 공개한 소형 모델 계열로 알고 있으며, Step-distilled 변형과 Base 변형이 함께 제공되는 것으로 기억합니다. 모델 이름만 쓰면 Klein 전체가 Step Distillation 모델이라고 읽힐 수 있습니다. 또 앞 문장들은 LLM 증류를 다루다가 확산 모델 증류로 갑자기 넘어가는데, Denoising Step을 정의하지 않습니다.
- 보강 제안: "FLUX.2 [klein]의 Step-distilled 변형처럼"으로 범위를 좁히고, "확산 모델은 노이즈를 여러 Step에 걸쳐 제거하며 이미지를 만든다"는 한 줄 정의를 앞에 둡니다. 11장의 확산 모델 증류 부분(`11-knowledge-distillation.qmd:1348` 부근)으로 연결합니다.
- 확신도: 중간

#### [우선순위 하] [사실 오류·오래된 정보 의심] 범용 벤치마크 예시가 2026년 기준으로 포화·오염 문제가 큰 것들임
- 위치: `chapters/00-overview.qmd:268` (3.3)
- 현재 내용: "MMLU, GSM8K, HumanEval 등의 범용 벤치마크와 직접 구축한 Domain Benchmark를 함께 사용"
- 문제·부족한 점: 세 벤치마크는 최신 모델에서 점수가 포화되었고 학습 데이터 오염 문제가 널리 지적되어, 2026년 말 기준으로는 망각 측정의 민감도가 낮습니다. 7B급 모델에서는 여전히 쓸 수 있지만, 예시로는 보완이 필요합니다.
- 보강 제안: MMLU-Pro, GPQA, LiveCodeBench(시점 분리로 오염 완화), IFEval(Instruction Following 보존 확인) 같은 대안을 함께 쓰고, "망각은 지식보다 Instruction Following·안전성·출력 형식에서 먼저 드러나는 경우가 많다"는 실무 관점을 한 줄 추가합니다.
- 확신도: 중간

#### [우선순위 하] [설명 부족] KV Cache 계산기의 가정 모델과 "24 GiB GPU"의 근거가 없고, 식의 변수 이름이 설명과 다름
- 위치: `chapters/00-overview.qmd:344-371` (4.2 KV Cache)
- 현재 내용: "32 Layers · 8 KV Heads · Head Dimension 128인 GQA 모델 가정", "24 GiB GPU 대비", 식 $M_{\text{KV}}=2L H_{\text{KV}}d_h S B b$ 다음 문장은 "H는 KV Head 수, d는 Head Dimension"입니다.
- 문제·부족한 점: 이 구성은 Llama-3-8B와 같은데 이름을 밝히지 않아, 독자는 이 모델의 가중치(BF16 약 16GB)도 같은 GPU에 올라간다는 사실을 놓칩니다. 그러면 24 GiB GPU에서 KV Cache에 쓸 수 있는 공간은 약 8GB라는 핵심 결론을 얻지 못합니다. 식은 $H_{\text{KV}}$, $d_h$인데 설명은 H, d라서 어긋납니다. "2"가 K와 V 두 개라는 설명도 없습니다. 토큰당 128 KiB라는 기준값은 3장(`03-transformer.qmd:1638`)과 4장(`04-model-serving.qmd:334`)에서 반복되는 숫자인데 0장에서는 나오지 않습니다.
- 보강 제안: 가정 문구를 "Llama-3-8B와 같은 구성(가중치 BF16 약 16GB)"으로 바꾸고, 카드에 "토큰당 KV Cache 128 KiB"와 "가중치를 뺀 남은 메모리 대비 %"를 추가합니다. 같은 모델을 MHA(32 KV Head)로 가정했을 때 4배가 된다는 비교 토글을 넣으면 `:373`의 "GQA가 중요한 이유"가 수치로 보입니다. 변수 설명을 식의 기호와 일치시키고 "2는 K와 V"를 추가합니다. 24 GiB를 고른 이유(12장 실습 기준인 RTX 3090)도 한 줄로 밝힙니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] 서빙 구조 그림의 GPU 0~3이 Replica인지 TP Shard인지 모호하고, 추론에서의 병렬화가 언급되지 않음
- 위치: `chapters/00-overview.qmd:285-306` (4. Model Serving 그림), `:443` (5.1의 추론 DP 문장)
- 현재 내용: Inference Engine에서 GPU 0~3으로 화살표가 갈라지고, 각 GPU에서 Token Streaming Response로 화살표가 모입니다.
- 문제·부족한 점: 이 그림은 요청이 GPU별로 따로 처리되는 것처럼 보이지만, 70B 같은 모델은 실제로 4개 GPU에 TP로 나뉘어 한 요청을 함께 처리합니다. 0장에서 TP·EP가 학습 기술로만 소개되고(5.2절 "대표적인 학습 구현"), 추론에서도 TP·EP·PD 분리를 쓴다는 연결은 5.1절의 DP 한 문장뿐입니다.
- 보강 제안: 그림 GPU 묶음에 "TP=4로 하나의 모델 인스턴스" 라벨을 붙이거나, "Replica 2개 × TP 2" 같은 구성을 명시합니다. 5절 도입부에 "학습과 추론 모두에서 쓰이며, 추론에서는 TP(지연 시간 감소)와 EP(MoE 서빙), DP(Replica로 처리량 확장)를 조합한다"는 한 줄을 추가합니다.
- 확신도: 높음

#### [우선순위 하] [사실 오류·오래된 정보 의심] Mixed Precision 설명이 BF16 수준에 머물러 FP8·FP4 학습 흐름이 빠짐
- 위치: `chapters/00-overview.qmd:708` (6.3 표 Mixed Precision 행)
- 현재 내용: "낮은 정밀도를 활용한 연산·메모리 최적화"
- 문제·부족한 점: 2026년 말 기준으로 대규모 학습에서는 FP8 학습(DeepSeek-V3, Transformer Engine)이 일반화되었고, Blackwell 세대에서는 MXFP8·NVFP4 같은 Block Scaling 형식이 쓰이기 시작했습니다. 9장과 10장은 FP8을 여러 번 언급하는데, 0장 지도에는 이 흐름이 없습니다.
- 보강 제안: 표 설명을 "BF16 Mixed Precision이 기본이고, 최근에는 FP8(Hopper 이후)과 MXFP8·NVFP4(Blackwell) 학습이 확산 중"으로 보강하고 9장·10장으로 연결합니다.
- 확신도: 중간

#### [우선순위 하] [설명 부족] LoRA를 "일부 파라미터만 학습"으로 설명한 부분이 부정확하고, 망각 관련 근거가 없음
- 위치: `chapters/00-overview.qmd:212`, `:222` (3.2)
- 현재 내용: "LoRA / PEFT: 기존 가중치를 고정하고 일부 파라미터만 학습", "LoRA를 사용한다고 해서 자동으로 망각 문제가 해결되는 것은 아니다."
- 문제·부족한 점: LoRA는 기존 파라미터 중 일부를 고르는 것이 아니라 저랭크 행렬 $\Delta W=BA$를 새로 추가해 학습합니다(일부를 고르는 방식은 BitFit 같은 Selective PEFT). 망각 주장도 근거가 없습니다.
- 보강 제안: "기존 가중치를 고정하고, 저랭크 행렬 $BA$를 추가해 학습($W'=W+BA$)"으로 고치고, LoRA가 Full Fine-tuning보다 덜 배우고 덜 잊는다는 실험(Biderman et al., "LoRA Learns Less and Forgets Less", 2024)을 근거로 링크합니다.
- 확신도: 높음(LoRA 정의), 중간(논문 연도)

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] 3D Parallelism 그림에서 Rank 배치 순서와 Topology의 관계가 드러나지 않음
- 위치: `chapters/00-overview.qmd:625-654` (6. 3D Parallelism 그림), `:691` (6.2)
- 현재 내용: GPU 0~7을 TP가 가장 안쪽, 그다음 PP, 가장 바깥이 DP인 순서로 번호를 붙였고, 6.2절에서 "TP는 서버 내부, PP·DP는 서버 간"을 제안합니다.
- 문제·부족한 점: 어떤 축을 연속된 Rank에 배치하느냐가 곧 어떤 통신이 NVLink를 타는지를 결정한다는 연결이 없습니다. Megatron-LM의 기본 순서는 TP가 가장 안쪽, PP가 가장 바깥쪽이라 그림의 번호 방식과 다릅니다(DP와 PP 순서가 바뀜). 그림만으로는 "번호 붙이는 방식"이 설계 결정이라는 점을 알기 어렵습니다.
- 보강 제안: 6.1절 계산기에 "노드당 GPU 수" 입력을 추가하고, TP·PP·DP 각 그룹이 노드 안에 들어가는지 밖으로 나가는지(NVLink/InfiniBand)를 카드로 표시합니다. 그림 아래에 "Rank 배치 순서(TP 가장 안쪽)가 통신 경로를 결정한다(10장)"는 한 줄을 추가합니다.
- 확신도: 중간(Megatron 기본 순서)

#### [우선순위 하] [독자 관점] 로드맵에 장 번호와 단계별 하드웨어 요구 사항이 없고, 실습 참고 구현이 없음
- 위치: `chapters/00-overview.qmd:879-960` (10. 학습 로드맵, 11. 실습 프로젝트)
- 현재 내용: 6단계 체크리스트와 주차, 실습 프로젝트 표, "GPU 한 개만 있어도 … 상당 부분 공부할 수 있다"는 문단이 있습니다.
- 문제·부족한 점: 체크리스트 단계가 어느 장에 대응하는지 표시가 없습니다(예: 1단계 1~3주는 1~3장 세 장을 모두 포함하지만 Transformer 연산 항목은 체크리스트에 없습니다). "GPU 한 개로 가능한 것"과 "Multi-GPU가 필요한 것"이 문단으로만 있어 단계별로 확인하기 어렵습니다. Mini-vLLM, Mini-Megatron처럼 난이도 "상·최상" 프로젝트에 참고할 작은 구현체가 없습니다.
- 보강 제안: 각 단계 제목에 "(1~3장)", "(4장)", "(5~10장)" 같은 장 번호를 붙이고, 1단계에 "Attention·KV Cache 직접 구현(3장)" 항목을 추가합니다. 체크리스트 항목마다 "GPU 1장 / 다중 GPU 필요 / CPU(gloo)로 가능" 표시를 붙입니다. 11절 표에 참고 구현 열을 추가해 nano-vllm(Mini-vLLM), picotron·nanotron(Mini-Megatron), Hugging Face Ultra-Scale Playbook을 연결합니다.
- 확신도: 높음(장 번호·항목 누락), 중간(참고 구현 저장소 이름)

#### [우선순위 하] [사실 오류·오래된 정보 의심] 메모리 비교 기준인 "80GB GPU"가 2026년 기준 주력 하드웨어와 거리가 있음
- 위치: `chapters/00-overview.qmd:674` (6.1 계산기 카드)
- 현재 내용: "80GB GPU 대비 가중치 사용량"
- 문제·부족한 점: 80GB는 A100·H100 기준입니다. 2026년 말에는 H200(141GB), B200(약 180~192GB), B300(288GB)이 대규모 학습·서빙에 널리 쓰여서, 고정된 80GB 기준은 405B 같은 예시의 결론을 바꿉니다.
- 보강 제안: GPU 메모리를 선택지(24/80/141/192/288GB)로 바꾸고, 1장의 하드웨어 표와 같은 기준을 쓰도록 맞춥니다.
- 확신도: 중간(B200 사용 가능 용량은 제품 구성에 따라 다름)

## Chapter 1 보강 분석

### 요약

- 이 챕터는 Roofline Model의 골격(I = F/Q, min(P_peak, BW×I), Ridge Point)을 잘 세웠지만, 그 골격을 LLM Decode에 적용하는 10절에서 핵심 유도가 빠져 있습니다. Batch Size B일 때 I ≈ 2B/b_w라는 식과 그로부터 나오는 임계 Batch Size(B* ≈ I_ridge·b_w/2)를 본문에서 유도하지 않았고, Batch를 키워도 줄지 않는 KV Cache 트래픽을 계산에서 빼 버려 "Batch를 늘리면 Compute-bound가 된다"는 오해를 남깁니다.
- 가상 GPU(140 TFLOPS, 1 TB/s)만 쓰고 실제 GPU 수치·스펙 시트 읽는 법을 다루지 않습니다. 특히 "RTX 3090과 비슷한 규모"라는 140 TFLOPS는 FP16 누산 기준이어서, PyTorch(FP32 누산)로 12절 실습을 하면 상한이 절반(약 71 TFLOPS)이 됩니다. 3장 14.4절은 이 점을 명시하므로 두 장 사이에 불일치가 있습니다.
- 9.3절 Tiling 분석은 I_tile = T/b를 구한 뒤 Ridge Point와 비교하지 않아, 16×16 FP32 Tiling도 여전히 Memory-bound라는 중요한 결론과 Register Tiling·큰 직사각형 Tile이 필요한 이유가 빠졌습니다.
- 12.5절 실험 C는 4096×4096 FP16 가중치(32 MiB)를 반복해서 읽기 때문에, L2가 큰 최신 GPU(A100 40 MB, H100 50 MB, RTX 4090 72 MB)에서는 가중치가 L2에 남아 측정점이 DRAM Roofline 위로 올라갈 수 있습니다.

### 발견 사항

#### [반영함] [상] [설명 부족] Decode의 Arithmetic Intensity 일반식과 임계 Batch Size 유도가 없음
- 위치: `chapters/01-gpu-roofline.qmd:1324-1391` (10.3 왜 Batching을 하면 빨라질까?), 관련 `:787-813` (7.2 GEMV)
- 현재 내용: "연산량은 32배 증가하지만 가중치 전송량은 동일하게 유지될 수 있다. Arithmetic Intensity가 증가하는 것이다." 계산기 아래에서 "특정 시점 이후에는 사용자 한 명당 생성 속도가 감소하기 시작"한다고만 설명합니다.
- 문제·부족한 점: "특정 시점"이 어디인지, 왜 거기인지를 본문에서 유도하지 않습니다. 7.2절의 GEMV I ≈ 1도 FP16 B=1이라는 특수한 경우인데 일반식으로 연결되지 않습니다. 독자는 계산기를 움직여 꺾이는 지점을 찾을 수는 있지만, 다른 GPU나 정밀도에서 그 지점을 직접 계산하지 못합니다. 이 챕터의 목표("정량적으로 판단하는 능력")에 가장 직결되는 식이 빠져 있습니다.
- 보강 제안: 10.3절에 다음 유도를 추가합니다.
  - 파라미터 P개, 가중치 1개당 b_w Bytes, Batch B일 때 F ≈ 2PB, Q ≈ P·b_w (activation은 B ≪ d이면 무시) → I ≈ 2B/b_w.
  - Memory-bound에서 Compute-bound로 바뀌는 임계점: 2B*/b_w = I_ridge → B* ≈ I_ridge·b_w/2.
  - 가상 GPU 기준 예: FP16(b_w=2)이면 B* ≈ 140, INT8이면 70, INT4이면 35. 계산기에서 꺾이는 지점이 정확히 이 값과 일치한다는 문장을 붙입니다.
  - "B < B*에서는 Batch를 늘려도 Step 시간이 거의 그대로라 Throughput이 공짜로 늘고, B > B*에서는 Step 시간이 B에 비례해 늘어 Sequence당 속도가 떨어진다"는 해석을 덧붙입니다.
  - 7.2절 표 아래에 "GEMV의 I ≈ 2/b(FP16 1, INT8 2, INT4 4)"를 적어 두면 11.1절 양자화 논의와도 연결됩니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] Decode Roofline 계산에서 KV Cache 트래픽이 빠져 Batching 효과가 과장됨
- 위치: `chapters/01-gpu-roofline.qmd:1322`, `:1385-1389` (10.2~10.3 계산기 주석)
- 현재 내용: 계산기 주석에서 "KV Cache, Attention ... 제외"라고 적고, 본문은 "실제 서빙에서는 요청 대기 시간과 KV Cache 메모리까지 고려해야 한다"로 끝납니다.
- 문제·부족한 점: KV Cache는 단순한 "추가 비용"이 아니라 Batching의 효과를 근본적으로 제한하는 항입니다. 가중치는 Batch 안의 모든 Sequence가 공유하지만 KV Cache는 Sequence마다 따로 있어서, Batch를 늘리면 KV 읽기량도 B에 비례해 늘어납니다. 따라서 Decode Attention 부분의 I는 Batch와 무관하게 낮게 유지되고(GQA 그룹 크기 정도), 긴 Context·큰 Batch에서는 KV 읽기가 가중치 읽기보다 커집니다. 현재 계산기는 B ≥ 140이면 "Compute-bound"로 표시하는데, KV를 포함하면 실제로는 그 지점에 도달하지 못하는 경우가 흔합니다.
- 보강 제안:
  - 토큰 1개당 KV 크기 = 2 × n_layers × n_kv_heads × d_head × b 공식을 소개합니다.
  - 예시: Llama-2-7B(MHA, 32 Layers, hidden 4096, FP16)는 토큰당 2×32×4096×2 B = 0.5 MiB입니다. Context 4096이면 Sequence당 2 GiB이고, Batch 32이면 Step마다 KV만 64 GiB를 읽어 가중치 14 GB보다 4배 이상 큽니다. GQA(n_kv_heads=8)를 쓰면 4분의 1로 줄어듭니다.
  - 계산기에 "평균 Context 길이"와 "KV Head 수" 입력을 추가해 t_mem = (가중치 + B × S × KV_per_token)/BW로 계산하면, Batch를 늘려도 Memory-bound에서 벗어나지 못하는 모습을 보여 줄 수 있습니다.
  - 3장 14.6절(Decode Attention 자체의 Arithmetic Intensity)과 4장(PagedAttention, KV Cache 관리)으로 Forward Reference를 둡니다.
- 확신도: 높음

#### [반영함] [상] [챕터 간 연결] 가상 GPU 140 TFLOPS가 RTX 3090의 FP16 누산 수치여서 실습 결과·3장과 어긋남
- 위치: `chapters/01-gpu-roofline.qmd:652-663` (5.3 연산 성능과 대역폭 비교), `:1697-1698` (실험 C의 `PEAK_TFLOPS = 140.0`), `:968` (8.3 Ridge Point)
- 현재 내용: "RTX 3090과 비슷한 규모의 GPU를 단순화한 가상 사양"으로 FP32 35 TFLOPS, FP16 Tensor 140 TFLOPS, 1 TB/s를 제시합니다.
- 문제·부족한 점: RTX 3090(GA102)의 FP16 Tensor Core Dense 성능 약 142 TFLOPS는 FP16 누산 기준이고, FP32 누산이면 약 71 TFLOPS입니다(GeForce 제품은 FP32 누산 처리량이 절반). PyTorch의 FP16·BF16 `torch.mm`은 FP32로 누산하므로, 독자가 RTX 3090에서 12.4절·12.5절 실습을 하면 측정값이 140의 50% 안팎에서 멈추고 "내 커널이 비효율적"이라고 잘못 해석하게 됩니다. 3장 14.4절(`chapters/03-transformer.qmd:2320`)은 이 차이를 명시하고 Ridge Point 75.9를 제시하므로, 같은 GPU를 기준으로 1장은 140, 3장은 151.7 또는 75.9를 말하는 셈입니다. 또 4장은 A100(312 TFLOPS, 2.039 TB/s), 5장은 1000 TFLOPS/3 TB/s, 8장은 989 TFLOPS를 쓰는데, 1장에 "이후 장은 실제 GPU 수치를 쓴다"는 안내가 없습니다.
- 보강 제안:
  - 5.3절 사양 카드 아래에 "140 TFLOPS는 FP16 입력·FP16 누산 기준이며, PyTorch 기본 경로(FP32 누산)에서 RTX 3090의 실제 상한은 약 71 TFLOPS"라는 주석을 추가합니다.
  - 실험 C의 `PEAK_TFLOPS` 주석을 "사용하는 GPU의 Dense, FP32 누산 기준 Tensor 성능으로 바꿀 것"으로 구체화합니다.
  - 5.3절 또는 8.3절에 "3장은 RTX 3090 실제 수치, 4장은 A100, 8장·10장은 H100 수치를 사용한다"는 안내를 넣습니다.
- 확신도: 높음 (GA102 백서 Appendix A 기준)

#### [반영함] [상] [빠진 주제] 실제 GPU 사양, 스펙 시트 읽는 법, 세대별 Ridge Point 추세가 없음
- 위치: `chapters/01-gpu-roofline.qmd:650-669` (5.3), `:958-974` (8.3 Ridge Point)
- 현재 내용: 가상 GPU 한 종류만 사용하고 "실제 제품의 공식 사양이나 측정 결과는 아니다"라고만 밝힙니다.
- 문제·부족한 점: 2026년 말 기준 독자가 실제로 다루는 GPU는 A100·H100·H200·B200·B300·MI300X 계열입니다. 이 GPU들의 Ridge Point가 얼마인지, 세대가 바뀔 때 연산 성능이 대역폭보다 빨리 늘어 Ridge Point가 올라간다는 추세(Memory Wall)를 모르면, "왜 최신 GPU에서도 Decode가 Memory-bound인가", "왜 HBM 용량·대역폭이 마케팅 핵심 수치인가"에 답하지 못합니다. 또 스펙 시트의 함정(2:4 Sparsity를 적용한 수치가 Dense의 2배로 표기됨, Boost Clock 기준, GeForce의 FP16 누산 수치)을 설명하지 않아 독자가 스펙 시트 숫자를 그대로 P_peak에 넣을 위험이 있습니다.
- 보강 제안: 8.3절 뒤에 "실제 GPU의 Ridge Point" 소절과 표를 추가합니다. 아래 수치는 공개 스펙 기반의 근사치이며 원고에 넣기 전에 각 제품의 Datasheet로 다시 확인해야 합니다.
  - A100 SXM 80GB: BF16 Dense 312 TFLOPS, HBM2e 약 2.0 TB/s → Ridge 약 150
  - H100 SXM: BF16 Dense 약 989 TFLOPS, FP8 Dense 약 1,979 TFLOPS, HBM3 3.35 TB/s → BF16 Ridge 약 295, FP8 Ridge 약 590
  - H200: H100과 같은 연산 성능, HBM3e 141 GB, 4.8 TB/s → BF16 Ridge 약 206 (연산은 그대로 두고 대역폭만 올려 Decode가 빨라진 사례)
  - B200: BF16 Dense 약 2.25 PFLOPS, FP8 Dense 약 4.5 PFLOPS, FP4 Dense 약 9 PFLOPS, HBM3e 약 8 TB/s → BF16 Ridge 약 280
  - AMD MI300X: BF16 Dense 약 1.3 PFLOPS, HBM3 192 GB, 5.3 TB/s → Ridge 약 245
  - 스펙 시트 읽기 체크리스트: Dense인지 Sparse인지, 누산 정밀도, Boost Clock 기준인지, 실제 GEMM이 달성하는 비율(보통 Peak의 70~85%)을 함께 적습니다.
- 확신도: 중간 (A100·H100·H200 수치는 높음, B200·MI300X 수치는 중간)

#### [반영함] [상] [설명 부족] Tiling의 I_tile을 Ridge Point와 비교하지 않아 "Tiling으로 해결된다"는 인상만 남음
- 위치: `chapters/01-gpu-roofline.qmd:1176-1233` (9.3 Tiling은 얼마나 효과적인가?), 시뮬레이터 `:1196-1215`
- 현재 내용: I_tile = T/b를 유도하고, 시뮬레이터에서 "Naive 입력 접근 대비 T× 감소"를 보여 줍니다.
- 문제·부족한 점: 두 가지가 빠졌습니다.
  - (1) Ridge Point와의 비교: FP32, T=16이면 I_tile = 4 FLOP/B로, 같은 챕터의 가상 GPU FP32 Ridge Point 35 FLOP/B보다 훨씬 낮습니다. T=64여도 16입니다. 즉 9.2절의 Shared Memory Tiling 커널은 이 모델로는 여전히 Memory-bound입니다(실제로는 L2가 일부를 흡수). 이 사실을 말해 주어야 9.3절 표의 Register Tiling, Tensor Core MMA, 큰 Tile이 왜 필요한지가 논리적으로 이어집니다.
  - (2) "T× 감소"의 유도: Naive는 출력 원소마다 A·B에서 2N개를 읽어 총 2N³ 원소를 읽고, Tiling은 각 원소를 N/T번만 읽어 총 2N³/T 원소를 읽는다는 계산이 본문에 없습니다.
- 보강 제안:
  - 9.3절에 전체 행렬 기준 트래픽 Q_tiled ≈ 2N³b/T와 Naive 대비 T배 감소를 유도합니다.
  - I_tile을 FP32 Ridge(35), FP16 Tensor Ridge(140)와 나란히 놓은 표를 추가하고, 시뮬레이터 카드에 "가상 GPU FP32 Ridge Point 대비 위치(Memory/Compute)"를 추가합니다.
  - 직사각형 Tile 일반식 I = 2·B_M·B_N / (b(B_M + B_N))을 소개합니다(2장 `chapters/02-cuda-triton.qmd:2751`의 식과 같은 형태). 실제 cuBLAS·CUTLASS의 128×128(FP16) Block Tile이면 I = 64 FLOP/B 수준이고, L2 재사용과 함께 Compute-bound에 가까워진다는 연결을 보여 줍니다.
  - "16×16 Tile 하나당 Thread는 2개 원소를 읽고 2T FLOP을 수행한다" 같은 Thread 관점 해석과, Shared Memory 대역폭이 다음 병목이 되어 Register Tiling이 필요해진다는 문장을 덧붙입니다.
- 확신도: 높음

#### [반영함] [상] [사실 오류] 실험 C의 가중치가 최신 GPU의 L2에 들어가 측정값이 Roofline을 넘을 수 있음
- 위치: `chapters/01-gpu-roofline.qmd:1700-1741` (12.5 실험 C), `:1709-1726` (benchmark 함수)
- 현재 내용: `K = N = 4096`, FP16 가중치를 한 번 만들고 같은 연산을 100회 반복해 평균을 냅니다. 본문은 "x축은 최소 데이터 이동량으로 계산한 Ideal Arithmetic Intensity"라고만 주의를 줍니다.
- 문제·부족한 점: 가중치는 4096×4096×2 B = 32 MiB입니다. L2가 40 MB(A100), 50 MB(H100), 72 MB(RTX 4090), 100 MB 이상(B200 계열)인 GPU에서는 반복 실행 중 가중치가 L2에 남아 있어, 작은 Batch에서 측정 TFLOPS가 DRAM Roofline(BW × I) 위로 찍힐 수 있습니다. 독자는 "Roofline을 넘었다"는 결과를 설명하지 못하게 됩니다. RTX 3090(L2 6 MB)에서는 문제가 덜하지만, 책이 다루는 데이터센터 GPU에서는 재현됩니다.
- 보강 제안:
  - K·N을 8192 이상으로 키우거나(FP16 128 MiB), 서로 다른 가중치 버퍼 여러 개를 번갈아 쓰거나, 반복 사이에 L2보다 큰 버퍼에 쓰기를 해서 L2를 비우는 방법을 코드에 반영합니다(`triton.testing.do_bench`가 내부에서 L2를 비우는 방식을 참고로 언급).
  - 12.3절 실험 A에서 N = 2²⁴(192 MiB)을 고른 이유가 "L2보다 커야 DRAM 대역폭이 측정되기 때문"이라는 설명을 추가하면 두 실험이 같은 원리로 묶입니다.
- 확신도: 높음

#### [중] [설명 부족] Peak FLOPS가 SM 수·코어 수·Clock에서 어떻게 나오는지 계산 예가 없음
- 위치: `chapters/01-gpu-roofline.qmd:619-634` (5.1 FLOP와 FLOPS의 차이), `:274` (2.3절 끝)
- 현재 내용: "100 TFLOPS라는 것은 ... 초당 최대 약 100조 번"이라는 정의만 있습니다.
- 문제·부족한 점: 2절에서 SM과 CUDA Core·Tensor Core를 배우고 5절에서 TFLOPS를 배우지만, 두 절을 잇는 계산이 없습니다. 그래서 "FP32 성능과 Tensor Core 성능은 서로 다른 실행 경로"라는 2.3절의 굵은 문장이 수치로 뒷받침되지 않습니다.
- 보강 제안: P_peak = SM 수 × SM당 연산 유닛 수 × 2(FMA) × Clock 공식을 넣고 RTX 3090 예를 듭니다. 82 SM × 128 FP32 Lane × 2 × 1.695 GHz ≈ 35.6 TFLOPS가 되어 5.3절의 35 TFLOPS와 연결됩니다. Tensor Core는 SM당 4개가 Clock당 훨씬 많은 FMA를 처리해서 4배 높은 수치가 나온다는 점을 덧붙입니다. Boost Clock 기준이어서 전력·온도 제한 시 실제 Peak가 낮아진다는 점도 함께 적습니다.
- 확신도: 높음 (RTX 3090: 82 SM, 10,496 CUDA Core, Boost 1.695 GHz)

#### [중] [빠진 주제] 정밀도 형식(TF32, BF16, FP8, FP4)과 실행 경로의 관계가 빠짐
- 위치: `chapters/01-gpu-roofline.qmd:274-276`, `:972-974` (8.3), `:1436-1442` (11.1 양자화 표)
- 현재 내용: FP32 Scalar(35 TFLOPS)와 FP16 Tensor(140 TFLOPS) 두 경로만 다룹니다. 양자화 표의 마지막 행은 "FP8 계열"입니다.
- 문제·부족한 점:
  - PyTorch에서 FP32 행렬 곱은 설정(`torch.backends.cuda.matmul.allow_tf32`, `torch.set_float32_matmul_precision`)에 따라 TF32로 Tensor Core를 쓸 수 있습니다. "FP32 연산이면 35 TFLOPS를 써야 한다"는 8.3절 문장은 Scalar 연산에는 맞지만 FP32 행렬 곱 전체에 적용된다고 오해될 수 있습니다.
  - 본문 전체가 FP16을 기준으로 하지만 현재 학습·서빙의 기본은 BF16입니다. 두 형식의 차이(지수부 범위)를 한 줄도 설명하지 않습니다.
  - 2026년 말 기준으로 Blackwell 세대의 FP4(NVFP4, MXFP4)와 FP8(E4M3/E5M2)이 서빙·학습에 널리 쓰이는데, 표에는 FP8만 있고 FP4는 없습니다.
- 보강 제안: 2.3절 또는 5절에 정밀도 표(형식, Bytes, 지수/가수 비트, 대표 용도, 지원 세대, 대략적인 Tensor 처리량 배율: 비트 수가 절반이 될 때마다 지원 하드웨어에서 약 2배)를 추가합니다. 양자화 표에는 W4A4(FP4, NVFP4/MXFP4) 행을 추가하고 "Blackwell 이후 지원"이라고 적습니다. 8.3절 문장은 "Tensor Core를 쓰지 않는 FP32 Scalar 연산이라면"으로 범위를 좁힙니다.
- 확신도: 높음 (TF32·BF16·FP8은 높음, NVFP4·MXFP4의 Blackwell 지원도 높음)

#### [중] [설명 부족] "토큰당 연산량 ≈ 2P"의 근거와 Attention FLOPs 제외 조건이 설명되지 않음
- 위치: `chapters/01-gpu-roofline.qmd:1289-1291` (10.2)
- 현재 내용: "Dense Model의 토큰당 주요 Linear 연산량은 대략 F ≈ 2P = 14 GFLOPs"라고만 씁니다.
- 문제·부족한 점: 왜 2P인지(각 가중치가 토큰 하나에 대해 곱셈 1회와 덧셈 1회에 참여한다)를 말하지 않습니다. Embedding 파라미터, Attention Score 계산(약 4 × n_layers × context × d_model FLOPs)처럼 2P에 포함되지 않는 항도 언급하지 않습니다. 이 식은 10장 MFU 계산과 학습 비용 6P(순전파 2P + 역전파 4P)로 이어지는 기본식이어서 근거를 한 번 짚어 둘 가치가 큽니다.
- 보강 제안: y = Wx에서 W의 원소 하나당 FMA 1회 = 2 FLOPs라는 한 줄 유도, 2P에 Attention Score 연산이 빠진다는 조건, 학습 시 6P로 늘어난다는 Forward Reference(10장 MFU)를 추가합니다.
- 확신도: 높음

#### [중] [설명 부족] Prefill의 Arithmetic Intensity와 "서로 다른 최적화"가 구체적으로 제시되지 않음
- 위치: `chapters/01-gpu-roofline.qmd:1239-1271` (10.1 Prefill과 Decode), 도입 질문 `:16`
- 현재 내용: 도입에서 "LLM의 Prefill과 Decode는 왜 서로 다른 최적화가 필요할까?"를 묻지만, 10.1절은 "Prefill은 높은 데이터 재사용 가능, Decode는 낮은 재사용"이라는 정성적 설명에서 끝납니다.
- 문제·부족한 점: Prefill에서 Prompt 길이 L개 토큰이 같은 가중치를 쓰면 I ≈ L(FP16, L ≪ d)이라는 수치가 없고, 그래서 Prompt가 수백 토큰만 넘어도 Compute-bound가 된다는 결론이 나오지 않습니다. 또 "서로 다른 최적화"가 무엇인지 목록이 없어 도입 질문에 답하지 못합니다.
- 보강 제안: I_prefill ≈ L·(2/b_w) 식과 "가상 GPU에서 L > 140이면 Compute-bound" 예를 추가합니다. 이어서 표로 정리합니다: Prefill은 Compute-bound이므로 FP8·FP4 연산, FlashAttention, Chunked Prefill이 유효하고, Decode는 Memory-bound이므로 Batching, Weight·KV 양자화, GQA/MLA, Speculative Decoding(여러 토큰을 한 번에 검증해 I를 높임)이 유효합니다. 3장 14.2~14.3절, 4장 Part 5(Chunked Prefill)·Part 8(Speculative Decoding)으로 연결합니다.
- 확신도: 높음

#### [중] [설명 부족] 11.1절 양자화 설명이 정량적이지 않고, 도입 질문(INT8이 왜 2배가 아닌가)과 사례가 어긋남
- 위치: `chapters/01-gpu-roofline.qmd:1393-1448` (11.1), 도입 질문 `:14`, 계산기 주석 `:1385`
- 현재 내용: 도입 질문은 LLM의 FP16→INT8을 묻는데, 11.1절은 "이미지 생성 모델"로 시작하고 Diffusion Transformer 사례로 끝납니다. 계산기 주석은 "정밀도를 바꿔도 연산 성능은 동일하다고 가정"합니다.
- 문제·부족한 점:
  - 같은 Roofline 틀로 두 경우를 나눠 계산하면 답이 명확한데 그 계산이 없습니다. (a) Memory-bound Decode에서 W8A16: 가중치 트래픽이 절반이라 이상적으로 최대 2배이지만, KV Cache·Activation 트래픽은 그대로이고 Dequantization 비용이 더해져 2배에 못 미칩니다. (b) Compute-bound Prefill·DiT에서 W8A16: 연산이 여전히 FP16이라 거의 이득이 없습니다. (c) W8A8(INT8 또는 FP8 Tensor Core): P_peak가 약 2배가 되어 Compute-bound에서도 이득이 납니다.
  - 계산기의 가정이 곧 Weight-only 양자화라는 사실을 밝히지 않아, W8A8을 고르면 어떻게 달라지는지 독자가 알 수 없습니다.
- 보강 제안: 11.1절 첫머리에 위 (a)·(b)·(c) 세 경우를 표로 정리하고, (a)에 대해 "가중치 14 GB → 7 GB, KV 4 GB 고정일 때 18 GB → 11 GB로 1.6배"처럼 숫자 예를 넣습니다. 계산기에 "양자화 방식(Weight-only / W8A8)" 선택을 추가해 W8A8이면 P_peak를 2배로 바꾸는 방안도 있습니다. 대표 기법 이름(GPTQ, AWQ, SmoothQuant)을 한 줄 덧붙입니다.
- 확신도: 높음

#### [중] [설명 부족] FlashAttention의 메모리 I/O 감소량이 정량적으로 제시되지 않고 최신 버전 정보가 없음
- 위치: `chapters/01-gpu-roofline.qmd:1450-1500` (11.2), 참고 자료 `:2195-2201`
- 현재 내용: "N×N 중간 행렬을 VRAM에 저장하지 않는다", "Arithmetic Intensity가 증가한다"고 정성적으로 설명합니다.
- 문제·부족한 점:
  - Roofline 챕터인데 Q가 얼마나 줄어드는지 숫자가 없습니다. 예를 들어 N = 8192, FP16이면 Head 하나의 S 행렬만 8192² × 2 B = 128 MiB이고, 표준 구현은 S와 P를 쓰고 읽어 Head당 약 512 MiB를 이동합니다. 반면 Q·K·V·O는 d=128일 때 Head당 각 2 MiB입니다. 이 대비를 보여 주면 "왜 IO-aware인가"가 바로 이해됩니다. 논문의 IO 복잡도 Θ(N²d²/M)(M은 SRAM 크기)도 언급되지 않습니다.
  - Decode에서는 Q 길이가 1이라 FlashAttention이 KV 읽기의 Memory-bound 성격을 바꾸지 못한다는 점(이를 다루는 Flash-Decoding·Split-K)이 빠졌습니다.
  - 2026년 말 기준으로 Hopper용 FlashAttention-3(2024)와 Blackwell용 FlashAttention-4가 쓰이고, PyTorch `scaled_dot_product_attention`이 자동으로 Flash 계열 Kernel을 고른다는 정보가 없습니다. 참고 자료도 FlashAttention-2(2023)에서 멈춥니다.
- 보강 제안: 11.2절에 위 숫자 예를 넣고, "N이 커질수록 표준 구현의 Q는 N²에 비례, FlashAttention은 Q·K·V·O 읽기·쓰기 중심"이라는 비교를 표로 둡니다. Decode에서의 한계를 한 문단으로 덧붙이고 4장으로 연결합니다. Online Softmax는 3장 12.3절에서 다룬다는 Forward Reference를 둡니다. 참고 자료에 FlashAttention-3(arXiv 2407.08608)을 추가합니다.
- 확신도: 높음 (FlashAttention-4의 공개 형태·논문 여부는 중간)

#### [중] [빠진 주제] Kernel Launch Overhead, 작은 Kernel, Wave Quantization 같은 Roofline 밖의 병목이 정량화되지 않음
- 위치: `chapters/01-gpu-roofline.qmd:902` (8.1 끝), `:1012` (8.4), `:1982-1984` (13.6 다이어그램)
- 현재 내용: "Kernel Launch, Synchronization ... 비용도 발생"한다고 나열만 합니다.
- 문제·부족한 점: Decode처럼 작은 Kernel이 수백 개 이어지는 워크로드에서는 Kernel 하나에 수 µs의 Launch·스케줄링 비용이 Roofline 시간보다 클 수 있습니다. 또 Grid의 Block 수가 SM 수의 배수가 아니면 마지막 Wave에서 SM 일부가 놀게 됩니다(예: 132 SM에 133 Block이면 2 Wave가 필요해 효율이 약 50%). 8.4절의 점 C·D가 왜 생기는지 설명할 핵심 원인인데 예가 없습니다.
- 보강 제안: t ≈ t_overhead + max(F/P, Q/BW) 형태의 보정식, "4K 원소 Vector Add는 크기와 무관하게 수 µs"라는 예, Wave Quantization 그림(Block 수에 따른 SM 활용률 막대)을 추가합니다. 13.6절의 CUDA Graph를 이 문제의 해법으로 연결합니다.
- 확신도: 높음 (Launch Overhead의 정확한 µs 값은 환경에 따라 다름)

#### [중] [설명 부족] Latency Hiding에 필요한 Warp 수를 정량적으로 판단할 근거(Little's Law)가 없음
- 위치: `chapters/01-gpu-roofline.qmd:535-570` (4.3 Latency Hiding)
- 현재 내용: "충분한 수의 실행 가능한 Warp가 필요하다"고 설명하고 Occupancy를 정의합니다.
- 문제·부족한 점: "충분한"이 얼마인지 판단할 수 없습니다. 메모리 대역폭을 다 쓰려면 "대역폭 × 지연시간"만큼의 Bytes가 항상 요청 중이어야 한다는 Little's Law를 쓰면 바로 계산할 수 있고, Roofline의 BW 선에 도달하려면 이 조건이 필요하다는 점(8.4절 점 C의 원인)과도 연결됩니다.
- 보강 제안: 필요 In-flight Bytes = BW × Latency 식과 예를 추가합니다. 예: 3.35 TB/s × 약 600 ns ≈ 2 MB를 132 SM으로 나누면 SM당 약 15 KB가 항상 요청 중이어야 하고, Thread 하나가 4 B씩 읽는다면 SM당 약 3,800개 요청이 필요하므로 Occupancy나 ILP(Thread당 여러 Load, Vectorized Load)가 필요하다는 결론을 이끕니다. 2장 4.3절 Occupancy 계산으로 연결합니다.
- 확신도: 중간 (DRAM 지연 수백 ns 범위는 높음, 정확한 값은 세대별로 다름)

#### [중] [설명 부족] 메모리 계층 표에 대역폭·지연 수치가 없고 Host-Device 경로(PCIe)도 빠짐
- 위치: `chapters/01-gpu-roofline.qmd:284-329` (3.1 Memory Hierarchy)
- 현재 내용: 피라미드와 함께 "위쪽으로 갈수록 낮은 지연, 높은 대역폭"이라 쓰고, 표에는 용량과 접근 범위만 있습니다.
- 문제·부족한 점: 수치 없이 방향만 제시해서 "얼마나 차이 나는가"를 알 수 없습니다. 이 챕터가 정량적 판단을 목표로 하고 13.4절에서 Hierarchical Roofline을 언급하므로, 계층별 대역폭 규모가 필요합니다. Host RAM과 GPU 사이 PCIe 대역폭(PCIe 4.0 x16 약 32 GB/s, 5.0 약 64 GB/s 단방향)은 HBM보다 두 자릿수 낮아서, 6장 ZeRO-Offload나 데이터 로딩 병목을 이해하는 기초가 됩니다.
- 보강 제안: 표에 "대략적인 지연(cycle)"과 "대략적인 대역폭" 열을 추가합니다. 예(H100급, 근사): Register 약 1 cycle, Shared Memory·L1 약 20~30 cycle, L2 약 200 cycle, HBM 약 400~600 cycle; HBM 3.35 TB/s, PCIe 5.0 x16 약 64 GB/s. "세대별로 다르므로 규모만 참고"라는 주석을 답니다. NVLink-C2C(Grace Hopper) 같은 예외도 한 줄 언급할 수 있습니다.
- 확신도: 중간

#### [중] [설명 부족] "Sector"라는 용어가 정의 없이 시뮬레이터에 등장하고, Warp 32개 기준 설명이 없음
- 위치: `chapters/01-gpu-roofline.qmd:572-613` (4.4 Memory Coalescing)
- 현재 내용: 시뮬레이터 범례와 카드에 "함께 전송되는 Sector 영역", "접근하는 32B Sector"가 나오지만 본문에서 Sector를 정의하지 않습니다. 시뮬레이터는 Thread 8개만 다룹니다.
- 문제·부족한 점: 독자는 왜 32 B 단위인지, 왜 Stride가 커지면 트래픽이 늘어나는지 계산 원리를 모릅니다. Warp는 32 Thread이므로 FP32 연속 접근이면 128 B = 32 B Sector 4개라는 기본 예가 빠졌습니다.
- 보강 제안: "메모리는 32 B Sector(L2 기준 128 B Cache Line 안에 4개) 단위로 전송된다"는 정의와 "Warp 32 Thread × 4 B = 128 B → Sector 4개, Stride 8이면 Sector 32개로 8배 트래픽"이라는 예를 본문에 추가합니다. 실효 대역폭 = 필요 Bytes / 전송 Bytes라는 효율식도 함께 둡니다. 2장 Memory Coalescing 절로 연결합니다.
- 확신도: 높음

#### [중] [설명 부족] SM의 구체적 수치(최대 Warp 수, Register File 크기 등)가 없어 Occupancy 식을 계산할 수 없음
- 위치: `chapters/01-gpu-roofline.qmd:211-235` (2.2 SM 내부 구조), `:566` (Occupancy 식)
- 현재 내용: SM 구성 요소의 역할만 표로 정리하고, Occupancy 식의 분모 "SM이 지원하는 최대 Warp 수"의 값은 제시하지 않습니다.
- 문제·부족한 점: 3.2절의 "Register를 너무 많이 쓰면 동시에 올라가는 Thread 수가 줄어든다"는 설명도 숫자 없이는 체감되지 않습니다.
- 보강 제안: 대표 세대 하나(예: H100 SM)의 수치 표를 추가합니다. 최대 64 Warp(2,048 Thread), Register File 256 KB(65,536개 32-bit Register), L1·Shared Memory 합산 256 KB(Shared 최대 228 KB), Tensor Core 4개, FP32 Lane 128개. 그리고 "Thread당 Register 64개 → 65,536/64 = 1,024 Thread = 32 Warp → Occupancy 50%" 계산 예를 4.3절에 넣습니다. 2장 4.3절 Occupancy 계산기와 연결합니다.
- 확신도: 높음 (H100 SM 수치)

#### [중] [빠진 주제] Arithmetic Intensity의 "Byte"가 어느 메모리 계층 기준인지에 따라 Roofline이 여러 개라는 점(Hierarchical Roofline)이 이름만 나옴
- 위치: `chapters/01-gpu-roofline.qmd:754` (7절 "VRAM과 On-chip 영역 사이"), `:1953` (13.4)
- 현재 내용: 7절에서 VRAM 기준이라고 밝히고, 13.4절에서 "Hierarchical Roofline 분석도 지원한다"고만 씁니다.
- 문제·부족한 점: Tiling이 하는 일은 결국 "DRAM 기준 I는 높이고, Shared Memory 기준 I의 부담은 On-chip이 감당하게 하는 것"인데, 계층별 Roofline 개념 없이는 9절의 Register Tiling, 12.5절의 L2 효과, 13.4절의 L1/L2 Hit Rate가 하나의 틀로 묶이지 않습니다.
- 보강 제안: 8절 끝이나 13.4절에 짧은 소절을 추가합니다. 같은 Kernel이 DRAM·L2·L1/SMEM 기준으로 서로 다른 I를 갖고, 각 계층마다 대역폭 선이 하나씩 그어진 다중 Roofline 그림(Nsight Compute 화면 형태)을 보여 줍니다. 시뮬레이터로 만든다면 DRAM/L2 대역폭을 각각 입력하고 Kernel의 DRAM Bytes와 L2 Bytes를 넣어 어느 선이 상한을 정하는지 보여 줄 수 있습니다.
- 확신도: 높음

#### [하] [사실 오류] "Block은 일반적으로 하나의 SM에 배정"의 "일반적으로"가 부정확함
- 위치: `chapters/01-gpu-roofline.qmd:440`, `:449` (4.1)
- 현재 내용: "Block은 일반적으로 하나의 SM에 배정되고"
- 문제·부족한 점: Thread Block은 항상 정확히 하나의 SM에서 실행되며 여러 SM에 걸치지 않습니다. "일반적으로"라는 단서는 예외가 있는 것처럼 읽힙니다. Hopper의 Thread Block Cluster는 여러 Block을 여러 SM에 배치하지만, Block 하나는 여전히 SM 하나에 있습니다.
- 보강 제안: "Block 하나는 반드시 하나의 SM에서 실행되며, 실행 도중 다른 SM으로 옮겨지지 않는다"로 고치고, Shared Memory가 Block 범위인 이유가 여기에 있다는 연결을 덧붙입니다. Cluster는 2장에서 다룬다는 Forward Reference를 둘 수 있습니다.
- 확신도: 높음

#### [하] [설명 부족] Warp Divergence가 Warp 경계에 맞춘 분기에서는 생기지 않는다는 점이 빠짐
- 위치: `chapters/01-gpu-roofline.qmd:487-533` (4.2 SIMT)
- 현재 내용: `threadIdx.x % 2` 분기로 활성 Lane 50%를 보여 줍니다.
- 문제·부족한 점: Divergence는 같은 Warp 안에서만 비용이 생긴다는 점을 명시하지 않아, 독자는 "GPU에서는 분기 자체가 나쁘다"로 일반화할 수 있습니다.
- 보강 제안: 시뮬레이터에 세 번째 패턴 `(threadIdx.x / 32) % 2`(Warp 단위 분기)를 추가해 활성 Lane 100%를 보여 주고, "같은 Warp 안의 Thread가 같은 경로를 따르면 비용이 없다"는 문장을 넣습니다. Volta 이후 Independent Thread Scheduling으로 Warp 내부 Thread가 독립적인 Program Counter를 갖지만 분기 경로는 여전히 직렬화된다는 점도 한 줄 덧붙일 수 있습니다.
- 확신도: 높음

#### [하] [예시·실습 보강] 벤치마크 함수의 Warmup 이유와 측정 재현성 주의 사항이 부족함
- 위치: `chapters/01-gpu-roofline.qmd:1587-1609` (12.2)
- 현재 내용: "Warmup은 초기 CUDA Context 생성, 라이브러리 초기화 등의 영향을 줄이기 위해 수행한다."
- 문제·부족한 점: GPU Clock이 Boost 상태로 올라가는 시간, cuBLAS의 알고리즘 선택(Heuristic) 같은 요인이 빠졌습니다. 또 반복 실행 시 L2에 데이터가 남는 문제(앞의 실험 C 항목 참조)와 측정마다 편차가 있다는 점(평균만 내고 분산·중앙값을 보지 않음)을 알리지 않습니다.
- 보강 제안: Warmup 이유에 Clock 상승과 cuBLAS 알고리즘 선택을 추가하고, 재현성 체크리스트(Clock 고정 `nvidia-smi -lgc`, 다른 프로세스 확인, 중앙값 사용, L2 비우기, `triton.testing.do_bench` 활용)를 짧게 둡니다.
- 확신도: 높음

#### [하] [독자 관점] 이해도 확인 문제에 계산형 문제가 적고 Tiling·Decode 일반식을 묻는 문제가 없음
- 위치: `chapters/01-gpu-roofline.qmd:2012-2128` (14. 이해도 확인)
- 현재 내용: 8문제 중 계산형은 Q2·Q3(Ridge Point, 성능 상한) 두 개이고, 나머지는 개념 선택형입니다. 모든 정답은 본문으로 뒷받침됩니다.
- 문제·부족한 점: 챕터의 목표인 "정량적 판단"을 확인하는 문제로는 부족합니다. 7절의 GEMV/GEMM I 계산, 10.2절의 Tokens/s 상한 계산, 9.3절 Tiling 효과를 묻는 문제가 없습니다.
- 보강 제안: 예시 문제 세 개를 추가합니다. (1) "13B 모델을 INT4로, 2 TB/s GPU에서 Batch 1로 Decode할 때 Tokens/s 상한은?"(약 308). (2) "FP16 Ridge Point가 300인 GPU에서 Weight-only INT4 Decode가 Compute-bound로 바뀌는 Batch Size는?"(B* = 300×0.5/2 = 75, 첫 번째 상 항목의 식을 본문에 넣은 뒤에만 출제 가능). (3) "FP32 16×16 Tiling의 I_tile은 가상 GPU FP32 Ridge Point보다 높은가?"(4 < 35, Memory-bound).
- 확신도: 높음

#### [하] [챕터 간 연결] 13.7절 분산 확장과 도입 질문 "GPU를 추가했는데 왜 선형적으로 빨라지지 않을까?"의 연결이 약함
- 위치: `chapters/01-gpu-roofline.qmd:1996-2010` (13.7), 도입 질문 `:18`
- 현재 내용: t ≥ max(t_compute, t_memory, t_communication)을 제시하고 "8배의 성능을 얻을 수 없다"고만 씁니다.
- 문제·부족한 점: 도입 질문에 대한 답이 이 짧은 문단뿐입니다. 5장 Part 15(분산 Roofline Model, Communication Intensity)와 10장 Part 11(MFU와 Scaling Efficiency)이 이 질문을 정식으로 다루는데 Forward Reference가 없습니다. 또 MoE는 Batch가 커지면 활성화되는 Expert가 늘어 가중치 트래픽도 늘어난다는 점(10.2절의 "Dense Model" 가정이 깨지는 경우)도 9장과 연결할 수 있습니다.
- 보강 제안: 13.7절에 "통신량 대비 FLOPs(Communication Intensity)"라는 이름만 소개하고 5장 Part 15, 10장 Part 11로 연결합니다. 10.2절 "Dense Model" 가정 옆에 "MoE는 9장에서 다룬다"는 한 줄을 둡니다. 도입 질문 목록 옆에 각 질문을 다루는 절 번호를 적어 두면 독자가 답을 찾기 쉽습니다.
- 확신도: 높음

#### [하] [사실 오류] Profiling 도구 표의 "Triton Profiler"가 실제 도구 이름이 아님
- 위치: `chapters/01-gpu-roofline.qmd:1842` (13.1 Profiling 도구)
- 현재 내용: "Triton Profiler | Triton Kernel 성능 분석"
- 문제·부족한 점: Triton에 포함된 Profiler의 이름은 Proton입니다. "Triton Profiler"로는 검색해도 찾기 어렵습니다.
- 보강 제안: "Proton (Triton 내장 Profiler)"로 표기합니다.
- 확신도: 중간

#### [하] [빠진 주제] 추가 학습 자료에 Roofline을 LLM에 적용한 대표 자료가 없음
- 위치: `chapters/01-gpu-roofline.qmd:2187-2212` (16. 추가 학습 자료)
- 현재 내용: Roofline 원논문(2009), FlashAttention 1·2, NVIDIA 문서, Triton, CUTLASS, GPU MODE를 소개합니다.
- 문제·부족한 점: 이 챕터 10절과 가장 가까운 내용(LLM 추론·학습에 Roofline을 적용하는 방법)을 다루는 자료가 없습니다.
- 보강 제안: Horace He의 블로그 글 "Making Deep Learning Go Brrrr From First Principles"(Compute·Memory·Overhead 3분류, 앞의 Launch Overhead 항목과 직결), Google DeepMind의 "How to Scale Your Model"(2025, Roofline과 LLM 추론·학습 계산을 체계적으로 다룸), FlashAttention-3(2024)를 추가합니다.
- 확신도: 높음

## Chapter 2 보강 분석

### 요약

- 이 챕터는 Ampere(RTX 3090)를 기준으로 Coalescing, Bank Conflict, Tiling, Pipelining, Triton을 고르게 다루지만, 각 개념을 실제 GEMM 성능 수치로 이어 주는 계산 예시가 부족합니다. 특히 7.2절의 Tile Arithmetic Intensity가 Chapter 1의 Ridge Point(140 FLOP/B)보다 낮게 나오는데, 이 모순을 L2 Cache가 메워 준다는 설명이 없어서 독자가 GEMM을 Memory-bound로 오해할 수 있습니다.
- Wave Quantization, Decode GEMM(M=1)의 GEMV 특성과 Split-K처럼 서빙 Workload에서 Tile을 고르는 핵심 근거가 빠져 있습니다. 14.2절 Auto-tuning 시뮬레이터의 가상 측정값은 Roofline 하한을 10배 이상 위반합니다.
- 2026년 말 기준 주력 GPU인 Hopper·Blackwell의 프로그래밍 모델(WGMMA, TMA, Warp Specialization, TMEM, `sm_90a`)은 이름만 나오고 정의가 없습니다. Chapter 9는 이 용어들을 이미 설명된 것으로 가정하고 사용합니다.
- 다단계 Pipelining이 필요한 이유(Latency와 Bandwidth 구분), TTGIR Layout 해석, Profiling의 Stall 원인처럼 "왜"에 답하지 않는 지점이 여러 군데 있습니다.

### 발견 사항

#### [반영함] [상] [설명 부족] Block Tile의 Arithmetic Intensity가 Ridge Point보다 낮다는 모순을 설명하지 않음

- 위치: `chapters/02-cuda-triton.qmd:945-969` (7.2 일반적인 Block Tile의 연산 집약도), `chapters/02-cuda-triton.qmd:1789-1841` (12.3 L2 Cache를 고려한 Program Scheduling)
- 현재 내용: $I_{\text{tile}}=2B_MB_N/(b(B_M+B_N))$를 유도하고 "입력 데이터의 재사용률은 주로 $B_M,B_N$에 의해 결정된다"고 마무리합니다. 7.4절 계산기는 BM=BN=64, FP16에서 32 FLOP/B를 표시합니다.
- 문제·부족한 점: Chapter 1(`01-gpu-roofline.qmd:968`)의 가상 GPU Ridge Point는 140 FLOP/B입니다. 7.2절 식을 적용하면 64×64 Tile은 32 FLOP/B, 128×128은 64 FLOP/B, 256×128도 약 85 FLOP/B로 모두 Ridge Point보다 낮습니다. 독자는 "대형 GEMM은 Compute-bound"라는 Chapter 1의 결론과 충돌한다고 느끼지만, 본문은 이 차이를 해소하지 않습니다. 실제로는 이 Intensity가 L2→Shared Memory 경로 기준이고, 같은 A 행·B 열 Tile을 읽는 다른 Block들이 L2에서 Hit하기 때문에 DRAM 기준 Intensity는 훨씬 높아집니다. 12.3절이 바로 그 장치(Grouped Ordering)인데 7.2절과 연결되지 않습니다. 또한 7.2절 식은 $B_M=B_N=B_K=T$일 때 Chapter 1의 $I=T/b$(`01-gpu-roofline.qmd:1192`)와 같아진다는 연결도 빠져 있습니다.
- 보강 제안: 7.2절 끝에 다음 계산을 추가합니다. (1) 4096³ FP16 GEMM의 이상적 Intensity $2\cdot4096^3/(2\cdot3\cdot4096^2)\approx1365$ FLOP/B, (2) 128×128 Tile의 Tile Intensity 64 FLOP/B, (3) 두 값의 차이를 L2 재사용이 메운다는 설명. "Hierarchical Roofline"(DRAM·L2·Shared Memory 대역폭별로 지붕이 따로 있다는 모델)을 한 문단으로 소개하고, 12.3절에서 "7.2절에서 남긴 질문의 답"이라고 되짚으면 두 절이 이어집니다. Chapter 1의 $T/b$ 식이 특수한 경우라는 한 줄도 넣습니다.
- 확신도: 높음

#### [반영함] [상] [설명 부족] Decode(M=1) GEMM이 GEMV가 되는 이유와 Split-K가 빠짐

- 위치: `chapters/02-cuda-triton.qmd:2039-2048` (14.1 Decode·Prefill Shape 표), `chapters/02-cuda-triton.qmd:2326-2367` (16.1 성능 비교 실험)
- 현재 내용: "Single Decode에 적합한 Tile과 대형 GEMM에 적합한 Tile은 다를 수밖에 없다"고만 씁니다. 16.1절 벤치마크는 M=1부터 4096까지 TFLOPS만 출력합니다.
- 문제·부족한 점: "다를 수밖에 없는" 이유가 빠져 있습니다. M=1이면 Intensity가 약 $2M/b=1$ FLOP/B로 완전한 Memory-bound이고, 실행 시간은 가중치 4096×4096×2 B = 33.5 MB를 읽는 시간(1 TB/s 기준 약 34 μs)으로 정해집니다. M=32도 Intensity가 약 32 FLOP/B라 여전히 Memory-bound이므로 시간이 거의 같습니다. 또한 BM=64 Tile로 M=1을 처리하면 행의 63/64가 Mask로 버려지고(MMA의 최소 m=16 기준으로도 15/16), Grid가 `cdiv(4096, 64)=64`개 Block뿐이라 82개 SM 중 18개가 놉니다. 이 때문에 실무에서는 K 차원을 나누는 Split-K, Stream-K, 전용 GEMV Kernel을 씁니다. 16.1절에서 M=1의 TFLOPS 수치는 의미가 거의 없고, 유효 대역폭(GB/s)으로 봐야 한다는 안내도 없습니다.
- 보강 제안: 14.1절 표에 "Intensity(FP16)"와 "병목" 열을 추가합니다(M=1: 약 1, M=32: 약 32, M=2048: 약 1000, Memory/Memory/Compute). Split-K의 원리(K를 S조각으로 나눠 Block 수를 S배 늘리고 마지막에 부분합을 더함)와 비용(부분합 쓰기·Reduction)을 한 소절로 추가합니다. 16.1절 코드는 `bytes = 2*(M*K + K*N + M*N)`로 GB/s도 출력하게 바꾸고, "작은 M은 GB/s로, 큰 M은 TFLOPS로 해석한다"는 해석 가이드를 붙입니다. Chapter 7의 "Batch Size가 작으면 GEMM은 GEMV에 가까워진다"(`07-tensor-parallelism.qmd:2138`)와 연결합니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] Wave Quantization과 Tail Effect가 없음

- 위치: `chapters/02-cuda-triton.qmd:428-472` (4.1 Thread와 CUDA Core 대응), `chapters/02-cuda-triton.qmd:1053-1057` (7.4 Tile Size의 Trade-off), `chapters/02-cuda-triton.qmd:2412` (16.3 "SM별 작업량 불균형")
- 현재 내용: Block이 SM에 배치된다는 그림과 "입력 행렬이 작으면 충분한 Block을 생성하지 못해 GPU의 일부 SM이 놀 수도 있다"는 문장만 있습니다. Chapter 1에도 "Wave"라는 개념은 없습니다.
- 문제·부족한 점: Block은 한 SM에 배치되면 끝날 때까지 이동하지 않으므로, 전체 Block 수를 "SM 수 × SM당 상주 Block 수"로 나눈 Wave 수가 정수가 아니면 마지막 Wave에서 SM 일부가 놉니다. Tile 선택에서 Occupancy만큼 중요한 요인인데 설명이 없어 7.4절의 "SM이 놀 수도 있다"와 16.3절의 "작업량 불균형"이 근거 없는 주장으로 남습니다.
- 보강 제안: 4.1절 뒤에 Wave 정의와 다음 계산 예시를 넣습니다. RTX 3090(82 SM), SM당 1 Block 상주 가정에서 4096×4096 출력을 128×128 Tile로 나누면 1,024 Block → 12.49 Wave → 13 Wave가 필요하고 마지막 Wave는 40/82만 사용하므로 효율은 약 96%입니다. M=2048이면 512 Block → 6.24 Wave → 7 Wave로 효율 약 89%입니다. 7.4절 계산기에 M·N·SM 수 입력을 추가해 Block 수, Wave 수, 마지막 Wave 활용률을 보여 주는 시뮬레이터를 권합니다. Persistent Kernel(SM 수만큼만 Block을 띄우고 Tile을 순회)과 Stream-K를 해결책으로 이름과 한 줄 원리를 함께 소개합니다.
- 확신도: 높음

#### [반영함] [상] [사실 오류·오래된 정보 의심] Auto-tuning 시뮬레이터의 가상 측정값이 Roofline 하한을 위반함

- 위치: `chapters/02-cuda-triton.qmd:2058-2091` (14.2 Auto-tuning 동작 시뮬레이션, 측정값 2077-2081줄)
- 현재 내용: "설명용 가상 Benchmark 데이터"라고 밝히고 M=1에 15~24 μs, M=2048에 41~95 μs를 표시합니다. 14.1절 표에 따르면 N=K=4096입니다.
- 문제·부족한 점: M=2048, N=K=4096의 연산량은 $2\cdot2048\cdot4096^2\approx68.7$ GFLOP입니다. 41 μs면 약 1,680 TFLOPS가 되어 Chapter 1의 가상 GPU(140 TFLOPS)보다 12배, B200의 Dense FP16 성능보다도 높습니다. M=1도 가중치 33.5 MB를 읽어야 하므로 1 TB/s 기준 하한이 약 34 μs인데 15 μs로 표시됩니다. "가상"이라고 밝혀도, 독자가 Chapter 1에서 배운 하한 계산을 적용하는 순간 모순이 드러나 시뮬레이터 신뢰도가 떨어집니다.
- 보강 제안: Chapter 1의 가상 GPU(140 TFLOPS, 1 TB/s)로 Roofline 하한을 계산한 뒤 Config별 효율(예: 40~85%)을 곱해 시간을 만듭니다. 그러면 M=1은 약 40~80 μs, M=2048은 약 0.6~1.2 ms 범위가 됩니다. 단위를 상대 시간(가장 빠른 Config 대비 배수)으로 바꾸는 방법도 있습니다. 시뮬레이터 카드에 "Roofline 하한"과 "하한 대비 효율"을 같이 보여 주면 14.1절과 Chapter 1이 연결됩니다.
- 확신도: 높음 (산술 계산)

#### [반영함] [상] [빠진 주제] Hopper·Blackwell 프로그래밍 모델(WGMMA, TMA, Warp Specialization, TMEM)이 이름만 나옴

- 위치: `chapters/02-cuda-triton.qmd:1231-1247` (8.5 GPU 세대별 Tensor Core 프로그래밍 방식), `chapters/02-cuda-triton.qmd:1341-1345` (9.3 Double Buffering), `chapters/02-cuda-triton.qmd:2715-2717` (FlashAttention-3 참고 문헌)
- 현재 내용: 표에 WGMMA("Warp Group 단위 행렬 연산"), TMA("하드웨어 기반 Tensor 데이터 이동"), `tcgen05`("새로운 Tensor Core 명령어 및 Tensor Memory 활용")를 한 줄씩 나열합니다. Warp Specialization은 참고 문헌 설명에만 나옵니다.
- 문제·부족한 점: 2026년 말 학습·서빙의 주력은 H100/H200/B200/B300인데, 본문의 실행 모델은 Ampere의 `mma.sync` + `cp.async`에서 멈춥니다. Chapter 9(`09-expert-parallelism.qmd:835`)는 "Persistent CTA Scheduling, Tensor Core MMA, TMA, Warp Specialization"을 설명 없이 사용하므로 이 챕터에서 정의해야 합니다. 또한 소비자용 Blackwell(RTX 50 시리즈, `sm_120`)에는 `tcgen05`와 TMEM이 없고 확장된 `mma.sync`를 쓴다는 점, `wgmma`와 `tcgen05`는 `sm_90a`·`sm_100a`처럼 "a" 접미사가 붙은 아키텍처 전용 Target으로만 컴파일된다는 점도 없습니다.
- 보강 제안: 8.6절 "Hopper 이후의 비동기 Tensor Core"를 신설해 다음을 정리합니다. (1) WGMMA: 연속된 4개 Warp(128 Thread)가 함께 발행하고, B(선택적으로 A)를 Shared Memory Descriptor로 직접 읽으며, 비동기라 `wgmma.fence`/`commit_group`/`wait_group`으로 동기화합니다. Shape는 m64nNk16입니다. (2) TMA: Thread 하나가 Tensor Map(차원·Stride·Tile 크기·Swizzle 모드)을 넘겨 Tile 전체를 복사하고, 완료는 `mbarrier`의 Transaction Count로 알립니다. (3) Thread Block Cluster와 Distributed Shared Memory, TMA Multicast. (4) Warp Specialization: Producer Warp(TMA 발행)와 Consumer Warpgroup(WGMMA)을 나누고 `setmaxnreg`로 Register를 재분배합니다. (5) Blackwell `tcgen05`: 단일 Thread가 MMA를 발행하고 Accumulator가 Register가 아닌 TMEM(SM당 256 KB)에 있으며, 2-CTA MMA와 Block-scaled FP4/FP6/FP8을 지원합니다. 세대별로 "누가 발행하고, 피연산자가 어디 있고, Accumulator가 어디 있는지"를 비교하는 표 하나가 가장 효과적입니다. Triton에서도 Tensor Descriptor(`tl.make_tensor_descriptor`)와 Warp Specialization 옵션으로 이 기능을 쓸 수 있다는 점을 덧붙입니다.
- 확신도: 높음 (Hopper·Blackwell 기능 정의), 중간 (`sm_120`의 `tcgen05` 미지원, Triton API 이름)

#### [중] [설명 부족] Pipeline Stage가 2개보다 많이 필요한 이유를 설명하지 않음

- 위치: `chapters/02-cuda-triton.qmd:1249-1349` (9. Instruction Pipelining과 Double Buffering), `chapters/02-cuda-triton.qmd:1031` (7.4 계산기 Stages 1~5), `chapters/02-cuda-triton.qmd:2110-2119` (Auto-tuning Config의 `num_stages=3`)
- 현재 내용: 9.2절 모델은 Load Time L과 Compute Time C 하나씩으로 시간을 계산하고, 9.3절은 Buffer 2개(Double Buffering)를 설명합니다. 그런데 계산기와 Auto-tuning 예시는 3~5 Stage를 씁니다.
- 문제·부족한 점: 9.2절 모델에서는 Buffer 2개면 항상 $L+C+(N-1)\max(L,C)$를 달성하므로, 독자는 Stage를 3 이상 늘릴 이유를 찾을 수 없습니다. 실제 이유는 Load의 Latency(DRAM 왕복 수백~천 Cycle)가 Load의 처리 시간(대역폭 점유 시간)보다 훨씬 길어서, Compute 하나가 끝나기 전에 여러 Tile의 Load를 미리 발행해 두어야 하기 때문입니다. 대략 $S \ge \lceil \text{Latency}/C \rceil + 1$입니다. 현재 모델은 Latency와 Bandwidth를 하나의 L로 섞고 있습니다. 또한 9.2절의 "Roofline Model의 시간 하한과 연결된다"는 문장도 $N\max(L,C)=\max(\sum\text{Load},\sum\text{Compute})$가 $\max(Q/BW, F/P)$에 대응한다는 한 줄이 없어 연결이 드러나지 않습니다.
- 보강 제안: 9.1절 시뮬레이터를 "Load Latency", "Load 처리 시간", "Stage 수" 세 입력으로 확장해 Stage가 부족하면 Compute Lane에 공백이 생기는 모습을 보여 줍니다. `cp.async`의 `commit_group`/`wait_group` 패턴을 짧은 코드로 보여 주고, Triton의 `num_stages`가 Loop 안의 `tl.load`를 몇 Iteration 앞서 발행하는 Software Pipelining이라는 점을 명시합니다.
- 확신도: 높음

#### [중] [설명 부족] Shared Memory Transpose 코드의 핵심 논리가 설명되지 않음

- 위치: `chapters/02-cuda-triton.qmd:800-927` (6.4 Matrix Transpose와 Padding)
- 현재 내용: Bank 번호 수식과 Padding 그림 다음에 전체 Transpose Kernel이 바로 나오고, "Coalescing과 Bank Conflict를 함께 고려한 코드다"로 끝납니다.
- 문제·부족한 점: (1) 왜 Transpose에 Shared Memory가 필요한지(Naive Transpose는 읽기와 쓰기 중 하나가 반드시 Stride 접근이 되어 5.1절의 12.5% 효율 문제가 생김)를 먼저 보여 주지 않습니다. 18절 실습 목록에는 `transpose_naive.cu`가 있지만 본문에는 Naive 코드가 없습니다. (2) 쓰기 단계에서 `x`, `y`를 `blockIdx.y`, `blockIdx.x`로 바꿔 계산하는 이유, `tile[threadIdx.x][threadIdx.y + j]`처럼 인덱스를 뒤집어 읽는 이유가 설명되지 않습니다. (3) `block(32, 8)`과 `ROWS` Loop로 Thread 하나가 4개 원소를 처리하는 구조(32×32 Tile을 256 Thread로 처리)가 설명되지 않습니다. (4) Bank Conflict가 정확히 어느 줄(Shared Memory 읽기)에서 생기는지 코드와 수식이 연결되지 않습니다.
- 보강 제안: Naive Transpose 코드 3~4줄과 그 Sector 효율(쓰기 12.5%)을 먼저 제시하고, "Global은 행 방향으로 읽고 쓰고, 방향 전환은 Shared Memory 안에서 한다"는 전략을 그림으로 보여 줍니다. 코드의 각 단계에 Warp 하나(같은 `threadIdx.y`, `threadIdx.x`=0..31)가 어떤 주소에 접근하는지 표로 정리하고, 읽기 단계 `tile[threadIdx.x][...]`가 6.4절의 $(32t+j)\bmod32$ 식에 해당한다고 명시합니다. 실습용으로 Naive/Shared/Padded 세 버전의 예상 유효 대역폭을 비교하는 표를 추가합니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터 보강] TTGIR Blocked Layout 예시를 실제 원소 배치로 풀어 주지 않음

- 위치: `chapters/02-cuda-triton.qmd:1423-1443` (10.3 Triton Compilation Pipeline), `chapters/02-cuda-triton.qmd:1402-1408` (10.2 BLOCK_SIZE와 num_warps)
- 현재 내용: `sizePerThread=[1,4], threadsPerWarp=[4,8], warpsPerCTA=[4,1], order=[1,0]`을 제시하고 각 필드가 무엇을 "표현한다"고만 나열합니다.
- 문제·부족한 점: 독자가 이 Layout이 실제로 어떤 Tile을 덮는지 계산하지 못합니다. 이 Layout은 행 1×4×4=16, 열 4×8×1=32로 16×32 Tile을 한 번에 덮고, 더 큰 Tensor는 이 패턴을 반복합니다. Thread 하나가 한 행에서 연속된 4개 원소를 가지므로 FP32라면 128-bit Vectorized Load(`LDG.E.128`)가 생성됩니다. 이 연결이 5.1절 Coalescing과 10.2절의 "1,024 원소를 128 Thread가 분담"(Thread당 8원소)을 설명하는 핵심인데 빠져 있습니다. `#mma`, `#dot_op`, `#shared`(Swizzle 포함) 같은 다른 Layout과, Layout 사이 변환(`convert_layout`)이 Shared Memory 왕복 비용을 낳는다는 점도 없어서 13.5절의 "비효율적인 Layout 변환"이 무엇인지 알 수 없습니다.
- 보강 제안: Layout 네 값을 입력받아 Tensor 격자에 Thread ID·Warp ID를 색으로 칠하는 시뮬레이터를 추가합니다. 위 예시의 계산 과정을 본문에 적고, 5.1절에 Vectorized Load(`float4`)를 한 소절로 추가해 이 Layout과 연결합니다. 최신 Triton이 Layout을 Linear Layout으로 통일해 표현한다는 점은 참고로 한 줄 언급합니다.
- 확신도: 높음 (계산), 중간 (Linear Layout 언급)

#### [중] [설명 부족] Occupancy 계산기와 본문의 정의·제약이 어긋남

- 위치: `chapters/02-cuda-triton.qmd:527-592` (4.3 Occupancy의 수학적 계산), `chapters/02-cuda-triton.qmd:2741` (20절 Occupancy 식)
- 현재 내용: 4.3절은 $B_{\text{resident}}$ 식만 제시하고, Occupancy = Resident Warps / Maximum Warps 식은 20절 핵심 정리에서 처음 나옵니다. 계산기는 Shared Memory 100 KiB를 Block 사용량으로 단순히 나눕니다.
- 문제·부족한 점: (1) $B_{\text{resident}}$에서 Occupancy로 넘어가는 식이 본문에 없습니다(Chapter 1 `01-gpu-roofline.qmd:566`에 정의가 있으니 참조라도 필요합니다). (2) Compute Capability 8.x부터 Block마다 Shared Memory 1 KB를 시스템이 예약하므로, 16 KiB Block은 계산기의 6개가 아니라 floor(100/17)=5개가 상주합니다. (3) Block당 48 KB를 넘는 Shared Memory는 Dynamic Shared Memory와 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`로 명시적으로 허용해야 한다는 실무 제약이 없습니다. (4) 1024 Thread × 255 Register처럼 Register 제한이 0 Block이 되면 Kernel Launch 자체가 실패("too many resources requested for launch")하는데, 계산기는 0%만 표시합니다. (5) Register는 Warp 단위로 256개씩 할당되는 등 할당 단위가 있다는 점이 캡션에만 있습니다. (6) Theoretical Occupancy와 Achieved Occupancy의 차이가 이 절에 없습니다. (7) "Register를 강제로 줄이면"이라고 하지만 그 수단(`__launch_bounds__`, `-maxrregcount`)이 나오지 않습니다.
- 보강 제안: 4.3절에 Occupancy 식과 256 Thread·64 Register 예시 계산(Register 제한 4 Block → 32 Warp / 48 Warp = 66.7%)을 본문으로 넣습니다. 계산기에 1 KB 예약을 반영하고 0 Block일 때 "Launch 불가"를 표시합니다. `__launch_bounds__`와 `-maxrregcount`, 48 KB Opt-in을 짧게 소개합니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터 보강] Warp Scheduling 시뮬레이터가 고정되어 있어 Latency Hiding 조건을 보여 주지 못함

- 위치: `chapters/02-cuda-triton.qmd:487-525` (4.2 Warp Scheduling 예시)
- 현재 내용: Warp 4개, Latency 3 Cycle로 고정한 그림을 보여 주고 "Eligible Warp가 충분한지 확인해야 한다"고 씁니다.
- 문제·부족한 점: 이 그림은 Warp 수가 정확히 Latency+1이라 Stall이 전혀 없는 경우만 보여 줍니다. "충분한"이 얼마인지 계산하는 방법(Little's Law: 필요한 Warp 수 ≈ Latency × Cycle당 발행 수 ÷ Warp당 독립 명령어 수)이 없습니다. 또한 Occupancy 대신 ILP(Thread 하나가 독립 명령어를 여러 개 발행)로도 Latency를 숨길 수 있다는 점이 4.3절 Register 논의와 연결되지 않습니다.
- 보강 제안: 시뮬레이터에 Warp 수, Latency, Warp당 연속 발행 가능한 독립 명령어 수(ILP) 입력을 추가하고 "Issue Slot 활용률"을 카드로 표시합니다. 본문에 Little's Law 한 줄과 예시(Latency 400 Cycle, ILP 4라면 Scheduler당 약 100 Warp가 필요하지만 실제 상한은 12 Warp이므로 ILP와 Tiling이 필요함)를 추가합니다. Volkov의 "Better Performance at Lower Occupancy"(2010)를 참고 문헌으로 넣습니다.
- 확신도: 높음

#### [중] [빠진 주제] Swizzling과 FP16·128-bit 접근에서의 Bank 분석이 없음

- 위치: `chapters/02-cuda-triton.qmd:715-798` (6.1~6.3 Bank Conflict), `chapters/02-cuda-triton.qmd:927` ("Swizzling을 이용해…"), `chapters/02-cuda-triton.qmd:2406` (16.3 표의 "Padding, Swizzling")
- 현재 내용: 모든 분석이 FP32 Word 하나씩 읽는 경우이고, Swizzling은 이름만 두 번 나옵니다.
- 문제·부족한 점: 이 챕터의 GEMM은 FP16 입력인데, FP16은 4 Byte Bank 하나에 원소 2개가 들어가므로 $\operatorname{bank}(i)=\lfloor i/2\rfloor \bmod 32$가 됩니다. 실제 Kernel은 `ldmatrix`나 128-bit 접근(Thread당 16 B)을 쓰고, 이때 Warp 요청이 여러 Phase로 나뉘어 처리되므로 Conflict 분석이 달라집니다. 또한 `ldmatrix`, WGMMA, TMA는 Padding된 Layout을 쓰기 어렵고 XOR Swizzle(예: 열 Chunk 번호를 `col ^ (row % 8)`로 바꿈)을 사용합니다. TMA의 32B/64B/128B Swizzle 모드가 그 예입니다. Padding만 배우고 넘어가면 현대 GEMM Kernel의 Shared Memory 배치를 이해할 수 없습니다.
- 보강 제안: 6.5절 "XOR Swizzling"을 추가해 8×8 Chunk 격자에서 `chunk' = chunk ^ (row % 8)`가 행 방향 쓰기와 열 방향 읽기를 모두 Conflict 없이 만든다는 것을 그림으로 보여 줍니다. 기존 6.4절 시뮬레이터에 "Padding / XOR Swizzle" 선택지를 추가하면 좋습니다. FP16 원소 기준 Bank 식과 128-bit 접근 시 Phase 단위 분석을 짧게 덧붙입니다.
- 확신도: 높음 (Swizzle 원리), 중간 (128-bit 접근의 Phase 세부)

#### [중] [설명 부족] FP32 Accumulation이 필요한 이유를 수치로 보여 주지 않고, 형식별 범위·정밀도 해석이 없음

- 위치: `chapters/02-cuda-triton.qmd:1208-1229` (8.4 FP16 입력인데 FP32 Accumulation을 하는 이유)
- 현재 내용: "낮은 정밀도로 누적하면 반복되는 반올림 과정에서 오차가 커질 수 있다"와 형식별 Bit 수 표를 제시합니다.
- 문제·부족한 점: 오차가 "얼마나" 커지는지 예시가 없습니다. FP16은 Fraction이 10 bit이므로 2048 이상에서 표현 간격이 2가 되어, 1보다 작은 값을 더해도 합이 변하지 않습니다(K=4096, 곱이 평균 1이면 합이 2048 근처에서 멈춤). BF16은 Fraction 7 bit라 256에서 이미 간격이 2가 되어 누적에는 더 나쁩니다. 표에도 최대값(FP16 65,504, BF16 약 3.4×10³⁸, E4M3 448, E5M2 57,344)과 Machine Epsilon(FP16 약 9.8×10⁻⁴, BF16 약 7.8×10⁻³)이 없어서, 학습에 BF16을 쓰는 이유(Range가 FP32와 같아 Loss Scaling이 필요 없음)를 독자가 표에서 읽어 낼 수 없습니다.
- 보강 제안: "K개의 값을 FP16/BF16/FP32로 누적"하는 작은 시뮬레이터나 PyTorch 코드(`torch.ones(4096, dtype=torch.float16).cumsum(0)`이 2048에서 멈추는 것 확인)를 추가합니다. 형식 표에 최대값, Epsilon, 주 용도 열을 추가합니다.
- 확신도: 높음

#### [중] [빠진 주제] FP8 Scaling, MX 형식, NVFP4 등 2026년 기준 저정밀도 연산이 빠짐

- 위치: `chapters/02-cuda-triton.qmd:1218-1229` (8.4 형식 표와 RTX 3090 FP8 미지원 문장)
- 현재 내용: FP8 E4M3/E5M2의 Bit 구성까지만 있고, "RTX 3090은 H100과 같은 Native FP8을 지원하지 않는다"로 끝납니다.
- 문제·부족한 점: FP8은 범위가 좁아 Per-tensor 또는 Block 단위 Scale Factor가 반드시 필요한데, 그 개념이 없습니다. Blackwell은 OCP MX 형식(MXFP8/MXFP6/MXFP4: 32개 원소마다 E8M0 Scale 하나)과 NVFP4(16개 원소마다 E4M3 Scale + Tensor 단위 FP32 Scale)를 Tensor Core에서 직접 지원하며, 2026년 서빙·학습의 주요 화제입니다. 또한 Hopper의 FP8 Tensor Core 누적은 완전한 FP32 정밀도가 아니어서, DeepSeek-V3가 일정 K 간격마다 CUDA Core의 FP32로 부분합을 옮기는 방법을 썼다는 사례가 8.4절의 "FP32로 누적한다"는 원칙과 직접 연결됩니다. Ada(RTX 4090, 8.9)도 FP8을 지원한다는 점이 빠져 3090 문장이 "H100부터"로 오해될 수 있습니다.
- 보강 제안: 8.4절에 "Block Scaling" 소절을 추가해 Scale Factor의 역할, MX/NVFP4의 Block 크기와 Scale 형식, Blackwell의 Block-scaled MMA를 표로 정리합니다. Hopper FP8 누적 정밀도 사례를 한 문단으로 넣고, FP8 지원 세대를 "Ada·Hopper 이후"로 고칩니다. Chapter 4(`04-model-serving.qmd:1699`)와 Chapter 6의 형식 표와 연결합니다.
- 확신도: 높음 (MX·NVFP4 정의, Ada FP8), 중간 (Hopper FP8 누적 정밀도 세부)

#### [중] [챕터 간 연결] RTX 3090의 FP32 Accumulate Tensor 성능이 Chapter 1의 140 TFLOPS와 다름

- 위치: `chapters/02-cuda-triton.qmd:1025` (7.4 "FP16 입력 · FP32 Accumulation"), `chapters/02-cuda-triton.qmd:1652` (12.1 FP32 Accumulation GEMM), `chapters/02-cuda-triton.qmd:2363` (16.1 결과 해석), Chapter 1 `01-gpu-roofline.qmd:657`
- 현재 내용: Chapter 1은 "RTX 3090과 비슷한 규모"의 가상 GPU를 FP16 Tensor 140 TFLOPS로 정의합니다. Chapter 2의 모든 GEMM은 FP16 입력·FP32 누적이고, 실습 기준 GPU는 RTX 3090입니다.
- 문제·부족한 점: GeForce 계열(Ampere·Ada)은 FP16 입력에 FP32 누적을 쓰면 Tensor Core 처리량이 FP16 누적의 절반입니다. RTX 3090은 FP16 누적 약 142 TFLOPS, FP32 누적 약 71 TFLOPS(Dense)입니다. 독자가 16.1절 벤치마크를 3090에서 돌리면 cuBLAS도 70 TFLOPS 근처에서 멈추는데, 140 TFLOPS 기준으로 "효율 50%"라고 잘못 해석할 수 있습니다. A100·H100 같은 데이터센터 GPU에는 이 제약이 없습니다.
- 보강 제안: 8.4절이나 16.1절에 "GeForce는 FP32 누적 시 Tensor 처리량이 절반"이라는 주석과 3090 수치를 넣고, 16.1절 결과를 해석할 기준 Peak를 명시합니다. Chapter 1의 가상 GPU 설명에도 "FP16 누적 기준"이라는 단서를 다는 것을 권합니다.
- 확신도: 중간 (절반이라는 사실은 높음, 정확한 수치는 중간)

#### [중] [빠진 주제] Compute Capability 표가 최신이 아니고, Binary 호환성 규칙이 없음

- 위치: `chapters/02-cuda-triton.qmd:216-249` (2.3 Compute Capability)
- 현재 내용: V100~B200의 Compute Capability 표와 `-arch=sm_86`, `-arch=compute_86` 명령을 보여 줍니다.
- 문제·부족한 점: (1) RTX 50 시리즈(12.0), B300/GB300(10.3) 같은 2025~2026년 GPU가 없습니다. (2) `-arch=sm_86`이 SASS와 PTX를 함께 넣는 축약형이라는 점, `-gencode arch=...,code=...`로 여러 아키텍처를 지정하는 방법이 없습니다. (3) Cubin은 같은 Major 버전 안에서 같거나 높은 Minor에서만 실행되고, 새 Major GPU에서는 PTX JIT가 있어야 실행된다는 호환성 규칙이 없습니다. 이 규칙은 PyTorch Wheel이 새 GPU에서 "no kernel image is available for execution on the device" 오류를 내는 이유(RTX 50 출시 초기의 대표 사례)이자 2.4절 JIT 설명의 근거입니다. (4) `sm_90a`·`sm_100a` 같은 아키텍처 전용 Target은 Forward Compatibility가 없다는 점도 없습니다. (5) CUDA 13부터 Maxwell·Pascal·Volta(표의 V100 포함) 대상 컴파일 지원이 제거되었습니다.
- 보강 제안: 표에 H200(9.0), B300(10.3), RTX 5090(12.0)을 추가하고 "CUDA 13 Toolkit에서 지원 여부" 열을 둡니다. 2.3절에 Cubin·PTX 호환 규칙을 그림 하나로 정리하고, `-gencode` 예시와 "no kernel image" 오류 해석을 실무 팁으로 넣습니다.
- 확신도: 높음 (호환 규칙, 12.0), 중간 (10.3, CUDA 13의 지원 제거 범위)

#### [중] [예시·그림·시뮬레이터 보강] Fusion과 Launch Overhead에 실제 수치가 없음

- 위치: `chapters/02-cuda-triton.qmd:1865-1877` (13.2 Kernel Launch Overhead까지 고려하기), `chapters/02-cuda-triton.qmd:2198-2242` (15.2 직접 비교하기)
- 현재 내용: $T_{\text{unfused}}\approx3\tau+24N/BW$ 식만 있고 τ의 크기와 N의 기준이 없습니다. 15.2절은 Eager와 Compiled를 비교하는 코드만 있고 예상 결과가 없습니다.
- 문제·부족한 점: "작은 Tensor에서는 Launch Overhead의 감소가 특히 중요할 수 있다"에서 "작은"이 얼마인지 알 수 없습니다. 15.2절 실습도 독자가 결과가 맞는지 판단할 기준이 없습니다.
- 보강 제안: τ를 GPU Launch 기준 수 μs, PyTorch Eager 연산당 CPU 오버헤드 기준 약 5~20 μs로 제시하고, τ=5 μs, BW=1 TB/s에서 교차점 $N^*=3\tau\cdot BW/24\approx6\times10^5$ 원소를 계산해 보여 줍니다. N과 τ를 조절하는 작은 시뮬레이터를 권합니다. 15.2절에는 "x가 2²⁴개 FP32(64 MiB)이면 Eager는 3개 Kernel이 총 약 400 MB를 읽고 써서 1 TB/s 기준 약 0.4 ms, Compiled는 약 134 MB로 약 0.13 ms, 약 3배 차이를 예상한다"는 예측을 먼저 적고 측정과 비교하게 합니다.
- 확신도: 높음 (산술), 중간 (τ 범위)

#### [중] [설명 부족] Profiling 명령이 대상 Kernel을 지정하지 않고, Stall 원인 목록이 없음

- 위치: `chapters/02-cuda-triton.qmd:2380-2398` (16.2 Profiling 명령어), `chapters/02-cuda-triton.qmd:2400-2414` (16.3 성능 지표별 원인), `chapters/02-cuda-triton.qmd:525` (4.2 "어떤 이유로 Warp가 Stall되는지")
- 현재 내용: `ncu --launch-count 1 ... python profile_kernel.py`로 첫 Kernel 하나를 측정하고, "별도의 스크립트를 만드는 것이 좋다"고 권합니다. Stall 원인은 16.3절 표의 Long Scoreboard 하나뿐입니다.
- 문제·부족한 점: Kernel 이름 Filter 없이 `--launch-count 1`을 쓰면, 별도 스크립트라도 입력을 만드는 `torch.randn`의 Kernel이 먼저 측정됩니다. 독자가 그대로 따라 하면 엉뚱한 Kernel의 보고서를 보게 됩니다. 4.2절은 Stall 원인을 확인하라고 하지만, Nsight Compute가 보여 주는 Stall 분류(Long Scoreboard, Short Scoreboard, Barrier, MIO Throttle, LG Throttle, Math Pipe Throttle, Wait, Not Selected 등)와 각각의 의미가 없습니다.
- 보강 제안: 명령을 `ncu -k regex:matmul_kernel --launch-skip 3 --launch-count 1 --set full ...`처럼 바꾸고 Warmup·Auto-tuning 실행을 건너뛰는 이유를 적습니다. NVTX Range로 측정 구간을 표시하는 방법(`torch.cuda.nvtx.range`)을 추가합니다. 16.3절 뒤에 주요 Stall 원인 6~8개와 대응하는 코드 패턴(예: Short Scoreboard는 Shared Memory 접근·SFU, Barrier는 `__syncthreads` 대기)을 표로 넣습니다.
- 확신도: 높음

#### [중] [빠진 주제] Triton의 인자 특수화와 Auto-tuning `key`가 서빙에서 재컴파일을 일으키는 문제

- 위치: `chapters/02-cuda-triton.qmd:2093-2168` (14.3 Triton Auto-tuning 구현, 14.4 실무에서 주의할 점), `chapters/02-cuda-triton.qmd:1561-1565` (`tl.constexpr`)
- 현재 내용: `key=["M", "N", "K"]`로 Auto-tuning하고, 14.4절에서 Shape가 계속 바뀌면 비용이 커지므로 Bucket을 쓰라고 권합니다.
- 문제·부족한 점: `key=["M","N","K"]`이면 Continuous Batching에서 M이 바뀔 때마다 모든 Config를 다시 컴파일·측정합니다. 14.4절의 Bucket 권고와 14.3절 코드가 어떻게 연결되는지(예: Wrapper에서 M을 Bucket으로 올리거나, `key`에 `M_BUCKET` 같은 파생 인자를 쓰기)가 없습니다. 또한 Triton은 `constexpr`가 아닌 정수 인자도 값이 1인지, 16의 배수인지에 따라 별도 Kernel로 특수화하므로, Stride나 크기가 바뀌면 예상하지 못한 재컴파일이 생깁니다(`do_not_specialize`로 끌 수 있음). Auto-tuning이 같은 Kernel을 여러 번 실행하므로 출력을 누적하는 Kernel(Split-K, Atomic)은 `reset_to_zero`/`restore_value` 없이 결과가 틀린다는 점도 14.4절의 "정확성 별도 검증" 경고와 직접 관련되는데 빠져 있습니다.
- 보강 제안: 14.4절에 (1) Triton 특수화 규칙과 `do_not_specialize`, (2) `key`에 Bucket을 쓰는 코드 예시, (3) `reset_to_zero`, `prune_configs_by` 옵션 소개를 추가합니다. `TRITON_PRINT_AUTOTUNING=1`로 선택 결과를 확인하는 방법도 덧붙입니다.
- 확신도: 높음 (특수화 규칙, `do_not_specialize`, `reset_to_zero`), 중간 (환경 변수 이름)

#### [중] [빠진 주제] Reduction 구현(Warp Shuffle)과 Softmax 실습의 본문 근거가 없음

- 위치: `chapters/02-cuda-triton.qmd:1980-2011` (13.4 RMSNorm의 `tl.sum`), `chapters/02-cuda-triton.qmd:2634`, `chapters/02-cuda-triton.qmd:2679` (18절 `softmax.py`, "Fused Softmax 구현")
- 현재 내용: RMSNorm에서 `tl.sum(x * x, axis=0)`을 쓰고 "매우 큰 Hidden Dimension에서는 … Reduction 비용 때문에 다른 분할 방식이 필요할 수 있다"고만 씁니다. 실습 체크리스트에는 Fused Softmax가 있지만 본문에 Softmax 내용이 없습니다.
- 문제·부족한 점: `tl.sum`이 Thread 내부 합 → Warp Shuffle(`shfl.sync.bfly`) → Shared Memory를 통한 Warp 간 합으로 Lowering된다는 설명이 없어 "Reduction 비용"의 실체를 알 수 없습니다. Warp Shuffle은 CUDA 기본 Primitive인데 챕터 전체에 등장하지 않고, Chapter 4(`04-model-serving.qmd:598`)는 "warp reduction"을 설명 없이 사용합니다. Softmax의 Max 빼기(수치 안정성)와 Online Softmax는 Chapter 3 12절과 Chapter 4에서 다루므로 최소한 참조가 필요합니다.
- 보강 제안: 13.4절 앞에 "Reduction은 어떻게 실행될까" 소절을 넣고 `__shfl_xor_sync`를 이용한 32→1 Butterfly Reduction 그림(5단계)과 짧은 CUDA 코드를 추가합니다. RMSNorm의 Unfused/Fused 메모리 이동량도 13.1절처럼 Byte로 계산해 보여 줍니다. 18절 Softmax 실습에는 Triton 공식 Fused Softmax Tutorial과 Chapter 3 12절을 참조로 답니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터 보강] Grouped Ordering의 Program ID 매핑 코드가 없음

- 위치: `chapters/02-cuda-triton.qmd:1789-1841` (12.3 L2 Cache를 고려한 Program Scheduling), `chapters/02-cuda-triton.qmd:1671-1672` (12.1의 2차원 `program_id`)
- 현재 내용: 시뮬레이터로 Row-major와 Grouped Ordering 순서를 비교하고, "Triton 공식 Tutorial에서 Grouped Ordering을 사용하는 이유"라고 씁니다.
- 문제·부족한 점: 12.1절 Kernel은 2차원 Grid를 쓰므로 독자가 Grouped Ordering을 적용하려면 1차원 `pid`에서 `pid_m`, `pid_n`을 계산하는 코드가 필요한데 본문에 없습니다. 시뮬레이터 내부(`tileOf`)에는 정확한 식이 있으나 독자에게 보이지 않습니다. 시뮬레이터 지표(누적 A 행·B 열 Tile 수)가 L2 재사용과 어떻게 연결되는지, 즉 "동시에 상주하는 Block 묶음(한 Wave) 안에서 몇 개의 입력 Tile이 필요한가"라는 해석도 없습니다.
- 보강 제안: Triton Tutorial의 `GROUP_SIZE_M` 매핑 코드(`group_id`, `first_pid_m`, `group_size_m`, `pid_m`, `pid_n` 다섯 줄)를 추가하고, 12.1절 Kernel에 적용하는 Wrapper 변경(1차원 Grid)을 보여 줍니다. 시뮬레이터 설명에 "Program 진행 값을 한 Wave의 Block 수(예: 82)로 놓고 읽으라"는 안내를 넣어 Wave Quantization 항목과 연결합니다.
- 확신도: 높음

#### [하] [독자 관점] GPU 없이 Triton을 실행·디버깅하는 방법이 없음

- 위치: `chapters/02-cuda-triton.qmd:1445-1466` (11.1 환경 구성), `chapters/02-cuda-triton.qmd:1608-1646` (11.4 컴파일된 PTX 확인), `chapters/02-cuda-triton.qmd:2701` ("NVIDIA GPU에서 직접 실행하여 검증한 결과물이 아니라")
- 현재 내용: 실습 환경은 Linux와 NVIDIA GPU가 전제이고, 디버깅 도구는 소개하지 않습니다.
- 문제·부족한 점: `TRITON_INTERPRET=1`을 설정하면 Triton Kernel을 CPU에서 NumPy로 해석 실행할 수 있어, GPU가 없는 독자도 Masking·Indexing 논리를 검증할 수 있습니다. `tl.device_print`, `tl.static_print`, `tl.static_assert`, CUDA 쪽의 `compute-sanitizer`(Transpose의 경계 오류 확인) 같은 기본 디버깅 도구도 없습니다. 2701줄이 코드를 GPU에서 검증하지 않았다고 밝히므로 독자 스스로 검증할 수단이 더 중요합니다. 11.4절의 `TRITON_CACHE_DIR`(기본 `~/.triton/cache`)과 2.4절 JIT 캐시 설명도 연결되지 않습니다.
- 보강 제안: 11.1절에 "GPU가 없을 때" 상자를 두고 `TRITON_INTERPRET=1 python add.py`를 소개합니다. 11.4절에 디버깅 도구 표와 Triton 캐시 위치를 추가합니다.
- 확신도: 높음

#### [하] [빠진 주제] 2025~2026년 Kernel DSL 생태계와 참고 문헌이 Triton·CUTLASS에서 멈춤

- 위치: `chapters/02-cuda-triton.qmd:98-112` (1.1 구성 요소 표), `chapters/02-cuda-triton.qmd:1351-1369` (10.1 Triton이 등장한 이유), `chapters/02-cuda-triton.qmd:2703-2733` (19 추가 학습 자료)
- 현재 내용: Kernel 작성 수단으로 CUDA C++, CUTLASS, Triton만 다룹니다. 참고 문헌은 Triton 논문, FlashAttention, FlashAttention-3입니다.
- 문제·부족한 점: 2026년 말에는 CUTLASS 4의 CuTe DSL(Python), Triton의 저수준 확장 Gluon, TileLang, ThunderKittens, NVIDIA의 CUDA Tile(cuTile Python), PyTorch의 Helion 등 Tile 기반 DSL이 여럿 쓰이고, 각자 "Triton이 자동화하는 것과 개발자에게 남기는 것"의 경계가 다릅니다. 10.1절 표에 이 스펙트럼을 한 줄씩만 놓아도 Triton의 위치가 분명해집니다. 참고 문헌에는 FlashAttention-2(2023), PyTorch 2 논문(Ansel et al., ASPLOS 2024, `torch.compile` 구조), Volkov(2010), CUTLASS CuTe 문서가 빠져 있습니다.
- 보강 제안: 10.1절 뒤에 "추상화 수준별 Kernel 작성 도구" 표(CUDA C++/PTX → CuTe·CuTe DSL → Gluon·ThunderKittens → Triton·TileLang·cuTile → Helion·torch.compile)를 추가하고, 19절에 위 문헌을 보강합니다.
- 확신도: 중간 (각 도구의 출시 시점과 명칭 세부)

#### [하] [사실 오류·오래된 정보 의심] PyTorch FP32 matmul의 TF32 기본값 설명이 없음

- 위치: `chapters/02-cuda-triton.qmd:1227-1229` (TF32 설명)
- 현재 내용: TF32는 FP32 입력을 Tensor Core에서 낮은 유효 정밀도로 처리하는 형식이라고 설명합니다.
- 문제·부족한 점: PyTorch는 1.12부터 FP32 matmul에서 TF32를 기본으로 쓰지 않습니다(`torch.backends.cuda.matmul.allow_tf32=False`, cuDNN Convolution은 기본 허용). 독자가 FP32 GEMM을 측정하면 Tensor Core가 쓰이지 않는 이유를 모를 수 있습니다. 최신 PyTorch는 `torch.set_float32_matmul_precision("high")`와 새 `fp32_precision` 설정 API로 이를 제어합니다.
- 보강 제안: 8.4절에 TF32 활성화 방법과 기본값을 한 문단으로 추가합니다.
- 확신도: 높음 (1.12 기본값 변경), 중간 (새 `fp32_precision` API의 정확한 이름)

#### [하] [챕터 간 연결] `torch.compile` 모드·Graph Break와 CUDA Graph의 제약이 Chapter 4와 연결되지 않음

- 위치: `chapters/02-cuda-triton.qmd:2170-2196` (15.1 `torch.compile()`), `chapters/02-cuda-triton.qmd:2262-2303` (15.4 CUDA Graph)
- 현재 내용: Dynamo → FX → AOTAutograd → Inductor 구조와, CUDA Graph가 Launch 비용을 줄인다는 설명이 있습니다.
- 문제·부족한 점: `mode="reduce-overhead"`(CUDA Graph 사용)와 `mode="max-autotune"`(Triton GEMM Template과 cuBLAS를 측정해 선택)이 14절 Auto-tuning, 15.4절 CUDA Graph와 직접 이어지는데 소개되지 않습니다. Graph Break와 Shape 변경 시 재컴파일(`TORCH_LOGS="graph_breaks,recompiles"`)도 없어 14.4절의 "Shape가 바뀌면 비용이 커진다"는 문제가 `torch.compile`에서도 같다는 점이 드러나지 않습니다. CUDA Graph가 고정 Shape·고정 메모리 주소를 요구해서 Batch Bucket이 필요하다는 점은 Chapter 4 7.2~7.3절(`04-model-serving.qmd:1130-1161`)에 있으므로 참조를 걸면 됩니다.
- 보강 제안: 15.1절에 `torch.compile` 모드 표와 재컴파일 로그 확인법을 추가하고, 14.4절 Batch Bucket과 15.4절 끝에 "Chapter 4 7절에서 CUDA Graph와 Continuous Batching의 충돌을 다룬다"는 전방 참조를 넣습니다.
- 확신도: 높음

#### [하] [독자 관점] 이해도 테스트가 Triton·Occupancy·Fusion 계산을 다루지 않고, Q6 해설 문장이 끊겨 있음

- 위치: `chapters/02-cuda-triton.qmd:2470-2612` (17 이해도 테스트), `chapters/02-cuda-triton.qmd:2554` (Q6 해설)
- 현재 내용: 10문항 중 계산 문항은 Sector 효율, Bank Conflict, MMA FLOPs, Pipeline 시간입니다. Q6 해설은 "MAC 하나를 곱셈과 덧셈 2 FLOPs로 세."로 끝납니다.
- 문제·부족한 점: 챕터의 핵심 계산인 Occupancy(4.3절), Tile Intensity(7.2절), Fusion 메모리 이동량(13.1절), TTGIR Layout 해석(10.3절)을 확인하는 문항이 없습니다. Q6 해설 마지막 문장은 서술어가 잘려 있습니다("센다"로 끝나야 함).
- 보강 제안: "256 Thread·64 Register·16 KiB Shared Memory일 때 RTX 3090의 Theoretical Occupancy는?"(정답 66.7%), "BM=BN=128, FP16의 Tile Intensity는?"(64 FLOP/B, Ridge 140과 비교), "M=1, N=K=4096 FP16 GEMM의 병목은?" 같은 문항을 추가합니다. Q6 해설의 끝을 고칩니다.
- 확신도: 높음

## Chapter 3 보강 분석

### 요약

- 성능 분석의 기준 수치가 서로 맞지 않습니다. 챕터 전체가 BF16을 가정하는데 Roofline 시뮬레이터 2개는 RTX 3090의 FP16 입력·FP16 누산 수치(142 TFLOPS)를 쓰고, 본문이 스스로 밝힌 PyTorch 실제 조건(FP32 누산, 71 TFLOPS)은 반영하지 않습니다. 16.1절 벤치마크 모델은 너무 작아서 "Decode는 Memory-bound"를 측정으로 재현할 수 없습니다.
- MLA 설명이 수식 수준에서 멈춥니다. Absorption을 적용하면 MLA Decode가 "576차원 KV Head 하나를 128개 Query Head가 공유하는 MQA"가 된다는 점, 그 결과 Arithmetic Intensity가 Ridge Point 근처까지 올라간다는 점, RoPE Key가 Head 간에 공유된다는 점이 빠져 있습니다.
- 2025~2026년 주류 모델이 채택한 Attention 변형(Sliding Window·Local/Global 교차, Hybrid Linear Attention, DeepSeek Sparse Attention, QK-Norm, Attention Sink)이 책 전체에서 이름만 한 번 언급되고 다루어지지 않습니다.
- Decode Attention의 Arithmetic Intensity가 Batch를 늘려도 증가하지 않는다는 핵심 사실이 명시되지 않아, 14.5절의 "Batching이 Decode를 빠르게 한다"가 Attention 부분까지 일반화되어 읽힐 위험이 있습니다.
- FLOPs 공식이 "Layer 하나 기준"인지 표시되지 않은 곳이 많고, 기호 N·P·M이 절마다 다른 뜻으로 쓰입니다.

### 발견 사항

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] Roofline 계산이 BF16 가정과 맞지 않는 142 TFLOPS를 사용함
- 위치: `chapters/03-transformer.qmd:2307-2330` (14.4 RTX 3090에서 Roofline 분석), `:2344` (LLM GEMM Roofline Simulator), `:2455` (LLM Decode Throughput Estimator)
- 현재 내용: 표와 Ridge Point를 "FP16 Dense Tensor Core Peak 142 TFLOPS", "151.7 FLOP/Byte"로 두고, 2320줄에서 "PyTorch의 FP16·BF16 GEMM처럼 FP32로 누산하면 … 71 TFLOPS이고, Ridge Point도 약 75.9 FLOP/Byte"라고 덧붙입니다. 그러나 두 시뮬레이터는 `peak = 142e12`를 그대로 씁니다.
- 문제·부족한 점: 이 챕터는 KV Cache, MLA, Decode 분석을 모두 BF16으로 가정합니다. GA102 백서 기준으로 RTX 3090의 BF16 Tensor Core는 FP32 누산만 지원하므로 Dense 성능이 71 TFLOPS이고, BF16에는 142 TFLOPS가 적용되지 않습니다. PyTorch의 FP16 GEMM도 기본적으로 FP32 누산이므로, 학습자가 16장 실습에서 측정할 수 있는 상한은 71 TFLOPS입니다. 지금 시뮬레이터는 Compute 상한을 2배로 잡고, Prefill/Decode의 경계가 되는 Ridge Point도 2배로 잡습니다. 그래서 "M이 몇일 때 Compute-bound로 넘어가는가"라는 핵심 결론(M≈152 대 M≈76)이 실제와 2배 차이 납니다.
- 보강 제안: 기본값을 "BF16(FP32 누산) 71 TFLOPS, Ridge Point 75.9"로 바꾸고, 142 TFLOPS는 "FP16 입력·FP16 누산을 명시적으로 쓰는 Kernel의 상한"이라는 보조 정보로 내립니다. 두 시뮬레이터에 "누산 정밀도" 또는 "GPU" 선택지를 추가하면 차이를 직접 볼 수 있습니다(아래 GPU 비교 항목과 함께 구현).
- 확신도: 높음

#### [반영함] [우선순위 상] [예시·그림·시뮬레이터·실습 보강] 16.1 벤치마크 모델이 너무 작아 Decode의 Memory-bound 특성을 재현할 수 없음
- 위치: `chapters/03-transformer.qmd:2520-2528` (Config), `:2802-2861` (16.1 Prefill과 Decode Latency 측정)
- 현재 내용: `dim=512, layers=6, heads=8, kv_heads=2, intermediate_dim=1536, vocab_size=4096` 모델을 FP16으로 올려 S별 Prefill·Decode Latency를 측정합니다.
- 문제·부족한 점: 이 모델의 Weight는 약 20M Parameter(FP16 약 40 MB)라서 936 GB/s에서 읽는 데 약 0.04 ms밖에 걸리지 않습니다. 반면 Layer당 Kernel이 15~20개(RMSNorm, Projection, RoPE의 여러 Elementwise, `torch.cat`, `repeat_interleave`, SDPA 등)이므로 Decode 한 Step에 100개 이상의 Kernel Launch와 Python Overhead가 발생해 수백 μs~1 ms 이상이 됩니다. 결과적으로 Decode Latency는 S와 거의 무관하게 일정하게 나오고, 짧은 S의 Prefill도 Launch-bound가 됩니다. 학습자는 14장의 "Decode는 Weight 대역폭에 묶인다"를 확인하려다 전혀 다른 병목(Launch Overhead)을 보게 됩니다.
- 보강 제안:
  - 측정용 Config를 따로 둡니다. 예: `dim=4096, heads=32, kv_heads=8, intermediate_dim=14336, layers=4~8` (Layer당 약 218M Parameter, 8 Layer면 FP16 약 3.5 GB로 RTX 3090에 들어감).
  - 측정한 Decode 시간으로 "달성 대역폭 = Weight Byte 수 / Decode 시간"을 계산해 936 GB/s와 비교하게 합니다. 이렇게 해야 14.7절 이론식과 측정값이 연결됩니다.
  - 작은 모델에서는 Launch Overhead가 지배한다는 사실을 별도 실험으로 보여 주고, `torch.compile(mode="reduce-overhead")` 또는 CUDA Graph로 줄어드는 것을 확인하게 하면 Chapter 4의 CUDA Graph로 자연스럽게 이어집니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] 2025~2026년 주류 Attention 변형이 책 전체에서 다루어지지 않음
- 위치: `chapters/03-transformer.qmd:2233` (13.4 끝), 관련 절: `:1653` (10.6 KV Cache 구현의 문제점), `:493` (5. MHA, MQA, GQA)
- 현재 내용: "Sparse Attention, Sliding Window, Linear Attention 등의 연구가 활발한 이유"라고 한 줄로만 언급합니다. 다른 챕터를 검색해도 이 주제를 다루는 곳이 없습니다.
- 문제·부족한 점: 2026년 말 기준으로 이 기법들은 "연구 주제"가 아니라 공개 모델의 기본 구성입니다. KV Cache 공식 `2LBH_kv S d_h b`와 Attention FLOPs `4BS²D`를 직접 바꾸는 구조 변화라서 이 챕터의 분석 틀에 바로 들어갈 수 있는데 빠져 있습니다.
- 보강 제안: "7.x 또는 13.5 Long Context를 위한 Attention 변형" 절을 추가합니다.
  - Sliding Window Attention: Window W를 넘는 과거 Token을 보지 않으므로 해당 Layer의 KV Cache가 `S` 대신 `min(S, W)`에 비례합니다. Mistral 7B(W=4096), Gemma 2(Local·Global 교차), Gemma 3(Local 5 : Global 1, W=1024), gpt-oss(W=128 Banded Layer와 Dense Layer 교차)를 예로 듭니다. KV Cache Calculator에 "Global Layer 비율, Window 크기" 입력을 추가하면 효과를 바로 볼 수 있습니다.
  - Attention Sink: Softmax 분모에 학습 가능한 항을 더하거나(gpt-oss) 처음 몇 Token을 Cache에 남기는(StreamingLLM) 방식입니다. 4.1절 Softmax의 "합이 1" 제약과 연결해 설명할 수 있습니다.
  - Hybrid Linear Attention: Qwen3-Next(Gated DeltaNet 3 : Gated Attention 1), Kimi Linear, Mamba 계열 Hybrid(Jamba, Nemotron-H 등)처럼 일부 Layer만 Full Attention을 쓰고 나머지는 고정 크기 State를 씁니다. Decode의 Cache가 Context Length에 비례하지 않는다는 점이 핵심입니다.
  - Sparse Attention: DeepSeek-V3.2의 DSA(가벼운 Indexer로 Top-k Token만 선택)를 MLA 위에 얹은 사례로 7장과 연결합니다.
- 확신도: 높음 (Kimi Linear의 세부 구성은 중간)

#### [반영함] [우선순위 상] [설명 부족] MLA의 Absorption 이후 연산 형태와 Trade-off, RoPE Key 공유가 설명되지 않음
- 위치: `chapters/03-transformer.qmd:963-1013` (7.3), `:1031-1047` (7.4 Decoupled RoPE), `:1099-1101` (7.5 끝), `:2394-2421` (14.6)
- 현재 내용: Absorption을 1개 Head의 수식으로만 보여 주고, "Latent Attention의 연산 차원이 커질 수 있으므로 FLOPs와 Memory Bandwidth 사이의 새로운 Trade-off가 발생한다"로 끝납니다. Decoupled RoPE에서는 "RoPE 부분은 별도의 작은 Key Vector를 Cache한다"라고만 씁니다.
- 문제·부족한 점:
  - `k_t^R`이 모든 Head가 공유하는 Vector 하나(64차원)라는 사실이 없습니다. 이것이 없으면 독자는 RoPE Key를 Head마다 64차원씩 저장한다고 생각하게 되고, 7.5절의 `512+64=576`을 유도할 수 없습니다.
  - Multi-Head에서 Absorption을 적용하면 Head마다 `q̃`가 512차원이 됩니다. 결과적으로 Decode는 "K 576차원·V 512차원인 KV Head 하나를 128개 Query Head가 공유하는 MQA"와 같은 형태가 됩니다. 이 관점이 있어야 "연산 차원이 커진다"의 크기를 알 수 있습니다. Head당 QK 내적 차원이 192에서 576으로 3배, AV 차원이 128에서 512로 4배가 됩니다.
  - 14.6절 표에 MLA 행이 없습니다. 위 형태로 계산하면 Token·Layer당 FLOPs ≈ 128×(2×576+2×512) = 278,528, 읽는 Byte = 576×2 = 1,152이므로 AI ≈ 242 FLOP/B입니다. RTX 3090 BF16 Ridge(75.9)를 넘고 H800/H100 Ridge(약 295)에 근접합니다. 즉 MLA Decode Attention은 Memory-bound에서 Compute 쪽으로 이동하며, FlashMLA 같은 전용 Kernel이 필요한 이유가 여기에 있습니다.
  - 실제 구현이 Prefill에서는 K/V를 복원하는 방식(연산 효율 우선), Decode에서는 Absorption 방식(대역폭 우선)으로 나눠 쓴다는 점이 빠져 있습니다.
- 보강 제안: 7.4절에 "`k^R`은 `W^{KR}h_t`로 만든 Head 공통 Vector이고, `q^R`은 Head마다 따로 있다"는 문장과 Shape 표(`q^C: [H, 128]`, `q^R: [H, 64]`, `c^KV: [512]`, `k^R: [64]`)를 추가합니다. 7.5절 뒤에 "Absorption 후 MLA = 576차원 MQA" 그림과 FLOPs 비교를 넣고, 14.6절 표에 MLA 행(약 242 FLOP/B)과 계산 과정을 추가합니다. 10.4절 KV Cache 공식 옆에 MLA 버전 `M = L·B·S·(d_c+d_R)·b`도 함께 둡니다.
- 확신도: 높음 (Prefill/Decode 구현 분리는 중간~높음)

#### [반영함] [우선순위 상] [설명 부족] Decode Attention의 Arithmetic Intensity가 Batch와 무관하다는 점이 명시되지 않음
- 위치: `chapters/03-transformer.qmd:2378-2392` (14.5), `:2394-2421` (14.6)
- 현재 내용: 14.5절은 `AI_decode ≈ 2B/b`로 Batching의 효과를 설명하고 "Batch가 증가하면 KV Cache의 읽기 비용도 증가하므로 무한히 효율이 좋아지는 것은 아니다"라고 씁니다. 14.6절은 `2H_q/(bH_kv)`를 유도합니다.
- 문제·부족한 점: 14.6절 식에서 B가 약분되어 사라진다는 사실, 즉 "요청마다 KV Cache가 따로 있으므로 Batching으로 KV 읽기를 재사용할 수 없다"는 결론을 말하지 않습니다. 이 사실은 Long Context Serving에서 Weight GEMM은 Batch로 Compute-bound에 가까워져도 Attention은 계속 Memory-bound로 남는 이유이고, GQA·MLA·KV Quantization이 중요한 이유입니다. 또 `2B/b`는 B ≪ K, N일 때의 근사인데 그 조건이 적혀 있지 않습니다.
- 보강 제안:
  - 14.5절에 일반식 `AI = 2BKN / (b(BK+KN+BN))`과 근사 조건을 적고, Ridge에 도달하는 Batch `B* ≈ AI_ridge·b/2`를 계산합니다(RTX 3090 BF16 약 76, FP16 누산 기준 약 152, H100 BF16 약 295).
  - 14.6절 끝에 "B가 약분된다 → Batching은 Attention의 AI를 높이지 못한다"를 굵게 넣습니다.
  - Decode 한 Step 전체의 AI를 `(2PB + 4BSDL) / (bP + 2LBH_kv S d_h b)`로 쓰고, B를 키우면 분모의 KV 항이 지배해 AI가 `2H_q/(bH_kv)`로 수렴하는 것을 보여 주면, 14.7절 Throughput Estimator의 동작이 설명됩니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] FLOPs 공식이 Layer 하나 기준이라는 표시와 `D=H_q d_h` 가정의 한계
- 위치: `chapters/03-transformer.qmd:371-393` (3.6), `:1781-1799` (11.3), `:3289-3295` (20장 ②)
- 현재 내용: `F_attention = 4BS²D`, `F_decode = 4BSD`를 제시하고 "일반적으로 D=H_q d_h이므로"라고 씁니다.
- 문제·부족한 점: 세 곳 모두 Layer 하나 기준인데 표시가 없습니다. 13.4절 시뮬레이터는 L을 곱하므로 독자가 두 값을 비교할 때 혼동합니다. 또 Qwen3-32B(Hidden 5120, Query Head 64×128=8192), Gemma 3(Hidden 5376, 32×128=4096)처럼 `H_q d_h ≠ D`인 최신 모델이 있어서 "일반적으로"가 성립하지 않는 경우가 늘었습니다. 5.6절 `P_Q = D²`도 같은 가정에 의존합니다.
- 보강 제안: 각 공식에 "(Layer 하나 기준)"을 붙이고, 원형 공식은 `4BS²H_q d_h`로 유지한 뒤 `D=H_q d_h`인 경우에만 `4BS²D`로 줄어든다고 씁니다. 5.6절에는 일반형 `P_attn = 2D·H_q d_h + 2D·H_kv d_h`를 둡니다.
- 확신도: 중간~높음 (Qwen3-32B 차원은 높음, Gemma 3 차원은 중간)

#### [우선순위 중] [설명 부족] Pre-Norm을 쓰는 이유와 Final Norm, QK-Norm 등 최신 정규화 배치가 없음
- 위치: `chapters/03-transformer.qmd:1474-1490` (9.5 Pre-Norm과 Post-Norm)
- 현재 내용: 두 수식만 제시하고 "이 두 줄이 현대적인 Dense Decoder Block의 핵심이다"로 끝납니다.
- 문제·부족한 점: 절 제목이 비교인데 왜 현대 LLM이 Pre-Norm을 택했는지 답하지 않습니다. 9.4절의 `∂y/∂x = I + ∂F/∂x`와 연결하면 Pre-Norm에서는 Residual 경로에 Norm이 끼지 않아 Identity 경로가 깨끗하게 유지되고, 그래서 Learning Rate Warmup에 덜 민감하고 깊은 모델 학습이 안정적이라는 설명을 바로 할 수 있습니다. 반대로 Residual Stream의 크기가 Layer를 지날수록 커지므로 마지막에 Final RMSNorm(1.1절 그림의 `NF`)이 필요하다는 점도 이 자리에서 설명되어야 합니다.
- 보강 제안: 위 두 가지 이유를 추가하고, 최신 변형으로 QK-Norm(Q와 K에 RMSNorm 적용: Qwen3, OLMo 2, Gemma 3), Sandwich Norm(Gemma 2·3), Logit Soft-capping(Gemma 2)을 짧게 소개합니다. QK-Norm은 3.5절의 "Softmax 포화" 문제를 학습 중에 직접 막는 장치이므로 3.5절에서 앞으로 참조를 걸 수 있습니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] SwiGLU의 2/3 규칙과 예시 모델의 I=14336이 맞지 않는 이유
- 위치: `chapters/03-transformer.qmd:1275-1279` (8.5), `:1281-1291` (8.6), `:113` (기호 표)
- 현재 내용: "동일한 Parameter Budget으로 비교하려면 `I_SwiGLU = 2/3 I_FFN`"이라고 한 뒤, 예시 모델은 `I=14336`을 씁니다.
- 문제·부족한 점: 독자가 `2/3 × 4 × 4096 ≈ 10923`을 계산하면 14336과 맞지 않아 혼란스럽습니다. Llama 2 7B는 2/3 규칙을 256의 배수로 올림해 11008이고, Llama 3 8B는 여기에 `ffn_dim_multiplier=1.3`을 곱하고 1024의 배수로 올림해 14336(=3.5D)입니다. 또 8.6절 제목은 "FFN이 더 큰 이유"인데 실제로는 크다는 결과만 보여 줍니다.
- 보강 제안: 위 계산을 한 문단으로 추가합니다. 8.6절은 D² 단위로 정리합니다: Attention(GQA, H_kv/H_q=1/4) = 2D² + 0.5D² = 2.5D², SwiGLU FFN = 3 × D × 3.5D = 10.5D². 그래서 FFN이 약 4.2배이고 "I/D 비율과 Matrix 3개" 때문에 FFN이 커진다는 이유를 드러냅니다. SwiGLU가 왜 더 좋은지에 대해서는 원 논문(Shazeer 2020)도 실험적 근거만 제시했다는 점을 밝혀 두면 8.3절의 "왜?"에 정직하게 답할 수 있습니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] RoPE Context 확장 기법이 이름만 나오고 원리가 없음
- 위치: `chapters/03-transformer.qmd:820-838` (6.5 고차원 RoPE)
- 현재 내용: "RoPE Base를 크게 설정하거나 Position Interpolation, YaRN 같은 기법을 사용하는 이유도 …", "단순히 Base만 증가시킨다고 … 제대로 처리할 수 있는 것은 아니다."
- 문제·부족한 점: 왜 학습 길이를 넘으면 문제가 생기는지(저주파 성분이 학습 중 한 바퀴도 돌지 않아 처음 보는 각도가 나타남), 각 기법이 무엇을 바꾸는지가 없습니다. β의 실제 값(Llama 2: 10,000, Llama 3: 500,000)도 없어 "Base를 크게"의 규모를 알 수 없습니다.
- 보강 제안:
  - 주파수별 "한 바퀴 도는 데 필요한 Token 수" `2π/θ_i`를 표나 그래프로 보여 주고, 학습 길이와 비교합니다.
  - Position Interpolation: `p → p·L_train/L_target`로 위치를 압축합니다.
  - NTK-aware·YaRN: 고주파 성분은 그대로 두고 저주파 성분만 보간합니다. YaRN은 Attention Temperature 보정을 추가합니다. Llama 3.1의 RoPE Scaling도 같은 계열입니다.
  - 6.3절 시뮬레이터를 확장해 여러 주파수를 동시에 보여 주고, 상대 거리에 따른 내적 평균이 줄어드는 RoFormer의 Long-term Decay 성질을 그래프로 보여 주면 6.5절이 구체화됩니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] FlashAttention의 Backward, 버전별 발전, Decode 전용 Kernel(Flash-Decoding)
- 위치: `chapters/03-transformer.qmd:2044-2060` (12.5 끝, 12.6), `:2495` (14.8 표의 "전용 Decode Kernel 활용")
- 현재 내용: Forward의 Online Softmax만 다루고, 14.8절 표에서 "전용 Decode Kernel 활용"이라고만 씁니다.
- 문제·부족한 점:
  - 학습에서는 Backward가 Softmax 결과를 필요로 합니다. FlashAttention은 행마다 logsumexp만 저장하고 Backward에서 Score를 다시 계산(Recomputation)하는데, 이 설명이 없으면 "S×S를 저장하지 않으면 Backward는 어떻게 하나"라는 질문에 답할 수 없습니다.
  - Decode에서는 Query가 1개라서 Query Tile 단위 병렬화만으로는 SM을 채울 수 없습니다. Flash-Decoding(2023)은 KV를 여러 조각으로 나눠 병렬 계산한 뒤 Online Softmax의 보정식으로 합칩니다. 12.3절의 `(m, ℓ, u)` 병합식이 그대로 재사용되는 좋은 예인데 빠져 있습니다. Chapter 4에도 이 내용이 없습니다.
  - FlashAttention-2(작업 분할 개선), FlashAttention-3(Hopper, 비동기·FP8), Blackwell용 후속 버전으로 이어지는 흐름이 없습니다. Chapter 2가 FA3를 참고 자료로만 언급합니다.
  - 12.6절은 FlashAttention의 IO 복잡도 `O(S²d²/M)`만 제시하고, 비교 대상인 표준 구현의 `Θ(Sd + S²)`를 쓰지 않아 얼마나 줄었는지 알 수 없습니다.
- 보강 제안: 12.7절 "Backward와 Recomputation", 12.8절 "Decode용 Split-KV(Flash-Decoding)"를 추가합니다. 12.4절 시뮬레이터에 "두 조각을 따로 계산한 뒤 병합" 모드를 넣으면 Split-KV를 바로 보여 줄 수 있습니다. 12.6절에는 d=128, M≈수만 원소일 때 두 복잡도를 숫자로 비교합니다.
- 확신도: 높음 (Blackwell용 FlashAttention-4의 세부 내용은 중간)

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] Prefill과 Decode의 시간을 같은 GPU에서 수치로 비교하는 예제가 없음
- 위치: `chapters/03-transformer.qmd:1729-1827` (11. Prefill과 Decode)
- 현재 내용: 11장은 FLOPs와 Shape만 비교하고, 병목의 성격은 14장에서 따로 다룹니다.
- 문제·부족한 점: 챕터 첫머리 질문 "Prefill은 왜 Compute-bound이고 Decode는 왜 Memory-bound인가"에 대해, 같은 모델·같은 GPU에서 두 단계의 시간을 나란히 계산한 예가 없습니다. 독자는 11장과 14장을 직접 이어 붙여야 합니다.
- 보강 제안: 14장 끝(또는 11장 끝에 앞으로 참조)에 예제를 둡니다. 8B, BF16, RTX 3090(71 TFLOPS, 936 GB/s) 기준으로 Prompt 2,048 Token Prefill ≈ 2×8×10⁹×2048 / 71×10¹² ≈ 0.46 s(Compute 하한), Weight 읽기 하한 ≈ 17 ms이므로 Compute-bound입니다. Decode 1 Token ≈ 17 ms(Memory 하한), Compute 하한 ≈ 0.23 ms이므로 Memory-bound입니다. 이 두 값이 Chapter 4의 TTFT, TPOT과 바로 연결된다는 앞으로 참조를 추가합니다.
- 확신도: 높음

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] 하드웨어 기준이 RTX 3090 하나뿐임
- 위치: `chapters/03-transformer.qmd:2307-2372` (14.4와 Roofline Simulator), `:2441-2471` (Throughput Estimator)
- 현재 내용: 모든 Roofline 계산이 RTX 3090 수치만 사용합니다.
- 문제·부족한 점: 2026년 말 기준으로 Serving과 학습의 주력은 H100/H200/B200 계열입니다. Ridge Point가 GPU마다 크게 달라서(RTX 3090 BF16 약 76, H100 SXM BF16 Dense 989 TFLOPS / 3.35 TB/s ≈ 295), "Batch 몇부터 Compute-bound인가"라는 결론이 GPU에 따라 4배 가까이 차이 납니다. 이후 챕터(TP, EP)는 데이터센터 GPU를 전제로 하므로 연결도 약해집니다.
- 보강 제안: 두 시뮬레이터에 GPU 선택지(RTX 3090 FP32 누산, H100 SXM, B200 등)를 추가하고, 표에 Ridge Point 열을 둡니다. FP8(Hopper)과 FP4(Blackwell) Tensor Core가 Compute 상한을 다시 2배씩 높인다는 점을 14.8절 Quantization과 연결합니다.
- 확신도: H100 수치 높음, B200 수치 중간

#### [우선순위 중] [독자 관점] 16.2 SDPA Backend 비교 코드가 그대로는 실행되지 않음
- 위치: `chapters/03-transformer.qmd:2863-2906` (16.2), `:712-722` (5.7)
- 현재 내용: `q, k, v`를 정의하지 않은 채 `SDPBackend.MATH`와 `SDPBackend.FLASH_ATTENTION`을 비교합니다.
- 문제·부족한 점: 독자가 가장 가까운 정의인 5.7절의 `q, k, v`를 쓰면 두 가지 이유로 실패합니다. 첫째, 5.7절 Tensor는 FP32인데 Flash Backend는 FP16/BF16만 지원하므로 "No available kernel" 오류가 납니다. 둘째, Q Head 32개와 KV Head 8개가 달라 `enable_gqa=True` 없이는 Shape 오류가 납니다. 또 `enable_gqa`는 PyTorch 2.5 이상에서만 있는데 5.7절은 "지원되는 PyTorch Backend"라고만 씁니다. S=128에서는 Peak Memory 차이도 거의 보이지 않습니다.
- 보강 제안: 독립 실행 가능한 코드로 바꿉니다. `B=1, H=32, S=8192, d=128, dtype=torch.bfloat16`으로 Tensor를 만들고, MATH Backend의 Peak Memory가 12.1절에서 계산한 Score Matrix 4 GiB(+Softmax 결과)와 맞는지 확인하게 합니다. 필요한 PyTorch 버전(2.5 이상)과 Flash Backend의 dtype·Head Dimension 조건을 적습니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] 13장 "메모리 분석"이 Weight 메모리에서 끝남
- 위치: `chapters/03-transformer.qmd:2062-2175` (13. LLM 전체 FLOPs와 메모리 분석)
- 현재 내용: Parameter 수와 Precision별 Weight 메모리만 계산합니다.
- 문제·부족한 점: 학습 시 메모리의 큰 부분은 Activation입니다. Chapter 8은 "Microbatch 하나에 필요한 Activation Memory가 A_i라면"이라고 정의 없이 사용하는데, 그 크기를 유도할 수 있는 곳은 Shape를 모두 다룬 이 챕터뿐입니다. 또 LM Head Logits `[B, S, V]`는 V=128,256에서 매우 큽니다(B=8, S=8192, FP32면 약 34 GB). 이것이 Chunked/Fused Cross-Entropy가 쓰이는 이유입니다.
- 보강 제안: "13.5 학습 시 메모리" 절을 추가합니다. Layer당 Activation ≈ `sbh(34 + 5as/h)` Byte(Korthikanti et al. 2022, FP16, Recomputation 없음, FlashAttention을 쓰면 `5as/h` 항이 사라짐)를 Shape 추적으로 대략 유도하고, Logits 메모리 예제를 넣습니다. Weight·Gradient·Optimizer State의 16 Byte/Parameter는 Chapter 6에서 다룬다고 앞으로 참조를 겁니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] 다음 Token 선택 방법(Sampling)이 책 전체에 없음
- 위치: `chapters/03-transformer.qmd:96` (1.2), `:2683-2691` (15.1 `generate`)
- 현재 내용: "추론할 때는 이 확률분포에서 다음 Token을 선택하고"라고만 쓰고, 구현에서는 `temperature`와 `torch.multinomial`을 설명 없이 사용합니다.
- 문제·부족한 점: Greedy, Temperature, Top-k, Top-p가 어느 챕터에도 설명되어 있지 않습니다. Chapter 4의 Speculative Sampling(Lossless 검증)과 Chapter 11의 Temperature를 이해하려면 Sampling이 무엇을 하는지 먼저 알아야 합니다. Tokenizer(BPE)와 Vocabulary 크기가 Embedding·LM Head 비용(13.1절)에 주는 영향도 언급되지 않습니다.
- 보강 제안: 1.2절 또는 11.1절 뒤에 "다음 Token 선택" 소절을 두고 Temperature가 Logit을 나누는 효과, Top-k/Top-p가 분포를 자르는 방법을 수식과 작은 시뮬레이터(Temperature·Top-p 슬라이더로 확률 막대가 바뀌는 그림)로 보여 줍니다. Sampling이 Decode 한 Step에서 무시할 수 없는 시간(V=128K에 대한 정렬·누적합)이 들 수 있다는 점도 덧붙입니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] 6PN 법칙의 출처, Recomputation 보정, 실제 학습 비용 예제
- 위치: `chapters/03-transformer.qmd:2147-2175` (13.3)
- 현재 내용: Backward에 GEMM 2개가 추가되어 `6PN`이 된다고 유도하고, 보정 요소를 한 줄로 나열합니다.
- 문제·부족한 점: 이 식이 실제로 어디에 쓰이는지(학습 예산 산정, MFU 계산)가 보이지 않습니다. Activation Recomputation을 쓰면 Forward를 한 번 더 하므로 약 `8PN`이 된다는 구체적인 숫자도 없습니다.
- 보강 제안: 출처(Kaplan et al. 2020)를 밝히고, 예제를 하나 넣습니다. 8B 모델을 15T Token으로 학습하면 6×8×10⁹×15×10¹² ≈ 7.2×10²³ FLOPs이고, H100 BF16 989 TFLOPS에서 MFU 40%를 가정하면 약 50만 GPU·시간이 필요하다는 식입니다. MFU의 정의는 Chapter 8 19절에서 다룬다고 앞으로 참조를 겁니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] `is_causal=True`가 Decode에서 틀리는 이유가 구체적이지 않음
- 위치: `chapters/03-transformer.qmd:2761` (15.2 끝)
- 현재 내용: "비정사각형 Attention Mask의 정렬 방식 때문에 잘못된 결과가 나올 수 있다."
- 문제·부족한 점: "정렬 방식"이 무엇인지 설명하지 않습니다. PyTorch SDPA의 `is_causal=True`는 왼쪽 위 정렬(Top-left) 삼각 Mask를 만들기 때문에, Query 1개와 Key S개인 Decode에서는 Query가 Key 0번만 보게 됩니다. 15.1절 구현이 직접 Mask를 만드는 이유도 이것인데 연결되지 않습니다.
- 보강 제안: T=1, S_k=5인 Mask를 Top-left와 Bottom-right 두 방식으로 그려 비교하고, PyTorch의 `torch.nn.attention.bias.causal_lower_right`나 15.1절처럼 Position 기반 Mask를 쓰라고 안내합니다. 4.2절의 Causal Attention Matrix 시뮬레이터에 "Decode(Query 1개)" 모드를 추가해도 좋습니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] Softmax 포화가 Gradient를 줄이는 이유와 시뮬레이터의 표준편차 표시
- 위치: `chapters/03-transformer.qmd:333` (3.5), `:348-366` (Attention Scaling 효과 시뮬레이터)
- 현재 내용: "분포가 지나치게 뾰족해지고 Gradient가 작아질 수 있다." 시뮬레이터 카드는 Scaling 적용 시 "Score 표준편차 1"을 표시합니다.
- 문제·부족한 점: Gradient가 작아지는 이유를 유도하지 않습니다. 시뮬레이터의 기준 Score 배열 `[1.2, 0.8, …, -1.3]`의 표준편차는 약 0.8이라서 "1"이라는 표시는 정확하지 않습니다.
- 보강 제안: Softmax Jacobian `∂p/∂z = diag(p) − pp^T`를 쓰고, p가 One-hot에 가까우면 모든 원소가 0에 가까워진다는 한 줄 설명을 넣습니다. 시뮬레이터는 기준 배열을 표준편차 1로 정규화하거나 실제 표준편차를 계산해서 표시합니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] MQA/GQA의 품질 Trade-off, 기존 Checkpoint 변환, Tensor Parallelism과의 연결
- 위치: `chapters/03-transformer.qmd:495` (5장 도입), `:552-576` (5.3, 5.4)
- 현재 내용: "이후 LLM Serving과 Tensor Parallelism을 이해하는 데 특히 중요하다", "GQA는 KV 표현의 다양성과 추론 비용 사이에서 균형을 잡기 위한 구조다."
- 문제·부족한 점: MQA가 품질 저하와 학습 불안정 문제로 GQA가 나왔다는 동기, GQA 논문의 Uptraining(MHA Checkpoint의 KV Head를 평균 Pooling으로 묶고 원래 학습량의 약 5%만 추가 학습)이 없습니다. "Tensor Parallelism에 중요"하다고 했지만 이유(TP 크기가 H_kv보다 크면 KV Head를 복제해야 함, MLA는 Latent를 Head별로 나눌 수 없어 Attention만 Data Parallel로 돌리는 방식이 쓰임)를 미리 알려 주지 않습니다.
- 보강 제안: 위 두 가지를 짧게 추가하고 Chapter 7의 7.2절 "GQA의 TP 분할 조건"으로 앞으로 참조를 겁니다.
- 확신도: 높음 (MLA의 DP Attention 사례는 중간~높음)

#### [우선순위 하] [빠진 주제] RoPE 이외의 위치 표현 방식
- 위치: `chapters/03-transformer.qmd:736` (6.1 끝), `:738-748` (6.2)
- 현재 내용: Sinusoidal PE 다음에 바로 RoPE로 넘어갑니다.
- 문제·부족한 점: 학습되는 Absolute Position Embedding(GPT-2), ALiBi(BLOOM, MPT), NoPE가 빠져 있어 RoPE가 "왜 이겼는지" 비교 기준이 없습니다. 6.1절에서 Causal Mask가 "순서에 따른 접근 제약"을 준다고만 쓰는데, Causal Mask만으로도 암묵적인 위치 정보가 생긴다는 연구 결과(NoPE)가 있고, 일부 최신 모델은 일부 Layer에서 RoPE를 빼기도 합니다.
- 보강 제안: 표 하나로 Sinusoidal, Learned Absolute, ALiBi, RoPE를 "어디에 더하는가 / 상대 위치 표현 / 길이 외삽"으로 비교합니다.
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] 기호 N, P, M의 중복 사용과 Chapter 1 예제와의 관계
- 위치: `chapters/03-transformer.qmd:158` (N = 출력 차원), `:1803` (P = Prompt 길이), `:2143` (P = Parameter 수, N = Token 수), `:2155` (M, N, K = GEMM 차원), `:432` (M = Mask), `:2054` (M = SRAM 크기), `:2423-2437` (14.7)
- 현재 내용: 같은 기호가 절마다 다른 뜻으로 쓰이고, 2.1절 기호 표에는 이 기호들이 없습니다.
- 문제·부족한 점: 20장 요약에서 `2PN`과 `2MNK`를 나란히 보면 N이 무엇인지 헷갈립니다. 14.7절의 Weight 대역폭 계산은 Chapter 1의 10.2절(7B, 1 TB/s, 71.4 Tokens/s)과 같은 계산인데 서로 참조하지 않습니다. Chapter 1은 가상 GPU(140 TFLOPS, 1 TB/s)를 쓰고 이 챕터는 RTX 3090을 쓰는 차이도 설명이 없습니다.
- 보강 제안: 2.1절 기호 표에 `P(Parameter 수)`, `N(Token 수)`, `T(생성 Token 수)`를 추가하고, Prompt 길이는 `S_p` 같은 다른 기호로 바꿉니다. 14.7절에 "Chapter 1 10.2절에서 가상 GPU로 계산한 것을 실제 GPU 수치로 다시 계산한다"는 문장을 넣습니다.
- 확신도: 높음

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] Online Softmax 시뮬레이터와 코드의 보완
- 위치: `chapters/03-transformer.qmd:1946-1985` (12.4), `:2019-2020` (12.5)
- 현재 내용: Tile 3개를 차례로 처리하며 Running Max, ℓ, u를 표시합니다.
- 문제·부족한 점: 마지막 Tile까지 처리했을 때 전체 Softmax로 계산한 정답과 같다는 것을 화면에서 확인할 수 없습니다. 교육용 코드는 Mask가 있는 경우(한 Block의 Score가 모두 −∞) `exp(−∞ − (−∞)) = NaN`이 되는 문제를 다루지 않는데, 실제 Causal FlashAttention 구현에서 자주 마주치는 함정입니다.
- 보강 제안: 시뮬레이터에 "전체 Softmax 기준 정답" 카드와 Tile마다 곱해지는 보정 계수 `e^{m−m_new}`를 표시합니다. 코드 설명에 −∞ 처리 방법(유한한 큰 음수 사용 또는 `m_new`가 −∞일 때 보정 계수 0)을 한 줄 추가합니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] RMSNorm이 쓰이는 이유와 구현 세부의 모델별 차이
- 위치: `chapters/03-transformer.qmd:1380-1388` (9.2), `:1435-1456` (9.3 코드)
- 현재 내용: RMSNorm이 Re-centering을 생략한다고만 설명합니다.
- 문제·부족한 점: 평균을 빼지 않아도 성능이 비슷하다는 실험 결과와 연산·Reduction이 하나 줄어 빠르다는 이유가 없습니다. Checkpoint를 불러올 때 영향을 주는 구현 차이(HF Llama는 정규화 후 원래 dtype으로 되돌린 뒤 Weight를 곱함, Gemma는 `(1 + weight)`를 곱함)도 6.6절 RoPE Layout 경고처럼 알려 줄 가치가 있습니다.
- 보강 제안: 이유 2가지를 한 문단으로 추가하고, 구현 차이를 "Checkpoint 호환 시 주의" 상자로 둡니다.
- 확신도: 중간~높음

#### [우선순위 하] [독자 관점] 이해도 테스트와 참고 자료의 범위
- 위치: `chapters/03-transformer.qmd:2976-3172` (17. 이해도 평가), `:3175-3189` (18. 주요 논문)
- 현재 내용: 14문항이 대부분 정의 확인형이고, 논문 표는 2024년 DeepSeek-V2에서 끝납니다.
- 문제·부족한 점: 챕터 첫머리 질문 중 "Prefill은 왜 Compute-bound이고 Decode는 왜 Memory-bound인가", MLA Cache 크기 계산, Online Softmax 보정, GQA가 Decode Attention의 AI를 높이는 이유를 묻는 문항이 없습니다. 논문 표에는 6PN의 출처(Kaplan 2020), Online Softmax(Milakov & Gimelshein 2018), FlashAttention-2/3, Flash-Decoding, YaRN, DeepSeek-V3가 빠져 있습니다.
- 보강 제안: 계산형 문항 3~4개를 추가합니다. 예: "RTX 3090 BF16에서 Batch 몇부터 Weight GEMM이 Compute-bound가 되는가", "MLA(d_c=512, d_R=64), 61 Layer, 128K Context의 Sequence당 KV Cache는?". 논문 표에 위 자료를 추가합니다.
- 확신도: 높음

## Chapter 4 보강 분석

### 요약

- 이 챕터는 Part 2에서 세운 Roofline 관점(Decode는 가중치 읽기가 지배하는 Memory-bound)을 뒤쪽 Part에서 거의 다시 쓰지 않습니다. Speculative Decoding의 검증 비용, Chunked Prefill의 Token Budget 선택, Disaggregation의 전송 비용 판단은 모두 이 관점으로 한두 줄이면 설명되는데, 지금은 결론만 있고 "왜"가 빠져 있습니다.
- 본문 수치 중 일부는 가정이 드러나 있지 않습니다(4.3절의 7 ms·0.15 ms, 3.4절의 20 GiB, 9.4절의 Decode GPU 1,000 tokens/s). 특히 4.3절 그래프는 A100 80GB에 실제로 올릴 수 없는 Batch 256까지 그려져 있습니다.
- Mini Engine 코드(13.5절)와 4.4절의 Flattening 예시에는 Decode 토큰이 섞인 경우가 빠져 있고, `prepare_inputs`가 Attention Kernel에 필요한 요청별 Context 길이(`seq_lens`)를 만들지 않습니다. 학습자가 그대로 따라 하면 막히는 지점입니다.
- Prefix Cache의 수명(완료 요청의 Block을 바로 해제하지 않고 Reference Count·LRU로 남겨 두는 방식), Copy-on-Write, Multi-GPU·클러스터 단위 Serving, Serving용 양자화가 빠져 있거나 이름만 나옵니다.
- Part 10·12의 일부 서술은 2026년 말 기준으로 갱신이 필요합니다(vLLM V1 구조와 Swap Preemption 제거, TensorRT-LLM의 PyTorch 기본 경로).

### 발견 사항

#### [반영함] [우선순위 상] [설명 부족] Speculative Decoding의 검증 비용이 왜 Target 1 step과 비슷한지 설명이 없음

- 위치: `chapters/04-model-serving.qmd:1277-1317` (8.5 예상 Speedup 계산, Speculative Decoding Simulator)
- 현재 내용: Speedup 식 $E[N]T_t/(kT_d+T_v(k))$를 제시하고, 시뮬레이터 기본값으로 "전체 Verification 비용 120%"를 둡니다. 마지막에 "GPU가 이미 큰 Batch로 Compute-bound 상태라면 이점이 작아질 수 있다"고만 씁니다.
- 문제·부족한 점: Speculative Decoding이 이득을 내는 핵심 이유는 $T_v(k)\approx T_t$라는 점인데, 이것이 왜 성립하는지가 빠져 있습니다. 독자는 "토큰 $k+1$개를 검증하면 비용도 $k+1$배가 아닌가?"라는 의문을 갖게 됩니다. 이 답은 2.2절의 $AI_{\text{weights}}\approx N$ 식에 이미 있습니다. Decode에서 $N=1$일 때 가중치 읽기가 시간을 지배하므로, 같은 가중치를 한 번 읽어 $k+1$개 위치를 처리해도 $N=k+1$이 Ridge Point(A100 약 153)보다 작으면 시간은 거의 늘지 않습니다. 반대로 Batch $B$가 이미 커서 $B(k+1)$이 Ridge Point를 넘으면 검증 비용이 $k+1$배에 가까워지고 이득이 사라집니다. 본문 마지막 문장은 이 내용을 결론만 적은 것입니다.
- 보강 제안:
  - 8.5절에 "검증 비용의 Roofline 해석" 단락을 추가합니다. $T_v(k)\approx\max\left(\frac{Pb}{BW},\ \frac{2P\,B(k+1)}{P_{\text{peak}}}\right)$ 형태로 쓰고, $B(k+1)\lesssim AI_{\text{ridge}}$이면 $T_v\approx T_t$, 넘으면 $T_v\approx (k+1)T_t\cdot(\ldots)$로 커진다는 것을 2.3절 Ridge Point와 연결합니다.
  - 시뮬레이터에 "현재 Batch Size" 입력을 추가하고, 검증 비용을 고정 슬라이더 대신 위 식으로 계산하게 바꾸면 "큰 Batch에서는 이득이 줄어든다"는 결론을 직접 확인할 수 있습니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] Lossless 증명과 채택률 α의 정의가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:1214-1242` (8.3 Lossless Speculative Sampling의 수학), `1279` (8.5의 $\alpha$)
- 현재 내용: 채택 확률 $a(x)$와 보정 분포 $r(x)$를 제시한 뒤 "이 과정을 따르면 최종 출력 분포는 원래 Target Model의 분포와 일치한다"고 결론만 씁니다. 8.5절에서는 "각 후보의 조건부 채택 확률을 단순화하여 $\alpha$"라고 정의합니다.
- 문제·부족한 점: 이 챕터의 다른 절은 대부분 유도를 보여 주는데, 핵심 정리인 Lossless 성질만 유도 없이 넘어갑니다. 유도는 두 줄이면 됩니다. 또한 8.5절의 $\alpha$가 8.3절의 $p, q$와 어떤 관계인지 연결되지 않아, 독자는 "Draft를 Target과 비슷하게 만들면 왜 빨라지는가"를 수식으로 이해하지 못합니다(8.6절 끝의 Knowledge Distillation 연결도 이 관계가 있어야 설득력이 생깁니다).
- 보강 제안:
  - 증명 추가: $P(\text{출력}=x)=q(x)\min\!\left(1,\frac{p(x)}{q(x)}\right)+(1-\beta)\,r(x)=\min(p(x),q(x))+\max(0,p(x)-q(x))=p(x)$. 여기서 $\beta=\sum_x\min(p(x),q(x))$이고 $1-\beta=\sum_x\max(0,p(x)-q(x))$임을 함께 보입니다.
  - 채택률 정의 추가: $\beta=\sum_x\min(p,q)=1-\mathrm{TV}(p,q)$. 8.3절의 예시 표로 계산하면 $\beta=0.5+0.2+0.1=0.8$이므로, 표 바로 아래에 "이 Draft의 기대 채택률은 80%"라고 쓰고 8.5절 시뮬레이터 기본값(80%)과 연결할 수 있습니다.
  - Greedy Decoding(temperature 0)에서는 채택 조건이 "Draft 토큰이 Target의 argmax와 같은가"로 단순해진다는 점도 한 줄 추가하면 좋습니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] 4.3절 수치의 가정이 드러나 있지 않고, 메모리 용량 한계가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:687-723` (4.3 Batch Size와 Throughput의 관계)
- 현재 내용: "가중치 로딩 시간 7ms, 요청당 KV 읽기 시간 0.15ms라고 단순화하자"로 시작하고, Batch 1~256 그래프를 그립니다.
- 문제·부족한 점:
  - 7 ms와 0.15 ms의 출처가 없습니다. 각각 14 GB ÷ 2.039 TB/s ≈ 6.9 ms, Context 2,048 기준 256 MiB ÷ 2.039 TB/s ≈ 0.13 ms에서 온 값으로 보이는데, 이 연결을 쓰지 않으면 독자가 Part 2·3의 수치와 이어 읽지 못합니다.
  - 그래프가 Batch 256까지 그려지지만, Context 2,048 요청 256개의 KV Cache는 64 GiB이고 가중치 14 GB를 더하면 A100 80GB를 넘습니다(Activation·Workspace 제외로도 한계). 같은 가정에서 실제로 올릴 수 있는 최대 Batch는 약 (80 − 14 − 여유) GB ÷ 0.27 GB ≈ 200 남짓입니다. "Batch를 무한히 늘릴 수 없는 이유"가 Bandwidth뿐 아니라 메모리 용량이라는 점이 빠져 있고, 이것이 바로 Part 3 PagedAttention이 필요한 이유와 이어지는 지점입니다.
  - 점근선 $\lim_{B\to\infty}Throughput=1000/0.15\approx6{,}667$ tokens/s를 명시하면 "KV 읽기는 amortize되지 않는다"는 결론이 숫자로 보입니다.
- 보강 제안: 두 상수의 유도식을 각각 한 줄로 추가하고, 그래프에 "A100 80GB KV 용량 한계" 세로선을 그립니다. 점근선 값과 그 의미도 한 문장으로 씁니다. 2.4절 시뮬레이터에도 같은 용량 검사를 넣습니다(아래 시뮬레이터 항목 참고).
- 확신도: 높음

#### [반영함] [우선순위 상] [예시·그림·시뮬레이터·실습 보강] Flattened Batch 예시와 `prepare_inputs`에 Decode 토큰과 Context 길이가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:725-765` (4.4 Ragged Batch와 Flattening), `1917-1955` (13.5 Model Runner의 입력 구성)
- 현재 내용: 4.4절은 세 요청 모두 위치 0부터 시작하는 Prefill 예시만 보여 주고 "이 구조가 서로 다른 길이의 Prefill과 Decode를 동일한 forward pass에 포함할 수 있게 해준다"고 결론짓습니다. 13.5절 `prepare_inputs`는 `input_ids`, `positions`, `slot_mapping`, `cu_seqlens`, `block_tables`만 만들고, 본문은 "Attention Kernel은 `block_tables`와 `cu_seqlens` 등을 이용하여 요청별 Context를 구분한다"고 씁니다.
- 문제·부족한 점:
  - 혼합 배치에서 가장 중요한 구분은 "이번에 계산할 Query 토큰 수"와 "Attention이 읽어야 할 전체 Context 길이"가 다르다는 점입니다. Decode 요청은 Query 1개, Context 수천 개입니다. 4.4절 예시만으로는 이 차이가 보이지 않습니다.
  - 13.5절의 `cu_seqlens`는 Query 토큰의 누적 길이뿐이므로, Kernel은 각 요청이 KV Cache에서 몇 개 토큰을 읽어야 하는지 알 수 없습니다. 실제 엔진(vLLM 등)은 `query_start_loc`(= 이 코드의 `cu_seqlens`)와 별도로 `seq_lens`(= `start + n`)를 넘깁니다. 이 필드가 빠진 상태로는 13장 코드를 실제 Kernel에 연결할 수 없습니다.
- 보강 제안:
  - 4.4절에 "A: Prefill 3 tokens, B: Decode (Context 57), C: Prefill chunk 2 tokens (이미 100개 계산됨)" 같은 혼합 예시를 추가하고, `positions = [0,1,2, 57, 100,101]`, `query_start_loc = [0,3,4,6]`, `seq_lens = [3,58,102]`를 함께 보여 줍니다.
  - 13.5절 코드에 `seq_lens.append(end)`를 추가하고 반환 dict에 넣습니다. 본문 설명도 "Query 경계는 `cu_seqlens`, Context 길이는 `seq_lens`, 위치는 `block_tables`로 찾는다"로 바꿉니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] Token Budget의 크기를 무엇으로 정하는지, 혼합 배치가 왜 이득인지 Roofline으로 설명하지 않음

- 위치: `chapters/04-model-serving.qmd:807-884` (5.2 Chunked Prefill의 수학적 원리, 5.3 Token Budget)
- 현재 내용: "Token Budget이 작으면 Decode latency를 보호하기 쉽지만 Prefill이 오래 걸린다. 반대로 크게 설정하면 Prefill 효율이 높아질 수 있지만 Decode의 지연이 증가한다"고 정성적으로만 씁니다.
- 문제·부족한 점:
  - Part 2의 결과를 쓰면 정량적으로 답할 수 있습니다. 한 iteration이 처리하는 토큰 수 $N$이 Ridge Point(A100 약 153, H100 약 300)를 넘으면 iteration은 Compute-bound가 되므로, Chunk를 그 이상 키워도 토큰당 효율은 거의 오르지 않고 iteration 시간만 선형으로 늘어납니다. 그래서 수백~수천 토큰의 Budget으로 나눠도 Prefill 효율 손실이 작다는 것이 Chunked Prefill이 성립하는 근거입니다.
  - Sarathi-Serve의 핵심 관찰인 "Decode 토큰이 Prefill Chunk에 올라타면(piggyback) 이미 읽은 가중치를 공유하므로 거의 공짜에 가깝다"는 설명이 없습니다. 그림(785-789줄)은 Chunk를 나눈다는 것만 보여 줍니다.
  - Chunking의 비용이 빠져 있습니다. $j$번째 Chunk는 앞선 $jC$개 토큰의 KV를 다시 읽으므로 뒤쪽 Chunk일수록 iteration이 느려지고, 긴 요청 자신의 TTFT는 늘어납니다. 5.2절이 "FLOPs를 크게 줄이지 않는다"고만 쓰고 이 비용을 언급하지 않으면, 독자는 Chunking을 공짜로 오해할 수 있습니다.
- 보강 제안: 5.3절에 "iteration 시간 ≈ max(가중치 읽기 시간, $2PN/P_{\text{peak}}$) + Attention 비용" 식을 넣고, Token Budget 시뮬레이터에 각 iteration의 예상 시간(= 기존 사용자의 ITL)과 긴 요청의 TTFT를 함께 출력하게 합니다. 이렇게 하면 "Budget을 512 → 8192로 바꿀 때 ITL과 TTFT가 어떻게 교환되는가"를 직접 볼 수 있고, 14.4절의 Chunked Prefill 실험과도 연결됩니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] Prefix Cache Block의 수명, Reference Count, Eviction, Copy-on-Write 설명이 없음

- 위치: `chapters/04-model-serving.qmd:98` (1.2 생명주기의 "Finished / KV Cache 해제"), `949-984` (6.3 vLLM의 Block Hash 방식), `1447` (10.2 "공유 Block이나 Copy-on-Write가 없다고 가정"), `1801` (13.2 "Reference Counting, Copy-on-Write는 지원하지 않는다")
- 현재 내용: 6.3절은 Block Hash 계산만 설명합니다. Copy-on-Write와 Reference Counting은 10.2절과 13.2절에서 "지원하지 않는다", "없다고 가정한다"는 형태로만 등장합니다.
- 문제·부족한 점:
  - Prefix Cache가 동작하려면 요청이 끝나도 Block을 바로 비우지 않고, Reference Count가 0인 Block을 "재사용 가능하지만 필요하면 빼앗을 수 있는" 상태로 남겨 두어야 합니다(vLLM은 이런 Block을 LRU 순서의 free queue에 두고, 새 할당 시 가장 오래된 것부터 evict합니다). 이 부분이 없으면 1.2절의 "Finished → KV Cache 해제"와 6장의 캐시 재사용이 서로 모순처럼 읽힙니다.
  - Copy-on-Write는 정의 없이 두 번 등장합니다. PagedAttention 논문의 핵심 이점 중 하나가 Parallel Sampling(n>1)과 Beam Search에서 Prompt Block을 공유하고, 마지막 Block에 쓰기가 생길 때만 복사하는 것인데 본문에는 이 내용이 없습니다.
  - Block 단위 캐시라서 마지막 미완성 Block은 캐시되지 않는다는 점(표 1015줄에만 있음)이 히트율에 주는 영향도 설명되지 않습니다.
- 보강 제안: 6.3절 뒤에 "6.3.1 Block의 수명과 Eviction" 소절을 추가해 Reference Count 증감, Ref 0 Block의 LRU 보관, 할당 시 Eviction 순서를 그림 하나로 보여 줍니다. 3.3절 또는 6절에 "Block 공유와 Copy-on-Write" 소절을 추가해 n=2 샘플링 예시(Prompt Block 공유 → 첫 Decode에서 마지막 Block 복사)를 보여 줍니다. 1.2절 그림에는 "Prefix Cache 사용 시 Block은 캐시로 남음"이라는 주석을 답니다. 13.2절의 `BlockManager`에 `ref_count` 확장 과제를 실습으로 제시할 수 있습니다.
- 확신도: 높음

#### [우선순위 중] [사실 오류·오래된 정보 의심] Part 10·12의 엔진 현황이 2025년 이후 변화를 반영하지 않음

- 위치: `chapters/04-model-serving.qmd:1470-1487` (10.4 Preemption), `1651-1721` (Part 12), `1704-1706` (12.3)
- 현재 내용: Preemption 방식으로 Recomputation과 Swapping을 대등하게 소개합니다. TensorRT-LLM은 "현대 TensorRT-LLM에는 PyTorch 기반 실행 경로도 있으므로"라고 씁니다. vLLM 내부 구조를 공부하라고 권하지만 V0/V1 구분은 없습니다.
- 문제·부족한 점:
  - vLLM은 2025년에 V1 엔진으로 전환했고 V0 코드는 제거되었습니다. V1 Scheduler는 Prefill/Decode를 구분하지 않는 토큰 단위 스케줄링, 기본 활성화된 Chunked Prefill과 Prefix Caching, Recompute 방식의 Preemption을 사용하며 V0의 CPU Swap Preemption은 지원하지 않습니다(KV를 CPU 등으로 내리는 기능은 KV Connector/Offloading으로 분리됨). 15장에서 추천하는 "Inside vLLM" 글도 V1 기준입니다. 독자가 옛 블로그나 논문(V0 기준)을 읽으면 구조가 맞지 않아 혼란스러울 수 있습니다. (확신도 중간~높음)
  - TensorRT-LLM은 1.0(2025) 이후 PyTorch 기반 경로가 기본이고 TensorRT Engine Build 경로는 레거시에 가깝습니다. "PyTorch 경로도 있다"보다 "PyTorch 경로가 기본"이 현재 상태에 가깝습니다. (확신도 중간)
- 보강 제안: 12.1절 vLLM 설명에 "V1 엔진(2025) 기준" 한 문단을 추가하고, 10.4절 표에 "vLLM V1 기본 = Recompute, Swap은 별도 Offloading 계층으로 이동" 주석을 답니다. 12.3절 TensorRT-LLM 문장을 현재 상태로 고칩니다. 엔진 버전 의존 서술 옆에 "2026년 말 기준"을 표시하면 이후 갱신이 쉬워집니다.
- 확신도: 중간~높음

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] Decode Roofline Simulator가 GPU를 바꿀 수 없고 메모리 초과를 표시하지 않음

- 위치: `chapters/04-model-serving.qmd:285-320` (2.4 Decode Roofline Simulator)
- 현재 내용: Bandwidth 슬라이더는 500~8,000 GB/s까지 움직이지만 `peak = 312e12`로 고정됩니다. Context 32K, Batch 256까지 선택할 수 있습니다.
- 문제·부족한 점:
  - Bandwidth를 8 TB/s(B200 수준)로 올려도 Compute 상한은 A100 그대로라서, 실제 GPU 조합과 다른 Ridge Point가 나옵니다.
  - 기본 7B 모델에서 Batch 256 × Context 32K를 선택하면 KV Cache가 1 TB를 넘는데, 시뮬레이터는 Throughput을 정상적으로 계산해 보여 줍니다. 4.3절과 같은 이유로 "메모리에 올라가는가"가 Throughput보다 먼저 확인해야 할 조건입니다.
- 보강 제안: GPU 프리셋(A100 80GB: 312 TFLOPS / 2.04 TB/s / 80 GB, H100 SXM: 약 989 TFLOPS / 3.35 TB/s / 80 GB, H200: 약 989 / 4.8 TB/s / 141 GB, B200: 약 2.25 PFLOPS dense BF16 / 8 TB/s / 약 180 GB)을 선택하게 하고, "가중치 + KV > HBM 용량"이면 "메모리 초과: 이 Batch는 올릴 수 없음"을 표시합니다. 가능하면 "이 GPU에 올릴 수 있는 최대 Batch"도 카드로 보여 줍니다.
- 확신도: 높음 (H100·B200 수치는 dense BF16 기준이며 SKU별로 약간 다릅니다.)

#### [우선순위 중] [설명 부족] KV 전송 비용을 무엇과 비교해야 하는지 빠져 있고, 대역폭 표기가 모호함

- 위치: `chapters/04-model-serving.qmd:1350-1392` (9.3 KV Cache 전송 비용, KV Transfer Calculator)
- 현재 내용: 8K Context 1 GiB를 여러 대역폭으로 나눈 전송 시간 표를 보여 주고, "Disaggregation이 유리하려면 이익이 전송 비용보다 커야 한다"고 씁니다. 대역폭 항목은 "100 GB/s GPU Link", "450 GB/s GPU Link"입니다.
- 문제·부족한 점:
  - 전송 시간만 있고 비교 대상이 없습니다. 같은 8K Prompt의 Prefill은 가중치 연산만 $2\times7\text{B}\times8192\approx115$ TFLOPs로 A100 Peak에서도 약 0.37 s입니다. 400 Gbps 전송 21.5 ms는 Prefill 시간의 약 6%입니다. 더 일반적으로 "토큰당 KV 바이트(128 KiB) ÷ 토큰당 Prefill FLOPs(14 GFLOPs)"가 상수이므로, 전송/연산 비율은 Context 길이와 거의 무관하고 모델 구조(GQA·MLA)와 GPU의 FLOPs/네트워크 대역폭 비율로 결정된다는 점이 Disaggregation이 실용적인 이유입니다.
  - "450 GB/s GPU Link"가 무엇인지 표기가 없습니다. H100 NVLink 4의 방향당 대역폭(양방향 합계 900 GB/s)으로 보이는데, P/D Pool은 보통 다른 노드에 있으므로 실제 경로는 GPU당 400 Gbps(50 GB/s) 급 RDMA NIC인 경우가 많습니다. Chapter 5 시뮬레이터(`chapters/05-distributed.qmd:333`)는 450을 "NVLink 4 GPU aggregate"로 표기하고 있어 두 챕터의 표기가 다릅니다.
  - TP로 분할된 Prefill/Decode 인스턴스는 각 GPU가 자기 KV Shard를 병렬로 보내므로 유효 대역폭이 GPU 수만큼 늘어난다는 점도 빠져 있습니다.
- 보강 제안: 9.3절 표에 "같은 Context의 Prefill 시간" 열을 추가하고, Calculator에 Prefill 시간 대비 전송 비율을 카드로 보여 줍니다. 대역폭 항목을 "NVLink 4 (H100, 방향당 450 GB/s)", "InfiniBand NDR / RoCE 400 Gbps (GPU당 NIC 1개)"처럼 실제 링크 이름으로 바꾸고 Chapter 5의 해당 표·시뮬레이터로 링크합니다. MLA 모델(Chapter 3 7.5절)에서는 같은 Context의 KV가 훨씬 작아진다는 비교도 한 줄 추가할 수 있습니다.
- 확신도: 높음 (수치 계산), 중간 (일반적인 배치 형태)

#### [우선순위 중] [설명 부족] Pool 크기 산정에서 Decode 처리량이 SLO에 의존한다는 점이 빠져 있음

- 위치: `chapters/04-model-serving.qmd:1394-1410` (9.4 Prefill Pool과 Decode Pool의 크기 결정)
- 현재 내용: $N_dC_d>\lambda E[T_{\text{out}}]$로 Decode GPU 수를 정하고, "Decode GPU가 1,000 tokens/s"를 예시로 씁니다.
- 문제·부족한 점: 4.3절에서 본 것처럼 Decode 처리량은 Batch Size에 따라 수천 tokens/s까지 올라가지만 그만큼 TPOT가 나빠집니다. 따라서 $C_d$는 상수가 아니라 "TPOT SLO를 만족하는 최대 Batch에서의 처리량"으로 정의해야 하고, $C_p$도 TTFT SLO에 따라 달라집니다. 이 정의가 없으면 4.3절의 5,000 tokens/s 이상 수치와 9.4절의 1,000 tokens/s가 서로 맞지 않는 것처럼 보입니다. 또한 예시는 등호에서 정확히 2개, 5개가 나오는데 식은 엄격한 부등호(>)라서 예시 결과와 식이 어긋납니다.
- 보강 제안: $C_d(\text{SLO}_{\text{TPOT}})$처럼 SLO의 함수로 표기하고, 4.3절 그래프에서 "TPOT ≤ 20 ms이면 Batch ≤ 86, 이때 Throughput ≈ 4,300 tokens/s"처럼 읽어내는 예시를 한 줄 추가합니다. 1,000 tokens/s의 가정(모델 크기, SLO)도 명시합니다. 이 절은 DistServe의 Goodput 기반 배치 탐색과 연결되므로 11.3절로 링크하면 좋습니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] CUDA Graph 절에 Launch Overhead의 크기와 Padding·Piecewise의 의미가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:1044-1161` (Part 7 CUDA Graph)
- 현재 내용: "GPU 연산 자체가 매우 짧다면 ... Kernel Launch 비용이 무시할 수 없는 수준이 된다"고 씁니다. 7.3절은 "남는 슬롯을 안전하게 Padding할 수 있다", "piecewise capture 등 더 다양한 전략도 사용한다"로 끝납니다.
- 문제·부족한 점:
  - 얼마나 큰 문제인지 숫자가 없습니다. 예를 들어 32-layer 모델의 Decode 1 step은 layer당 10~20개 Kernel로 수백 개 Kernel을 실행하고, Kernel 하나당 CPU 측 Launch·Python 오버헤드가 수 µs~수십 µs이므로 합계가 수 ms에 이를 수 있습니다. 이는 4.3절의 Decode step 7 ms와 같은 규모라서 "작은 모델·작은 Batch일수록 CUDA Graph 효과가 크다"는 결론이 숫자로 보입니다.
  - 왜 Padding이 "안전한지"(Padding 슬롯은 dummy slot에 쓰고 결과를 버림, Attention metadata도 dummy로 채움)와 Padding 비용(Batch 12 → 16에서 25% 추가 계산)이 빠져 있습니다.
  - Piecewise capture가 무엇이고 왜 필요한지 설명이 없습니다. Attention은 요청별 Context 길이·Block Table이 매번 달라 Graph에 담기 어렵기 때문에, Attention을 Graph 밖에 두고 나머지 구간만 Capture하는 방식입니다(vLLM V1은 `torch.compile`과 결합한 piecewise 방식이 기본이고, Full Graph 모드도 지원합니다).
  - CUDA Graph를 주로 Decode에 적용하고 큰 Prefill에는 효과가 작은 이유(Prefill은 Kernel이 길어 Launch 비용 비중이 작고 shape가 다양함)도 빠져 있습니다.
- 보강 제안: 7.1절에 Kernel 수 × Launch 비용 추정 예시와 작은 시뮬레이터(Kernel 수, Kernel 평균 시간, Launch 비용 → GPU Idle 비율)를 추가합니다. 7.3절에 Padding 처리와 Piecewise의 이유를 각각 한 단락으로 씁니다. 7.2절 코드에는 Replay 결과 `y`가 다음 Replay에서 덮어써지므로 필요하면 `clone()`해야 한다는 점을 한 줄 덧붙입니다.
- 확신도: 중간 (Kernel 수와 Launch 비용은 모델·구현에 따라 다르므로 범위로 제시하는 것이 안전합니다.)

#### [우선순위 중] [설명 부족] 10.5절 Scheduler 코드가 Chunked Prefill 중인 요청과 FCFS 순서를 잘못 다룸

- 위치: `chapters/04-model-serving.qmd:1489-1527` (10.5 Scheduler의 개념적 코드)
- 현재 내용: running의 모든 요청에 토큰 1개를 할당하고, waiting 요청은 할당할 수 없으면 `continue`로 건너뜁니다.
- 문제·부족한 점:
  - Chunked Prefill 중인 요청도 running에 있으면 1 토큰만 받게 되어, 5장에서 설명한 Chunked Prefill이 이 코드에서는 동작하지 않습니다(13.4절의 Unified Scheduler는 `pending_tokens`로 이 문제를 풉니다).
  - waiting에서 `continue`를 쓰면 메모리가 부족한 앞 요청을 건너뛰고 뒤의 짧은 요청을 먼저 받으므로 FCFS가 깨지고, 긴 요청이 계속 밀리는 starvation이 생길 수 있습니다. 실제 vLLM은 이 경우 대기열 처리를 중단합니다.
  - running 요청이 `can_allocate`에 실패하면 조용히 건너뛰는데, 실제 엔진은 이때 10.4절의 Preemption을 실행합니다. 바로 앞 절과 코드가 연결되지 않습니다.
- 보강 제안: running 루프를 `num_tokens = min(req.pending_tokens, budget)`로 바꾸고, 할당 실패 시 가장 낮은 우선순위 요청을 preempt하는 분기를 추가합니다(주석 대신 코드로). waiting 루프는 `break`로 바꾸고, "`continue`를 쓰면 어떤 문제가 생기는가"를 연습 문제로 남기면 좋습니다. 13.4절도 같은 `continue` 패턴이므로 함께 언급합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] Multi-GPU Serving과 클러스터 단위 Serving이 빠져 있음

- 위치: `chapters/04-model-serving.qmd:2049` (14.1 옵션 표의 `tensor-parallel-size`), `2393-2397` (다음 챕터), Part 9·12 전반
- 현재 내용: `tensor-parallel-size`는 옵션 표에 "Tensor Parallel GPU 수"로만 등장합니다. 마지막 절은 "Chapter 4까지는 주로 단일 GPU 또는 하나의 논리적인 GPU Pool"이라고 씁니다.
- 문제·부족한 점:
  - 70B 이상 모델이나 MoE 모델은 단일 GPU에 올라가지 않으므로 Serving에서 TP, Expert Parallelism, DP Attention(Attention은 DP, MoE는 EP로 나누는 DeepSeek 방식)이 필수입니다. 이 책은 Chapter 7 §23(Inference에서의 TP)과 Chapter 9 §22(MoE Serving)에서 이 주제를 다루는데, Chapter 4에서 이 절들로 가는 전방 참조가 없습니다.
  - 여러 엔진 인스턴스 앞단의 Router(Prefix Cache를 고려한 라우팅, KV 사용량 기반 부하 분산), 오토스케일링, 그리고 이를 묶는 프레임워크(NVIDIA Dynamo, llm-d, SGLang Router 등)가 빠져 있습니다. 6.5절에서 강조한 Prefix Cache Hit는 요청이 같은 인스턴스로 가야만 생기므로, 라우팅 없이는 실제 서비스에서 효과가 크게 줄어듭니다.
  - KV Cache를 GPU 밖(CPU 메모리, SSD, 원격 저장소)까지 계층적으로 두는 방식(LMCache, SGLang HiCache, Mooncake Store)이 빠져 있습니다. 긴 Context Agent 워크로드가 많아진 2026년에는 Prefix Caching의 실질적인 확장입니다.
- 보강 제안: Part 9 뒤 또는 Part 12 앞에 "클러스터 단위 Serving" 절을 추가해 (1) 인스턴스 내부 병렬화: TP/EP/DP Attention 개요와 Chapter 7 §23, Chapter 9 §22 링크, (2) Prefix-aware Routing 예시(동일 System Prompt 요청을 같은 인스턴스로 보냈을 때와 무작위 분산했을 때의 Hit율 비교 그림), (3) KV 계층 저장 구조 그림을 넣습니다. "다음 챕터" 절에도 Chapter 7·9의 Serving 절을 언급합니다.
- 확신도: 높음 (빠진 주제), 중간 (프레임워크 이름과 현황)

#### [우선순위 중] [빠진 주제] Serving 관점의 양자화와 Structured Output이 이름만 나옴

- 위치: `chapters/04-model-serving.qmd:2179-2181` (14.5 표의 "Quantization", "KV Quantization"), `2251`, `2259` (최종 개념 정리 카드), `1665` (SGLang "구조화된 생성")
- 현재 내용: 양자화는 해결책 표와 카드에만 등장하고 본문 설명이 없습니다. SGLang의 강점으로 "구조화된 생성"을 꼽지만 무엇인지 설명이 없습니다.
- 문제·부족한 점:
  - Chapter 1 §11은 Weight-only 양자화의 기본 원리만 다룹니다. Serving에서 중요한 판단, 즉 "작은 Batch(Memory-bound)에서는 Weight-only INT4/AWQ가 유리하고, 큰 Batch(Compute-bound)에서는 FP8 W8A8이나 Blackwell의 FP4처럼 연산까지 저정밀도로 하는 방식이 유리하다", "FP8 KV Cache는 Batch 용량과 KV 읽기량을 절반으로 줄인다"는 내용은 이 챕터의 Roofline·KV 계산과 바로 이어지는데 빠져 있습니다. 2.4절 시뮬레이터의 Weight Precision 라디오 버튼도 이 내용이 있어야 의미가 생깁니다.
  - Structured Output(JSON Schema, 문법 기반 제약 디코딩)은 Agent·Tool Calling 서비스(6.5절, Chapter 13)의 핵심 기능이고, Sampler 단계에서 Logit Mask를 적용하는 방식이라 Part 1의 Sampler 구성 요소와 연결됩니다.
- 보강 제안: Part 11 앞이나 Part 7 뒤에 "Serving에서의 양자화" 절을 짧게 추가해 Weight-only vs W8A8 vs KV Cache 양자화를 Roofline 위치와 함께 표로 정리하고, 2.4절 시뮬레이터에 KV Precision 옵션을 추가합니다. Sampler 설명에 Temperature·Top-p와 함께 Grammar 기반 Logit Mask를 한 단락으로 넣고, 12.1절 SGLang 설명과 연결합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] M/M/1 식의 기호가 정의되지 않고, Little's Law를 용량 계획에 연결하지 않음

- 위치: `chapters/04-model-serving.qmd:1618-1634` (11.4 Queueing Theory)
- 현재 내용: $W=\frac{1}{\mu-\lambda}$를 제시하지만 $\mu$를 정의하지 않습니다. Little's Law 예시는 "평균 100개의 요청이 존재한다"에서 끝납니다.
- 문제·부족한 점:
  - $\mu$(서비스율)와 이용률 $\rho=\lambda/\mu$를 정의하지 않으면 "포화될수록 지연이 급격히 증가한다"는 직관이 식에서 보이지 않습니다. $W=\frac{1}{\mu(1-\rho)}$로 쓰면 $\rho\to1$일 때 발산한다는 점이 바로 보입니다.
  - Little's Law는 이 챕터에서 바로 쓸 수 있습니다. 동시에 시스템에 있는 요청 100개 × 요청당 KV(Context 2K 기준 256 MiB) = 25 GiB이므로, 이 부하를 받으려면 KV 공간이 그만큼 필요하다는 용량 계획 계산으로 이어집니다. 지금은 Queueing 이론이 앞 Part와 분리되어 있습니다.
  - 10.2절의 $\lambda_1, \lambda_2$(가중치), 9.4절과 11.4절의 $\lambda$(도착률)가 같은 기호라서 혼동될 수 있습니다.
- 보강 제안: $\mu$, $\rho$ 정의와 $W$ vs $\rho$ 그래프(또는 작은 시뮬레이터)를 추가하고, Little's Law → 필요한 동시 요청 수 → 필요한 KV 메모리 → 필요한 GPU 수로 이어지는 예시를 한 단락 추가합니다. 10.2절 가중치 기호는 $\gamma_1, \gamma_2$ 등으로 바꿉니다.
- 확신도: 높음

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] 14.2절 벤치마크에서 Goodput과 KV 지표를 얻는 방법이 빠져 있음

- 위치: `chapters/04-model-serving.qmd:2070-2091` (14.2 Serving Benchmark)
- 현재 내용: `vllm bench serve` 명령을 보여 주고 "TTFT, TPOT, ITL, Output Throughput, Request Goodput, GPU Memory Usage, KV Cache Usage, Preemption 횟수"를 기록하라고 씁니다.
- 문제·부족한 점:
  - 제시된 명령에는 SLO 지정이 없어서 Goodput이 출력되지 않습니다. vLLM 벤치마크는 `--goodput ttft:500 tpot:50`처럼 SLO를 넘겨야 Request Goodput을 계산합니다(11.3절의 SLO 예시와 같은 값을 쓰면 본문과 연결됩니다).
  - KV Cache Usage와 Preemption 횟수는 벤치마크 출력이 아니라 서버의 `/metrics` Prometheus 엔드포인트(예: `vllm:kv_cache_usage_perc`, `vllm:num_preemptions_total` 계열)에서 읽어야 하는데, 어디서 얻는지가 없습니다. 메트릭 이름은 버전에 따라 바뀌므로 `curl localhost:8000/metrics | grep -i kv`처럼 확인 방법을 제시하는 편이 안전합니다.
  - `random` 데이터셋은 Prefix가 거의 겹치지 않으므로 Prefix Cache 실험(14.4절)에는 공통 Prefix를 갖는 데이터셋 옵션이 필요하다는 점도 빠져 있습니다.
  - `--request-rate`가 Poisson 도착을 가정한다는 점을 쓰면 11.4절의 Queueing 모델과 연결됩니다.
- 보강 제안: 명령에 `--goodput` 옵션을 추가하고, `/metrics`에서 KV 사용률과 Preemption을 확인하는 명령을 함께 제시합니다. Prefix Cache 실험용으로 공통 Prefix 데이터셋 옵션(`--dataset-name prefix_repetition` 등, 버전에 따라 이름 확인 필요)을 언급합니다.
- 확신도: 중간 (`--goodput` 옵션은 높음, 메트릭·데이터셋 이름은 버전에 따라 다름)

#### [우선순위 중] [독자 관점] 정의 없이 등장하는 용어: Persistent Batch, Selective Batching, Teacher Forcing, Async Scheduling

- 위치: `chapters/04-model-serving.qmd:2275` (최종 개념 정리의 "Persistent Batch"), `2195` (Orca의 "Selective Batching"), `1212` (8.2의 "Teacher Forcing"), `2267` ("Kernel Fusion")
- 현재 내용: 카드와 논문 소개에 용어만 나옵니다.
- 문제·부족한 점:
  - "Persistent Batch"는 본문 어디에도 설명이 없습니다(vLLM V1이 iteration 사이에 입력 Tensor를 다시 만들지 않고 변경분만 갱신하는 기법). Execution Overhead 카드의 3개 항목 중 하나가 본문에 없는 셈입니다.
  - 같은 맥락에서 CPU 스케줄링과 GPU 실행을 겹치는 Async/Overlap Scheduling(SGLang의 overlap scheduler, vLLM의 async scheduling)이 빠져 있습니다. 14.3절 Timeline 그림의 "Idle Gap (CPU 병목)"을 줄이는 대표 기법이므로 함께 설명하면 그림의 의미가 살아납니다.
  - Orca의 Selective Batching은 4.4절 Flattening("Linear는 합쳐서, Attention은 요청별로")과 같은 아이디어인데 연결되어 있지 않습니다.
  - Teacher Forcing은 학습 개념이라 Serving 독자에게 생소할 수 있습니다. 한 줄 정의나 Chapter 3·11 참조가 필요합니다.
- 보강 제안: Part 7 끝에 "CPU 오버헤드를 줄이는 다른 기법" 소절을 추가해 Persistent Batch와 Async Scheduling을 그림 한 장(겹치기 전/후 Timeline)으로 설명합니다. 4.4절에 "Orca는 이를 Selective Batching이라고 불렀다"는 연결 문장을 넣습니다. 8.2절에 Teacher Forcing 한 줄 정의를 넣습니다.
- 확신도: 높음 (용어 미정의), 중간 (Persistent Batch 세부 구현)

#### [우선순위 중] [설명 부족] Speculative Decoding을 Continuous Batching 엔진에 넣을 때의 문제가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:1271-1275` (8.4 끝), `1319-1330` (8.6 발전 방향)
- 현재 내용: "거절된 후보의 KV Cache는 논리적으로 Rollback해야 한다"고만 씁니다. 8.6절 표는 Medusa, EAGLE, Tree speculation, MTP를 한 줄씩 소개합니다.
- 문제·부족한 점:
  - Paged KV Cache에서 Rollback이 무엇인지(이미 쓴 Slot은 그대로 두고 `num_computed_tokens`만 되돌려 다음 step이 덮어씀, 넘친 Block만 반환) 설명이 없습니다. 13장의 `num_computed_tokens` 구조로 바로 설명할 수 있는 내용입니다.
  - 배치 안에서 요청마다 채택 길이가 다르므로 다음 step의 Query 길이가 요청마다 달라진다는 점, 즉 4.4절의 Ragged Batch가 Decode에서도 생긴다는 점이 빠져 있습니다. CUDA Graph와의 상호작용(7.3절)도 같은 이유로 복잡해집니다.
  - Tree speculation은 "트리 형태로 검증"만 있고, 여러 분기를 한 번에 검증하려면 Tree Attention Mask가 필요하다는 핵심이 없습니다.
  - 표에 연도와 현재 위상이 없습니다. 2025~2026년 기준으로 EAGLE-3와 MTP(DeepSeek-V3 등 모델이 학습한 MTP 헤드를 Draft로 사용)가 주요 엔진의 주력 방식이고, n-gram·suffix 방식은 코드 편집처럼 반복이 많은 Agent 워크로드에서 쓰입니다.
- 보강 제안: 8.4절에 "Paged KV에서 Rollback" 단락과 작은 그림(Block 안에서 무효 Slot 표시)을 추가합니다. 8.6절 표에 연도·대표 논문·엔진 지원 열을 추가하고, Tree Attention Mask 예시(2분기 트리의 Mask 행렬)를 하나 넣습니다.
- 확신도: 높음 (구조 설명), 중간 (방식별 현재 위상)

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] 3.2절 단편화 그림이 External Fragmentation을 보여 주지 않고, 원 논문의 수치가 없음

- 위치: `chapters/04-model-serving.qmd:349-382` (3.2 기존 메모리 할당 방식의 문제)
- 현재 내용: 요청별 16 슬롯 고정 예약 그림 하나로 세 가지 문제(Internal, External, Over-reservation)를 설명합니다.
- 문제·부족한 점: 그림은 Over-reservation과 Internal Fragmentation만 보여 줍니다. External Fragmentation(빈 공간 총량은 충분하지만 연속 구간이 없어 새 요청을 못 받는 상황)은 그림에 없어서, 세 항목 중 하나는 말로만 남습니다. 또한 PagedAttention 논문이 보고한 "기존 시스템은 KV 메모리 중 실제 토큰 상태에 쓰이는 비율이 약 20~38%, vLLM은 낭비가 4% 미만" 같은 수치를 넣으면 문제의 크기가 전달됩니다.
- 보강 제안: 요청 A, C가 끝난 뒤 생긴 두 빈 구간 사이에 큰 요청이 들어가지 못하는 External Fragmentation 그림을 추가하고, 논문 수치를 출처와 함께 한 줄 넣습니다. 3.3절에는 GPU 가상 메모리 API로 연속 주소를 유지하는 대안(vAttention, 2024)을 한 줄 언급하면 "왜 하드웨어 페이지 테이블을 쓰지 않는가"라는 질문에 답이 됩니다.
- 확신도: 중간 (논문 수치는 기억에 근거하므로 원문 확인 권장)

#### [우선순위 하] [설명 부족] 3.4절의 "20 GiB KV 공간"이 어디서 나오는지 설명이 없음

- 위치: `chapters/04-model-serving.qmd:459` (3.4 실제 KV Cache Tensor Shape), `2046` (14.1 `gpu-memory-utilization`)
- 현재 내용: "GPU에 20 GiB의 KV Cache 공간이 있다면 10,240개의 Block을 확보할 수 있다." 14.1절에서는 `gpu-memory-utilization`을 "엔진의 GPU 메모리 사용 목표 비율"로 설명합니다.
- 문제·부족한 점: 실제 엔진이 KV Block 수를 정하는 과정(전체 메모리 × utilization − 가중치 − 프로파일링으로 측정한 최대 Activation − CUDA Graph 메모리 = KV 공간 → Block 수)이 빠져 있습니다. 이 계산을 알면 14.1절 옵션의 효과와 서버 시작 로그의 "KV cache 용량 / 최대 동시 요청 수" 메시지를 이해할 수 있습니다.
- 보강 제안: 3.4절에 A100 80GB, utilization 0.9 기준의 예산 분해(가중치 14 GB, Activation 수 GB 등 → KV 공간 → Block 수 → Context 2K 기준 최대 동시 요청 수)를 표 하나로 추가하고, 14.1절에서 이 표를 참조합니다.
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] Chapter 3과 기호·내용이 겹치거나 다름

- 위치: `chapters/04-model-serving.qmd:326-345` (3.1 KV Cache의 메모리 문제), `427-435` (Block Size $S$), `808-829` (Prompt 길이 $T$)
- 현재 내용: Chapter 4는 Block Size를 $S$, 시퀀스 길이를 $T$로 씁니다. 3.1절의 토큰당 128 KiB 표는 Chapter 3 10.5절 표와 거의 같습니다.
- 문제·부족한 점: Chapter 3(`chapters/03-transformer.qmd:1594-1600`, `1783-1797`)은 $S$를 시퀀스 길이로 씁니다($M_{\text{KV}}=2LBH_{kv}Sd_hb$, $F_{\text{decode}}=4BSD$). 두 챕터를 이어 읽는 독자는 Chapter 4의 $\text{Slot}=pS+o$에서 $S$를 시퀀스 길이로 오해할 수 있습니다. 또 Chapter 3 10.6절이 이미 Paged KV Cache 그림을 보여 주고 "Chapter 4에서 자세히 다룰 것"이라고 예고하는데, Chapter 4 3.1~3.3절은 이를 다시 처음부터 설명하고 Chapter 3을 참조하지 않습니다. 첨자 표기도 $H_{KV}$(Chapter 4)와 $H_{kv}$(Chapter 3)로 다릅니다.
- 보강 제안: Block Size 기호를 $B_s$ 또는 $S_{\text{blk}}$로 바꾸거나, 3.3절에 "여기서 $S$는 Block Size이며 Chapter 3의 시퀀스 길이 $S$와 다르다"를 명시합니다. 3.1절 첫머리에 "Chapter 3 10.4~10.6절의 식과 계산기를 다시 사용한다"는 연결 문장을 넣고 중복 표는 줄입니다.
- 확신도: 높음

#### [우선순위 하] [사실 오류·오래된 정보 의심] 기준 GPU가 A100뿐이라 2026년 독자에게는 비교 기준이 부족함

- 위치: `chapters/04-model-serving.qmd:224-231` (2.3 GPU Roofline Model과 Serving)
- 현재 내용: A100 80GB SXM(312 TFLOPS, 2.039 TB/s, Ridge 약 153)을 예시로 씁니다.
- 문제·부족한 점: 수치 자체는 맞습니다. 다만 2026년 말 Serving의 주력은 H100/H200/B200 계열이고, Ridge Point가 약 300 수준으로 A100의 두 배입니다. Ridge Point가 높아질수록 Decode가 Compute-bound에 도달하려면 더 큰 Batch가 필요하다는 점이 Batch·Speculative Decoding 판단에 영향을 주므로, 최신 GPU 수치를 한 줄이라도 비교해 두면 좋습니다. Chapter 1은 가상 GPU(140 TFLOPS / 1 TB/s)를 쓰므로 Chapter 4가 실제 GPU 수치를 보여 주는 첫 장소입니다.
- 보강 제안: 2.3절에 A100, H100 SXM(dense BF16 약 989 TFLOPS / 3.35 TB/s, Ridge 약 295), B200(dense BF16 약 2.25 PFLOPS / 약 8 TB/s, Ridge 약 280) 비교 표를 추가하고 "세대가 바뀌어도 Ridge Point는 비슷하거나 커지므로 Decode의 Memory-bound 성격은 유지된다"는 해석을 붙입니다.
- 확신도: 중간~높음 (B200은 SKU·전력 설정에 따라 수치가 다름)

#### [우선순위 하] [독자 관점] 8.5절 시뮬레이터 아래 고정 문장이 슬라이더 결과와 어긋남

- 위치: `chapters/04-model-serving.qmd:1313`
- 현재 내용: 시뮬레이터 출력이 이미 "현재 가정에서는 일반 Decode보다 빠르다/느리다"를 동적으로 보여 주는데, 그 아래 정적 문장 "현재 가정에서는 일반 Decode보다 빠르다."가 다시 있습니다.
- 문제·부족한 점: 슬라이더를 움직여 Speedup이 1 미만이 되면 시뮬레이터 출력과 본문 문장이 서로 반대 내용을 말합니다.
- 보강 제안: 정적 문장을 지우거나 "기본값(k=5, α=80%, Draft 10%, 검증 120%)에서는 약 2.17배"처럼 기본값 조건을 명시한 문장으로 바꿉니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] Part 15 논문 목록에 Serving의 주요 후속 연구가 빠져 있음

- 위치: `chapters/04-model-serving.qmd:2187-2239` (Part 15 주요 논문 및 학습 자료)
- 현재 내용: Orca, FlashAttention, PagedAttention, Speculative Decoding, SGLang, Sarathi-Serve, DistServe, EAGLE이 있습니다.
- 문제·부족한 점: 본문에서 다룬 주제와 직접 이어지는 논문이 빠져 있습니다. Splitwise(2024, P/D 분리), Mooncake(2024~2025, KV 중심 분리 아키텍처), FlashInfer(2025, Paged KV Attention Kernel 라이브러리), Medusa(2024), EAGLE-2/3(2024~2025), Flash-Decoding(2023, 긴 Context Decode에서 KV 축 분할), vAttention(2024) 등입니다. 특히 Flash-Decoding은 "Batch가 작고 Context가 길 때 Decode Attention이 SM을 다 쓰지 못한다"는, 본문에 없는 병목을 다룹니다. Speculative Decoding 항목도 같은 시기의 DeepMind 논문(Chen et al., 2023, Speculative Sampling)을 함께 적으면 출처가 정확해집니다.
- 보강 제안: 위 논문을 연도별로 추가하고, 본문에서 Flash-Decoding을 3.7절 "PagedAttention과 FlashAttention의 차이" 뒤에 한 단락으로 소개합니다.
- 확신도: 중간 (연도는 arXiv/학회 기준에 따라 1년 차이 날 수 있음)

#### [우선순위 하] [독자 관점] Quiz가 Part 7, 10, 11.4를 다루지 않음

- 위치: `chapters/04-model-serving.qmd:2291-2391` (이해도 확인)
- 현재 내용: 7문항이 PagedAttention, Batching, Chunked Prefill, Prefix Cache, Speculative Sampling, Disaggregation, Goodput을 다룹니다. 모든 정답은 본문으로 뒷받침됩니다.
- 문제·부족한 점: CUDA Graph(Part 7), Scheduling·Preemption(Part 10), Little's Law(11.4)는 문항이 없습니다. 또한 대부분 정의를 고르는 문항이라, 이 챕터의 강점인 계산(KV 크기, Ridge Point, 기대 채택 토큰 수)을 확인하는 문항이 없습니다.
- 보강 제안: 계산형 문항 2~3개를 추가합니다. 예: "Context 4K 요청 50개의 KV Cache는?"(25 GiB), "α=0.8, k=4일 때 검증당 기대 토큰 수는?"(약 3.36), "CUDA Graph가 Prefill보다 Decode에서 효과가 큰 이유는?", "초당 20 요청, 평균 체류 3초일 때 시스템 안 평균 요청 수는?"(60).
- 확신도: 높음

## Chapter 5 보강 분석

### 요약

- 서문(`index.qmd`)은 "6~10장의 Parallelism은 5장에서 설명한 통신 비용 모델을 계속 사용한다"고 안내하지만, 5장은 All-Reduce의 시간식만 유도하고 All-Gather·Reduce-Scatter·All-to-All의 시간식은 제시하지 않습니다. 6장(`06-data-parallelism.qmd:1315`, `:1402`)과 9장(`09-expert-parallelism.qmd:1086`)은 그 식을 "Chapter 5에서 배운" 것으로 인용하므로, Collective별 비용 요약표가 가장 먼저 필요합니다.
- 2026년 말 기준으로 가장 큰 내용 공백은 In-network Reduction(NVLS, SHARP/CollNet)과 서버 간 네트워크 Topology(Fat-tree, Rail-optimized, Bisection Bandwidth, RoCE의 무손실 설정)입니다. NVLS는 표에 이름만 나오고, 클러스터 네트워크 구조는 다루지 않습니다.
- Ring 시간식에 쓰는 $B$가 "Ring에서 가장 느린 링크의 단방향 대역폭"이라는 정의가 없어서, Multi-node Ring과 Hierarchical All-Reduce가 왜 필요한지 정량적으로 설명되지 않습니다.
- Tree 시뮬레이터는 파이프라이닝하지 않은 Tree를 Ring과 비교하므로 큰 메시지에서 Tree가 실제보다 $\log N$배 불리하게 나옵니다. NCCL Protocol(LL/LL128/Simple), Channel과 SM 점유의 관계도 "왜"가 빠져 있습니다.
- TP Decode의 지연 시간 문제를 Ring 모델로만 설명하고, 실제 서빙 엔진이 쓰는 One-shot/Two-shot All-Reduce와 Symmetric Memory는 다루지 않습니다. 또 13.3절(Collective당 10μs)과 15.2절 시뮬레이터(Ring 단계당 5μs, TP=4에서 Collective당 30μs)의 가정이 서로 다릅니다.

### 발견 사항

#### [반영함] [상] [챕터 간 연결] All-Gather·Reduce-Scatter·All-to-All·Broadcast의 비용식(α 항 포함)이 없음

- 위치: `chapters/05-distributed.qmd:667-798` (5.4~5.7절), `:1030-1060` (7.5절 Ring All-Reduce의 통신량 유도), `:2147-2175` (14.1절 Collective별 통신량 계산기)
- 현재 내용: 7.5절은 All-Reduce에 대해서만 $T_{\text{ring}}=2(N-1)\alpha+2\frac{N-1}{N}\frac{M}{B}$를 유도합니다. All-Gather와 Reduce-Scatter의 $(N-1)/N$ 계수는 14.1절 계산기의 JavaScript 코드와 14.3절 busbw 표에만 간접적으로 나옵니다. All-to-All은 비용식이 전혀 없습니다.
- 문제·부족한 점: 6장 19~20절은 "Chapter 5에서 배운 Ring Collective 공식"으로 $T_{\text{AG}}=(N-1)\alpha+\frac{N-1}{N}M\beta$를 인용하고, 9장 11.2절은 $T_{\text{A2A}}\approx(q-1)\alpha+Q/BW$를 씁니다. 하지만 5장 본문에는 두 식 모두 없습니다. 또한 $M$이 "입력 크기"인지 "결합된 출력 크기"인지에 따라 계수가 달라지는데, 이 정의는 14.1절 계산기 아래 주석(`:2175`)에만 있습니다.
- 보강 제안: 7.5절 뒤에 "7.7 Collective별 비용 요약" 절을 추가합니다. 표의 열은 Collective, $M$의 정의(입력/출력/전체), 알고리즘, 순차 단계 수, Rank당 송신량, 시간식으로 구성합니다.
  - Ring All-Gather / Reduce-Scatter: $(N-1)\alpha+\frac{N-1}{N}\frac{M}{B}$ ($M$은 결합된 전체 크기)
  - Ring All-Reduce: $2(N-1)\alpha+2\frac{N-1}{N}\frac{M}{B}$
  - Pairwise All-to-All: $(N-1)\alpha+\frac{N-1}{N}\frac{M}{B}$ (Rank당 입력 $M$을 균등 분할한다고 가정). 실제 NCCL은 $N-1$개 Peer에 동시에 send/recv를 걸기 때문에 α 항이 겹칠 수 있다는 점도 덧붙입니다.
  - Pipelined Broadcast(Ring/Chain): 약 $(N-1+k)\left(\alpha+\frac{M}{kB}\right)$
  - Recursive Halving/Doubling(Rabenseifner): $2\log_2N\,\alpha+2\frac{N-1}{N}\frac{M}{B}$
  이 표를 6·7·9장이 그대로 참조하도록 절 번호를 고정하면, 각 장의 "Chapter 5에서 배운" 인용이 실제 본문을 가리키게 됩니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] In-network Reduction(NVLS, SHARP/CollNet)이 이름만 나오고 설명이 없음

- 위치: `chapters/05-distributed.qmd:1390` (9.6절 Algorithm 표의 "NVLS, CollNet"), `:1403`, `:1431` (9.7절 "NVSwitch의 Reduction 기능")
- 현재 내용: "현대 NCCL에는 Ring과 Tree 외에도 NVLink 기반의 In-network Reduction 및 다양한 하드웨어 특화 경로가 존재한다"는 한 문장뿐입니다.
- 문제·부족한 점: H100/H200/B200 NVSwitch 시스템과 GB200/GB300 NVL72에서 NCCL이 서버 내부 All-Reduce에 기본으로 고르는 경로가 NVLS(NVLink SHARP)입니다. NVLS는 Switch가 Reduction을 수행하므로 GPU당 송신량이 Ring 하한인 $2\frac{N-1}{N}M$보다 작아집니다(각 GPU가 약 $M$을 보내고 약 $M$을 받음). 이 사실을 모르면 독자가 nccl-tests에서 이론 NVLink 대역폭보다 높은 busbw를 보고 해석할 수 없습니다. 서버 간에서는 InfiniBand SHARP(Quantum-2/Quantum-X800 Switch)가 같은 역할을 하고, NCCL에서는 CollNet 알고리즘으로 노출됩니다.
- 보강 제안: 8장에 "8.6 In-network Reduction" 절을 추가합니다.
  - Switch가 Reduction을 수행하는 구조를 Mermaid로 그립니다(GPU → NVSwitch에서 합산 → Multicast로 전체 GPU에 결과 전달).
  - 송신량 비교: Ring $2\frac{N-1}{N}M$ 대 NVLS 약 $M$. 단계 수는 $O(1)$입니다.
  - 지원 조건: Hopper 이상 NVSwitch, CUDA Multicast Object, `NCCL_NVLS_ENABLE`. NVLS는 추가 메모리를 쓴다는 점(멀티캐스트 버퍼)도 적습니다.
  - IB SHARP와 CollNet(CollNetDirect/CollNetChain), NVLSTree(서버 내부 NVLS + 서버 간 Tree)를 한 표로 정리합니다.
  - 8.2절 Ring vs Tree 시뮬레이터에 "NVLS(이상적)" 선택지를 추가하는 방안도 좋습니다.
- 확신도: 높음 (NVLS의 존재와 Hopper 이상 지원), 중간 (NVLS의 정확한 송신량 계수)

#### [반영함] [상] [설명 부족] Ring 시간식의 $B$가 무엇인지 정의되지 않았고, Ring은 가장 느린 링크에 묶인다는 핵심이 빠짐

- 위치: `chapters/05-distributed.qmd:835-841` (6.1절 $\beta=1/B$), `:1048-1052` (7.5절), `:1227-1254` (8.5절 Hierarchical All-Reduce)
- 현재 내용: $B$를 "대역폭"이라고만 정의합니다. 7.5절은 Full-duplex 가정만 덧붙입니다.
- 문제·부족한 점: Ring All-Reduce에서 모든 Rank는 매 단계 동시에 다음 Rank로 보내므로, 한 단계의 시간은 Ring에서 가장 느린 Hop이 결정합니다. 즉 $B$는 "Ring을 구성하는 링크 중 최솟값의 단방향 대역폭"입니다. 이 정의가 없으면 다음 내용을 설명할 수 없습니다.
  - 서버 2대에 걸친 Ring은 NVLink(450GB/s)가 아니라 NIC(50GB/s)에 묶인다는 점
  - 8.5절 Hierarchical All-Reduce가 필요한 정량적 이유
  - 12.3절에서 TP를 서버 안에 두는 이유
  8.5절도 "더 효율적인 구현"의 단계만 나열하고 비용은 계산하지 않습니다.
- 보강 제안:
  - 6.1절 또는 7.5절에 "$B$ = Ring에서 가장 느린 링크의 단방향 대역폭"을 명시하고, 서버 2대(각 8 GPU, NVLink 450GB/s, GPU당 400Gbps NIC 50GB/s)에서 평면 Ring의 시간을 계산하는 예제를 넣습니다.
  - 8.5절에 2단계 Hierarchical 비용식을 추가합니다. 서버당 GPU $G$개, 서버 $K$개일 때
    $T\approx 2(G-1)\alpha_{\text{intra}}+2\frac{G-1}{G}\frac{M}{B_{\text{intra}}}+2(K-1)\alpha_{\text{inter}}+2\frac{K-1}{K}\frac{M/G}{B_{\text{inter}}}$
    서버 간 링크를 지나는 데이터가 GPU당 $M/G$로 줄어든다는 점을 숫자로 보여 줍니다.
  - 그림의 ①②③ 표시가 각각 Reduce, 서버 간 All-Reduce, Broadcast라는 범례가 본문에 없으므로 함께 적습니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] 서버 간 네트워크 Topology(Fat-tree, Rail-optimized, Bisection Bandwidth)와 RoCE 운용 조건이 빠짐

- 위치: `chapters/05-distributed.qmd:356-483` (Part 3), `:450` (3.4절 "적절하게 설계된 RoCE 네트워크"), `:1254` (8.5절 "서버당 여러 NIC를 병렬로 활용")
- 현재 내용: Part 3는 InfiniBand 세대별 Port 속도와 RDMA 개념만 다룹니다. 3.4절은 "적절하게 설계된 RoCE"라고만 쓰고 무엇이 "적절한 설계"인지 설명하지 않습니다.
- 문제·부족한 점: 8.5절의 "동일 Shard 담당 GPU끼리 All-Reduce"가 효율적인 이유는 Rail-optimized 설계(각 서버의 GPU $i$와 NIC $i$가 같은 Leaf Switch, 즉 같은 Rail에 연결됨) 때문인데, 이 개념이 없습니다. 9장 EP의 All-to-All 성능은 Bisection Bandwidth와 Oversubscription에 직접 좌우되는데, 5장에서 이 용어를 정의하지 않습니다. RoCE는 무손실 Ethernet(PFC), ECN, DCQCN 같은 Congestion Control이 필요하다는 점도 빠져 있습니다. 2025~2026년 신규 대형 클러스터에서 RoCE 계열(NVIDIA Spectrum-X, Ultra Ethernet Consortium 1.0 사양)의 비중이 커졌다는 맥락도 독자에게 도움이 됩니다.
- 보강 제안: Part 3에 "3.6 클러스터 네트워크 Topology" 절을 추가합니다.
  - Fat-tree(Leaf-Spine) 그림과 Rail-optimized 그림(서버 4대 × GPU 4개, Rail별 Leaf Switch)
  - Bisection Bandwidth, Oversubscription 비율(1:1, 2:1)의 정의와, All-Reduce(Rail 내부 통신이 대부분)와 All-to-All(Rail을 넘나드는 통신이 많음)이 받는 영향의 차이
  - GPU 1개당 NIC 1개(400/800Gbps) 구성이 표준이 된 이유
  - RoCE: PFC, ECN, DCQCN, Adaptive Routing을 표로 정리
  - 8.5절과 9장의 All-to-All로 Forward 참조를 연결합니다.
- 확신도: 높음 (개념), 중간 (2026년 시장 비중에 대한 서술)

#### [중] [사실 오류·오래된 정보] NVLink·NVSwitch 세대별 사양과 랙 단위 NVLink 도메인(NVL72)이 구체적이지 않음

- 위치: `chapters/05-distributed.qmd:161` (2.1절 "랙 단위 NVLink 도메인"), `:260-321` (2.4~2.5절), `:326-352` (2.6절 대역폭 차트)
- 현재 내용: 차트는 "NVLink 4 GPU aggregate 450", "NVLink 5 GPU aggregate 900"(단방향)이라고만 표시하고, 어떤 GPU인지와 Link 수를 밝히지 않습니다. 2.5절은 "72개"를 언급하지만 NVL72가 무엇인지 설명하지 않습니다.
- 문제·부족한 점: 7장(`07-tensor-parallelism.qmd:1278`)은 "H100 SXM NVLink 900 GB/s, 양방향 합산"으로 적습니다. 독자는 5장의 "NVLink 4 450"과 7장의 "H100 900"이 같은 사양(단방향/양방향 차이)이라는 것을 스스로 연결해야 합니다. 2026년 말 기준으로는 GB200/GB300 NVL72(72 GPU가 하나의 NVLink 도메인, GPU당 1.8TB/s 양방향)가 Scale-up의 대표 사례이고, Rubin 세대(NVLink 6, GPU당 3.6TB/s 양방향)가 출시되는 시점입니다.
- 보강 제안: 2.4절에 세대 표를 추가합니다. 열은 세대, 대표 GPU, GPU당 Link 수, GPU당 양방향/단방향 대역폭으로 구성합니다.
  - NVLink 3: A100, 12 Link, 600/300 GB/s
  - NVLink 4: H100/H200, 18 Link, 900/450 GB/s
  - NVLink 5: B200/GB200/B300, 18 Link, 1,800/900 GB/s
  - NVLink 6: Rubin, 3,600/1,800 GB/s
  2.5절에는 HGX 8-GPU(서버 내부 NVSwitch)와 NVL72(랙 단위 NVLink Switch Tray) 구조 그림을 넣고, Scale-up 도메인이 8에서 72로 커지면 TP·EP 배치(12.3절)가 어떻게 달라지는지 한 문단 덧붙입니다.
- 확신도: 높음 (A100~B200 수치), 중간 (Rubin NVLink 6 수치와 출시 시점)

#### [중] [설명 부족] Tree 시뮬레이터가 파이프라이닝 없는 Tree와 비교해서 큰 메시지에서 Tree를 과도하게 불리하게 보여 줌. Double Binary Tree는 그림이 없음

- 위치: `chapters/05-distributed.qmd:1126-1132` (8.1절 Tree 시간식), `:1136-1169` (8.2절 시뮬레이터), `:1171-1179` (8.3절 Double Binary Tree)
- 현재 내용: $T_{\text{tree}}\approx 2\lceil\log_2N\rceil(\alpha+M/B)$를 쓰고 "단순 모델"이라고 주석을 답니다. 8.3절은 Double Binary Tree를 문장으로만 설명합니다.
- 문제·부족한 점: 파이프라이닝하지 않은 Tree는 대역폭 항이 $2\log_2N\cdot M/B$여서, $N=256$에서 큰 메시지를 보내면 Ring보다 약 16배 느리게 나옵니다. 하지만 메시지를 $k$개로 나누어 파이프라이닝하면 시간은 약 $(2\log_2N+k)(\alpha+\frac{M}{kB})$가 되어, $k$가 충분히 크면 대역폭 항이 $M/B$ 수준으로 내려갑니다. Double Binary Tree는 이 대역폭을 두 Tree가 나눠 써서 Ring과 비슷한 대역폭 효율을 내는 것이 핵심인데, 현재 설명으로는 "왜 Tree를 둘 쓰면 좋은지"를 납득하기 어렵습니다. 또 "내부 Node가 많은 데이터를 처리한다"는 문장은 Binary Tree에서 내부 Node가 자식 2개로부터 받고 부모 1개로 보내므로 링크 부하가 불균형하다는 뜻인데, 이 계산이 없습니다.
- 보강 제안:
  - 8.1절에 파이프라이닝 Tree 식을 추가하고, 최적 $k$를 $\alpha$와 $M/B$로 구하는 과정을 보여 줍니다($k^*\approx\sqrt{2\log_2N\cdot M/(\alpha B)}$).
  - 8.2절 시뮬레이터에 "Pipelined Tree" 곡선을 추가해, 단순 Tree / Pipelined Tree / Ring 세 가지를 비교하게 합니다.
  - 8.3절에 Rank 8개의 두 Tree를 나란히 그린 그림을 넣고, Tree 1의 Leaf(짝수 Rank)가 Tree 2의 내부 Node가 되는 구조를 색으로 표시합니다. 근거 논문(Sanders, Speck, Träff 2009, "Two-tree algorithms for full bandwidth broadcast, reduction and scan")도 17장에 추가합니다.
  - 8.4절의 Recursive Halving/Doubling도 이름만 나오므로 시간식 $2\log_2N\,\alpha+2\frac{N-1}{N}\frac{M}{B}$를 적어 Ring과 대역폭 항이 같다는 점을 보여 줍니다.
- 확신도: 높음

#### [중] [설명 부족] NCCL Protocol(Simple, LL, LL128)이 "왜" 지연 시간과 대역폭에서 다른지 설명이 없음

- 위치: `chapters/05-distributed.qmd:1383-1401` (9.6절)
- 현재 내용: "LL: 작은 메시지의 낮은 지연 시간에 유리", "LL128: 균형을 개선"처럼 결과만 적혀 있습니다.
- 문제·부족한 점: Quiz 10번이 Algorithm과 Protocol의 차이를 묻지만, 본문만으로는 Protocol이 무엇을 바꾸는지 구체적으로 알 수 없습니다.
- 보강 제안: 표에 "동기화 방식"과 "유효 대역폭 비율" 열을 추가합니다.
  - Simple: 큰 Chunk를 쓰고 메모리 Fence와 Flag로 동기화합니다. 대역폭은 거의 100%이지만 단계마다 동기화 지연이 큽니다.
  - LL(Low Latency): 8 Byte마다 4 Byte 데이터와 4 Byte Flag를 한 번에 저장하므로 수신 측이 Flag만 Polling하면 됩니다. Fence가 없어서 지연 시간은 짧지만 유효 대역폭은 약 50%입니다.
  - LL128: 128 Byte 단위에서 120 Byte가 데이터, 8 Byte가 Flag여서 유효 대역폭이 약 94%입니다. NVLink처럼 128 Byte 쓰기 순서가 보장되는 경로에서만 사용합니다.
  이 설명을 6.2절의 $M_{\text{critical}}$과 연결해, 작은 메시지에서는 $\alpha$를 줄이는 것이 대역폭 손실보다 중요하다는 점을 보여 줍니다.
- 확신도: 높음 (LL의 4+4 구조), 중간 (LL128의 정확한 비율과 사용 조건)

#### [중] [설명 부족] Channel이 Thread Block(SM)과 대응한다는 점과, 통신이 연산 SM을 빼앗는 양이 정량화되지 않음

- 위치: `chapters/05-distributed.qmd:1365-1381` (9.5절 Channel), `:1429` (9.7절), `:1585-1592` (10.3절 Overlap 조건)
- 현재 내용: "Channel 수를 늘리면 GPU SM 사용량과 Buffer 비용도 증가할 수 있다", "NCCL Kernel의 SM 사용량"이라고만 씁니다.
- 문제·부족한 점: NCCL은 Channel 하나를 CUDA Thread Block 하나로 실행합니다. 따라서 Channel 수가 곧 통신이 점유하는 SM 수입니다. H100(132 SM)에서 NCCL이 수십 개 SM을 쓰면 Overlap 중인 GEMM이 그만큼 느려집니다. 이 관계를 알아야 10.1절 Overlap 시뮬레이터가 생략한 "자원 경합"을 이해할 수 있고, 9장(`09-expert-parallelism.qmd:1972`)에서 DeepEP가 "통신에 사용되는 SM 수"를 중시하는 이유와도 연결됩니다.
- 보강 제안: 9.5절에 "Channel = Thread Block = SM 점유"라는 대응을 명시하고, `NCCL_MIN_NCHANNELS`/`NCCL_MAX_NCHANNELS`(최근 버전에서는 `NCCL_MIN_CTAS`/`NCCL_MAX_CTAS`) 환경변수를 14.6절 표에 추가합니다. 10.1절 시뮬레이터에는 "통신이 점유하는 SM 비율" 슬라이더를 추가해, Overlap 중 Compute 시간이 $T_c/(1-s)$로 늘어나는 효과를 보여 줍니다. Copy Engine 기반 전송이 SM을 쓰지 않는다는 9.7절 문장과도 연결합니다.
- 확신도: 높음 (Channel과 Thread Block의 대응), 중간 (환경변수 이름의 버전별 차이)

#### [중] [빠진 주제] TP Decode에서 실제로 쓰는 One-shot/Two-shot All-Reduce와 Symmetric Memory를 다루지 않음. 13.3절과 15.2절의 지연 시간 가정도 서로 다름

- 위치: `chapters/05-distributed.qmd:2072-2094` (13.3절), `:2626-2663` (15.2절 TP Decode 시뮬레이터)
- 현재 내용: 13.3절은 "Collective 하나가 10μs"로 계산합니다. 15.2절 시뮬레이터는 "Ring Step Startup Latency" 5μs를 Ring 식에 넣으므로 TP=4에서 Collective 하나가 $2\times3\times5=30$μs, TP=8에서는 70μs가 됩니다.
- 문제·부족한 점:
  - 두 절의 가정이 3~7배 차이 나는데, 이유를 설명하지 않습니다. 7장(`07-tensor-parallelism.qmd:2144`)도 "Collective당 10μs"를 씁니다.
  - 8KiB 같은 작은 메시지에서 실제 시스템은 Ring을 쓰지 않습니다. vLLM·SGLang·TensorRT-LLM의 Custom All-Reduce는 각 GPU가 모든 Peer의 버퍼를 NVLink P2P로 직접 읽어 한 단계에 합산하는 One-shot 방식(작은 메시지), 또는 Reduce-Scatter + All-Gather를 두 단계로 하는 Two-shot 방식(중간 크기)을 씁니다. PyTorch의 `SymmetricMemory`와 NCCL의 Symmetric Memory 등록 기능(NCCL 2.27 이후)도 같은 방향입니다. Ring 모델만 보여 주면 독자는 "TP=8 Decode는 통신 때문에 거의 이득이 없다"는 과도한 결론을 얻습니다.
- 보강 제안:
  - 13.3절에 One-shot($\alpha+\frac{(N-1)M}{B}$, 단계 1회)과 Two-shot($2\alpha+2\frac{N-1}{N}\frac{M}{B}$)의 시간식을 추가하고, 8KiB 메시지에서 Ring과 비교하는 표를 넣습니다.
  - 15.2절 시뮬레이터에 알고리즘 선택(Ring / One-shot)을 추가하거나, 최소한 "Collective당 지연 시간"을 직접 입력하게 바꿔 13.3절의 10μs와 맞춥니다.
  - 4장(Model Serving)에서 TP 서빙을 다루는 부분과 Backward 참조로 연결합니다.
- 확신도: 높음 (One-shot/Two-shot과 Custom All-Reduce의 존재), 중간 (NCCL Symmetric Memory가 도입된 정확한 버전)

#### [중] [사실 오류·오래된 정보] 서버 1대에서 `NCCL_ALGO=Tree`로 비교하면 8.2절의 Tree 동작이 재현되지 않음

- 위치: `chapters/05-distributed.qmd:2449-2463` (14.6절 Ring과 Tree 비교 실험)
- 현재 내용: `--standalone --nproc-per-node=4`로 Ring과 Tree를 비교하는 실험을 제시합니다.
- 문제·부족한 점: NCCL의 Tree는 서버 내부를 Chain으로 연결하고 서버 사이에만 Double Binary Tree를 씁니다. 따라서 서버 1대에서 Tree를 강제하면 사실상 Chain이 되어, 8.2절 시뮬레이터가 보여 주는 "작은 메시지에서 Tree가 유리한" 결과가 나오지 않습니다. NVSwitch 서버에서는 NVLS가 기본으로 선택되는 경우가 많다는 점도 비교 실험 해석에 영향을 줍니다.
- 보강 제안: 실험 설명에 "Tree의 단계 수 이점은 Multi-node에서 나타난다"는 조건을 명시하고, 서버 2대 이상에서 `NCCL_ALGO=Ring`/`Tree`/`NVLS`/`NVLSTree`를 비교하는 실험으로 바꿉니다. `NCCL_DEBUG_SUBSYS=TUNING` 로그에서 크기별로 선택된 Algorithm과 Protocol을 읽는 예시 출력도 함께 보여 줍니다.
- 확신도: 중간~높음

#### [중] [설명 부족] 예제의 기본값(α=5μs, B=50GB/s)이 어떤 하드웨어를 가정하는지 밝히지 않음. α를 구성하는 요소도 설명이 없음

- 위치: `chapters/05-distributed.qmd:829-833` (6.1절), `:896-902` (6.2절 $M_{\text{critical}}$ 예제), `:1064` (7.6절), `:2038` (13.1절)
- 현재 내용: "통신을 시작하는 데 필요한 고정 비용", "α=5μs, B=50GB/s라고 가정"이라고만 씁니다.
- 문제·부족한 점: 50GB/s는 3.2절 표의 NDR 400Gbps NIC 1개와 같은 값이고, 서버 내부 NVLink(450GB/s 이상)와는 한 자릿수 차이가 납니다. 독자는 7.6절 예제가 서버 내부인지 서버 간인지 판단할 수 없습니다. α가 무엇으로 구성되는지(Kernel Launch, GPU 간 Flag 동기화, NIC·Switch 지연, Proxy Thread 처리)가 없어서 "왜 α가 수 μs인가", "왜 NVLink에서도 α가 0이 아닌가"에 답하지 못합니다.
- 보강 제안: 6.1절에 α의 구성 요소 표를 넣고, 서버 내부 NVLink와 서버 간 InfiniBand 각각의 대략적인 α·B 범위를 예시로 적습니다(값은 "자릿수 감각"으로 표시). 7.6절과 13.1절 예제에는 "서버 간 400Gbps NIC 기준"처럼 가정한 경로를 한 줄 덧붙이고, 같은 예제를 NVLink 450GB/s로 다시 계산한 값을 나란히 보여 줍니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터·실습 보강] Communication Intensity를 실제 Parallelism에 적용한 계산 예가 없음

- 위치: `chapters/05-distributed.qmd:2580-2624` (15.1절)
- 현재 내용: $I_{\text{comm}}=F/V_{\text{comm}}$을 정의하고 개념도를 그립니다. 실제 값을 계산한 예는 없습니다.
- 문제·부족한 점: 정의만 있으면 "TP는 NVLink 안에, DP는 서버 사이에"(12.3절)라는 결론을 이 모델로 확인할 수 없습니다.
- 보강 제안: 두 가지 계산 예를 추가합니다.
  - DP: GPU당 Step 연산량 $F\approx6PT$($T$는 GPU당 Token 수), 통신량 $V\approx2Pb_g$이므로 $I_{\text{comm}}\approx3T/b_g$입니다. BF16이면 $1.5T$ FLOPs/Byte입니다. $P_{\text{peak}}=1000$ TFLOPS, $B=50$GB/s에서 통신에 묶이지 않으려면 $I\geq20{,}000$, 즉 GPU당 Step 약 13,000 Token 이상이 필요합니다(Overlap이 없을 때).
  - TP(Forward, Layer당): $F\approx24BSH^2/N$, $V\approx4\frac{N-1}{N}BSHb$이므로 $I_{\text{comm}}\approx\frac{6H}{(N-1)b}$입니다. $H=4096$, $N=4$, BF16이면 약 4,100 FLOPs/Byte입니다. NVLink 450GB/s의 Ridge(약 2,200)보다 크므로 Compute-bound이고, 50GB/s 네트워크의 Ridge(20,000)보다 작으므로 서버 간에 두면 통신이 병목이 됩니다.
  이 두 예로 12.3절 배치 원칙을 수치로 뒷받침할 수 있습니다. 15.1절 차트에 두 점을 표시하는 방법도 좋습니다.
- 확신도: 높음 (식 유도), 중간 (예시 수치는 가정에 따라 달라짐)

#### [중] [빠진 주제] Hang 진단 도구(Timeout, Watchdog, Flight Recorder)와 "NCCL 호출은 CPU에서 비동기"라는 성질이 빠짐

- 위치: `chapters/05-distributed.qmd:2465-2497` (14.7절), `:2544-2556` (14.9절)
- 현재 내용: 잘못된 호출 순서 예제 두 개와 "Rank별 로그, Timeout"이라는 표 항목만 있습니다.
- 문제·부족한 점: NCCL Collective는 CPU에서 Stream에 작업을 넣고 바로 반환하므로, Hang은 잘못된 호출 지점이 아니라 이후의 `.item()`, `cuda.synchronize()`, 다음 Collective에서 드러납니다. 이 성질을 모르면 독자가 엉뚱한 위치를 디버깅합니다. 실무에서 쓰는 `init_process_group(timeout=...)`, PyTorch NCCL Watchdog(`TORCH_NCCL_ASYNC_ERROR_HANDLING`), Flight Recorder(`TORCH_NCCL_TRACE_BUFFER_SIZE`로 Rank별 마지막 Collective 기록을 덤프), `TORCH_DISTRIBUTED_DEBUG=DETAIL`도 소개되지 않습니다.
- 보강 제안: 14.7절에 "Hang이 드러나는 위치"를 설명하는 짧은 예제와, 위 환경변수·도구 표를 추가합니다. Flight Recorder 덤프에서 Rank마다 Collective Sequence 번호가 어긋난 지점을 찾는 절차를 한 문단으로 보여 줍니다.
- 확신도: 높음 (Watchdog, Timeout), 중간 (환경변수 이름의 버전별 차이)

#### [하] [설명 부족] Variable-size All-to-All을 쓰려면 수신 크기를 먼저 교환해야 한다는 점이 빠짐

- 위치: `chapters/05-distributed.qmd:787-798` (5.7절)
- 현재 내용: `output_split_sizes=recv_counts, input_split_sizes=send_counts`를 쓰는 코드만 제시합니다.
- 문제·부족한 점: 각 Rank는 자신이 보낼 양(`send_counts`)은 Router 결과로 알지만, 받을 양(`recv_counts`)은 모릅니다. 그래서 MoE Dispatch는 보통 개수를 먼저 교환하는 작은 All-to-All과 실제 데이터 All-to-All, 두 번의 통신을 합니다. 이 단계를 모르면 코드를 그대로 따라 할 수 없고, 첫 번째 All-to-All이 CPU 동기화(`.tolist()`)를 유발한다는 성능 문제도 이해하기 어렵습니다.
- 보강 제안: `send_counts`를 `all_to_all_single`로 교환해 `recv_counts`를 얻는 3~4줄 코드를 앞에 추가하고, 9장 Dispatch 절로 Forward 참조를 겁니다.
- 확신도: 높음

#### [하] [챕터 간 연결] 5.6절 그림과 7.4절 Ring 시뮬레이터에서 Reduce-Scatter 이후 각 Rank가 갖는 Chunk 위치가 다름

- 위치: `chapters/05-distributed.qmd:734-758` (5.6절 Mermaid), `:1003-1011` (7.4절 시뮬레이터)
- 현재 내용: 5.6절 그림은 Reduce-Scatter 후 R0이 28(Chunk 0)을 갖습니다. 7.4절 시뮬레이터에서는 Reduce-Scatter Step 3 후 Rank 0이 완성된 Chunk 1(32)을 갖습니다(Rank $r$은 Chunk $(r+1)\bmod N$).
- 문제·부족한 점: 두 그림 모두 맞지만, 독자는 "Ring으로 Reduce-Scatter를 하면 Rank $i$가 Chunk $i$를 갖는다"는 API 의미(`reduce_scatter_tensor`)와 Ring 구현의 결과가 왜 다른지 궁금해할 수 있습니다.
- 보강 제안: 7.4절 아래에 "Ring 구현은 시작 Chunk를 한 칸 옮기면 Rank $i$가 Chunk $i$를 갖도록 맞출 수 있고, NCCL은 API 의미에 맞게 시작 위치를 정한다"는 설명을 한두 문장 추가합니다.
- 확신도: 높음

#### [하] [설명 부족] GPUDirect RDMA의 동작 조건과 GPU–NIC PCIe 거리(12.1절 PIX/SYS)의 관계가 연결되지 않음

- 위치: `chapters/05-distributed.qmd:452-483` (3.5절), `:1930-1964` (12.1~12.2절)
- 현재 내용: 3.5절은 "지원되는 GPU 메모리에 직접 접근"이라고만 씁니다. 12.1절은 PIX·SYS 표시를 설명하지만 GPUDirect RDMA와 연결하지 않습니다.
- 문제·부족한 점: GPUDirect RDMA는 GPU와 NIC가 같은 PCIe Switch 아래(PIX/PXB)에 있을 때 성능이 좋고, CPU Root Complex나 소켓 간 연결(PHB/SYS)을 거치면 느려지거나 NCCL이 사용하지 않습니다. 커널 모듈(`nvidia-peermem` 또는 DMA-BUF) 요구 사항, `NCCL_NET_GDR_LEVEL` 환경변수도 빠져 있습니다.
- 보강 제안: 3.5절에 "동작 조건" 소절을 추가하고, 12.1절 출력 예시에서 GPU0–NIC0이 PIX인 행을 짚어 "이 조합에서 GPUDirect RDMA가 유리하다"고 연결합니다. 14.6절 환경변수 표에 `NCCL_NET_GDR_LEVEL`을 추가합니다.
- 확신도: 높음

#### [하] [독자 관점] torchrun이 설정하는 환경변수와 Rendezvous 과정을 설명하기 전에 코드가 `LOCAL_RANK`를 사용함

- 위치: `chapters/05-distributed.qmd:489-524` (4.1절), `:1672-1676` (11.2절), `:1914-1916` (11.5절)
- 현재 내용: Part 4는 Rank 개념만 설명하고, 11.2절 코드가 `os.environ["LOCAL_RANK"]`를 바로 읽습니다.
- 문제·부족한 점: `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`를 누가 설정하는지, `init_process_group`이 TCPStore로 무엇을 교환하는지(9.4절 Bootstrap과 같은 단계) 설명이 없습니다. 최신 PyTorch에서는 `init_process_group(device_id=...)`를 넘기는 방식이 권장되며, 넘기지 않으면 `barrier()`에서 장치를 추측한다는 경고가 나옵니다.
- 보강 제안: 4.1절 표 아래에 torchrun이 설정하는 환경변수 표를 추가하고, 9.4절 Bootstrap 단계와 연결합니다. 11.2절 코드에서 `dist.init_process_group(backend="nccl", device_id=device)`로 바꾸는 것을 검토합니다.
- 확신도: 높음 (환경변수), 중간 (`device_id` 경고 동작은 PyTorch 버전에 따라 다름)

#### [하] [빠진 주제] Ring All-Reduce가 "대역폭 최적"인 이유(하한 논증)가 없음

- 위치: `chapters/05-distributed.qmd:1054-1060` (7.5절), `:2718-2720` (17.1절 2009년 논문)
- 현재 내용: "$2M$에 수렴한다. 이것이 Ring All-Reduce의 중요한 장점이다"라고만 씁니다. 17.1절은 대역폭 최적성 논문을 소개합니다.
- 문제·부족한 점: "왜 더 줄일 수 없는가"가 빠져 있어서, NVLS처럼 Switch가 연산하면 이 하한이 깨지는 이유(위 NVLS 항목)도 설명할 수 없습니다.
- 보강 제안: 각 Rank의 결과는 다른 $N-1$개 Rank의 데이터에 의존하므로 Reduce 단계에서 최소 $\frac{N-1}{N}M$을 보내야 하고, 결과를 퍼뜨리는 단계에서 다시 $\frac{N-1}{N}M$이 필요하다는 직관적 논증을 3~4문장으로 추가합니다. "단, 이 하한은 끝점(GPU)만 연산한다는 가정에서 성립한다"는 단서를 달아 In-network Reduction 절과 연결합니다.
- 확신도: 높음

#### [하] [사실 오류·오래된 정보] 1.1절의 "80GB GPU에 70B BF16이 들어가지 않는다" 예시가 2026년 기준으로는 동기가 약함

- 위치: `chapters/05-distributed.qmd:54-93` (1.1절)
- 현재 내용: 70B BF16 가중치 140GB가 80GB GPU에 들어가지 않는다는 예시와 차트를 제시합니다.
- 문제·부족한 점: 계산 자체는 맞습니다. 하지만 2026년 말에는 H200(141GB), B200(약 180~192GB), B300(288GB)이 일반적이어서 독자는 "B200 한 장이면 되지 않나"라고 생각할 수 있습니다.
- 보강 제안: "80GB GPU 기준"이라는 가정을 유지하되, 최신 GPU 용량 표를 짧게 덧붙이고 "용량이 늘어도 KV Cache, 학습 시 Optimizer State(6장), 405B·MoE 모델 때문에 여전히 분산이 필요하다"는 문장으로 동기를 보강합니다.
- 확신도: 높음

#### [하] [사실 오류·오래된 정보] PCIe Gen6를 다루지 않고, 128b/130b 식이 Gen3~5에만 해당한다는 이유를 설명하지 않음

- 위치: `chapters/05-distributed.qmd:169-183` (2.2절)
- 현재 내용: Gen3~5 표만 있고, 식이 "Gen3~5"에 해당한다고 범위를 한정합니다.
- 문제·부족한 점: 범위 한정은 정확하지만, 왜 Gen6에는 이 식을 쓸 수 없는지(Gen6는 PAM4 신호와 FLIT 기반 인코딩을 써서 128b/130b를 쓰지 않음) 설명이 없습니다. ConnectX-8 같은 최신 NIC는 PCIe Gen6를 지원합니다.
- 보강 제안: 표에 Gen6(64 GT/s, x16 단방향 약 128GB/s 수준)를 추가하고, 인코딩 방식이 바뀌었다는 각주를 답니다. Gen6가 중요한 이유로 800Gbps NIC 1개를 PCIe Gen5 x16(약 63GB/s)으로는 다 채울 수 없다는 계산을 보여 줍니다.
- 확신도: 중간 (Gen6 유효 대역폭의 정확한 값과 지원 제품 목록)

#### [하] [챕터 간 연결] 기호와 기준 수치가 절마다 다름($M$의 의미, HBM 대역폭, 13.1절의 Gradient dtype)

- 위치: `chapters/05-distributed.qmd:821-833` (6.1절), `:2562-2572` (Part 15), `:335`, `:2598-2599`, `:2643`, `:2024-2038` (13.1절)
- 현재 내용:
  - 6.1절은 Chapter 1의 $T_{\text{memory}}\geq M/BW$를 인용한 직후, 같은 $M$을 메시지 크기로 다시 정의합니다. Part 15는 메모리 접근량을 $Q$로 씁니다.
  - HBM 대역폭이 2.6절 차트에서 3,000GB/s, 15.1절 차트에서 3TB/s, 15.2절 시뮬레이터에서 2TB/s로 다릅니다. Chapter 1은 1TB/s 가상 GPU를 씁니다.
  - 13.1절은 BF16 Gradient를 가정합니다.
- 문제·부족한 점: 같은 절 안에서 $M$의 의미가 바뀌면 독자가 혼동할 수 있습니다. 13.1절의 경우, Mixed Precision 학습에서 Master Parameter가 FP32이면 DDP가 FP32 Gradient를 All-Reduce하므로 통신량이 2배(49GB, 약 980ms)가 됩니다. 이 가정을 밝히지 않았습니다.
- 보강 제안: 6.1절에서 Chapter 1 식을 인용할 때 메모리 접근량을 $Q$로 바꿔 Part 15와 통일합니다. 챕터 안의 가상 GPU 사양을 하나로 정하거나, 각 차트에 어떤 사양인지 밝힙니다. 13.1절에 "Gradient를 BF16으로 통신하는 경우"라는 조건과 FP32일 때의 값을 한 줄 추가합니다.
- 확신도: 높음

#### [하] [빠진 주제] 핵심 참고 문헌 일부가 빠짐

- 위치: `chapters/05-distributed.qmd:2712-2744` (17.1절)
- 현재 내용: 2009년 대역폭 최적 All-Reduce 논문, Megatron-LM, ZeRO, Megatron-LM 2021, Tutel이 있습니다.
- 문제·부족한 점: 본문이 쓰는 α-β 비용 분석, Double Binary Tree, DDP Bucket, In-network Reduction의 원출처가 없습니다.
- 보강 제안: 다음을 추가합니다.
  - Thakur, Rabenseifner, Gropp, "Optimization of Collective Communication Operations in MPICH" (2005): Collective별 α-β 비용과 Recursive Halving/Doubling
  - Sanders, Speck, Träff, "Two-tree algorithms for full bandwidth broadcast, reduction and scan" (2009): Double Binary Tree
  - Sergeev, Del Balso, "Horovod" (2018): 딥러닝에 Ring All-Reduce를 보급
  - Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training" (VLDB 2020): DDP Bucket
  - Graham et al., "Scalable Hierarchical Aggregation Protocol (SHARP)" (2016): In-network Reduction
  - 2025년에 공개된 NCCL 내부 Protocol·Algorithm 분석 논문(제목 확인 필요)
- 확신도: 높음 (앞의 다섯 개), 낮음 (마지막 NCCL 분석 논문의 정확한 제목)

#### [하] [독자 관점] Quiz가 계산 능력(busbw, $M_{\text{critical}}$, Hierarchical)을 확인하지 않음

- 위치: `chapters/05-distributed.qmd:2845-2987` (Chapter 5 Quiz)
- 현재 내용: 10문항 중 7문항이 개념 선택형이고, 계산 문항은 PCIe 대역폭, Ring 송신량, Overlap 시간 3개입니다.
- 문제·부족한 점: 이후 장에서 반복해서 쓰는 algbw/busbw 변환, Latency/Bandwidth 경계 메시지 크기, 서버 간 링크가 Ring 시간을 결정한다는 점은 확인하지 않습니다. 정답 근거는 모두 본문에 있어서 Quiz의 근거 부족 문제는 발견하지 못했습니다.
- 보강 제안: 다음 문항을 추가합니다. "16 GPU All-Reduce의 algbw가 40GB/s일 때 busbw는?"(75GB/s), "α=2μs, B=400GB/s일 때 $M_{\text{critical}}$은?"(800KB), "서버 2대 Ring에서 시간을 결정하는 링크는?"
- 확신도: 높음

## Chapter 6 보강 분석

### 요약

- 이 챕터는 메모리 계산(16 Bytes/Param, ZeRO 단계별 공식)과 Collective 통신량 계산은 탄탄합니다. 하지만 "Data Parallelism이 언제 통신에 막히는가"와 "왜 DP만으로는 무한히 확장할 수 없는가"(Critical Batch Size)를 정량적으로 다루지 않아서, Chapter 7 이후로 넘어가는 동기가 메모리 하나로만 설명됩니다.
- Part 6의 Activation Memory는 개별 Tensor 크기만 계산하고 Layer당 전체 Activation 공식을 주지 않습니다. 그리고 Checkpointing의 √L 모델이 실제 코드(Block마다 Checkpoint)와 모순되어 보입니다.
- ZeRO-1에서 Gradient가 어떻게 동기화되는지가 빠져 있어서, ZeRO-1과 ZeRO-2의 차이가 "Gradient를 언제 해제하느냐"라는 점이 드러나지 않습니다.
- 실습 코드 `train.py`는 모든 Rank가 같은 Seed로 같은 Synthetic Batch를 생성하므로 실제로는 Data Parallelism이 아닙니다. 그리고 챕터 전체에 `DistributedSampler` 같은 데이터 분할 방법이 나오지 않습니다.
- Mixed Precision은 FP16/BF16까지만 다룹니다. Loss Scaling은 이름만 나오고, FP8 학습과 저정밀 Optimizer State, Offloading의 정량 분석, HSDP의 통신량 비교, 2026년 기준 하드웨어 수치도 보강해야 합니다.

### 발견 사항

#### [반영함] [우선순위 상] [설명 부족] DP 통신이 숨겨지는 조건(GPU당 Token 수 하한)을 유도하지 않음
- 위치: `chapters/06-data-parallelism.qmd:586-598` (7. Communication-Computation Overlap), `:2429` (32. Strong Scaling과 Weak Scaling)
- 현재 내용: Overlap을 $T=\max(T_{\text{compute}},T_{\text{comm}})$ 같은 일반식으로만 설명합니다. Strong Scaling에서는 "어느 순간 통신이 지배적이 된다"라고만 서술합니다.
- 문제·부족한 점: 19절에서 통신량($2\frac{N-1}{N}M$)을, 1.3절에서 연산량($6PT$)을 구해 놓고도 두 값을 연결하지 않습니다. 그래서 독자는 "GPU당 Batch가 얼마 이상이어야 통신이 숨겨지는가"를 계산할 수 없습니다. 이 챕터에서 가장 실용적인 결론을 빠뜨린 셈입니다.
- 보강 제안: 다음 유도를 7절이나 32절에 추가합니다.
  - DDP의 All-Reduce는 Backward와만 겹칠 수 있습니다. Backward 연산량은 $4P\,b_{\text{tok}}$이고, 통신량은 BF16 Gradient 기준 $\approx 2\cdot 2P=4P$ Bytes입니다. 따라서 $\frac{4P}{BW}\le\frac{4P\,b_{\text{tok}}}{F\,u}$ 조건에서 $\boxed{b_{\text{tok}}\ge F u/BW}$가 나옵니다. 여기서 $b_{\text{tok}}$은 GPU당 한 번의 동기화에 처리하는 Token 수이고, $u$는 MFU입니다. **$P$가 소거된다**는 점을 강조합니다.
  - FSDP도 Forward All-Gather($2P$ Bytes)와 Forward 연산($2P\,b_{\text{tok}}$), Backward All-Gather + Reduce-Scatter($4P$ Bytes)와 Backward 연산($4P\,b_{\text{tok}}$)을 짝지으면 같은 조건이 나옵니다.
  - 수치 예시: H100 BF16 989 TFLOPS, MFU 40%로 두면 유효 연산 속도는 약 396 TFLOPS입니다. Node 간 연결이 GPU당 400Gb/s InfiniBand(약 50GB/s)이면 GPU당 약 7,900 Token이 필요하고, NVLink(450GB/s)이면 약 880 Token이 필요합니다.
  - `no_sync()` Gradient Accumulation에서는 통신이 마지막 Microbatch의 Backward와만 겹친다는 점도 함께 씁니다. 대신 노출된 통신 시간은 K개 Microbatch에 나누어 부담됩니다.
  - 시뮬레이터 아이디어: 입력은 GPU Peak, MFU, 연결 Bandwidth, GPU당 Token 수로 두고, 출력은 Compute 시간, 통신 시간, 노출 통신 비율로 합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] Critical Batch Size와 대규모 Batch 학습: DP 확장의 근본 한계
- 위치: `chapters/06-data-parallelism.qmd:2394-2431` (32. Weak Scaling), `:623-644` (8.1 Global Batch Size 공식)
- 현재 내용: "Weak Scaling에서는 Global Batch Size가 증가하기 때문에 모델의 수렴 특성까지 함께 평가해야 한다"라는 한 문장만 있습니다.
- 문제·부족한 점: $B_{\text{global}}=N_{\text{DP}}B_{\text{micro}}K$에서 DP 차수를 늘리면 Global Batch가 커집니다. 그런데 Global Batch가 Critical Batch Size를 넘으면 Token당 학습 효율이 떨어집니다. 이 사실이 "DP만으로 GPU 수천 개를 쓸 수 없는 이유"이자 TP·PP가 필요한 두 번째 이유(메모리 외의 이유)인데, 챕터에 빠져 있습니다. 40절의 결론("왜 DP, TP, PP를 함께 조합하는지")도 메모리 측면만 근거로 듭니다.
- 보강 제안:
  - Gradient Noise Scale과 Critical Batch Size(McCandlish et al., 2018, "An Empirical Model of Large-Batch Training")를 직관적으로 설명합니다. Batch를 2배로 늘렸을 때 필요한 Step 수가 절반으로 줄어드는 구간과, 줄지 않는 구간을 그래프로 보여 줍니다.
  - 학습률 조정 규칙을 정리합니다: Linear Scaling + Warmup(Goyal et al., 2017), Adam의 Square-root Scaling, LAMB/LARS, Batch Size Ramp-up(Megatron `--rampup-batch-size`, GPT-3).
  - 위의 "GPU당 Token 하한" 결과와 연결합니다. GPU 1,024개를 Node 간 DP로만 쓰면 Global Batch가 약 8M Token 이상이어야 통신이 숨겨집니다. 이는 실제 LLM 사전학습의 Batch 규모(수 M~16M Token)에 근접하므로 DP 확장이 막힌다는 결론으로 이어집니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] Layer당 전체 Activation Memory 공식이 없음
- 위치: `chapters/06-data-parallelism.qmd:1471-1526` (22.1 Transformer Activation Shape와 계산기)
- 현재 내용: Hidden $BSH\times b$, Naive Score $BAS^2\times b$처럼 개별 Tensor의 크기만 계산합니다. 계산기 설명에도 "실제 전체 Activation Memory 예측값은 아니다"라고 적혀 있습니다.
- 문제·부족한 점: 22절의 $M_{\text{peak}}$ 식과 40절의 70B 설계에서 Activation이 핵심 변수인데, 독자는 이 값을 추정할 방법이 없습니다. 다른 챕터(Chapter 7, 10)에도 이 공식이 없습니다. Chapter 10의 4.3절도 단일 Tensor만 다룹니다.
- 보강 제안:
  - Korthikanti et al.(2022, "Reducing Activation Recomputation in Large Transformer Models")의 Layer당 공식 $sbh\,(34+5as/h)$ Bytes(BF16, 병렬화 없음)를 항목별로 분해해 보여 줍니다(QKV 입력, Q·K·V, Softmax 출력, Dropout Mask, MLP 입력·중간값, LayerNorm 입력 등).
  - FlashAttention을 쓰면 $5as/h$ 항이 사라진다는 점을 설명합니다. 그리고 SwiGLU를 쓰고 Dropout이 없는 Llama 계열은 계수가 달라진다는 점을 덧붙입니다.
  - 수치 예시: $b=1, s=4096, h=4096, a=32$이면 FlashAttention을 쓸 때 Layer당 약 570MB, 32 Layer 합계 약 18GB입니다. Naive Attention이면 Layer당 약 3.3GB, 합계 약 104GB입니다.
  - 22.1절 계산기에 "Layer당 전체 Activation 추정" 카드를 추가하고, 14절 메모리 계산기의 "Activation 및 기타" 입력에 이 추정값을 쓸 수 있도록 연결합니다.
- 확신도: 높음(공식), 중간(현대 아키텍처의 계수)

#### [반영함] [우선순위 상] [설명 부족] √L Checkpointing 모델과 Block 단위 Checkpoint 코드가 서로 모순되어 보임
- 위치: `chapters/06-data-parallelism.qmd:1560-1616` (23.1), `:1636-1655` (23.3), `:1862-1868` (model.py)
- 현재 내용: Checkpoint 하나의 크기를 Layer Activation $A$와 같다고 두고 $M\approx A(L/k+k)$를 세웁니다. 그 결과 최적점은 $k=\sqrt L$입니다. 그런데 23.3절과 `model.py`는 모든 Block마다 `checkpoint()`를 호출합니다.
- 문제·부족한 점: 본문의 모델에서 $k=1$(모든 Layer를 Checkpoint)은 $A(L+1)$이 되어 Checkpointing을 하지 않을 때보다 나쁩니다. 시뮬레이터에서도 $k=1$이 최악입니다. 그런데 실제 코드는 바로 그 방식을 씁니다. 실제로는 저장하는 Block 입력($2sbh$ Bytes)이 Block 내부 Activation(약 $34sbh$ Bytes)보다 훨씬 작기 때문에 Block 단위 Checkpoint가 효과적인데, 이 전제가 빠져 있습니다.
- 보강 제안:
  - 모델을 두 크기로 나눕니다. 경계 Tensor 크기 $c$와 Block 내부 Activation 크기 $A$를 구분하면 Block 단위 Checkpointing의 메모리는 $M\approx Lc+A$입니다($c\ll A$). 예를 들어 32 Layer에서 $c$=33.5MB, $A$=570MB이면 약 1.6GB로, Checkpointing을 하지 않을 때의 약 18GB와 비교됩니다.
  - √L 결과는 "경계 Tensor와 내부 Activation의 크기가 비슷한 연산 사슬"에서 성립한다고 범위를 밝힙니다(Chen et al., 2016).
  - Selective Activation Checkpointing을 추가합니다(Korthikanti 2022: Attention 핵심부만 재계산하며, 논문 기준 추가 연산은 수 % 수준). PyTorch의 Selective AC(`torch.utils.checkpoint.create_selective_checkpoint_contexts`)와 Activation Offloading도 소개합니다.
  - FlashAttention이 Backward에서 Score를 이미 재계산한다는 사실과도 연결합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] ZeRO-1에서 Gradient 동기화 방식이 빠져 ZeRO-1과 ZeRO-2의 차이가 흐려짐
- 위치: `chapters/06-data-parallelism.qmd:820-853` (11. ZeRO Stage 1), `:920-926` (12.2), `:1335-1345` (19.2)
- 현재 내용: 11절은 "각 GPU가 자신이 담당하는 Partition만 업데이트 → All-Gather"라고만 설명합니다. 12.2절은 "자신의 Partition Gradient만 받으면 된다"를 ZeRO-2의 근거로 듭니다. 19.2절은 ZeRO-1도 Reduce-Scatter를 쓸 수 있다고 하면서 "All-Reduce를 쓰면 추가 통신"이라고만 덧붙입니다.
- 문제·부족한 점: 독자가 "ZeRO-1에서도 Reduce-Scatter로 충분하다면 Gradient 메모리는 왜 그대로인가?"라고 물으면 본문으로 답할 수 없습니다. 두 단계의 핵심 차이는 **Backward 도중 Bucket 단위로 Reduce-Scatter한 뒤 담당하지 않는 Gradient를 즉시 해제하느냐**입니다. ZeRO-1은 전체 Gradient Buffer를 Step이 끝날 때까지 유지하고, ZeRO-2는 Backward 진행 중에 해제합니다. 이 차이가 설명되지 않습니다.
  - 또한 "Parameter 2P 복제"가 BF16 작업용 사본이고, FP32 Master Weight는 12P/N 안에서 분할된다는 점도 명시되지 않습니다. 그래서 11절의 All-Gather 대상(BF16 사본)이 무엇인지 모호합니다.
- 보강 제안:
  - ZeRO-1, ZeRO-2 각각에 대해 "Backward → Gradient 통신 → Optimizer Step → Parameter All-Gather"의 시간축을 그리고, 각 시점의 Gradient Buffer 크기를 표시하는 그림을 추가합니다.
  - "FP32 Master Shard 갱신 → BF16으로 Cast → BF16 Parameter All-Gather"의 자료형 흐름을 한 줄로 명시합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [예시·그림·시뮬레이터·실습 보강] `train.py`의 모든 Rank가 같은 데이터를 학습하고, 데이터 분할(DistributedSampler)이 챕터 어디에도 없음
- 위치: `chapters/06-data-parallelism.qmd:1973` (`torch.manual_seed(0)`), `:1999-2005` (`torch.randint`), Part 2 전체
- 현재 내용: 모든 Rank가 `torch.manual_seed(0)`을 호출한 뒤 같은 순서로 `torch.randint(..., device=device)`를 호출합니다. 그래서 모든 GPU가 똑같은 Token Batch를 받습니다. 처리량 측정에는 영향이 없지만, "서로 다른 데이터를 처리한다"는 DP의 정의와 어긋납니다. 이 코드를 실제 Dataset으로 바꾸려는 독자에게 데이터 분할 방법도 제시하지 않습니다.
- 문제·부족한 점: DP의 핵심 구성 요소 중 하나인 "각 Rank에 서로 다른 Shard를 나누는 방법"(`DistributedSampler`, `set_epoch()`, `drop_last`, Rank별 Seed)이 챕터에 없습니다. 오히려 Chapter 7(`07-tensor-parallelism.qmd:1933`)에서 `DistributedSampler`가 처음 등장합니다. 같은 Seed는 Model Init 일치(DDP Broadcast가 있지만)와 데이터 다양성을 혼동하게 만듭니다.
- 보강 제안:
  - 5절 또는 6절에 DataLoader + `DistributedSampler(rank, num_replicas)` + `sampler.set_epoch(epoch)` 예시를 추가합니다. Epoch마다 Shuffle이 달라지는 이유, Rank 사이의 Sample 수 불균형과 `drop_last`도 함께 설명합니다.
  - `train.py`의 Synthetic Token을 Rank별 `torch.Generator(device).manual_seed(seed + rank)`로 생성하도록 고칩니다. 그리고 Model Init용 Seed와 Data Seed를 분리합니다.
  - LLM 사전학습에서는 Token Stream을 Rank별로 Offset해 읽는 방식(Megatron의 Index 기반 Sampler 등)이 쓰인다는 점을 한 줄 언급합니다.
- 확신도: 높음

#### [우선순위 중] [사실 오류·오래된 정보 의심] 3.2절 예시는 BF16만의 문제가 아니며, 결과를 "사라질 수 있다"로 흐리게 씀
- 위치: `chapters/06-data-parallelism.qmd:229-241` (3.2 왜 모든 것을 BF16으로 저장하지 않는가?)
- 현재 내용: $w=1.0,\Delta w=0.0001$일 때 "BF16의 정밀도로는 이 작은 변화가 반올림 과정에서 사라질 수 있다"라고 씁니다.
- 문제·부족한 점: BF16에서 [0.5, 1) 구간의 간격은 $2^{-8}\approx0.0039$이므로 0.9999는 **반드시** 1.0으로 반올림됩니다. FP16도 같은 구간의 간격이 $2^{-11}\approx0.00049$이어서 0.9999가 1.0으로 반올림됩니다. 따라서 이 예시는 "BF16이라서"가 아니라 "16bit 자료형 전반의 문제"이고, FP32 Master Weight가 필요한 이유를 정확히 보여 주려면 수치를 드러내야 합니다.
- 보강 제안: ULP(Unit in the Last Place) 개념을 짧게 소개합니다. "$|\Delta w|<\text{ulp}(w)/2$이면 갱신이 사라진다"라는 판정 기준과 각 자료형의 상대 정밀도($2^{-8}$, $2^{-11}$, $2^{-24}$)를 표로 보여 줍니다. 대안으로 Stochastic Rounding과 Kahan Summation(BF16 전용 Optimizer)도 언급합니다. 입력한 $w$와 $\Delta w$를 BF16, FP16, FP32로 반올림해 보여 주는 소형 시뮬레이터가 효과적입니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Loss Scaling과 Mixed Precision의 세부(FP32로 유지하는 연산, reduce_dtype)를 설명하지 않음
- 위치: `chapters/06-data-parallelism.qmd:216-227` (3.1 표의 "Loss Scaling" 행), `:1949-1952` (`reduce_dtype=torch.float32`), `:2011` (`logits.float()`)
- 현재 내용: 표에 "Loss Scaling: FP16은 주로 필요"라고만 나옵니다. 실습 코드는 `reduce_dtype=torch.float32`와 `logits.float()`를 쓰지만 이유를 설명하지 않습니다.
- 문제·부족한 점: Loss Scaling이라는 용어가 정의되지 않은 채 쓰입니다. 작은 Gradient가 FP16 최소 정규값(6.1×10⁻⁵, Subnormal 5.96×10⁻⁸) 아래로 떨어져 0이 되는 문제를 Loss를 키워서 피한다는 원리, Dynamic Loss Scaling(Overflow 감지 시 Step을 건너뛰고 Scale을 절반으로 줄임), `torch.amp.GradScaler`가 모두 빠져 있습니다. Autocast가 Softmax, LayerNorm, Cross-Entropy 같은 Reduction 연산을 FP32로 유지하는 이유와, N개 Gradient를 합산하는 Reduction을 FP32로 하는 이유도 없습니다.
- 보강 제안: 3.1절 뒤에 "3.x Loss Scaling" 소절을 추가합니다. 그리고 실습 코드의 `reduce_dtype`, `logits.float()` 바로 아래에 이유를 설명하는 문장을 추가합니다. 참고 논문 목록(42절)에 Micikevicius et al.(2017, "Mixed Precision Training")을 넣습니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] 16 Bytes/Param의 변형을 표로 보여 주지 않음
- 위치: `chapters/06-data-parallelism.qmd:253-316` (3.3), `:2111`
- 현재 내용: "16 Bytes/Param은 절대적인 공식이 아니다"라고 하고 일반식 $P(b_w+b_g+b_o)$를 줍니다. 그러나 구체적인 변형 사례는 보여 주지 않습니다.
- 문제·부족한 점: 독자는 실습 코드(FP32 Parameter + autocast), Megatron, 8-bit Optimizer가 각각 몇 Bytes/Param인지 계산하지 못합니다. 2111줄에서도 "세부 구성과 다르다"라고만 말합니다.
- 보강 제안: 다음과 같은 표를 추가합니다.
  - 전통적 방식(ZeRO 논문): 2 + 2 + 12 = 16
  - PyTorch AMP(FP32 Parameter + autocast): 4 + 4 + 8 = 16, 여기에 Forward 중 BF16 Weight Cache가 임시로 생김
  - Megatron 방식(BF16 Parameter, FP32 Gradient 누적 `main_grad`): 2 + 4 + 12 = 18
  - FSDP2 `MixedPrecisionPolicy`(FP32 Shard, BF16 연산): (4 + 4 + 8)/N + BF16 Unsharded 임시 Buffer
  - 8-bit Adam(bitsandbytes) + FP32 Master: 2 + 2 + 4 + 2 = 10
  - 순수 BF16(Master 없음, Stochastic Rounding): 2 + 2 + 4 = 8
- 확신도: 중간(구현별 기본값은 버전에 따라 다름)

#### [우선순위 중] [빠진 주제] FP8 학습과 저정밀 Optimizer State
- 위치: `chapters/06-data-parallelism.qmd:174-316` (Part 1의 3절), `:2768` ("Optimizer State 저정밀도화"라는 언급만 있음)
- 현재 내용: Mixed Precision은 FP32/FP16/BF16만 다룹니다. 39절은 "Optimizer State 저정밀도화"라고 이름만 언급합니다.
- 문제·부족한 점: 2026년 말 기준으로 Hopper/Blackwell에서 FP8 학습은 대규모 사전학습의 주요 선택지입니다(예: DeepSeek-V3의 FP8 Mixed Precision, Blackwell의 MXFP8). Chapter 2에 FP8 형식이 있고 Chapter 10 표(`10-multidimensional-parallelism.qmd:1976`)에 "FP8 mixed precision"이 등장합니다. 하지만 FP8 학습이 메모리와 통신에 어떤 영향을 주는지 설명하는 곳은 없습니다.
- 보강 제안: 짧은 소절을 추가합니다.
  - E4M3(Forward)와 E5M2(Gradient) 구분
  - Scaling 방식: Per-tensor Delayed Scaling, Blockwise/Tile Scaling(DeepSeek-V3의 1×128, 128×128), MXFP8의 32원소 Block Scale
  - Master Weight와 Optimizer State는 여전히 고정밀로 유지한다는 점
  - FSDP2 + torchao Float8의 FP8 All-Gather로 Parameter 통신량이 절반이 된다는 점
  - 8-bit Adam
  - NVFP4 학습은 연구 단계라는 정도의 언급
- 확신도: 높음(FP8 학습 일반, DeepSeek-V3, MXFP8), 중간(NVFP4 학습의 보급 정도)

#### [우선순위 중] [설명 부족] CPU Offloading의 Step당 비용을 정량적으로 분석하지 않음
- 위치: `chapters/06-data-parallelism.qmd:1700-1729` (25. CPU Offloading), `:1748-1766` (전송 비용 계산기)
- 현재 내용: "PCIe Bandwidth가 새로운 Bottleneck이 된다"라고 말하고, 계산기는 단일 전송 시간만 계산합니다.
- 문제·부족한 점: 실제 판단에 필요한 비교, 즉 Step당 전송량과 CPU Adam 시간을 GPU Compute 시간과 견주는 계산이 없습니다. 그래서 "Offloading은 언제 감당할 만한가"를 판단할 수 없습니다. ZeRO-Offload의 설계 근거(Forward/Backward는 GPU에, Optimizer는 CPU에 두는 이유)와 Delayed Parameter Update도 빠져 있습니다.
- 보강 제안:
  - 7B 예시를 듭니다. BF16 Gradient D2H 14GB + BF16 Parameter H2D 14GB = 28GB/Step이므로, PCIe 4.0(유효 약 25GB/s)에서 약 1.1초입니다. CPU Adam은 Parameter당 약 28 Bytes를 읽고 써야 하므로 약 200GB의 DRAM 트래픽이 생기고, 약 150GB/s DRAM에서 약 1.3초가 걸립니다.
  - 반면 H100 한 장이 32K Token을 처리하는 Compute 시간은 $6\cdot7\text{B}\cdot32\text{K}/(396\text{ TFLOPS})\approx3.5$초입니다. 즉 GPU당 Batch가 클수록 Offloading의 상대 비용이 작아집니다.
  - 계산기를 "Compute 시간 vs PCIe 시간 vs CPU Optimizer 시간" 비교형으로 확장합니다.
  - 한 Node의 GPU 8개가 PCIe Switch와 CPU 메모리 Bandwidth를 공유한다는 점도 언급합니다.
- 확신도: 중간(수치는 하드웨어에 따른 예시)

#### [우선순위 중] [설명 부족] HSDP의 통신 시간을 Global FSDP와 정량 비교하지 않음
- 위치: `chapters/06-data-parallelism.qmd:2273-2374` (30~31절)
- 현재 내용: "Node 간 Network까지 통과해야 하므로 훨씬 느릴 수 있다"라고 정성적으로만 설명합니다. 31.1절 계산기는 메모리만 보여 줍니다.
- 문제·부족한 점: 31.1절에서 "Sharding Group을 크게 만들면 메모리는 줄지만 통신 범위가 확대된다"라는 Trade-off를 말하면서도 통신 쪽 수치를 주지 않습니다. Ring Collective는 가장 느린 링크가 시간을 결정한다는 점(Chapter 5 연결)도 적용하지 않습니다.
- 보강 제안:
  - 7B, 2 Node × 8 GPU, NVLink 450GB/s, IB 50GB/s/GPU로 가정합니다. Global FSDP는 $3\cdot\frac{15}{16}\cdot14\text{GB}/50\approx0.79$초이고, HSDP는 Node 내부 $3\cdot\frac78\cdot14/450\approx0.08$초 + Node 간 Shard All-Reduce $2\cdot\frac12\cdot(14/8)/50\approx0.035$초입니다.
  - 31.1절 계산기에 "Step당 Node 간 통신 시간" 카드를 추가해 메모리와 통신의 Trade-off를 한 화면에서 보게 합니다.
  - DeepSpeed ZeRO++의 hpZ(Secondary Partition)가 같은 아이디어라는 점도 연결합니다.
- 확신도: 중간(Ring 근사, NCCL의 실제 알고리즘 선택은 다를 수 있음)

#### [우선순위 중] [사실 오류·오래된 정보 의심] 하드웨어 수치와 계산기 선택지가 2026년 기준으로 낮음
- 위치: `chapters/06-data-parallelism.qmd:1693` (GPU VRAM 1,000~3,000GB/s), `:1756` (계산기 "GPU VRAM — 1,000 GB/s"), `:966` (VRAM 선택지 24/40/48/80/141), `:1375` (Bandwidth 최대 450GB/s), `:1691-1698` (CPU-GPU 연결 표)
- 현재 내용: 위의 수치를 씁니다.
- 문제·부족한 점:
  - HBM Bandwidth는 H100 SXM 3.35TB/s, H200 4.8TB/s, B200/B300 약 8TB/s입니다.
  - VRAM 선택지에는 B200(약 180~192GB), B300·MI355X(288GB), MI300X(192GB)가 없습니다.
  - NVLink 5세대(Blackwell)는 GPU당 1.8TB/s 양방향(방향당 900GB/s)입니다.
  - Offloading 표에 GH200/GB200의 NVLink-C2C(CPU-GPU 900GB/s 양방향)가 빠져 있습니다. NVLink-C2C는 PCIe보다 한 자릿수 가까이 빨라서 Offloading의 경제성을 바꿉니다.
- 보강 제안: 표의 VRAM Bandwidth를 "2,000~8,000GB/s(A100~B200)"로 갱신하고, 표에 NVLink-C2C 행을 추가합니다. 계산기 선택지에 192/288GB와 900GB/s를 추가합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] Meta Device 초기화와 Sharded Loading(대형 모델을 각 GPU에 통째로 만들 수 없는 문제)
- 위치: `chapters/06-data-parallelism.qmd:1934-1961` (`build_model`), `:2774-2801` (40. 70B 모델)
- 현재 내용: `Transformer(...).to(device)`로 전체 모델을 GPU에 만든 뒤 `fully_shard`를 적용합니다.
- 문제·부족한 점: 40절의 70B 모델은 FP32로 280GB이므로 이 방식으로는 Sharding 전에 OOM이 납니다. FSDP를 쓰는 이유(모델이 GPU 하나에 안 들어감)와 실습 코드의 초기화 방식이 서로 충돌합니다. Chapter 7(`07-tensor-parallelism.qmd:1926`)은 Meta Device를 한 줄 언급하지만 Chapter 6에는 없습니다.
- 보강 제안: `with torch.device("meta"): model = Transformer(...)` → `fully_shard` → `model.to_empty(device="cuda")` → `init_weights()`/`reset_parameters()` 흐름을 코드로 보여 줍니다. 사전학습 Weight는 DCP 또는 Rank 0 Load + Broadcast로 Sharded Loading한다는 점을 37.5절과 연결합니다.
- 확신도: 높음

#### [우선순위 하] [사실 오류·오래된 정보 의심] FSDP1의 Deprecated 상태와 FSDP2 Import 경로의 최소 버전을 밝히지 않음
- 위치: `chapters/06-data-parallelism.qmd:1297-1309` (18.3 비교), `:1892-1896` (Import), `:2045-2047`
- 현재 내용: FSDP1은 "기존 코드 유지 시"에 쓰고, FSDP2는 "우선 검토할 방식"이라고 씁니다. Import는 `from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, CPUOffloadPolicy`이고, 버전은 "최근 PyTorch"로만 적혀 있습니다.
- 문제·부족한 점: PyTorch 문서는 2.x 후반부터 FSDP1(`FullyShardedDataParallel`)을 Deprecated로 표기하고 FSDP2 사용을 권장합니다. `torch.distributed.fsdp.fully_shard` 공개 경로는 PyTorch 2.6 무렵부터 제공되고, 이전에는 `torch.distributed._composable.fsdp`였습니다. 이 사실을 모르면 독자가 구버전에서 ImportError를 만납니다.
- 보강 제안: 18.3절 표에 "현재 상태: Deprecated 예정·유지보수 / 권장"을 추가합니다. 27.2절에 "PyTorch 2.6 이상 필요"를 명시합니다.
- 확신도: 중간

#### [우선순위 하] [챕터 간 연결] 기호 $L$, $A$, $B$를 서로 다른 의미로 재사용함
- 위치: `chapters/06-data-parallelism.qmd:1416` ($L$ = FSDP 통신 Group 수), `:1480` ($L$ = Layer 수), `:1478` ($A$ = Head 수), `:1562` ($A$ = Layer당 Activation), `:356-360` ($B$ = Global Batch), `:1475` ($B$ = Microbatch)
- 현재 내용: 같은 기호를 절마다 다른 의미로 씁니다.
- 문제·부족한 점: 20절 식의 $3L(N-1)\alpha$에서 $L$을 Layer 수로 오독하기 쉽습니다. 23.1절의 $A$는 22.1절의 Head 수 $A$와 충돌합니다. Chapter 10은 기호표(`10-multidimensional-parallelism.qmd:37`)를 쓰므로, Chapter 6에도 기호를 통일해 두면 이후 챕터와 연결하기 쉬워집니다.
- 보강 제안: FSDP Group 수는 $G$로, Layer당 Activation은 $M_a$로 바꿉니다. Global Batch와 Microbatch는 8.1절의 $B_{\text{global}}$, $B_{\text{micro}}$로 통일합니다. 챕터 앞부분에 기호표를 둡니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] Activation을 저장하는 이유를 $G_W=G_Y^TX$와 연결하지 않음
- 위치: `chapters/06-data-parallelism.qmd:63` (1.1 Forward Pass), `:1172` (17.1)
- 현재 내용: "Autograd는 Backward에 필요한 중간 결과를 저장한다. 이것이 Activation Memory가 발생하는 이유다"라고만 씁니다.
- 문제·부족한 점: 바로 아래 1.2절의 $G_W=G_Y^TX$가 **입력 $X$를 필요로 한다**는 점이 Activation 저장의 직접적인 이유입니다. 17.1절은 반대로 "$G_X$에는 $W$가 필요하다"를 강조합니다. 두 식을 대비하면 "Activation은 $G_W$ 때문에, Parameter 재복원은 $G_X$ 때문에"라는 대칭 구조가 명확해지는데, 본문은 이 대비를 놓칩니다. GELU처럼 비선형 함수의 미분에 입력이 필요하다는 점도 함께 언급할 만합니다.
- 보강 제안: 1.2절 끝에 "$G_W$ 계산에 $X$가 필요하므로 Forward에서 $X$를 저장한다"라는 문장을 추가합니다. 17.1절에서 이 문장을 다시 참조합니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] DDP의 실무 옵션(find_unused_parameters, static_graph, broadcast_buffers, Communication Hook)
- 위치: `chapters/06-data-parallelism.qmd:467-533` (6절), `:3045` (참고 표에 "Communication Hook" 언급만 있음)
- 현재 내용: Reducer, Bucket, Hook의 구조는 설명하지만 실무에서 자주 만나는 옵션은 다루지 않습니다.
- 문제·부족한 점: 조건부 분기나 MoE처럼 일부 Parameter가 Gradient를 받지 않는 모델에서 생기는 DDP 오류와 `find_unused_parameters`, 첫 Iteration 이후 실제 Gradient 준비 순서로 Bucket을 재구성하는 동작, BatchNorm Buffer를 Broadcast하는 비용과 SyncBatchNorm, BF16 Compress Hook과 PowerSGD 같은 Gradient 압축이 빠져 있습니다. 4.1절에서 BatchNorm을 언급하면서 SyncBatchNorm으로 연결하지 않습니다. 6절에는 DDP가 Gradient를 World Size로 나누어 평균을 낸다는 사실도 명시되어 있지 않습니다.
- 보강 제안: 6.2절 "DDP 주요 옵션" 표를 추가합니다(옵션, 언제 쓰는지, 비용).
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] Loss 정규화 문제(37.1절)를 4.1절과 8절에서 미리 예고하지 않고, Token 수 All-Reduce 비용도 빠짐
- 위치: `chapters/06-data-parallelism.qmd:378-380` (4.1), `:621` (8절), `:2632-2652` (37.1)
- 현재 내용: 4.1절과 8절은 "Local Batch 크기와 Loss 정규화가 동일하다는 가정"을 전제로 하고, 37.1절에서 비로소 Token 가중 평균을 다룹니다.
- 문제·부족한 점: 37.1절의 식 $\mathcal L_r=N\sum\ell_i/\sum_r n_r$을 계산하려면 Backward 전에 $\sum_r n_r$을 구하는 All-Reduce가 한 번 더 필요하고, Gradient Accumulation에서는 Window 전체의 Microbatch를 미리 읽어 Token 수를 세야 합니다. 이 구현상의 함의가 빠져 있습니다. 2024년 Hugging Face Transformers에서 실제로 발생했던 Gradient Accumulation Loss 정규화 버그는 좋은 사례입니다.
- 보강 제안: 4.1절과 8절의 가정 문장 뒤에 "LLM에서는 이 가정이 깨진다, 37.1절 참조"를 추가합니다. 37.1절에 Token 수 All-Reduce 코드 예시를 추가합니다.
- 확신도: 높음(원리), 중간(사례 시점)

#### [우선순위 하] [빠진 주제] DP 차원의 확장 주제: ZeRO++, Low-communication DP(DiLoCo), Fault Tolerance
- 위치: Part 9~11 전반 (`chapters/06-data-parallelism.qmd:2271-2801`)
- 현재 내용: HSDP까지 다루고 끝납니다.
- 문제·부족한 점: ZeRO++(qwZ: Weight 양자화 All-Gather, hpZ: Node 내부 Secondary Partition, qgZ: 양자화 Gradient Reduce-Scatter)는 HSDP와 FP8 All-Gather와 같은 문제를 푸는 대표 기법입니다. DiLoCo와 Streaming DiLoCo 같은 Local SGD 계열은 데이터센터 사이의 저대역폭 DP로 2025~2026년에 주목받았습니다. DP Replica 단위의 장애 복구(torchrun Elastic, TorchFT)도 대규모 학습에서 필수입니다.
- 보강 제안: "더 읽을거리" 수준의 소절을 추가해 각 기법이 푸는 문제를 한 줄씩 정리하고 논문 링크를 답니다.
- 확신도: 높음(ZeRO++, DiLoCo의 존재), 중간(보급 정도)

#### [우선순위 하] [빠진 주제] 참고 논문 목록에 본문의 근거 논문이 빠짐
- 위치: `chapters/06-data-parallelism.qmd:3014-3038` (42. 논문 읽는 순서)
- 현재 내용: DDP, ZeRO, FSDP, Chen 2016, ZeRO-Offload, ZeRO-Infinity 논문을 싣고 있습니다.
- 문제·부족한 점: 본문의 Mixed Precision(3절)과 위에서 제안한 Activation 공식, Large Batch 논의의 근거 논문이 없습니다.
- 보강 제안: Micikevicius et al. 2017(Mixed Precision Training), Korthikanti et al. 2022(Reducing Activation Recomputation), Goyal et al. 2017(Accurate, Large Minibatch SGD), McCandlish et al. 2018(An Empirical Model of Large-Batch Training), Micikevicius et al. 2022(FP8 Formats for Deep Learning)를 추가합니다. ZeRO 논문은 arXiv 2019, SC20 게재라고 병기합니다.
- 확신도: 높음

#### [우선순위 하] [독자 관점] 퀴즈가 개념 선택형뿐이고 계산 문제가 없음
- 위치: `chapters/06-data-parallelism.qmd:2870-3010` (Chapter 6 Quiz)
- 현재 내용: 10문항이 모두 개념을 고르는 선택형입니다.
- 문제·부족한 점: 이 챕터의 강점은 메모리·통신량·MFU 계산인데, 퀴즈로 이것을 확인하지 않습니다. 6번 문항("Gradient Accumulation을 4회 수행하면 어떤 메모리를 줄일 수 있는가?")은 엄밀히 말하면 Accumulation 자체가 아니라 작은 Microbatch가 메모리를 줄이는 것이어서, 질문의 인과가 어색합니다.
- 보강 제안: "13B, GPU 16개, ZeRO-2의 GPU당 Model State는?", "70B, 1,024 GPU, 3M tokens/s, Peak 989 TFLOPS일 때 MFU는?", "IB 50GB/s에서 DDP 통신을 숨기려면 GPU당 Token이 몇 개 필요한가?" 같은 계산 문항을 2~3개 추가합니다. 6번 문항은 "작은 Microbatch + Gradient Accumulation 조합으로 줄일 수 있는 메모리는?"으로 바꿉니다.
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] MFU 절이 Chapter 10과 중복되고, Attention FLOPs 항을 생략한 채 둠
- 위치: `chapters/06-data-parallelism.qmd:2433-2465` (33. MFU)
- 현재 내용: 6P 근사와 계산기를 제공하고 "Attention의 Sequence Length 의존 연산 등을 제외"했다고 씁니다.
- 문제·부족한 점: Chapter 10 Part 11(`10-multidimensional-parallelism.qmd:1246-1292`)에도 같은 MFU 정의, 계산기, HFU 설명이 있습니다. 긴 Sequence에서 Attention 항($12\,n_{\text{layer}}\,d_{\text{model}}\,S$ FLOPs/Token, Kaplan/PaLM 방식)의 비중이 커져 MFU가 과소평가된다는 점을 수치로 보여 주지 않습니다.
- 보강 제안: Chapter 6에는 정의와 Attention 보정식만 남기고, 계산기는 Chapter 10으로 넘기거나 상호 참조를 답니다. 예를 들어 7B, $S$=8K에서 Attention 항이 6P 대비 몇 %인지 한 줄로 보여 줍니다.
- 확신도: 높음

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] 8절 의사코드와 DeepSpeed 예시의 작은 결함
- 위치: `chapters/06-data-parallelism.qmd:610-619` (8절 코드), `:2252-2267` (DeepSpeed Loop)
- 현재 내용: 8절 코드는 `for micro_batch in micro_batches:` 안에서 정의되지 않은 `target`을 씁니다. DeepSpeed Loop는 Batch를 GPU로 옮기는 코드가 없습니다.
- 문제·부족한 점: 그대로 따라 쓰는 학습자가 NameError나 Device 불일치 오류를 만납니다. 또한 `engine.backward()`가 Gradient Accumulation용 Loss Scaling(1/K)을 자동으로 처리한다는 점이 8절의 수동 `loss / accumulation_steps`와 대비되는데, 이 대비가 설명되지 않습니다.
- 보강 제안: `for inputs, target in micro_batches:`로 고치고, DeepSpeed 예시에 `.to(engine.device)`를 추가합니다. 그리고 "Engine이 1/K Scaling과 Step 시점을 대신 처리한다"를 한 줄 덧붙입니다.
- 확신도: 높음

## Chapter 7 보강 분석

### 요약

- 16.1절의 직접 구현 코드는 모든 TP Rank가 같은 기본 Seed로 Weight Shard를 초기화하기 때문에, Shard가 서로 똑같아지고 학습 내내 대칭이 깨지지 않습니다. 학습자가 그대로 따라 하면 조용히 틀린 모델을 학습하게 되므로 가장 먼저 고쳐야 합니다.
- Sequence Parallelism의 존재 이유인 **Activation 메모리**를 정량적으로 계산하는 부분이 이 챕터에도 Chapter 10에도 없습니다. Korthikanti et al.(2022)의 Layer당 Activation 메모리 식을 넣으면 10절과 11절이 하나로 연결됩니다.
- 통신 Overlap(22절)은 Backward의 dX/dW Overlap만 다루고, TP의 진짜 병목인 Forward 임계 경로 통신을 숨기는 기법(Collective Matmul, PyTorch Async TP, Transformer Engine의 TP Overlap)이 빠져 있습니다.
- 하드웨어 서술(14절, 25절)이 "TP는 8 GPU 서버 내부"라는 전제에 머물러 있습니다. 2026년 말 기준으로는 GB200/GB300 NVL72처럼 72 GPU가 하나의 NVLink 도메인을 이루는 구성이 보편화되었으므로 이 전제를 갱신해야 합니다.
- DTensor 절(17.1절)은 제목이 "Layout 변환"인데 정작 Layout 변환과 Collective의 대응표가 없고, 13.1절의 통신 Arithmetic Intensity는 비교할 하드웨어 기준값(Machine Balance)이 없어 독자가 결론을 숫자로 확인할 수 없습니다.

### 발견 사항

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] 직접 구현한 TP Linear가 모든 Rank에서 같은 Weight Shard로 초기화됨

- 위치: `chapters/07-tensor-parallelism.qmd:1463-1500` (16.1 Linear Layer 구현), 관련 `:1504-1522` (16.2 SwiGLU 구현)
- 현재 내용: `ColumnParallelLinear`와 `RowParallelLinear`가 각 Rank에서 `torch.empty(out_features // self.tp, in_features)`를 만든 뒤 `nn.init.normal_(self.weight, std=0.02)`로 초기화합니다. Seed 처리에 대한 설명은 없습니다.
- 문제·부족한 점: PyTorch의 기본 CPU Generator Seed는 프로세스마다 무작위가 아니라 고정값(`67280421310721`)입니다. 따라서 `torchrun`으로 띄운 모든 Rank가 같은 순서로 같은 Shape의 Tensor를 초기화하면 모든 Shard가 똑같아집니다. 17.2절처럼 `torch.manual_seed(0)`을 모든 Rank에서 호출해도 결과는 같습니다. 이 경우 Gate·Up·Down의 Shard가 Rank마다 동일하므로 Rank마다 부분 결과도, Gradient도 동일하고, 대칭이 영원히 깨지지 않습니다. 결국 Intermediate Dimension이 $I$가 아니라 사실상 $I/p$인 모델을 학습하게 됩니다. 오류가 나지 않고 Loss도 줄어들기 때문에 학습자가 알아채기 어렵습니다.
- 보강 제안: 두 가지 해법 중 하나를 코드와 함께 제시합니다. (1) 모든 Rank가 같은 Seed로 전체 Weight를 만든 뒤 `chunk(tp, dim=0)[rank]`처럼 자기 Shard만 잘라 쓰는 방식입니다. 단일 GPU 결과와 비교하는 27절의 등가성 테스트에도 이 방식이 필요합니다. (2) Megatron의 `model_parallel_cuda_manual_seed`처럼 TP 구간에서는 `seed + tp_rank`로 Seed를 다르게 하는 방식입니다. 17.2절의 DTensor 예제가 이 문제를 피하는 이유(모든 Rank가 같은 전체 모듈을 만든 뒤 `parallelize_module`이 잘라 냄)도 함께 설명하면 두 실습이 연결됩니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] TP·SP의 Activation 메모리 정량 계산이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:830-852` (10. Sequence Parallelism), `:954-1038` (11. Tensor Parallelism의 메모리 계산)
- 현재 내용: 10절은 "TP Size를 아무리 늘려도 이 Tensor의 GPU당 메모리는 줄어들지 않는다"고만 쓰고, 11절의 계산기는 모델 상태(Weight·Gradient·Optimizer)만 다루며 Activation은 "제외했다"고 적습니다.
- 문제·부족한 점: SP를 도입하는 동기가 Activation 메모리인데, 독자는 SP가 Activation 전체에서 얼마를 줄이는지 알 수 없습니다. Chapter 10의 SP 메모리 계산기(`chapters/10-multidimensional-parallelism.qmd:363`)도 단일 Tensor 하나만 계산하고 "전체 모델의 Activation memory가 동일한 비율로 감소한다는 의미는 아니다"라고 끝나므로, 책 전체에서 이 공백이 메워지지 않습니다. 28절에서 Korthikanti et al.(2022)을 "핵심 논문"으로 소개하면서 그 논문의 핵심 식은 본문에 없습니다.
- 보강 제안: Korthikanti et al.의 Layer당 Activation 메모리 식(16-bit, Dropout 포함, Recompute 없음)을 유도와 함께 넣습니다.
  - TP 없음: $sbh\,(34 + 5as/h)$ bytes
  - TP만 적용: $sbh\,(10 + 24/t + 5as/(ht))$ bytes. 상수 10이 Norm·Dropout·Residual 등 복제되는 부분입니다.
  - TP + SP: $sbh\,(34 + 5as/h)/t$ bytes
  - Selective Recompute까지 적용: $34\,sbh/t$ bytes (FlashAttention을 쓰면 $5as^2b$ 항은 사실상 사라진다는 점도 함께 설명)
  - 11절의 계산기에 "Activation" 항목과 SP On/Off 토글을 추가해, 예를 들어 $s=4096, b=1, h=8192, a=64, t=8, L=80$에서 TP만 쓸 때와 TP+SP일 때 GPU당 Activation이 몇 GB인지 보여 주면 SP의 효과가 숫자로 드러납니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] Forward 임계 경로 통신을 숨기는 기법(Collective Matmul, Async TP)이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:2031-2109` (22. Communication Overlap)
- 현재 내용: Column Parallel Backward에서 $dX$ All-Reduce와 $dW$ GEMM을 겹치는 예시만 있습니다.
- 문제·부족한 점: TP의 Forward All-Reduce(또는 SP의 All-Gather·Reduce-Scatter)는 바로 다음 연산이 그 결과를 기다리는 데이터 의존성이 있어서 `async_op=True`만으로는 숨길 수 없습니다. 23.2절이 지적한 Decode 지연이나 12절의 70 GiB 송신량이 실제로 문제가 되는 지점이 바로 이 부분인데, 해결책이 소개되지 않습니다. 2024~2026년에 실무에서 가장 많이 쓰이는 TP 최적화가 빠져 있는 셈입니다.
- 보강 제안:
  - 원리: All-Gather → GEMM을 Chunk 단위로 분해해, $k$번째 Chunk를 받는 동안 $k-1$번째 Chunk로 GEMM을 수행하는 파이프라인(Wang et al., "Overlap Communication with Dependent Computation via Decomposition", ASPLOS 2023, 흔히 Collective Matmul로 부름)을 그림으로 설명합니다. GEMM → Reduce-Scatter도 대칭적으로 설명합니다.
  - 구현체: PyTorch의 Async TP(SymmetricMemory 기반, torchtitan과 `torch.compile` 경로에서 사용), Megatron-LM의 `--tp-comm-overlap`(Transformer Engine Userbuffers), 추론 엔진의 GEMM+All-Reduce 융합 Kernel을 이름과 함께 소개합니다.
  - 기존 Overlap 시뮬레이터에 "Forward AG+GEMM Chunk 수" 슬라이더를 추가하면, Chunk가 너무 작으면 GEMM 효율이 떨어지는 Trade-off까지 보여 줄 수 있습니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] NVLink 도메인이 "8 GPU 서버 내부"라는 전제가 2026년 기준으로 오래됨

- 위치: `chapters/07-tensor-parallelism.qmd:1268-1280` (14. 대역폭 표), `:1342` (15절 도입), `:2328` (25절 결론)
- 현재 내용: 대역폭 표의 최신 GPU 항목이 "H100 SXM NVLink 900 GB/s, 양방향 합산"이고, 25절은 "TP를 빠른 노드 내부 연결에 배치하고, DP/FSDP 또는 PP를 활용해 노드 간 확장"을 권합니다.
- 문제·부족한 점: Blackwell 세대(B200, GB200, GB300)는 NVLink 5로 GPU당 1.8 TB/s(양방향 합산)를 제공하고, GB200/GB300 NVL72는 72개 GPU를 하나의 NVLink Switch 도메인으로 묶습니다. 이 환경에서는 TP=16이나 그 이상, 또는 TP와 EP를 NVLink 도메인 안에서 크게 잡는 설계가 가능해지므로 "노드 = NVLink 도메인 = 8 GPU"라는 등식이 성립하지 않습니다. 또한 Chapter 5(`chapters/05-distributed.qmd:161`)는 이미 "랙 단위 NVLink 도메인처럼 그 경계가 확장되고 있다"고 썼는데, 정작 TP 챕터의 결론은 이를 반영하지 않습니다.
- 보강 제안: 표에 B200/GB200 NVLink 5(GPU당 1.8 TB/s 양방향, 단방향 900 GB/s)와 NVL72(72 GPU 단일 도메인) 행을 추가하고, 25절의 원칙을 "TP는 NVLink 도메인 안에 배치한다. 도메인 크기는 서버(8 GPU)일 수도, 랙(72 GPU)일 수도 있다"로 바꿉니다. NVL72에서는 TP Size를 키울 수 있어도 13.1절의 $I_{\text{network}}$가 $p$에 반비례해 줄어든다는 점과 연결하면, "도메인이 커져도 TP를 무한정 키우지 않는 이유"를 설명할 수 있습니다. Rubin 세대(NVLink 6, NVL144)는 출시 시점에 따라 언급 여부를 정합니다.
- 확신도: 높음(Blackwell/NVL72 수치), 중간(Rubin 출하 시점)

#### [반영함] [우선순위 상] [설명 부족] 17.1절 "DTensor의 Layout 변환"에 변환표가 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1562-1568` (17.1 DTensor의 Layout 변환)
- 현재 내용: Partial과 Replicate의 의미 차이만 3문장으로 설명합니다. Layout 변환이 어떤 Collective가 되는지는 19절에서 두 가지(`Shard → Replicate`, `Partial → Shard`)만 언급됩니다.
- 문제·부족한 점: 이 챕터의 핵심 메시지는 "어느 지점에서 왜 Collective가 발생하는가"입니다. DTensor는 그 질문을 Placement 변환으로 일반화한 도구인데, 변환표가 없으면 독자가 `ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`의 기본 입출력 Layout을 Megatron의 f/g와 연결하지 못합니다.
- 보강 제안: 다음 표를 넣고, 각 TP Style의 기본 `input_layouts`/`output_layouts`를 함께 정리합니다.

  | 변환 | Collective |
  | --- | --- |
  | Shard(d) → Replicate | All-Gather |
  | Partial → Replicate | All-Reduce |
  | Partial → Shard(d) | Reduce-Scatter |
  | Replicate → Shard(d) | 통신 없음(로컬 Chunk) |
  | Shard(d) → Shard(d') | All-to-All |

  이어서 `ColwiseParallel`의 기본값(입력 Replicate, 출력 Shard(-1), `use_local_output=True`)과 `RowwiseParallel`의 기본값(입력 Shard(-1), 출력 Replicate)을 9절의 f/g와 나란히 놓으면, f/g가 "Replicate 입력의 Backward Gradient가 Partial이 되므로 All-Reduce"라는 같은 규칙에서 나온다는 점을 보여 줄 수 있습니다. 17.2절에서 `self.gate(x)`의 출력이 DTensor가 아니라 일반 Tensor라서 `F.silu(...) * ...`가 로컬로 실행된다는 점도 이 맥락에서 설명해야 합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [설명 부족] 통신 Arithmetic Intensity를 판단할 하드웨어 기준값이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1152-1176` (13.1 Communication Arithmetic Intensity)
- 현재 내용: $I_{\text{network}} = 3I/((p-1)b)$를 유도하고 "Intermediate Dimension이 클수록 유리, TP Size가 커질수록 감소"라는 정성적 결론만 냅니다.
- 문제·부족한 점: Chapter 1의 Roofline에서는 Arithmetic Intensity를 Machine Balance(Peak FLOPS / Bandwidth)와 비교해야 Compute-bound인지 판단할 수 있었습니다. 여기서는 비교 대상인 "Network Machine Balance"가 정의되지 않아 독자가 어떤 TP Size부터 통신이 병목이 되는지 계산할 수 없습니다. 또한 이 식에서 $M$(토큰 수)이 약분되어 사라진다는 중요한 사실을 짚지 않아, 13.2절 시뮬레이터에서 토큰 수를 줄였을 때 통신 비중이 커지는 현상(지연 시간 $\alpha$ 항 때문)과 이 식의 관계가 설명되지 않습니다.
- 보강 제안:
  - $B_{\text{net}} = P_{\text{GPU}} / BW_{\text{link}}$를 정의하고, $I_{\text{network}} > B_{\text{net}}$이면 대역폭 측면에서 통신을 숨길 수 있다고 설명합니다.
  - 수치 예시: H100 SXM은 BF16 Dense 약 989 TFLOPS, NVLink 단방향 450 GB/s이므로 $B_{\text{net}} \approx 2200$ FLOP/B입니다. 11절 모델($I=28672$, $b=2$)에서 $p=8$이면 $I_{\text{network}} = 3\cdot28672/(7\cdot2) \approx 6144$, $p=16$이면 약 2867로 기준값에 가까워집니다. 실측 busbw(약 350~400 GB/s)를 쓰면 기준값이 더 높아진다는 점도 덧붙입니다.
  - "$M$이 약분되므로 대역폭 관점의 비율은 Batch와 무관하지만, 메시지가 작을 때는 $n\alpha$ 항이 지배한다"는 문장을 넣어 13.2절과 23.2절로 연결합니다.
- 확신도: 높음(유도), 중간(실측 busbw 범위)

#### [우선순위 중] [설명 부족] Sequence Parallelism용 통신 연산자(All-Gather ↔ Reduce-Scatter 쌍)가 f/g 체계에 없음

- 위치: `chapters/07-tensor-parallelism.qmd:763-828` (9. Megatron의 f와 g 연산자), `:890-920` (10.2)
- 현재 내용: 9절은 f(Identity/All-Reduce)와 g(All-Reduce/Identity)만 정의하고, 10.2절은 SP에서 All-Gather와 Reduce-Scatter를 쓴다고만 설명합니다.
- 문제·부족한 점: SP를 켜면 f와 g는 각각 "Forward All-Gather / Backward Reduce-Scatter"와 "Forward Reduce-Scatter / Backward All-Gather"로 바뀝니다(Korthikanti et al.은 $g$와 $\bar g$로 표기). 이 Backward 쌍이 설명되지 않으면 독자는 SP의 Backward에서 어떤 통신이 일어나는지 알 수 없고, 9절의 직접 구현 코드를 SP로 확장할 수도 없습니다.
- 보강 제안: 9절의 표에 두 행을 추가하고, "All-Gather의 Adjoint는 Reduce-Scatter, Reduce-Scatter의 Adjoint는 All-Gather"라는 규칙을 짧게 유도합니다. `GatherFromSequenceParallel`, `ReduceScatterToSequenceParallel`에 해당하는 `autograd.Function` 코드 예시를 9절 코드와 같은 형식으로 덧붙이면 27절 체크리스트의 `sequence_parallel.py` 실습과도 연결됩니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] SP 적용 시 Norm Weight Gradient를 TP 그룹에서 합산해야 한다는 점이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1414-1425` (15.2 통신의 역할 분리), `:1817-1867` (19절 SP Plan), 관련 `:759`
- 현재 내용: 15.2절의 통신 표에는 FSDP 통신과 TP Activation 통신만 있고, 8절은 "복제 파라미터 Gradient 동기화 등은 별도"라고만 언급합니다.
- 문제·부족한 점: SP를 켜면 RMSNorm의 $\gamma$처럼 TP 그룹 안에서 복제된 파라미터가 Rank마다 서로 다른 토큰으로 Gradient를 계산하므로, TP 그룹에서 All-Reduce해야 올바른 Gradient가 됩니다. SP가 없을 때는 모든 Rank가 같은 입력으로 같은 Gradient를 계산하므로 필요 없습니다. 이 차이를 모르면 직접 구현에서 Norm Weight가 Rank마다 서서히 달라지는 버그가 생깁니다. Megatron은 이 파라미터에 `sequence_parallel` 속성을 붙여 별도로 All-Reduce하고, DTensor의 `SequenceParallel`은 Weight를 Replicate DTensor로 만들어 Partial Gradient를 자동으로 합산합니다.
- 보강 제안: 15.2절 표에 "복제 파라미터 Gradient All-Reduce | TP | SP 적용 시 Norm Weight 등" 행을 추가하고, 10절 끝이나 19절에 위의 이유를 2~3문장으로 설명합니다. 7.3절의 KV 복제 Gradient 합산과 같은 원리라는 점도 연결합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] g의 Backward가 Identity인 이유가 수식 없이 설명됨

- 위치: `chapters/07-tensor-parallelism.qmd:782-786` (9절 "왜 All-Reduce의 Backward가 Identity일까?")
- 현재 내용: "일반적인 수학적 All-Reduce의 미분이 항상 Identity라는 뜻은 아니다", "복제 의미론에 맞춰 Backward를 정의"한다고 서술합니다.
- 문제·부족한 점: "의미론에 맞춰 정의한다"는 표현은 독자에게 임의의 약속처럼 읽힙니다. 실제로는 간단한 미분으로 유도됩니다. 또 f의 Backward가 All-Reduce인 이유는 3.3절에 있지만 9절에서 다시 연결되지 않습니다.
- 보강 제안: 다음 유도를 넣습니다. 논리적인 Loss $L$은 하나이고, 각 Rank는 복제된 $Y$로 같은 $L$을 계산합니다. $Y=\sum_i P_i$이므로 $\partial L/\partial P_i = \partial L/\partial Y$이고, 각 Rank는 이미 $\partial L/\partial Y$를 온전히 가지고 있으므로 Backward는 Identity입니다. 반대로 Loss를 "Rank마다 하나씩, 총 $p$개의 합"으로 보면 Gradient가 $p$배가 된다는 점을 대조합니다. f는 쌍대(Dual) 관계로, $X$가 $p$개 경로에서 쓰이므로 다변수 연쇄 법칙에 따라 Gradient를 더해야 해서 All-Reduce가 된다고 한 줄로 정리합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Column → Row 순서를 택하는 이유(반대 순서가 안 되는 이유)가 없음

- 위치: `chapters/07-tensor-parallelism.qmd:385-427` (5.1 MLP를 분할하기)
- 현재 내용: 첫 번째 Weight를 Column, 두 번째를 Row로 나눈다고 결정을 제시하고, "GELU는 Element-wise 연산이므로 독립 실행 가능"이라고 설명합니다.
- 문제·부족한 점: Megatron 논문은 대안을 검토하는 과정으로 이 조합을 정당화합니다. 첫 번째 Weight를 Row로 나누면 $\operatorname{GELU}(X_0W_{1,0}+X_1W_{1,1}) \ne \operatorname{GELU}(X_0W_{1,0})+\operatorname{GELU}(X_1W_{1,1})$이므로 GELU 앞에 동기화(All-Reduce)가 필요하고, 두 Weight를 모두 Column으로 나누면 중간에 All-Gather가 필요합니다. 이 비교가 없으면 5절 도입부의 "구조를 이용하여 통신을 최소화하는 조합"이라는 주장이 근거 없이 남습니다.
- 보강 제안: 세 가지 조합(Row→Row, Column→Column, Column→Row)을 표로 비교해 각각의 필요한 통신 횟수를 보여 줍니다. 비선형 함수가 합에 대해 분배되지 않는다는 짧은 수치 예시(예: $\operatorname{ReLU}(-1+2) \ne \operatorname{ReLU}(-1)+\operatorname{ReLU}(2)$)를 붙이면 4.2절의 숫자 예시와도 어울립니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Head 경계와 Column 분할이 맞아떨어지는 이유, 그리고 Fused QKV·Gate/Up 분할의 함정

- 위치: `chapters/07-tensor-parallelism.qmd:501` (6.1절), `:443-449` (5.2 SwiGLU 표), `:1540` (16.2절 Fused Linear 언급), `:1700-1767` (18절 GQA 코드와 Plan)
- 현재 내용: "Q/K/V Projection은 Column Parallel로, Output Projection은 Row Parallel로 분할한다"는 결론만 있고, 16.2절은 "QKV Projection이나 Gate/Up Projection을 Fused Linear로 묶는 이유"를 언급합니다.
- 문제·부족한 점: (1) $W_Q$의 열 $[h\cdot d_h, (h+1)\cdot d_h)$가 Head $h$에 대응하고, $\operatorname{Concat}(A)$의 열 순서가 $W_O$의 행 순서와 같기 때문에 Column/Row 분할이 Head 단위 분할과 일치한다는 Shape 수준의 설명이 없습니다. (2) 실제 모델에서 흔한 Fused `qkv_proj`(출력 차원 $(n_Q+2n_{KV})d_h$)나 Fused `gate_up_proj`(출력 $2I$)에 `ColwiseParallel`을 그대로 적용하면 Rank 0이 Q만, 마지막 Rank가 V만 받는 식으로 잘못 나뉩니다. 16.2절이 Fused Linear를 권하므로 독자가 바로 마주칠 함정입니다. Megatron은 QKV Weight를 KV 그룹 단위로 교차 배치(interleave)해서 연속 분할이 맞도록 하고, vLLM은 `QKVParallelLinear`, `MergedColumnParallelLinear`로 구간별로 따로 자릅니다.
- 보강 제안: 6.1절에 $W_Q$의 열 구간과 Head의 대응을 보여 주는 작은 그림(Head 4개, TP 2)을 추가합니다. 5.2절이나 18절 끝에 "Fused Weight는 구간별로 잘라야 한다"는 단락과, 잘못 자른 경우와 올바르게 자른 경우를 비교하는 그림을 추가합니다.
- 확신도: 높음

#### [우선순위 중] [사실 오류·오래된 정보 의심] TP + FSDP의 Weight 분할 예시가 FSDP2의 실제 분할 차원과 다름

- 위치: `chapters/07-tensor-parallelism.qmd:1392-1412` (15.1 Weight가 어떻게 분할되는가?)
- 현재 내용: 수학 표기 $W_{\text{TP}}\in\mathbb R^{8192\times2048}$를 "첫 번째 차원에 추가 분할"해 $[4096, 2048]$이 된다고 설명합니다.
- 문제·부족한 점: 4.4절에서 수학 표기와 PyTorch 저장 방식이 반대라고 강조했는데, 15.1절은 다시 수학 표기로 "첫 번째 차원"을 말합니다. 20절의 FSDP2(`fully_shard`)는 PyTorch Weight(`[out, in]`)의 dim 0을 나누므로, Colwise Weight `[2048, 8192]`는 `[1024, 8192]`가 됩니다. 즉 FSDP2가 나누는 차원은 수학 표기로 출력 차원 $N$이며, 본문이 나눈 $K$가 아닙니다. Chapter 6도 `placements=[Shard(0)]`(`chapters/06-data-parallelism.qmd:1291`)로 설명하므로, 20절 실습에서 `to_local().shape`를 출력해 보면 본문과 다른 결과가 나옵니다. TP와 FSDP가 같은 dim 0을 나누는 경우 PyTorch가 `_StridedShard` Placement로 처리한다는 점도 덧붙일 만합니다.
- 보강 제안: 15.1절의 예시를 PyTorch Shape 기준(`[8192, 8192] → TP → [2048, 8192] → FSDP2 → [1024, 8192]`)으로 바꾸거나, 수학 표기와 PyTorch 표기를 나란히 적습니다. "어느 차원을 나누든 All-Gather 후에는 TP Shard만 복원된다"는 결론은 그대로 유지됩니다.
- 확신도: 중간~높음

#### [우선순위 중] [빠진 주제] 추론 TP의 실무 요소: Custom All-Reduce, DP Attention, 정량 비교

- 위치: `chapters/07-tensor-parallelism.qmd:644-661` (7.3 MQA의 문제), `:2111-2171` (23. Inference에서의 Tensor Parallelism)
- 현재 내용: 7.3절은 "다른 분할 방식도 가능하지만 추가적인 통신이나 특수 Kernel 설계가 필요하다"고만 쓰고, 23절은 Decode에서 All-Reduce 160회 × 10μs = 1.6ms를 계산한 뒤 TP와 Replica를 정성적으로 비교합니다.
- 문제·부족한 점:
  - KV Head가 1개인 MQA나 MLA(DeepSeek-V2/V3)에서는 TP로 KV Cache를 나눌 수 없어, 추론 엔진(SGLang, vLLM)이 Attention은 DP로, MoE·MLP는 TP/EP로 실행하는 "DP Attention"을 씁니다. Chapter 9가 DeepSeek-V3와 MLA를 다루므로 연결할 지점인데 이름조차 나오지 않습니다. Pope et al.(2022)의 "Batch 차원으로 KV Cache를 나누는 MQA 분할"도 같은 문제의 고전적 해법입니다.
  - 1.6ms가 큰지 작은지 판단할 비교 대상이 없습니다. 예를 들어 70B BF16 모델(140 GB)을 TP=8로 H100(HBM 3.35 TB/s)에 올리면 토큰당 GPU별 Weight 읽기 시간이 약 $17.5\text{ GB} / 3.35\text{ TB/s} \approx 5.2\text{ ms}$이므로 통신이 약 23%를 차지한다는 식의 계산이 있어야 합니다.
  - 작은 메시지용 Custom All-Reduce(One-shot/Two-shot, NVLS)와 All-Reduce + RMSNorm 융합 Kernel처럼, 추론 엔진이 10μs 지연을 줄이는 기법이 소개되지 않습니다.
  - TP와 Replica 비교에서 "TP는 Weight가 차지하는 비율이 줄어 KV Cache에 쓸 수 있는 메모리가 늘고, 그 결과 최대 Batch가 커진다"는 핵심 Trade-off가 빠져 있습니다.
- 보강 제안: 23.2절에 위의 Weight 읽기 대비 통신 비율 계산을 추가하고, 23.3절에 "GPU 4개 × 80 GB, 모델 16 GB"처럼 구체적인 조건에서 TP=4와 Replica=4의 KV Cache 용량과 최대 동시 요청 수를 비교하는 표나 계산기를 넣습니다. 7.3절에는 DP Attention과 Batch 분할 KV Cache를 한 단락으로 소개하고 Chapter 9로 연결합니다. Chapter 4(`chapters/04-model-serving.qmd:2049`)가 `tensor-parallel-size` 옵션을 다루므로 역참조도 추가합니다.
- 확신도: 높음(DP Attention과 계산), 중간(Custom All-Reduce 세부 구현 명칭)

#### [우선순위 중] [설명 부족] Vocabulary Parallel의 입력 Embedding, Vocab Padding, Backward가 빠짐

- 위치: `chapters/07-tensor-parallelism.qmd:1977-1989` (21절 구성 요소 표), `:1991-2029` (21.1 Vocabulary Parallelism)
- 현재 내용: 표에 `VocabParallelEmbedding`이 이름만 있고, 21.1절은 LM Head의 Cross-Entropy Forward만 유도합니다.
- 문제·부족한 점:
  - 입력 Embedding을 Vocab 차원으로 나누면 각 Rank는 자기 범위 밖 Token ID를 0 벡터로 마스킹하고 조회한 뒤 All-Reduce로 합칩니다. 이 과정이 설명되지 않습니다. 이는 4장의 Row Parallel과 같은 구조라서 설명하기 좋은 예입니다.
  - 예시의 Vocab 128,000은 TP로 나누어떨어지지만, 실제 Llama 3의 Vocab은 128,256이고 Megatron은 `--make-vocab-size-divisible-by`(기본 128) × TP의 배수로 Padding합니다. 나누어떨어지지 않을 때의 처리가 없습니다.
  - Cross-Entropy의 Backward(각 Rank가 로컬 Softmax 확률에서 정답 위치에만 1을 빼면 되므로 통신이 필요 없음)가 없어, Forward에서 All-Reduce 3번(max, sum, 정답 Logit)이 일어난다는 점과 Backward 통신량을 함께 비교할 수 없습니다.
- 보강 제안: 21.1절에 입력 Embedding의 마스킹 + All-Reduce 그림, Vocab Padding 규칙, CE Backward 수식 $\partial L/\partial z_j = \operatorname{softmax}(z)_j - \mathbf 1[j=y]$를 추가합니다. 통신량도 "Logits All-Gather 시 $M\cdot V\cdot b$ 대비 Scalar All-Reduce 시 $3M\cdot 4$ bytes"처럼 숫자로 비교합니다.
- 확신도: 높음

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] SP 실습에 모델 단위 Plan과 `loss_parallel`이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1817-1867` (19. PyTorch 실습 4 — Sequence Parallel Plan)
- 현재 내용: Block 내부 Plan만 보여 주고 "Block 입력이 이미 Sequence Shard인지 … 확인해야 한다"고 끝납니다.
- 문제·부족한 점: Block 입력을 Sequence Shard로 만드는 부분(Embedding)과 마지막 Norm, LM Head를 어떻게 지정하는지가 없어서 실제로 실행 가능한 모델을 만들 수 없습니다. PyTorch에는 21.1절의 Vocab Parallel Cross-Entropy에 해당하는 `loss_parallel()` Context Manager가 있는데 소개되지 않아, 21.1절의 이론과 PyTorch 실습이 연결되지 않습니다.
- 보강 제안: PyTorch 공식 TP 튜토리얼의 구성처럼 모델 단위 Plan을 추가합니다. 예: `"tok_embeddings": RowwiseParallel(input_layouts=Replicate(), output_layouts=Shard(1))`, `"norm": SequenceParallel()`, `"output": ColwiseParallel(input_layouts=Shard(1), output_layouts=Shard(-1), use_local_output=False)`, 그리고 `with loss_parallel(): loss = F.cross_entropy(...)`. 17절의 API 표에도 `PrepareModuleInput`, `PrepareModuleOutput`, `loss_parallel`을 추가합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] SP의 Backward에는 Weight Gradient용 All-Gather가 추가로 필요함

- 위치: `chapters/07-tensor-parallelism.qmd:922-940` (10.3 통신량이 증가하지 않는 이유)
- 현재 내용: $V_{\text{AR}} = V_{\text{AG}} + V_{\text{RS}}$이므로 이상적인 전송량은 같다고 설명하고, 호출 횟수 증가만 단서로 답니다.
- 문제·부족한 점: Column Parallel Linear의 $dW = X^\top dY$를 계산하려면 All-Gather된 전체 입력 $X$가 필요합니다. 이를 저장하면 SP의 메모리 절감이 사라지므로, Megatron은 Sequence Shard만 저장하고 Backward에서 All-Gather를 한 번 더 수행해 $dX$ 계산과 겹칩니다. 따라서 학습 시 SP의 실제 통신량은 "같다"가 아니라 Backward에서 All-Gather만큼 늘어나며, 이를 Overlap으로 숨기는 구조입니다. 22절의 Overlap 설명과도 직접 연결되는 지점입니다.
- 보강 제안: 10.3절에 "메모리를 위해 Backward에서 다시 All-Gather하며, 이 통신은 $dX$ GEMM과 겹친다"는 단락을 추가하고, Forward·Backward 각각의 Collective 목록을 표로 정리합니다.
- 확신도: 중간

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] 12절의 송신량을 연산 시간과 비교하는 계산이 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1040-1121` (12. Tensor Parallelism의 통신량 계산)
- 현재 내용: Training 1 Step에서 GPU당 약 70 GiB를 송신한다고 계산하고 끝납니다.
- 문제·부족한 점: 70 GiB라는 절대량만으로는 이것이 병목인지 판단할 수 없습니다. 같은 조건의 연산 시간을 함께 계산해야 13절 Roofline의 동기가 생깁니다.
- 보강 제안: 같은 조건($B=2, S=4096$, 11절 모델 68.45B, TP=8)에서 GPU당 Training FLOPs $\approx 6 \cdot 68.45\text{B} \cdot 8192 / 8 \approx 4.2\times10^{14}$이고, 유효 600 TFLOPS 가정 시 약 0.7초입니다. 통신은 유효 busbw 400 GB/s 가정 시 $70\text{ GiB}/400\text{ GB/s} \approx 0.19$초입니다. 따라서 Overlap이 없으면 Step의 약 20%가 통신이라는 결론을 보여 줍니다. 계산기에도 "연산 시간 대비 통신 비율" 카드를 추가하면 좋습니다.
- 확신도: 높음(계산 방식), 중간(유효 성능 가정값)

#### [우선순위 중] [빠진 주제] TP 구간의 Dropout RNG 관리가 없음

- 위치: `chapters/07-tensor-parallelism.qmd:1611`, `:1624` (17.2절 `torch.manual_seed`), `:1949` (20절 데이터 분배)
- 현재 내용: 17.2절은 `torch.manual_seed(0)`, `torch.manual_seed(1)`을 이유 설명 없이 호출하고, 20절은 "TP 그룹 내부의 RNG와 입력 일치 여부도 관리해야 한다"고만 씁니다.
- 문제·부족한 점: TP에서는 RNG를 구간별로 다르게 다뤄야 합니다. 복제 구간(Residual 뒤 Dropout)에서는 TP Rank 사이에 같은 Mask를 써야 복제본이 일치하고, 분할 구간(Attention Dropout처럼 Head별로 나뉜 Tensor)에서는 Rank마다 다른 Mask를 써야 단일 GPU와 통계적으로 같아집니다. Megatron은 이를 위해 `CudaRNGStatesTracker`로 두 RNG 상태를 따로 관리합니다. 17.2절에서 `manual_seed(1)`이 "TP 그룹의 모든 Rank가 같은 입력 `x`를 받아야 하기 때문"이라는 설명도 빠져 있어, 첫 번째 발견 사항(초기화 대칭 문제)과 함께 RNG 주제가 전반적으로 비어 있습니다.
- 보강 제안: 16절이나 20절에 "TP와 난수" 소절을 추가해 초기화, 입력, Dropout 세 가지 경우를 표로 정리합니다(같은 Seed가 필요한 곳 / 다른 Seed가 필요한 곳). 17.2절의 두 `manual_seed` 호출에 각각 이유를 붙입니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] 1절 비교표의 "TP 주요 통신: Activation, Gradient"가 모호함

- 위치: `chapters/07-tensor-parallelism.qmd:84` (1절 비교표)
- 현재 내용: TP의 주요 통신을 "Activation, Gradient"로 적습니다. 같은 행의 DDP·FSDP 칸에서 "Gradient"는 Weight Gradient를 뜻합니다.
- 문제·부족한 점: TP에서 통신하는 Gradient는 Activation(입력) Gradient이고, Weight Gradient는 TP 그룹 안에서 통신하지 않습니다(SP의 Norm Weight처럼 복제된 파라미터는 예외). 같은 행에서 같은 단어가 다른 대상을 가리키므로 독자가 "TP도 Weight Gradient를 동기화한다"고 오해할 수 있습니다.
- 보강 제안: "Activation, Activation Gradient"로 바꾸고, 3.3절 표의 "Weight Gradient: 통신 없음"과 연결합니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] Activation Recomputation을 쓰면 All-Reduce 횟수와 통신량이 늘어남

- 위치: `chapters/07-tensor-parallelism.qmd:749-761` (8절 Block당 4회), `:1060-1062` (12.2 Training Forward + Backward)
- 현재 내용: Block당 Forward 2회 + Backward 2회 = 4회, 통신량 $8L\frac{p-1}{p}BSHb$로 계산합니다.
- 문제·부족한 점: 대형 모델 학습에서는 Full Activation Recomputation을 흔히 쓰고, 그 경우 Backward 직전에 Forward를 다시 실행하므로 Forward All-Reduce 2회가 더 발생해 Block당 6회가 됩니다. Korthikanti et al.의 Selective Recompute가 TP 통신을 늘리지 않는다는 점이 그 논문의 장점 중 하나인데, 이 맥락이 빠져 있습니다.
- 보강 제안: 8절이나 12.2절에 "Full Recompute 시 $6L$회" 한 줄과 Selective Recompute와의 차이를 덧붙입니다. Activation 메모리 식(두 번째 발견 사항)과 함께 넣으면 자연스럽습니다.
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] 기호와 단위가 다른 챕터와 맞지 않고, SP 설명이 Chapter 10과 중복됨

- 위치: `chapters/07-tensor-parallelism.qmd:667` (KV Cache 식), `:1278` (H100 NVLink 행), `:830-952` (10절 SP 전체), `:1300-1307` (topo 표)
- 현재 내용: KV Cache를 $C_{\text{KV}} = 2LBSn_{KV}d_hb$로, TP Size를 $p$로, H100 NVLink를 "900 GB/s, 양방향 합산"으로 적습니다.
- 문제·부족한 점: Chapter 3은 같은 식을 $M_{\text{KV}} = 2LBH_{kv}Sd_hb$(`chapters/03-transformer.qmd:1600`)로, Chapter 10은 TP Size를 $T$로 씁니다. Chapter 5의 대역폭 그래프(`chapters/05-distributed.qmd:333-352`)는 NVLink 4를 단방향 450 GB/s로 표기하므로, 같은 하드웨어가 챕터마다 다른 기준으로 나옵니다. 또한 Chapter 10 Part 4(`chapters/10-multidimensional-parallelism.qmd:299-386`)는 이 챕터 10절의 SP 설명(복제 문제, All-Reduce 분해, 통신량 동일)을 거의 그대로 반복하면서 Chapter 7을 참조하지 않습니다. `nvidia-smi topo` 표기 표도 Chapter 5(`chapters/05-distributed.qmd:1945`)와 중복됩니다.
- 보강 제안: KV 기호와 TP Size 기호를 책 전체에서 하나로 통일하고, NVLink 수치는 단방향 기준으로 맞추되 괄호로 양방향 합산을 병기합니다. 10.4절 끝에 "Context Parallelism과 Ring Attention은 Chapter 10 Part 5~6에서 다룬다"는 전방 참조를 넣고, Chapter 10 쪽 SP 설명은 이 챕터를 참조하는 요약으로 줄이도록 담당자에게 전달합니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] GQA 분할 가능 조건과 계산기의 KV 복제 반영이 불완전함

- 위치: `chapters/07-tensor-parallelism.qmd:604-610` (7.2절), `:1005-1017` (11절 계산기)
- 현재 내용: TP=16일 때 KV Head를 복제한다고 설명하지만, 일반적인 조건은 제시하지 않습니다. 11절 계산기는 TP=16을 선택할 수 있는데 파라미터를 단순히 $P/p$로 나눕니다.
- 문제·부족한 점: 실제 엔진이 쓰는 조건은 "$n_Q$가 $p$로 나누어떨어지고, $n_{KV}$가 $p$로 나누어떨어지거나 $p$가 $n_{KV}$로 나누어떨어져야 한다"입니다(예: $n_{KV}=8$, TP=6은 불가). 이 규칙이 없으면 독자가 25절의 "모델 차원 확인" 단계를 실행할 수 없습니다. 11절 계산기는 TP=16에서 K/V Projection이 2배 복제되는 것을 반영하지 않아 7절의 결론과 어긋납니다(영향은 수 % 수준).
- 보강 제안: 7.2절에 위 조건을 식으로 적고, 시뮬레이터에 TP=6 같은 불가능한 선택지를 넣어 경고를 띄우게 합니다. 11절 계산기는 $\max(1, n_{KV}/p)$를 반영하거나 "KV 복제 미반영"이라고 각주를 답니다.
- 확신도: 높음

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] 3.2절 Shape 예시에서 M과 H가 모두 4096이라 구분이 안 됨

- 위치: `chapters/07-tensor-parallelism.qmd:217-225` (3.2 Tensor Shape)
- 현재 내용: $B=2, S=2048, H=4096$이므로 Input이 `[4096, 4096]`, GPU당 Weight도 `[4096, 4096]`입니다.
- 문제·부족한 점: 표의 거의 모든 숫자가 4096이라, 독자가 어느 4096이 토큰 수 $M$이고 어느 것이 $H$나 $I/p$인지 구분할 수 없습니다. Shape 감각을 기르려는 절의 목적과 맞지 않습니다.
- 보강 제안: $S=1024$($M=2048$)처럼 숫자를 바꾸거나, 표에 `[M=4096, H=4096]`처럼 기호를 함께 적습니다.
- 확신도: 높음

#### [우선순위 하] [독자 관점] 이해도 테스트가 핵심 개념 일부를 다루지 않음

- 위치: `chapters/07-tensor-parallelism.qmd:2336-2476` (26. 이해도 테스트)
- 현재 내용: 10문항이 Column/Row, Shape, Collective 이름, GQA Head 수, Global Batch, Overlap을 묻습니다.
- 문제·부족한 점: 챕터가 "직접 수식으로 유도"를 목표로 하는데, f/g의 Backward, Vocab Parallel CE의 통신, 통신 Arithmetic Intensity, SP의 Norm Gradient 동기화처럼 유도가 필요한 주제는 문항이 없습니다. 현재 문항은 대부분 이름 맞히기 수준입니다.
- 보강 제안: 예를 들어 "Row Parallel 뒤의 g를 All-Reduce로 정의하고 Backward도 All-Reduce로 구현하면 Gradient는 몇 배가 되는가?(정답: $p$배)", "H=8192, I=28672, BF16, TP=8에서 MLP의 $I_{\text{network}}$는?" 같은 계산형 문항을 2~3개 추가합니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] 2D TP, 체크포인트 재분할, FP8과 TP의 상호작용

- 위치: `chapters/07-tensor-parallelism.qmd:2303-2330` (25절), `:2560-2597` (28. 필수 논문 및 학습 자료)
- 현재 내용: 1D TP(Megatron 방식)만 다루며, 참고 자료도 Megatron 계열과 GQA 논문에 한정됩니다.
- 문제·부족한 점:
  - TP Size가 커지면 통신 비중이 커진다는 13절의 결론에 대한 구조적 해법인 2D/2.5D/3D TP(Optimus, Tesseract)와 추론용 2D Weight-stationary 분할(Pope et al., "Efficiently Scaling Transformer Inference", 2022)이 이름조차 나오지 않습니다. NVL72처럼 큰 NVLink 도메인에서 다시 의미가 커진 주제입니다.
  - 학습은 TP=8로, 서빙은 TP=4로 하는 식으로 TP Size가 바뀔 때 체크포인트를 다시 나누는 문제(Megatron 체크포인트 변환, PyTorch Distributed Checkpoint의 재분할 로드)가 없습니다.
  - FP8 학습에서 Shard마다 amax를 따로 계산하면 Scale이 Rank마다 달라지므로 TP 그룹에서 amax를 맞춰야 한다는 점(Transformer Engine이 처리)도 실무에서 자주 부딪히는 문제입니다.
- 보강 제안: 25절 뒤에 "더 나아가기" 소절을 두고 세 주제를 각각 2~3문장과 참고 문헌으로 소개합니다. 28절에 Pope et al.(2022)과 Wang et al.(2023, Collective Matmul) 논문을 추가합니다.
- 확신도: 높음(주제 존재), 중간(FP8 amax 처리 세부)

## Chapter 8 보강 분석

### 요약

- 이 챕터는 GPipe와 1F1B까지는 시뮬레이터와 수식이 잘 맞물려 있지만, 그 뒤의 핵심 심화 주제인 Interleaved 1F1B와 Zero Bubble은 실제 스케줄 타임라인과 Bubble 유도 과정이 없어서 독자가 공식을 외우는 수준에 머물게 됩니다.
- Activation Memory 절(8.2)은 계수 $c$를 정의하지 않고 숫자 예시도 없어서, "1F1B를 쓰면 첫 Stage가 결국 모델 전체 레이어의 Activation을 들고 있다"는 PP 설계의 핵심 사실을 놓치고 있습니다.
- FSDP(ZeRO-3)와 PP의 결합을 $16P/(dpt)$로 당연하게 제시하지만, 실제로는 ZeRO-2/3와 PP가 잘 맞지 않아 DeepSpeed는 이 조합을 막고 Megatron은 ZeRO-1 계열을 씁니다. 이 사실이 빠져 있습니다.
- Embedding·LM Head·Tied Embedding으로 인한 첫/마지막 Stage 불균형, P2P가 Warmup·Cooldown의 Critical Path에 들어가는 문제, DualPipe 같은 최신 스케줄이 빠져 있습니다.
- 퀴즈가 1문항뿐이며(5~7장은 약 10문항), Interleaved 효율 시뮬레이터는 $m<p$일 때 틀린 값을 보여 줍니다. Chapter 10은 "1F1B가 Bubble을 줄인다"고 서술해 이 챕터와 충돌합니다.

### 발견 사항

#### [반영함] [우선순위 상] [예시·그림·시뮬레이터·실습 보강] Interleaved 1F1B의 실제 타임라인과 Bubble 유도가 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:533-565` (6.2 Bubble 감소 원리), `:490-519` (6.1 Virtual Pipeline Stage)
- 현재 내용: Block 배치도만 보여 준 뒤 "적절한 Interleaved Schedule에서는 Bubble 시간도 다음과 같이 감소한다"며 $T_{\text{bubble}}\approx\frac{p-1}{v}(t_f+t_b)$를 바로 제시합니다.
- 문제·부족한 점: 왜 Bubble이 $1/v$로 줄어드는지 설명이 없습니다. GPU가 어떤 순서로 Chunk를 실행하는지(Megatron 방식은 Microbatch를 $p$개씩 묶어 Chunk 0 → Chunk 1 순으로 깊이 우선 실행) 보여 주는 그림도 없어서, 독자는 "Chunk가 작아지면 Bubble도 작아진다"는 직관만 얻고 실제 스케줄을 머릿속에 그릴 수 없습니다. 이미 있는 `ppSimulate`는 `gpipe`와 `1f1b`만 지원합니다. 또한 Round-robin(비연속) 배치가 왜 필요한지(GPU 0이 Chunk 0과 1을 연속으로 가지면 Microbatch가 다른 GPU로 넘어가지 않으므로 Pipeline이 생기지 않음)도 설명되지 않습니다.
- 보강 제안:
  - `ppSimulate`에 `interleaved` 모드를 추가해 PP=4, VPP=2, $m=8$의 타임라인을 1F1B와 나란히 보여 줍니다(Chunk별 색 구분, 각 블록 길이 $t/v$).
  - 유도를 한 단락 추가합니다: Warmup 동안 마지막 GPU가 첫 일을 받기까지 기다리는 시간은 "Chunk $p-1$개 분량"이고, Chunk 하나의 시간은 $(t_f+t_b)/v$이므로 Bubble은 $(p-1)(t_f+t_b)/v$가 된다는 흐름입니다.
  - Megatron 원래 구현에서는 $m$이 $p$의 배수여야 한다는 제약과, Warmup Microbatch 수가 $(p-i-1)\cdot2+(v-1)p$ (Chunk 단위)로 늘어난다는 점을 함께 적습니다.
- 확신도: 높음 (Warmup 개수 식은 중간)

#### [반영함] [우선순위 상] [예시·그림·시뮬레이터·실습 보강] Zero Bubble의 전체 스케줄과 정량적 효과가 빠져 있음
- 위치: `chapters/08-pipeline-parallelism.qmd:628-744` (7.2~7.4)
- 현재 내용: Input Backward를 먼저 보내는 부분 타임라인(7.2)과 ZB1P/ZB2P/ZB-V 한 줄 표(7.4)만 있습니다. 7.4 표는 "Activation Memory 증가를 제한하면서 Bubble 감소", "더 많은 Activation을 보관하면서"라고만 설명합니다.
- 문제·부족한 점: 챕터가 스스로 "가장 중요한 심화 개념"이라고 하면서도, $W$를 어디로 옮겨서 Bubble이 채워지는지 보여 주는 전체 스케줄이 없습니다. 얼마나 줄어드는지 수치도 없습니다. ZB1P/ZB2P가 "제한한다"는 표현도 구체적이지 않습니다.
- 보강 제안:
  - 1F1B와 ZB-H1(또는 ZB-H2)을 $p=4$, $m=8$, $T_F=T_B=T_W=1$로 그린 타임라인을 추가하고, Cooldown 구간의 빈칸에 $W$가 채워지는 모습을 강조합니다. `ppSimulate`를 F/B/W 3종 연산으로 확장하면 14절 실습 과제와도 연결됩니다.
  - 논문 기준 수치를 적습니다: 1F1B의 Bubble은 $(p-1)(T_F+T_B+T_W)$, ZB-H1은 $(p-1)(T_F+T_B-T_W)$이며 $T_F=T_B=T_W$이면 1F1B의 약 1/3입니다. ZB-H1은 1F1B와 같은 최대 Activation Memory를, ZB-H2는 약 2배를 쓰는 대신 Bubble을 거의 없앱니다. ZB-1p/ZB-2p는 같은 메모리 상한(1배/2배) 아래에서 스케줄을 자동 탐색한 버전이라는 점도 적습니다.
  - Attention의 $\text{softmax}(QK^T)V$ 부분은 Weight가 없어서 $W$ 연산이 없으므로, 실제 Transformer에서는 $T_B>T_W$가 된다는 점을 7.1 FLOPs 표 아래에 덧붙입니다.
- 확신도: 중간 (ZB-H1 Bubble 식과 메모리 배율은 논문 기억 기반이며, 원문 확인을 권합니다)

#### [반영함] [우선순위 상] [설명 부족] Activation Memory 계수 $c$가 정의되지 않고, 1F1B 첫 Stage가 "모델 전체 레이어"만큼 저장한다는 핵심 사실이 빠짐
- 위치: `chapters/08-pipeline-parallelism.qmd:777-809` (8.2 Transformer Activation), `:423-468` (5.2~5.3)
- 현재 내용: $A_i\approx cB_\mu SHbL_i$로 쓰고 $c$를 "저장되는 Activation의 유효 크기 계수"라고만 설명합니다. 5.3 시뮬레이터의 기본값 "Microbatch당 Stage Activation 0.5 GiB"도 근거 없이 주어집니다.
- 문제·부족한 점:
  - 독자는 $c$가 2인지 30인지 알 수 없어서 실제 모델에 대입해 볼 수 없습니다.
  - $L_i=L/p$를 대입하면 1F1B Stage 0의 메모리는 $p\cdot c B_\mu SHb\cdot L/p=cB_\mu SHbL$이 되어 **$p$와 무관하게 모델 전체 레이어의 Microbatch 1개분 Activation**과 같아집니다. 즉 PP Degree를 늘려도 첫 Stage의 Activation Memory는 줄지 않습니다. 이 사실은 PP 설계에서 매우 중요한데 본문에 드러나 있지 않습니다.
  - Interleaved를 쓰면 이 값이 약 $(1+\frac{p-1}{pv})$배로 더 커진다는 점도 빠져 있어서, 22절 표의 "스케줄 의존"이 구체화되지 않습니다.
- 보강 제안:
  - Korthikanti et al.(2022) 식을 인용해 레이어당 Activation을 $SB_\mu H(34+5aS/H)$ bytes(16-bit, Attention Score 저장 시), FlashAttention·Selective Recomputation 사용 시 약 $34SB_\mu H$ bytes, TP+SP 적용 시 $1/t$로 정리합니다. 이렇게 하면 $c\cdot b\approx34$라는 감을 줄 수 있습니다.
  - 숫자 예시를 추가합니다: $H=8192$, $S=4096$, $B_\mu=1$, 80 Layer, PP=8, TP=8(SP)이면 레이어당 $34\cdot4096\cdot8192/8\approx136$ MiB, Stage 0은 $8\times10\times136$ MiB $\approx10.6$ GiB처럼 계산합니다.
  - 5.3 시뮬레이터에 "전체 레이어 수 고정, $p$ 변경" 모드를 추가해 Stage 0 막대가 $p$를 바꿔도 그대로인 것을 보여 줍니다.
- 확신도: 높음 (34 계수는 논문 기준이며 구현에 따라 달라짐)

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] FSDP(ZeRO-3)와 PP 결합을 기본 구성처럼 제시함
- 위치: `chapters/08-pipeline-parallelism.qmd:761-775` (8.1), `:1086-1115` (11.3), `:1126` (12절 계산기 "FSDP Full Shard")
- 현재 내용: $M_{\text{persistent}}\approx16P/(dpt)$를 박스 공식으로 제시하고, 11.3에서 "반복 All-Gather 문제가 있다, Parameter 재사용·Prefetch로 해결한다"고만 설명합니다.
- 문제·부족한 점:
  - PP는 Microbatch마다 Forward/Backward를 반복하므로 ZeRO-3는 Microbatch마다 All-Gather를, ZeRO-2는 Microbatch마다 Gradient Reduce-Scatter를 하게 됩니다. 그래서 DeepSpeed의 PipelineEngine은 ZeRO Stage 2/3와 PP 조합을 허용하지 않고, Megatron-LM은 Distributed Optimizer(ZeRO-1 계열, Optimizer State만 샤딩)를 표준으로 씁니다. 이 사실을 모르면 독자는 계산기의 "FSDP Full Shard" 결과를 실제 구성으로 오해합니다.
  - "Unsharded Parameter 재사용"의 비용도 정량화되어 있지 않습니다. Stage Parameter를 Step 내내 Unshard 상태로 두면 GPU당 $2P/(pt)$ bytes를 추가로 쓰므로 Weight 샤딩 효과가 사라지고 사실상 ZeRO-2/ZeRO-1에 가까워집니다.
- 보강 제안:
  - 8.1 아래에 ZeRO-1/2/3 각각을 PP와 결합했을 때의 통신 횟수(Step당 1회 vs Microbatch당 1회)를 표로 비교하고, 실제 프레임워크 선택(Megatron Distributed Optimizer, DeepSpeed ZeRO-1+PP, TorchTitan의 FSDP2+PP에서 `reshard_after_forward=False` 설정)을 적습니다.
  - 12절 계산기에 "ZeRO-1(Optimizer State만 샤딩)" 옵션을 추가해 $2+2+12/d$ bytes/param 결과를 비교하게 합니다.
  - Chapter 6의 ZeRO 단계별 식(`06-data-parallelism.qmd:3085`)을 역참조합니다.
- 확신도: 높음 (DeepSpeed 제약과 Megatron 관행), 중간 (TorchTitan 설정 이름)

#### [반영함] [우선순위 상] [독자 관점] 퀴즈가 1문항뿐임
- 위치: `chapters/08-pipeline-parallelism.qmd:1953-1969` (23. 이해도 검증 퀴즈)
- 현재 내용: GPipe Bubble 비율 계산 1문항만 있습니다.
- 문제·부족한 점: Chapter 5~7은 약 10문항씩 있어서 분량 차이가 큽니다. 이 챕터의 핵심인 1F1B 메모리, Interleaved 통신 배율, Zero Bubble의 의존성, Global Batch 계산, TP+PP 경계 Layout을 점검하는 문항이 없습니다.
- 보강 제안: 다음 문항을 추가합니다.
  - PP=8, $m=32$, 1F1B에서 Stage 0과 Stage 7이 동시에 저장하는 Microbatch 수(8, 1)
  - 1F1B가 GPipe보다 Bubble을 줄이는가?(아니오, 메모리만 줄임. 단 같은 메모리로 $m$을 키울 수 있음)
  - PP=4, VPP=4일 때 경계 통신량 배율(5배)
  - Zero Bubble에서 이전 Stage로 즉시 보내야 하는 것은 $G_X$와 $G_W$ 중 무엇인가
  - $B_{\text{global}}=1024$, DP=16, $B_\mu=2$일 때 $m$과 PP=8의 Bubble 비율
  - TP=4+SP일 때 Stage 경계 전송량이 왜 $Q/4$인가
- 확신도: 높음

#### [우선순위 중] [챕터 간 연결] Chapter 10이 "1F1B가 Bubble을 줄인다"고 서술해 이 챕터와 충돌함
- 위치: `chapters/08-pipeline-parallelism.qmd:405-407` (5.1), 대조 대상 `chapters/10-multidimensional-parallelism.qmd:2050`
- 현재 내용: 8장은 "일반적인 1F1B는 GPipe의 이상적인 Bubble 비율 자체를 개선하지 않는다"고 굵게 강조합니다. 10장 15.6절은 "일반적인 1F1B Pipeline은 Forward와 Backward를 교차 실행하여 Pipeline bubble을 줄인다"고 씁니다.
- 문제·부족한 점: 독자가 두 챕터를 연달아 읽으면 모순으로 받아들입니다.
- 보강 제안: 10장 문장을 "1F1B는 Activation Memory를 줄이고, 그만큼 Microbatch 수를 늘릴 수 있게 해서 간접적으로 Bubble 비율을 낮춘다"로 맞추고, 8장 5.1에도 같은 간접 효과를 한 줄 추가합니다(다음 항목 참고).
- 확신도: 높음

#### [우선순위 중] [설명 부족] 1F1B의 실질적 이점(같은 메모리로 $m$ 증가)과 출처가 빠짐
- 위치: `chapters/08-pipeline-parallelism.qmd:380-407` (5절), `:470-476` (5.4), `:2047-2051` (참고 문헌)
- 현재 내용: 1F1B는 Bubble을 개선하지 않고 메모리를 개선한다고만 말합니다. 참고 문헌은 PipeDream(SOSP 2019)을 "1F1B 계열 스케줄"로 소개합니다.
- 문제·부족한 점:
  - 메모리가 $\min(m,p)$에서 포화되므로 Microbatch 수를 메모리 걱정 없이 늘릴 수 있고, 그 결과 Bubble $(p-1)/(m+p-1)$을 낮출 수 있다는 실전 논리가 빠져 있습니다. 이 논리가 있어야 "왜 모두 1F1B를 쓰는가"가 설명됩니다.
  - Megatron이 쓰는 동기식 1F1B(Flush 포함)는 PipeDream-Flush(Narayanan et al., "Memory-Efficient Pipeline-Parallel DNN Training", ICML 2021, PipeDream-2BW와 같은 논문)와 DAPPLE(Fan et al., PPoPP 2021)에서 나온 것입니다. SOSP 2019 PipeDream은 비동기·Weight Stashing 버전입니다. 5.4는 이 구분을 암시만 합니다.
- 보강 제안: 5.1 강조 문장 바로 뒤에 "같은 메모리 예산에서 $m$을 늘려 Bubble을 낮추는" 예시(PP=8, 메모리 한도 8 Microbatch: GPipe는 $m\le8$ → Bubble 46.7%, 1F1B는 $m=64$ → Bubble 9.9%)를 추가하고, 참고 문헌에 PipeDream-2BW/Flush와 DAPPLE을 넣습니다.
- 확신도: 높음 (출처), 예시 수치는 식에서 직접 계산함

#### [우선순위 중] [사실 오류·오래된 정보 의심] Interleaved 효율 시뮬레이터가 $m<p$에서 틀린 값을 보여 줌
- 위치: `chapters/08-pipeline-parallelism.qmd:271-287` (Pipeline Efficiency 시뮬레이터), `:543` (공식)
- 현재 내용: `eta = m / (m + (p - 1) / v)`를 $m$ 범위 1~128, $v$ 1~8에 그대로 적용합니다.
- 문제·부족한 점: $m=1$이면 Microbatch 하나가 모든 레이어를 순차로 통과해야 하므로 $v$와 무관하게 효율은 $1/p$입니다. 예를 들어 PP=8, $m=1$, VPP=8에서 실제 값은 12.5%인데 시뮬레이터는 53.3%를 보여 줍니다. Interleaved 공식은 $m\ge p$(Megatron 원래 구현은 $m$이 $p$의 배수)일 때만 성립합니다.
- 보강 제안: $v>1$이고 $m<p$이면 경고 문구를 띄우거나 계산을 막고, 6.2 공식 옆에 "$m\ge p$일 때 성립"이라는 조건을 명시합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] Embedding·LM Head·Tied Embedding으로 인한 첫/마지막 Stage 불균형
- 위치: `chapters/08-pipeline-parallelism.qmd:1719-1768` (18.1 Stage Imbalance), `:36-42` (1절 표 "PP: Send, Recv")
- 현재 내용: "Embedding과 LM Head가 존재하고 레이어마다 연산량이 다르다면" 균등 분할이 최적이 아니라고만 말하고, 시뮬레이터는 Stage 2의 시간을 임의로 늘리는 방식입니다.
- 문제·부족한 점:
  - 실제로 불균형이 생기는 곳은 첫 Stage(Embedding, 가장 많은 Activation 저장)와 마지막 Stage(LM Head GEMM, $[B_\mu,S,V]$ Logits와 Cross Entropy)입니다. 예를 들어 $V=128\text{K}$, $S=8192$, $B_\mu=1$이면 FP32 Logits만 4 GiB이고, LM Head는 $H=4096$ 모델에서 Transformer Layer 몇 개분 연산과 맞먹습니다. 이런 숫자가 없어서 불균형의 크기를 짐작할 수 없습니다.
  - Input Embedding과 LM Head Weight를 공유(Tied)하면 첫 Stage와 마지막 Stage 사이에 Embedding Gradient All-Reduce가 추가로 필요합니다(Megatron의 Embedding Group). 1절 표의 "PP 통신 = Send, Recv"는 이 예외를 빠뜨립니다.
- 보강 제안: 18.1에 LM Head 연산량을 Layer 단위로 환산하는 계산과, 실제 대응책(Megatron의 `--decoder-first-pipeline-num-layers`/`--decoder-last-pipeline-num-layers` 같은 비균등 분할, Embedding/Loss를 분할 계산에 포함하는 옵션, Llama 3 논문의 첫/마지막 Stage 레이어 축소, Vocabulary Parallelism 연구)을 추가합니다. 시뮬레이터도 "Stage 0 = Embedding 포함, Stage 3 = LM Head 포함" 시나리오로 바꾸면 현실감이 생깁니다. 1절 표 아래에는 Tied Embedding 예외를 한 줄 적습니다.
- 확신도: 높음 (Tied Embedding All-Reduce), 중간 (Megatron 옵션 이름)

#### [우선순위 중] [설명 부족] "PP가 노드 사이에 적합하다"는 주장에 정량 비교가 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:858-932` (9.1~9.3)
- 현재 내용: 1회 전송량 64 MiB와 전체 통신량 식을 계산하고, 9.3에서 "TP는 통신 빈도가 높고 PP는 낮다"고 정성적으로 결론 짓습니다.
- 문제·부족한 점: 64 MiB가 큰지 작은지 판단할 기준(같은 Microbatch의 Stage 연산 시간, 같은 구간의 TP 통신량)이 없습니다.
- 보강 제안: 같은 설정($B_\mu=2$, $S=4096$, $H=4096$, Stage당 8 Layer)으로 다음을 나란히 계산합니다.
  - Stage Forward FLOPs ≈ $24NH^2\times8$ ($N=8192$) ≈ 26 TFLOP → 유효 400 TFLOPS에서 약 66 ms
  - PP 경계 전송: 64 MiB ÷ 50 GB/s ≈ 1.3 ms (연산의 약 2%)
  - 같은 8 Layer를 TP=8로 실행할 때 Forward All-Reduce: Layer당 2회 × $2\frac{t-1}{t}\cdot$64 MiB → 8 Layer 합계 약 1.8 GiB
  이 비교를 계산기 카드("Stage 연산 시간 대비 통신 비율")로 넣으면 9.3의 결론이 숫자로 뒷받침됩니다.
- 확신도: 높음 (계산 방식), 수치는 가정값

#### [우선순위 중] [설명 부족] P2P 통신이 Warmup·Cooldown의 Critical Path에 들어가 Bubble을 키운다는 점이 빠짐
- 위치: `chapters/08-pipeline-parallelism.qmd:934-990` (10. Communication-Computation Overlap), `:239-265` (3절)
- 현재 내용: 독립적인 Compute/Comm 두 단계의 이상적 중첩 모델로 $T\approx\max(T_c,T_{\text{comm}})$을 설명합니다.
- 문제·부족한 점: PP에서는 다음 Stage가 Activation을 받아야 시작할 수 있으므로, 정상상태에서는 통신을 숨길 수 있어도 Fill/Drain 구간에서는 통신이 그대로 노출됩니다. 그래서 실제 Bubble은 대략 $(p-1)(t_f+t_b+2t_{\text{comm}})$이 되고, Interleaved에서는 이 항이 $v$배로 늘어납니다. 20절 모식도는 `ppSimulate(..., 0.3)`로 이 효과를 그리고 있지만 본문 설명이 없습니다.
- 보강 제안: 10절 끝에 "PP에서 통신을 숨길 수 없는 구간" 단락과 위 근사식을 추가하고, 5.1 비교 시뮬레이터에 통신 시간 슬라이더(`comm` 인자 이미 존재)를 노출합니다.
- 확신도: 높음

#### [우선순위 중] [빠진 주제] DualPipe 등 최신 PP 스케줄 언급이 없고 Chapter 10으로의 연결도 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:707-744` (7.4), `:1935-1951` (기술 발전 과정)
- 현재 내용: 발전 과정이 GPipe → 1F1B → Interleaved → Zero Bubble에서 끝납니다.
- 문제·부족한 점: 2026년 말 기준으로 DeepSeek-V3(2024)의 DualPipe(양방향 Pipeline + Forward/Backward Chunk 중첩으로 EP All-to-All까지 숨김)와 이를 V자 배치로 줄인 DualPipeV, Controllable Memory 계열(V-Half/V-Min 등)이 대표적인 후속 흐름입니다. Chapter 10(`10-multidimensional-parallelism.qmd:2048`)이 DualPipe를 다루지만 8장에서는 전혀 예고하지 않습니다.
- 보강 제안: 7.4 끝 또는 22절 발전 과정에 "5. DualPipe/DualPipeV: Zero Bubble의 B/W 분리 + 양방향 배치 + MoE 통신 중첩"을 추가하고 Chapter 10 15.6절로 연결합니다. 16.1 표에도 PyTorch 쪽 구현 여부를 확인해 추가합니다(다음 API 항목 참고).
- 확신도: 높음 (DualPipe 존재와 내용), 낮음 (Controllable Memory 명칭 세부)

#### [우선순위 중] [빠진 주제] Zero Bubble의 Optimizer Step 동기화 문제(Post-validation)
- 위치: `chapters/08-pipeline-parallelism.qmd:699-705` (7.3 제약 조건)
- 현재 내용: "Optimizer Step 이전 Gradient 완료 등의 제약"을 나열만 합니다.
- 문제·부족한 점: Zero Bubble 논문은 Gradient Norm Clipping과 NaN/Inf 검사가 모든 Stage의 All-Reduce를 요구해서, Bubble을 다 메워도 Step 끝에 동기화 Bubble이 다시 생긴다는 점을 지적하고, 일단 Update한 뒤 검증해서 문제가 있으면 되돌리는 Post-validation 방식을 제안합니다. 이 내용이 없으면 "Zero"의 의미와 실제 한계를 오해하게 됩니다.
- 보강 제안: 7.3 끝에 3~4문장으로 이 문제와 해법을 설명합니다. 20절 Profiling 표의 "Optimizer에서 전체 대기" 행과도 연결합니다.
- 확신도: 중간

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] ZB-V 그림의 색이 Forward/Backward로 오해됨
- 위치: `chapters/08-pipeline-parallelism.qmd:715-736` (ZB-V의 V자형 Stage 배치)
- 현재 내용: Stage 0~3은 `ppPalette["Forward"]`(파랑), Stage 4~7은 `ppPalette["Backward"]`(주황)로 칠합니다.
- 문제·부족한 점: 챕터 전체에서 파랑=Forward, 주황=Backward로 쓰므로, 독자는 Stage 4~7이 Backward 연산이라고 오해합니다. 실제로는 Stage 4~7도 Forward를 하는 두 번째 Model Chunk입니다. 또한 왜 V자로 배치하는지(첫 Stage와 마지막 Stage가 같은 GPU 0에 있어 Loss 계산 직후 Backward를 통신 없이 시작할 수 있고, GPU별 Activation 저장량이 균형을 이룸)가 설명되지 않습니다.
- 보강 제안: Chunk 0/Chunk 1을 Forward·Backward와 겹치지 않는 별도 색(예: GPU 색 또는 회색/보라)으로 바꾸고 범례를 붙입니다. 그림 아래에 V자 배치의 두 가지 이점을 적고, ZB-V가 1F1B와 같은 메모리로 Bubble을 거의 없앤다는 점을 덧붙입니다.
- 확신도: 높음

#### [우선순위 중] [사실 오류·오래된 정보 의심] 22절 표의 "Naive PP Activation 낮음"
- 위치: `chapters/08-pipeline-parallelism.qmd:1926-1933` (22. 전체 Pipeline Schedule 비교)
- 현재 내용: Naive PP의 Activation을 "낮음", GPipe를 $O(mA)$로 표시합니다.
- 문제·부족한 점: Naive PP는 Batch 전체($m B_\mu$)를 한 번에 Forward하고 Backward까지 Activation을 들고 있으므로, Global Batch가 같다면 GPipe와 같은 $O(mA)$입니다. "낮음"은 틀린 비교입니다. 4.2의 "Microbatch Size가 고정된 경우 특히 심각하다"라는 구분도 표에서 사라졌습니다.
- 보강 제안: Naive PP의 Activation을 "$O(mA)$ (Batch 전체)"로 고치고, 표 아래에 "Global Batch 고정 시 GPipe의 Activation은 Naive와 같고, Microbatch Size 고정 시 $m$에 비례해 증가"라는 주석을 추가합니다. Zero Bubble 행도 "ZB-H1: 1F1B와 동일, ZB-H2: 약 2배"처럼 구체화합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] GPipe 원 논문의 Re-materialization이 4.2에서 빠짐
- 위치: `chapters/08-pipeline-parallelism.qmd:337-378` (4.2 GPipe의 문제), `:2041-2045` (참고 문헌)
- 현재 내용: GPipe의 문제를 $M\approx mA_i$로 설명하고, 참고 문헌 소개에만 "Activation Recomputation"이 나옵니다.
- 문제·부족한 점: GPipe 원 논문은 Stage 경계 Activation만 저장하고 나머지는 재계산해서 이 문제를 이미 완화했습니다. 본문만 읽으면 GPipe가 메모리 문제를 그대로 안고 있는 방식처럼 보이고, 참고 문헌 설명과 어긋납니다.
- 보강 제안: 4.2 끝에 "원 논문은 Re-materialization으로 Stage 입력만 저장해 $m$개 Microbatch의 Stage 입력 + 1개 Microbatch의 전체 Activation으로 줄였다, 대신 Forward 재계산 비용을 냈다"는 설명을 추가하고 8.3과 연결합니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] TP+PP 경계 Layout에서 수신 측 처리와 Scatter-Gather 최적화가 빠짐
- 위치: `chapters/08-pipeline-parallelism.qmd:1018-1084` (11.2)
- 현재 내용: SP를 쓰면 $[B_\mu,S/4,H]$만 보내면 된다는 두 개의 Mermaid 그림을 보여 줍니다.
- 문제·부족한 점: 수신 측 Stage가 $S/4$ 조각을 받아서 바로 쓸 수 있는 이유(다음 Stage의 첫 연산인 LayerNorm이 SP 구간이라 Sequence 분할 상태 그대로 처리)를 설명하지 않습니다. SP를 쓰지 않는 경우에도 Megatron 2021 논문은 송신 측에서 $1/t$씩 쪼개 InfiniBand로 보내고 수신 측에서 NVLink All-Gather로 복원하는 Scatter-Gather 최적화를 썼습니다. 또한 Rail-optimized 구성에서는 TP Rank마다 자기 NIC을 쓰므로 $t$개 NIC 대역폭을 동시에 쓴다는 점도 통신 시간 계산에 중요합니다.
- 보강 제안: 두 그림 사이에 "SP 없이 Scatter-Gather로 보내는 경우" 그림을 하나 더 넣고, 수신 측 처리와 NIC 병렬 사용을 2~3문장으로 설명합니다. Chapter 7의 SP 절을 역참조합니다.
- 확신도: 높음

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] $m^*=\arg\min T_{\text{step}}(m)$이 구체화되지 않음
- 위치: `chapters/08-pipeline-parallelism.qmd:289-309` (Microbatch는 많을수록 좋을까?)
- 현재 내용: Microbatch Size가 작아지면 GEMM 효율이 떨어진다고 말한 뒤 $m^*$을 정의만 합니다.
- 문제·부족한 점: Bubble 감소와 GEMM 효율 저하가 어떻게 맞서는지 수치나 그래프가 없어서, 최적점이 존재한다는 주장이 추상적으로 남습니다.
- 보강 제안: Microbatch 처리 시간을 $t(B_\mu)=t_0+kB_\mu$(고정 오버헤드 + 선형 항)로 두고, $B_{\text{global}}/d$ 고정 시 $T_{\text{step}}(m)=(m+p-1)\,t(B_{\text{global}}/(dm))$의 U자 곡선을 그리는 작은 시뮬레이터를 추가합니다. $t_0$ 슬라이더로 Kernel Launch/작은 GEMM 비효율을 조절하게 하면 최적 $m$이 이동하는 것을 볼 수 있습니다. DP를 늘리면 같은 Global Batch에서 $m$이 줄어 Bubble이 커진다는 3D 설계상의 상충 관계도 이 자리에서 한 줄로 짚습니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] Warmup 개수 $p-i-1$의 직관이 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:409-427` (5.2)
- 현재 내용: $w_i=\min(m,p-i-1)$을 제시하고 바로 메모리 식으로 넘어갑니다.
- 문제·부족한 점: 왜 $p-i-1$인지(Stage $i$에서 Microbatch 0의 Forward가 끝난 뒤 그 Backward가 돌아오기까지 뒤쪽 $p-i-1$개 Stage를 왕복하는 시간 동안 다른 Forward를 채워 넣는 개수) 설명이 없어서 공식이 외워야 할 대상이 됩니다. Cooldown Backward 개수도 같은 값이라는 점이 빠져 있습니다.
- 보강 제안: 5.1 타임라인 위에 Stage 1의 Warmup 구간을 표시하고 위 설명을 2~3문장으로 추가합니다.
- 확신도: 높음

#### [우선순위 하] [사실 오류·오래된 정보 의심] 메모리 예산 단위 표기와 GPU 세대
- 위치: `chapters/08-pipeline-parallelism.qmd:1127` (12절 계산기 `mc_budget`)
- 현재 내용: "24 GiB, 48 GiB, 80 GiB, 141 GiB"를 선택지로 줍니다.
- 문제·부족한 점: H100 80 GB와 H200 141 GB는 10진 GB 기준이라 각각 약 74.5 GiB, 131 GiB입니다. GiB로 표시하면 실제보다 약 7% 크게 잡힙니다. 또한 2026년 말 기준 주력인 B200(약 180~192 GB), B300(약 288 GB)이 선택지에 없습니다.
- 보강 제안: 라벨을 "80 GB(≈74.5 GiB)"처럼 바꾸거나 값을 GiB로 환산하고, B200/B300급 선택지를 추가합니다.
- 확신도: 높음 (단위), 중간 (B200/B300 용량)

#### [우선순위 하] [사실 오류·오래된 정보 의심] 통신 계산기의 대역폭 선택지가 현행 하드웨어보다 낮음
- 위치: `chapters/08-pipeline-parallelism.qmd:897-905` (PP 통신 비용 계산기)
- 현재 내용: "50 GB/s — 고속 네트워크급", "200 GB/s — 고속 GPU Interconnect급"
- 문제·부족한 점: 400 Gb/s NDR은 약 50 GB/s가 맞지만 800 Gb/s(XDR, ConnectX-8급)는 약 100 GB/s입니다. NVLink 4(H100)는 GPU당 단방향 약 450 GB/s, NVLink 5(B200)는 약 900 GB/s여서 "200 GB/s"는 현행 NVLink P2P보다 낮습니다.
- 보강 제안: 100 GB/s(800G NIC), 400 GB/s 안팎(NVLink P2P 실측급) 선택지를 추가하고, Chapter 5의 대역폭 표와 수치를 맞춥니다.
- 확신도: 중간

#### [우선순위 하] [사실 오류·오래된 정보 의심] 프레임워크 API·옵션 현황 확인 필요
- 위치: `chapters/08-pipeline-parallelism.qmd:1452` (16절 "아직 Alpha 상태"), `:1600-1611` (16.1 표), `:1617-1620` (17절 Megatron 플래그)
- 현재 내용: `torch.distributed.pipelining`이 Alpha 상태라고 쓰고, 6개 Schedule 클래스를 나열하며, Megatron의 `--num-layers-per-virtual-pipeline-stage`를 사용합니다.
- 문제·부족한 점: PyTorch 2.8~2.9 무렵 `ScheduleDualPipeV`가 추가된 것으로 기억하며, 표에 없습니다. Megatron-LM은 `--num-virtual-stages-per-pipeline-rank` 옵션도 제공하는 것으로 기억합니다. Alpha 표기는 2026년 말 문서 기준으로 바뀌었을 수 있습니다.
- 보강 제안: 원고 확정 전에 현재 PyTorch·Megatron 문서와 대조해 표와 플래그를 갱신하고, 확인한 버전을 본문에 적습니다.
- 확신도: 낮음

#### [우선순위 하] [빠진 주제] LLM Serving PP 절이 얕음
- 위치: `chapters/08-pipeline-parallelism.qmd:1900-1922` (21절)
- 현재 내용: Decode 단일 요청 Latency는 줄지 않고, 여러 요청이면 활용률이 오른다고 설명합니다.
- 문제·부족한 점: Chapter 4는 PP Serving을 다루지 않으므로 이 절이 유일한 설명입니다. 그런데 단일 요청 Decode에서는 PP가 Stage 간 Hop만큼 Latency를 오히려 늘린다는 점, Pipeline을 채우려면 최소 $p$개의 독립 Batch가 동시에 돌아야 한다는 점(vLLM이 PP 크기만큼 Batch를 번갈아 넣는 방식), TP와 PP를 고르는 기준(노드 간 연결이 느리거나 PCIe GPU일 때 PP 유리, Latency 중시면 TP 유리)이 빠져 있습니다.
- 보강 제안: 위 세 가지를 짧은 표로 정리하고, $p$개 Batch가 Stage를 돌아가며 채우는 작은 타임라인 그림을 추가합니다.
- 확신도: 중간 (vLLM 내부 구현 방식 세부)

#### [우선순위 하] [챕터 간 연결] 기호 $\beta$와 $P$의 의미가 다른 챕터와 충돌함
- 위치: `chapters/08-pipeline-parallelism.qmd:263` (Bubble 비율 $\beta$), `:750` ($P$ = Parameter 수)
- 현재 내용: $\beta$를 Bubble 비율로, $p$를 PP Degree, $P$를 Parameter 수로 씁니다.
- 문제·부족한 점: Chapter 5(`05-distributed.qmd:829`)는 $\beta$를 Byte당 전송 비용으로 쓰고, 이 챕터 9.2도 바로 그 Alpha-Beta 모델을 다시 씁니다. Chapter 10은 $P$를 PP Degree, $P_m$을 Parameter 수로 씁니다(`10-multidimensional-parallelism.qmd:157`, `:1439`).
- 보강 제안: Bubble 비율을 $f_{\text{bubble}}$(Chapter 10과 동일)로 바꾸고, 챕터 첫머리 기호 표에 $P$와 $p$의 구분을 명시하거나 Chapter 10과 표기를 통일합니다.
- 확신도: 높음

#### [우선순위 하] [챕터 간 연결] 3D Parallelism·MFU 내용이 Chapter 10과 중복되며 상호 참조가 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:1002-1016` (11.1 Rank Mapping), `:1821-1855` (19. MFU)
- 현재 내용: Rank Mapping 식과 MFU 계산기가 Chapter 10(`10-multidimensional-parallelism.qmd:157`, `:1246-1294`)과 거의 같은 내용으로 다시 나옵니다. 8.3에서 Activation Checkpointing을 다루지만 MFU 절에는 재계산 FLOPs를 어떻게 셀지 언급이 없습니다.
- 문제·부족한 점: Chapter 10에는 MFU와 HFU의 차이가 있는데 8장은 이를 예고하지 않아, Checkpointing으로 33% FLOPs가 늘어날 때 MFU가 어떻게 되는지 독자가 헷갈립니다. 또 Rank 식은 DP를 가장 바깥에 두는데, Megatron-Core 기본 순서(`tp-cp-ep-dp-pp`)는 PP를 가장 바깥에 두므로 실제 프레임워크와 Rank 배치가 다르다는 점도 알려 주면 좋습니다.
- 보강 제안: 19절 끝에 "재계산 FLOPs는 MFU에 넣지 않고 HFU에 넣는다, 자세한 내용은 Chapter 10 11.2절"을 추가하고, 11.1에 "Rank 순서는 프레임워크마다 다르며 Chapter 10 Part 8에서 Topology와 함께 다룬다"는 연결 문장을 넣습니다.
- 확신도: 높음 (HFU 연결), 중간 (Megatron 기본 순서 문자열)

#### [우선순위 하] [사실 오류·오래된 정보 의심] PP와 Gradient Accumulation 시 Gradient Dtype
- 위치: `chapters/08-pipeline-parallelism.qmd:750-775` (8.1 Model State Memory)
- 현재 내용: BF16 Gradient 2 bytes를 포함해 16 bytes/param으로 계산합니다.
- 문제·부족한 점: PP는 구조적으로 $m$개 Microbatch의 Gradient를 누적하므로, BF16으로 누적하면 정밀도 손실이 커집니다. Megatron은 기본적으로 FP32 `main_grad` 버퍼에 누적하므로 Gradient가 4 bytes가 되어 18 bytes/param(Distributed Optimizer 미사용 시)이 됩니다. 775줄의 단서 문장만으로는 PP에서 특히 이 차이가 중요하다는 점이 드러나지 않습니다.
- 보강 제안: 8.1 표 아래에 "PP·Gradient Accumulation에서는 FP32 Gradient 누적이 일반적이며 이 경우 18 bytes/param"이라는 한 줄과 이유를 추가합니다.
- 확신도: 중간

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] 수동 PP 코드에 정답 검증과 1F1B 버전이 없음
- 위치: `chapters/08-pipeline-parallelism.qmd:1307-1446` (15절), `:2013-2015` (Level 2 체크리스트)
- 현재 내용: `manual_pp.py`는 모든 Forward 후 모든 Backward를 하는 GPipe 형태이고, Rank마다 `torch.manual_seed(42 + rank)`로 다른 Seed를 씁니다. 15.2는 1F1B Deadlock을 설명하지만 Rank 한쪽의 `batch_isend_irecv` 조각만 보여 줍니다.
- 문제·부족한 점: 코드가 GPipe 형태라는 사실을 본문이 밝히지 않습니다. 체크리스트의 "단일 GPU와 Gradient 일치 검증"을 하려면 같은 초기 Weight와 입력이 필요한데, 예제는 Seed가 Rank마다 달라 바로 비교할 수 없습니다. 15.2도 상대 Rank 쪽 코드가 없어 "올바른 순서로 등록"의 의미가 구체화되지 않습니다.
- 보강 제안: 15절 첫머리에 "아래 코드는 GPipe 순서"라고 밝히고, 단일 GPU 모델의 Gradient와 PP 결과를 `torch.allclose`로 비교하는 짧은 검증 코드를 추가합니다. 15.2에는 Stage $i$와 $i+1$이 1F1B 정상상태에서 각각 등록하는 `P2POp` 목록을 나란히 보여 줍니다.
- 확신도: 높음

## Chapter 9 보강 분석

### 요약

- 이 챕터는 Router, Dispatch, Grouped GEMM, All-to-All, DeepSeek-V3까지 개념 순서가 잘 잡혀 있고, 확인한 수치(3.3절 표, 15.1절 Parameter 계산, 13.1절 조합 수, 6.3절 Gradient 유도)는 모두 맞습니다.
- 가장 큰 공백은 "Fine-grained MoE에서 EP 통신이 왜 연산보다 비싸지는가"를 보여 주는 연산 대 통신 비율 유도가 없다는 점입니다. 이 비율이 없어서 18~19절의 Node-limited Routing, Dedup, Overlap, DualPipe가 왜 필요한지 정량적인 근거가 약합니다.
- 22절 MoE Serving은 2025~2026년 실무의 중심인 DP Attention + Wide EP, EPLB(중복 Expert), DeepEP Low-latency 모드, NVL72 같은 대형 NVLink 도메인을 다루지 않아 내용이 오래되었습니다.
- 12절과 14절 코드에는 학습자가 그대로 옮기면 틀리는 지점(Expert Gradient 스케일 불일치, Routing Bias가 Rank마다 달라지는 문제)이 있습니다.
- 퀴즈가 1문항뿐이라 Chapter 1~7(7~14문항)과 비교해 이해도 검증이 거의 되지 않습니다.

### 발견 사항

#### [반영함] [상] [독자 관점] 퀴즈가 1문항뿐이고 핵심 개념을 검증하지 않음
- 위치: `chapters/09-expert-parallelism.qmd:2499` 26. 이해도 검증 퀴즈
- 현재 내용: "Expert 수가 64개이고 Top-K=4라면 … 활성화 비율은?" 한 문항만 있습니다.
- 문제·부족한 점: Chapter 1~7은 정답 해설 상자가 7~14개인데 이 챕터는 1개입니다(Chapter 8, 10, 11도 1개라서 같은 시기에 잘린 것으로 보입니다). Capacity, Load Balancing Loss, All-to-All 횟수, Gradient 동기화 Group, Decode Arithmetic Intensity처럼 본문이 공들여 설명한 내용이 하나도 검증되지 않습니다.
- 보강 제안: 본문에서 바로 답을 찾을 수 있는 문항을 8~10개 추가합니다. 예시는 다음과 같습니다.
  - Token 1024, Expert 8, Top-2, Capacity Factor 1.25일 때 Capacity는? (5.1절, 320)
  - Top-1에서 모든 Token이 한 Expert로 쏠렸을 때 $\mathcal L_{\text{balance}}$ 값은? (6.2절, $E$)
  - EP 학습에서 MoE Layer 하나가 필요로 하는 Token All-to-All 횟수는? (10.2절, 4회)
  - Router Gradient는 All-Reduce하고 서로 다른 Expert의 Gradient는 All-Reduce하지 않는 이유는? (12.4절)
  - Decode Batch 32, Expert 256, Top-8일 때 Expert당 평균 Token 수와 병목 종류는? (22.2절, 1개, Memory-bound)
  - Auxiliary-Loss-Free 방식에서 과부하 Expert의 Bias는 어느 방향으로 움직이며, Combine Weight에 Bias가 들어가는가? (14절)
  - $DP=8$을 $EP=4$, $EDP=2$로 나눌 때 같은 Expert를 가진 GPU 쌍은? (20.1절)
  - Batch가 커지면 Token당 활성 Parameter는 같아도 Weight Traffic이 전체 모델에 가까워지는 이유는? (22.3절)
- 확신도: 높음

#### [반영함] [상] [설명 부족] EP의 연산 대 통신 비율 유도가 없어 Fine-grained MoE의 통신 병목이 정량적으로 드러나지 않음
- 위치: `chapters/09-expert-parallelism.qmd:1019` 11. Expert Parallelism의 통신량 계산, `:1395` 13.2 Fine-grained Expert의 시스템 비용, `:1055` 11.1 EP 통신량 계산기
- 현재 내용: 통신량 $V\approx 2NKHb(1-1/q)$와 연산량 $6NKHI$를 각각 따로 제시하고, 13.2절에서 "Top-K가 증가하면 통신 비용이 커질 수 있다"고만 씁니다. 11.1절 계산기는 통신 시간만 보여 주고 같은 조건의 Expert 연산 시간은 보여 주지 않습니다.
- 문제·부족한 점: 독자는 "통신량이 몇 MiB"인지는 알지만 그것이 연산에 비해 큰지 작은지를 판단할 수 없습니다. 두 식을 나누면 $N$과 $K$가 소거되어 비율이 Expert Intermediate 크기 $I$와 하드웨어에만 의존한다는 핵심 결론이 나오는데, 이 결론이 빠져 있습니다. 이 결론이 있어야 Fine-grained Expert(작은 $I$)가 왜 통신 병목을 만들고, DeepSeek-V3가 왜 Node-limited Routing, Dedup, FP8 Dispatch, DualPipe를 모두 썼는지 납득할 수 있습니다.
- 보강 제안:
  - Assignment 하나 기준으로 $T_{\text{comp}}=6HI/P_{\text{peak}}$, $T_{\text{comm}}=2Hb(1-1/q)/BW$를 놓고 $\frac{T_{\text{comp}}}{T_{\text{comm}}}=\frac{3I\cdot BW}{b\,P_{\text{peak}}(1-1/q)}$를 유도합니다.
  - DeepSeek-V3 값($I=2048$, BF16 $b=2$, H100 989 TFLOPS)을 넣으면 노드 간 50 GB/s에서는 약 0.16(통신이 연산의 약 6배), NVLink 약 450 GB/s에서는 약 1.4가 된다는 예시를 추가합니다. $I=14336$(Mixtral급)과 비교하면 Fine-grained 설계의 대가가 바로 보입니다.
  - 11.1절 계산기에 Peak TFLOPS와 MFU 입력을 추가해 "Layer당 Expert 연산 시간"과 "연산/통신 비율" 카드를 함께 보여 주고, 대역폭을 "NVLink(노드 내부) / InfiniBand(노드 간) / NVL72" 프리셋으로 고를 수 있게 하면 18~19절로 자연스럽게 이어집니다. 현재 기본값 50 GB/s가 400 Gb/s InfiniBand에 해당한다는 가정도 적어 줍니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] MoE Serving에서 DP Attention + Wide EP, EPLB, DeepEP Low-latency 모드가 빠져 있음
- 위치: `chapters/09-expert-parallelism.qmd:2155` 22. MoE Serving, `:1805` Expert Balance와 GPU Balance는 다르다, `:2250` 22.4 Serving 최적화 전략
- 현재 내용: Prefill/Decode 차이, Expert 활성화 기댓값, 최적화 기술 표(Expert Replication, Expert Placement 등 한 줄씩)를 다룹니다.
- 문제·부족한 점: 2025년 이후 DeepSeek 추론 시스템 공개와 vLLM·SGLang·TensorRT-LLM의 Wide EP 구현으로, 대형 MoE Serving의 표준 구성은 "Attention은 DP로 복제하고 MoE는 수십~수백 GPU EP로 나누는" 방식이 되었습니다. 이 구성의 핵심 이유는 16절 Roofline과 22.2절 Decode 문제를 직접 푸는 것입니다. EP Group이 커질수록 한 Expert가 받는 Token 수 $n_e = (\text{전체 Decode Batch})\cdot K/E$가 커져 Memory-bound에서 벗어나기 때문입니다. 본문은 이 연결을 하지 않습니다. 또한 17절이 말하는 "Expert Placement 최적화"는 실제로 EPLB(Expert Parallelism Load Balancer, 통계 기반으로 Hot Expert를 중복 배치하는 방식)로 구현되는데 이름도 나오지 않습니다. DeepEP의 Normal 모드(Prefill용, NVLink 전달)와 Low-latency 모드(Decode용, 순수 RDMA, SM을 쓰지 않는 Hook 기반 Overlap) 구분도 없습니다.
- 보강 제안:
  - 22절에 "DP Attention + EP MoE" 소절을 추가합니다. Attention과 KV Cache는 DP Rank마다 독립이고(MLA는 KV Head를 나눌 수 없어 TP가 불리하다는 점을 Chapter 3과 연결), MoE에서만 All-to-All로 모인다는 그림을 넣습니다.
  - Roofline 시뮬레이터(16.1절)에 "EP Degree × Rank당 Decode Batch" 입력을 추가해, EP를 키우면 $n_e$와 AI가 함께 커지는 것을 보여 줍니다.
  - EPLB 소절: Expert별 Load 통계 수집, Hot Expert 복제(Redundant Expert), 노드 단위 배치, 주기적 재배치 비용을 설명합니다.
  - DeepSeek이 공개한 배치 구성(Prefill과 Decode를 분리하고 각각 다른 EP 크기를 씀)을 Chapter 4의 Prefill-Decode Disaggregation과 연결해 소개합니다. 구체적인 EP 숫자는 원문을 확인한 뒤 넣는 것을 권합니다.
- 확신도: 높음(주제의 중요성), 중간(DeepSeek 배치의 구체적인 EP 숫자)

#### [반영함] [상] [사실 오류·오래된 정보 의심] 12절 EP 코드에서 Expert Gradient와 Router Gradient의 스케일이 서로 다름
- 위치: `chapters/09-expert-parallelism.qmd:1283` 12.3 분산 학습 실행, `:1316` 12.4 가장 중요한 Gradient 동기화 원칙
- 현재 내용: 각 Rank가 자기 Token의 `mse_loss`로 `backward()`를 하고, Router Gradient만 `all_reduce` 후 `/= world`로 평균합니다. Expert Gradient는 손대지 않습니다.
- 문제·부족한 점: Expert를 가진 Rank는 AllToAll Backward를 통해 모든 Rank의 Loss에서 온 Gradient를 받으므로 Expert Gradient는 $\sum_r \partial L_r/\partial W$입니다. 반면 Router Gradient는 $\frac1q\sum_r \partial L_r/\partial W_r$로 평균입니다. 즉 Expert만 EP 크기 $q$배로 커진 Gradient를 받아, 같은 목적 함수를 최적화하지 않습니다. Adam은 Parameter별 스케일에 둔감해서 이 예제에서는 잘 드러나지 않지만, SGD, 전역 Gradient Clipping, Weight Decay 비율, Expert DP와 결합할 때 문제가 됩니다. 실제로 Megatron-Core는 Expert Parameter에 별도 Gradient Scaling 계수를 적용합니다. 12.4절이 "Gradient 동기화 원칙"을 가장 중요하다고 강조하는 만큼, 스케일 문제를 빠뜨리면 학습자가 잘못된 원칙을 배웁니다.
- 보강 제안: 12.4절에 "Expert Gradient는 이미 모든 EP Rank의 Loss 기여가 합쳐진 값이므로, 전체 Loss를 Rank 평균으로 정의했다면 Expert Gradient도 $q$(일반적으로 전체 DP 크기)로 나눠야 한다"는 문단과 `for p in model.experts.parameters(): p.grad /= world` 한 줄을 추가합니다. 20.2절 표의 "Expert Gradient" 행에도 "EDP Group All-Reduce + 전체 DP 크기 기준 스케일"을 명시합니다.
- 확신도: 높음

#### [반영함] [상] [설명 부족] Auxiliary-Loss-Free Bias를 Rank 사이에서 동기화해야 한다는 설명이 없음
- 위치: `chapters/09-expert-parallelism.qmd:1549` 14.2 PyTorch 구현(`update_bias`), `:1557`
- 현재 내용: "Gradient Accumulation에 포함된 전체 Microbatch의 Expert Load를 집계한 뒤 Optimizer Step 단위로 Bias를 업데이트"하라고 안내합니다.
- 문제·부족한 점: `routing_bias`는 Buffer라서 DDP나 12.3절의 수동 All-Reduce 대상이 아닙니다. 각 DP/EP Rank가 자기 Local `counts`로 Bias를 갱신하면 Rank마다 Bias가 달라지고, 같은 Token이라도 Rank에 따라 다른 Expert를 고르게 되어 Router 복제본이 서로 어긋납니다. 또 Load Balancing의 목적은 EP Group 전체의 Expert Load인데 Local Count로는 전체 Load를 반영하지 못합니다.
- 보강 제안: `update_bias` 전에 `dist.all_reduce(counts)`로 전체 DP·EP 범위의 Load를 합산한다는 단계를 코드와 문장으로 추가합니다. 같은 맥락에서 6절 Auxiliary Loss의 $f_e$를 어느 범위(Microbatch, Sequence, 전체 Batch)에서 계산하느냐가 결과를 바꾼다는 점도 함께 설명합니다(아래 "Load Balancing 범위" 항목 참고).
- 확신도: 높음

#### [중] [설명 부족] Capacity가 왜 필요한지(정적 Shape)와 Drop된 Token이 어떻게 되는지가 빠져 있음
- 위치: `chapters/09-expert-parallelism.qmd:405` 5. Expert Capacity와 Load Imbalance, `:482` 5.3 Capacity 초과 처리 방법
- 현재 내용: Routing Collapse 설명 직후 Capacity 식을 제시하고, 초과 Assignment를 Drop한다고 설명합니다.
- 문제·부족한 점: 흐름상 Capacity가 Collapse를 막는 장치처럼 읽히지만, 원래 동기는 All-to-All Buffer와 Batched GEMM의 Shape을 고정하려는 시스템 제약입니다(GShard, Switch Transformer는 TPU/XLA의 정적 Shape 요구에서 출발). 또 Drop된 Assignment는 해당 Expert 출력이 0으로 처리되고 Token은 Residual Connection으로 다음 Layer에 그대로 전달된다는 점이 없습니다. 이 점을 알아야 "Drop이 Token 삭제가 아니다"(480행)와 "학습 품질 저하 가능"의 정도를 이해할 수 있습니다. 어떤 Assignment를 먼저 Drop하는지(Batch 순서, Router 점수 우선순위)도 다루지 않습니다.
- 보강 제안: 5.1절 앞에 "고정 크기 Buffer가 필요한 이유" 문단을 넣고, 5.3절에 $y=h+\text{MoE}(\cdot)$에서 Drop된 항이 0이 되는 식을 보여 줍니다. Serving 엔진은 보통 Dropless로 동작한다는 점도 22절과 연결해 한 줄 적습니다.
- 확신도: 높음

#### [중] [빠진 주제] Router 수치 안정성(Router z-loss, FP32 Router)과 ST-MoE가 빠져 있음
- 위치: `chapters/09-expert-parallelism.qmd:108` 2. Router와 Top-K Gating, `:563` 6.4 Auxiliary Loss의 Trade-off, `:665` 7절 코드의 `.float()`, `:2441` 25. 논문 목록
- 현재 내용: Router는 Softmax와 Load Balancing Loss로만 설명합니다. 코드에서는 Router 출력을 `.float()`로 바꾸지만 이유를 설명하지 않습니다.
- 문제·부족한 점: 대규모 MoE 학습에서 Router Logit이 커져 BF16에서 Softmax가 불안정해지고 Loss Spike가 나는 문제는 Load Balancing만큼 중요한 실무 주제입니다. ST-MoE(2022)의 Router z-loss $\frac1N\sum_i(\log\sum_e e^{z_{i,e}})^2$가 표준 해법이고, Megatron-Core 등에도 옵션으로 들어 있습니다. 코드의 `.float()`가 바로 이 문제 때문인데 독자는 이유를 알 수 없습니다.
- 보강 제안: 6절 끝에 "Router z-loss" 소절을 추가해 식, 목적(Logit 크기 억제), 일반적인 계수 범위를 설명하고, 7절 코드의 `.float()`에 대한 설명 문장을 본문에 추가합니다. 25절 논문 목록에 ST-MoE를 넣습니다. 2.2절에는 Noisy Top-K Gating(Shazeer 2017)처럼 선택되지 않은 Expert가 학습 신호를 받지 못하는 문제를 완화하는 방법도 한 줄 소개하면 좋습니다.
- 확신도: 높음

#### [중] [사실 오류·오래된 정보 의심] 18절 Topology가 8-GPU 노드만 가정하고 NVL72 같은 대형 NVLink 도메인을 다루지 않음
- 위치: `chapters/09-expert-parallelism.qmd:1815` 18. GPU Topology와 Node-limited Routing
- 현재 내용: "GPU 8개씩 탑재된 서버 4대"를 예로 노드 내부 NVLink, 노드 간 InfiniBand 구조만 설명합니다.
- 문제·부족한 점: 2026년 말 기준으로 GB200/GB300 NVL72처럼 72개 GPU가 하나의 NVLink 도메인으로 묶인 시스템이 대형 MoE 학습과 Serving에서 널리 쓰입니다. 이 경우 EP=64~72 All-to-All을 InfiniBand 없이 NVLink 대역폭으로 수행할 수 있어, Node-limited Routing과 Hierarchical Dispatch의 필요성이 크게 달라집니다. 독자가 "EP는 노드 경계에서 반드시 InfiniBand 병목을 만난다"는 인상을 받을 수 있습니다.
- 보강 제안: 18절에 "NVLink 도메인 크기가 EP 설계를 바꾼다" 문단을 추가하고, 위의 연산 대 통신 비율 식에 NVL72의 GPU당 NVLink 대역폭을 넣은 비교를 보여 줍니다. Chapter 5의 Topology 설명과도 연결합니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터·실습 보강] DeepSeek-V3의 37B 활성 Parameter가 어떻게 나오는지 계산이 끊김
- 위치: `chapters/09-expert-parallelism.qmd:1599` 15.1 Expert Parameter 직접 계산, `:1609`
- 현재 내용: Expert 부분(전체 656.46B, 활성 22.99B)만 계산하고 "여기에 Attention, Dense FFN, Embedding … 이 추가되어 671B, 37B 규모가 된다"고 마무리합니다.
- 문제·부족한 점: 활성 Parameter의 약 40%(약 14B)가 Expert 바깥에서 나오는데 계산이 생략되어, 독자가 직접 검산할 수 없습니다. Chapter 3의 MLA와 연결하겠다고 15절 첫 문장에서 밝혔지만 실제 연결은 없습니다.
- 보강 제안: 공개 Config(Head 128, q_lora_rank 1536, kv_lora_rank 512, qk_nope 128, qk_rope 64, v_head 128, Vocab 129,280, Dense Layer Intermediate 18,432)로 다음 분해를 표로 추가합니다. MLA Layer당 약 187M × 61 ≈ 11.4B, Dense FFN 3 Layer ≈ 1.19B, Embedding과 LM Head 각각 ≈ 0.93B, Router ≈ 0.1B입니다. 그러면 전체는 656.5 + 11.4 + 1.2 + 1.9 + 0.1 ≈ 671B, 활성은 23.0 + 11.4 + 1.2 + 1.9 + 0.1 ≈ 37.5B로 표의 수치와 맞습니다. 숫자는 원문 Config로 한 번 더 확인한 뒤 넣는 것을 권합니다.
- 확신도: 중간(Config 수치는 기억에 의존했지만 합계가 671B/37B와 맞아떨어집니다)

#### [중] [설명 부족] "어떤 Dense 모델과 비교하느냐가 중요하다"는 질문에 답하지 않음
- 위치: `chapters/09-expert-parallelism.qmd:247` 3.3 Dense와 MoE의 비교, `:262`
- 현재 내용: "동일한 크기의 Dense FFN보다 연산량이 무조건 적은 것은 아니다. 어떤 Dense 모델을 비교 대상으로 삼느냐가 중요하다"로 끝납니다.
- 문제·부족한 점: 비교 기준(같은 활성 연산량의 Dense, 같은 전체 Parameter의 Dense)을 제시하지 않아 MoE의 이점이 무엇인지 결론이 나지 않습니다. 또 63행 "Attention 등은 그대로 유지할 수 있다"의 결과로 Mixtral 8x7B가 56B가 아니라 약 46.7B(활성 약 12.9B)라는 대표 예시가 빠져 있습니다.
- 보강 제안: "같은 Token당 FLOPs의 Dense 대비 품질이 높고, 같은 품질의 Dense 대비 학습·추론 FLOPs가 적다"는 두 비교 축을 명시하고, Mixtral 8x7B의 전체/활성 Parameter를 직접 계산하는 짧은 예제를 넣습니다(Attention은 공유되고 FFN만 8배). MoE Scaling Law와 Granularity 연구(Fine-grained MoE Scaling Laws, 2024)를 13절과 연결해 한 줄 소개할 수 있습니다.
- 확신도: 높음(Mixtral 수치는 논문 기준 46.7B/12.9B)

#### [중] [설명 부족] Node-limited Routing과 Group-limited Routing의 선택 방법이 설명되지 않음
- 위치: `chapters/09-expert-parallelism.qmd:1848` 18.1 Node-limited Routing, `:1559`
- 현재 내용: "Token이 접근하는 노드 수를 제한한다. 실제 학습 구성에서는 Token당 최대 4개 노드"라고만 설명하고, 14.2절에서 "Group-limited Routing은 생략"이라고 언급합니다.
- 문제·부족한 점: "어떻게" 노드를 고르는지가 없어 Top-K와 노드 제한이 어떻게 함께 동작하는지 알 수 없습니다. Group-limited Routing은 이름만 나오고 정의가 없습니다.
- 보강 제안: DeepSeek-V3 방식(노드마다 그 노드 Expert 중 Affinity 상위 $K/M$개의 합을 노드 점수로 삼아 상위 $M$개 노드를 고르고, 그 노드들의 Expert 안에서만 Top-K)을 식과 의사 코드로 설명합니다. 공개 추론 Config의 `n_group`, `topk_group`이 같은 메커니즘이라는 점도 연결합니다. 18.1절 그림을 "노드 점수 계산 → 노드 선택 → Expert 선택" 단계로 바꾸면 이해가 쉬워집니다.
- 확신도: 높음

#### [중] [빠진 주제] Load Balancing의 계산 범위(Microbatch, Sequence, Global Batch)와 Expert Choice Routing이 본문에 없음
- 위치: `chapters/09-expert-parallelism.qmd:495` 6. Load Balancing Loss, `:1510` Sequence-wise Auxiliary Loss, `:2461` Expert Choice 논문
- 현재 내용: $f_e$, $P_e$를 "전체 Token"에 대해 정의하고, 14.1절에서 Sequence-wise Loss를 한 줄 언급합니다. Expert Choice는 논문 목록에만 있습니다.
- 문제·부족한 점: 실제 구현에서는 Loss를 Microbatch 단위, Sequence 단위, 여러 DP Rank를 합친 Global Batch 단위 중 어디서 계산하느냐에 따라 Expert 특화 정도가 달라집니다(Qwen 팀의 Global-batch Load Balancing 연구 등). DeepSeek-V3의 Sequence-wise Loss가 왜 따로 필요한지도 이 관점이 있어야 이해됩니다. Expert Choice는 Load Balancing을 구조적으로 해결하는 대안인데, Token마다 Expert 수가 달라지고 Autoregressive Decode에서 미래 Token을 봐야 하는 문제가 있다는 점까지 설명해야 독자가 왜 주류가 되지 않았는지 압니다.
- 보강 제안: 6절에 "Balance를 어느 범위에서 맞추는가" 소절을 추가하고, 5절이나 6절 끝에 Token Choice와 Expert Choice를 비교하는 표(Load 균형, Token당 Expert 수, Decode 적용 가능성)를 넣습니다.
- 확신도: 중간(Global-batch 연구의 세부 결과), 높음(Expert Choice의 Causality 문제)

#### [중] [사실 오류·오래된 정보 의심] 2025~2026년 주요 MoE 모델이 빠져 있어 사례가 DeepSeek-V3와 Mixtral에 한정됨
- 위치: `chapters/09-expert-parallelism.qmd:1561` 15. DeepSeek-V3 아키텍처 분석, `:2441` 25. 반드시 읽어야 할 MoE 논문
- 현재 내용: 사례 모델은 Mixtral(2024)과 DeepSeek-V3(2024)입니다.
- 문제·부족한 점: 2026년 말 기준으로 Qwen3 MoE(Shared Expert 없이 128 Expert, Top-8), Kimi K2(약 1T, 384 Expert, Top-8), gpt-oss(MXFP4 Expert Weight), Llama 4(Shared Expert 사용) 등 설계가 다른 공개 MoE가 많습니다. 이 모델들을 비교하면 Shared Expert 유무, Expert 수와 Top-K, Expert 크기 선택이 모델마다 다르다는 점을 보여 줄 수 있습니다. 또 Dense 모델에서 MoE로 전환하는 Sparse Upcycling도 빠져 있습니다.
- 보강 제안: 15절 앞이나 뒤에 "공개 MoE 모델 구성 비교" 표(전체/활성 Parameter, Routed/Shared Expert 수, Top-K, Expert Intermediate, Router 종류)를 추가하고, 3.4절 계산기에 모델 프리셋을 넣습니다. 수치는 각 모델 카드로 확인한 뒤 넣어야 합니다.
- 확신도: 중간(각 모델의 세부 수치는 원문 확인 필요)

#### [중] [사실 오류·오래된 정보 의심] DP = EP × EDP를 일반 규칙처럼 제시하지만 최근 Megatron-Core는 EP를 TP·CP 축과도 겹쳐 배치함
- 위치: `chapters/09-expert-parallelism.qmd:1982` 20.1 DP 축을 EP와 Expert DP로 분해
- 현재 내용: $DP=EP\times EDP$, $N_{\text{GPU}}=TP\times PP\times EP\times EDP$로 정리합니다.
- 문제·부족한 점: 이 구성은 고전적인 방식이고, Megatron-Core의 MoE Parallel Folding처럼 Attention 쪽은 $TP\times CP\times DP\times PP$, MoE 쪽은 $ETP\times EP\times EDP\times PP$로 독립적으로 잡고 EP가 TP·CP 축까지 걸칠 수 있게 하는 방식이 쓰입니다. 20.3절에서 "Fine-grained Expert에서는 Expert TP=1이 효율적"이라고 했으므로, Dense TP=2와 Expert TP=1을 함께 쓰려면 바로 이 분리가 필요합니다. Chapter 10의 3.2절(`chapters/10-multidimensional-parallelism.qmd:295`)도 "그룹 구성까지 달라질 수 있다"고만 씁니다.
- 보강 제안: 20.1절 끝에 "Attention과 MoE가 서로 다른 Parallel 분해를 쓰는 경우" 문단과, 같은 GPU 수에서 $TP\times DP$와 $ETP\times EP\times EDP$가 어떻게 같은 GPU 집합을 다르게 묶는지 보여 주는 그림을 추가합니다.
- 확신도: 중간

#### [하] [설명 부족] Load Balancing Loss가 왜 곱 형태이고 왜 균등할 때 최소가 되는지 설명이 약함
- 위치: `chapters/09-expert-parallelism.qmd:523` 6.1 균등한 Routing ~ `:561` 6.3
- 현재 내용: 균등할 때 1, Collapse일 때 $E$라는 두 지점을 계산하고, Gradient 식으로 과사용 Expert의 확률을 낮춘다고 설명합니다.
- 문제·부족한 점: $f_e$는 미분할 수 없어서 미분 가능한 $P_e$를 대리 변수로 곱한다는 설계 의도가 명시되지 않습니다. $f\approx P$일 때 $E\sum_e P_e^2\ge1$(Cauchy-Schwarz)이라서 균등이 최소라는 한 줄 논증이 있으면 "1이 최솟값"이라는 직관이 생깁니다. Top-K Collapse(모든 Token이 같은 $K$개 Expert 선택)일 때의 값도 Top-1과 비교해 보여 주면 6절 끝의 정규화 차이 설명(521행)과 연결됩니다.
- 보강 제안: 6.1절에 위 부등식과 "곱 형태 = 미분 불가능한 Load를 미분 가능한 확률로 끌어내리는 장치"라는 문단을 추가합니다.
- 확신도: 높음

#### [하] [예시·그림·시뮬레이터·실습 보강] 10.1절 Dispatch Matrix 예시가 완전히 균등해서 All-to-All-v의 필요성을 보여 주지 못함
- 위치: `chapters/09-expert-parallelism.qmd:961` 10.1 Dispatch Matrix
- 현재 내용: 행렬의 모든 행 합과 열 합이 8입니다. 바로 뒤에서 "Send Count와 Receive Count는 GPU마다 다를 수 있다. 따라서 All-to-All-v가 중요하다"고 씁니다.
- 문제·부족한 점: 예시가 우연히 Send/Receive 모두 균등해서 본문 주장과 맞지 않습니다.
- 보강 제안: 한 GPU의 열 합이 큰 불균형 예시로 바꾸거나, 행렬 셀 값을 조절하고 GPU별 Send/Receive 합계와 가장 오래 걸리는 GPU를 표시하는 작은 시뮬레이터로 바꿉니다. 17절 Straggler와도 연결됩니다.
- 확신도: 높음

#### [하] [사실 오류·오래된 정보 의심] PyTorch에 이미 Autograd를 지원하는 All-to-All이 있다는 점이 빠져 있음
- 위치: `chapters/09-expert-parallelism.qmd:1108` 12.1 Autograd를 지원하는 All-to-All
- 현재 내용: "일반적인 `all_to_all_single()`을 그대로 호출하는 것만으로는 Autograd 연결이 보장되지 않는다. 따라서 Custom Autograd Function을 구현하자."
- 문제·부족한 점: 직접 구현하는 교육적 의도는 좋지만, `torch.distributed.nn.functional.all_to_all_single`처럼 Backward를 지원하는 함수와 Functional Collectives(`torch.distributed._functional_collectives`의 Autograd 버전)가 이미 있다는 점을 알려야 학습자가 실무 코드에서 바퀴를 다시 만들지 않습니다.
- 보강 제안: 12.1절 끝에 "실무에서는 이 함수를 쓸 수 있다"는 한 문단을 추가합니다. 버전별 API 이름은 설치된 PyTorch 문서로 확인한 뒤 넣는 것을 권합니다.
- 확신도: 중간

#### [하] [설명 부족] 7절 코드에서 `top_k=1`이면 Router가 Task Loss Gradient를 받지 못함
- 위치: `chapters/09-expert-parallelism.qmd:665` 7절 `MoE.forward`, `:191` 2.2절
- 현재 내용: 2.2절에서 "Top-1을 1로 정규화하면 Gradient 경로가 사라진다"고 설명하지만, 7절 코드는 항상 `weights / weights.sum()`으로 재정규화합니다.
- 문제·부족한 점: 학습자가 `top_k=1`로 바꿔 실험하면 Router가 Aux Loss로만 학습되는데, 코드에는 경고나 옵션이 없어 2.2절 내용과 실습이 연결되지 않습니다.
- 보강 제안: `normalize_topk` 인자를 두고 Top-1에서는 Switch Transformer처럼 비정규화 확률을 쓰는 분기를 보여 주거나, 7.1절에 "`top_k=1`로 바꿔 Router Weight의 Gradient Norm을 비교해 보라"는 실습 과제를 추가합니다.
- 확신도: 높음

#### [하] [설명 부족] DeepSeek-V3가 Softmax 대신 Sigmoid Affinity를 쓰는 이유가 없음
- 위치: `chapters/09-expert-parallelism.qmd:1433` 14. DeepSeek-V3의 Auxiliary-Loss-Free Load Balancing
- 현재 내용: "먼저 Sigmoid 기반 Affinity Score를 계산한다"로 바로 시작합니다.
- 문제·부족한 점: 2절에서 Softmax Router만 자세히 다뤘기 때문에 독자는 왜 바뀌었는지 궁금해합니다. Sigmoid는 Expert마다 점수가 독립적이라 다른 Expert의 Bias 변화가 이 Expert의 점수를 바꾸지 않고, 256개처럼 Expert가 많아도 확률이 지나치게 작아지지 않는다는 설명이 필요합니다. DeepSeek-V2가 Softmax였다는 비교도 도움이 됩니다.
- 보강 제안: 14절 첫머리에 Softmax와 Sigmoid Router의 차이를 2~3문장과 작은 표로 설명합니다. 공개 Config의 Routed Scaling Factor(Combine Weight에 곱하는 상수)도 한 줄 언급할 수 있습니다.
- 확신도: 중간(설계 이유는 논문에 명시적으로 길게 서술되지 않아 해석이 포함됩니다)

#### [하] [챕터 간 연결] 19절 Overlap에서 실제로 통신을 가리는 연산과 DualPipe 연결이 빠져 있음
- 위치: `chapters/09-expert-parallelism.qmd:1903` 19. Communication-Computation Overlap
- 현재 내용: Two-microbatch Overlap 그림에서 다른 Microbatch의 Expert GEMM으로 Dispatch/Combine을 가립니다.
- 문제·부족한 점: 위의 연산 대 통신 비율이 1보다 작으면 Expert GEMM만으로는 통신을 가릴 수 없고, 실제 시스템(DeepSeek의 Two-batch Overlap, DualPipe)은 다른 Microbatch의 Attention과 MLP까지 겹칩니다. DualPipe는 Chapter 10의 15.6절(`chapters/10-multidimensional-parallelism.qmd:2048`)에서 설명하는데 이 챕터에서는 25절 논문 소개에만 이름이 나옵니다.
- 보강 제안: 19절 그림에 Attention 블록을 추가하고, "Chapter 10의 DualPipe에서 Pipeline 단위로 확장한다"는 전방 참조를 넣습니다.
- 확신도: 높음

#### [하] [챕터 간 연결] 기호와 GPU 사양 수치가 다른 챕터와 다름
- 위치: `chapters/09-expert-parallelism.qmd:921`(EP Degree $q$), `:2004`(EDP), `:1699` 16.1 Roofline 프로파일
- 현재 내용: EP Degree를 $q$, Expert DP를 $EDP$·$d_e$로 씁니다. Roofline 프로파일의 "RTX 3090급"은 71 TFLOPS, 0.936 TB/s입니다.
- 문제·부족한 점: Chapter 10의 3.2절(`chapters/10-multidimensional-parallelism.qmd:277`)은 같은 개념을 $E_P$, $D_{\text{expert}}$로 씁니다. Chapter 1은 RTX 3090과 비슷한 가상 GPU를 FP16 Tensor 140 TFLOPS로 정의했습니다(`chapters/01-gpu-roofline.qmd:657`). 71 TFLOPS는 GeForce Ampere의 BF16(FP32 Accumulate) Dense 값이라 맞는 수치이지만, 설명이 없으면 독자는 같은 GPU의 Peak가 챕터마다 다르다고 느낍니다.
- 보강 제안: 기호를 두 챕터 중 하나로 통일하거나 처음 등장할 때 "Chapter 10의 $E_P$와 같다"고 적습니다. 16.1절 주석에 "BF16 + FP32 Accumulate 기준이며, Chapter 1의 140 TFLOPS는 FP16 Accumulate 기준"이라고 밝힙니다.
- 확신도: 높음(기호 불일치), 중간(3090 Accumulate 모드별 수치)

#### [하] [빠진 주제] Grouped GEMM의 Backward Shape과 현재 쓸 수 있는 구현이 없음
- 위치: `chapters/09-expert-parallelism.qmd:760` 8. Grouped GEMM
- 현재 내용: Forward에서 Expert마다 $M$이 다른 GEMM을 하나의 Kernel로 스케줄링하는 방식을 설명합니다.
- 문제·부족한 점: Backward의 Weight Gradient $dW_e=X_e^\top dY_e$는 가변 차원이 $M$이 아니라 $K$(Reduction 축)로 바뀌어 다른 형태의 Grouped GEMM이 필요합니다. 학습 관점에서 중요한 차이인데 빠져 있습니다. 또 실습 Level 3에서 Triton Grouped GEMM을 과제로 내지만, 비교 기준으로 쓸 수 있는 구현(CUTLASS Grouped GEMM, DeepGEMM의 Contiguous/Masked Layout, PyTorch의 Grouped MM 연산)이 소개되지 않습니다.
- 보강 제안: 8.2절 뒤에 "Backward의 Grouped GEMM" 소절과, 24절 표에 Grouped GEMM 구현 비교 행을 추가합니다. PyTorch 연산 이름은 버전마다 다르므로 확인 후 넣습니다.
- 확신도: 높음(Backward Shape), 낮음(PyTorch API 이름과 도입 버전)

#### [하] [사실 오류·오래된 정보 의심] DeepSeek-V3 표와 Weight Memory 표에 MTP 모듈과 FP8 원본 Checkpoint 정보가 없음
- 위치: `chapters/09-expert-parallelism.qmd:1565` 15절 표, `:1640` 15.2 Weight Memory, `:298`
- 현재 내용: 전체 671B, BF16 1,342 GB, FP8 671 GB를 "이론적 Weight Memory"로 제시합니다. 298행은 모델 이름 없이 "671B Parameter 모델에서 37B만 활성화"라고 씁니다.
- 문제·부족한 점: 671B는 Main Model 기준이고 MTP(Multi-Token Prediction) 모듈 약 14B가 별도로 있어 공개 Checkpoint는 약 685B입니다. 또 DeepSeek-V3는 FP8로 학습되어 공개 Weight 자체가 FP8(Block Scale 포함)입니다. FP8 671 GB가 8×80GB(640 GB)에 들어가지 않는다는 점까지 계산하면 "왜 EP가 필수인가"가 구체적으로 보입니다.
- 보강 제안: 15절 표 아래에 MTP 주석을 달고, 15.2절에 "FP8 원본 Weight만으로도 H100 80GB 8장에 들어가지 않는다"는 계산을 추가합니다. 298행에는 "DeepSeek-V3(15절)"라고 모델을 밝힙니다.
- 확신도: 중간

## Chapter 10 보강 분석

### 요약

- 이 챕터는 "왜 DP만으로 확장하지 않는가"라는 출발점을 설명하지 않습니다. Global batch size의 상한(critical batch size) 때문에 TP·PP·CP가 필요해진다는 논리가 빠져 있어서, 이후의 모든 차원 조합이 동기 없이 나열된 것처럼 읽힙니다.
- CP 그룹이 Weight를 복제한다는 사실(Gradient 동기화와 Optimizer sharding이 DP×CP 그룹에서 일어난다는 사실)이 빠져 있어서, 14.2절의 D 전략 Model State(43.8GB)가 과대 계산되었고 12.4절 탐색 코드의 DP 통신도 CP를 무시합니다.
- 14.3절의 권장 구성(8K Sequence에서 CP=2)은 3.1절의 "128K 이상에서 CP가 필요하다"는 설명과 충돌하는데, 근거가 본문에 없습니다. 12.4절 코드를 직접 실행하면 Activation memory 때문에 TP4·PP4·DP4가 80GB를 넘는다(84.3GB)는 근거가 나오므로, 이 출력을 본문에 넣으면 해결됩니다.
- Activation memory 공식(Korthikanti의 `34·sbh/t`)과 1F1B에서 첫 Stage가 Microbatch P개분의 Activation을 들고 있다는 사실이 책 어디에도 유도되어 있지 않은데, 12.4절 코드는 이 두 가지를 전제로 씁니다.
- 2026년 말 기준으로 GB200/GB300 NVL72 같은 72-GPU NVLink 도메인이 주류인데, 챕터의 Topology 논의는 전부 "8 GPU/node" 가정입니다. Ulysses·All-Gather 방식 CP와 DualPipe의 실제 원리도 이름만 언급되어 있습니다.

### 발견 사항

#### [반영함] [우선순위 상] [빠진 주제] Global batch size 상한 때문에 DP만으로는 확장할 수 없다는 논리 누락
- 위치: `chapters/10-multidimensional-parallelism.qmd:74-86` (1.2 병렬화가 해결하는 세 가지 문제), `:1298-1316` (11.3 Strong Scaling, 11.4 Weak Scaling)
- 현재 내용: "7B 모델을 더 빠르게 학습시키고 싶은 문제는 … DP만으로도 해결할 수 있는 경우가 많다", Weak scaling은 "GPU를 두 배 늘리면서 Global batch도 두 배 증가시키는 경우"라고만 설명합니다.
- 문제·부족한 점: DP(FSDP 포함)를 늘리면 GPU당 최소 1개 Sequence를 처리해야 하므로 Global batch가 `N × S` Token 이상으로 커집니다. 그런데 Global batch에는 수렴 품질 때문에 상한(critical batch size)이 있습니다. 예를 들어 16,384 GPU × 8,192 Token이면 Global batch가 최소 134M Token이 되는데, Llama 3 405B는 16M Token 수준의 batch를 썼습니다. 이 제약이 대규모 클러스터에서 TP·PP·CP를 쓰는 가장 근본적인 이유인데, 챕터에서는 메모리 이유만 제시합니다. 그래서 "모델이 FSDP로 들어가는데 왜 TP·PP를 쓰는가"라는 질문에 답할 수 없고, Weak scaling을 무한히 할 수 있는 것처럼 읽힙니다. 도입부 질문 "GPU를 두 배 늘렸는데 1.3배밖에 증가하지 않는 이유"에도 이 관점이 빠져 있습니다.
- 보강 제안: 1.2절 표에 "Batch size 제약"을 네 번째 목적으로 추가합니다. 그리고 `B_global ≥ D × B_μ × S`(Token 단위)에서 D를 줄이려면 T·P·C를 늘려야 한다는 관계식을 넣습니다. 11.4절에는 "Weak scaling은 Global batch가 critical batch size에 닿으면 멈춘다"는 문단을 넣고, Llama 3 논문이 이 이유로 TP·PP를 썼다고 밝힌 점을 근거로 인용합니다. 12.1절의 제약식 목록에도 `B_global ≤ B_crit`를 추가합니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] CP 그룹의 Gradient 동기화·Optimizer sharding 범위 누락으로 14.2절 D 전략 수치가 과대 계산됨
- 위치: `:1756-1794` (14.2 후보 전략 비교, 막대그래프 `D. TP4 PP4 CP2 DP2 + ZeRO-1: 43.8 GB`, `:1790` 각주), `:1555-1558` (12.4 `t_dp` 계산), `:387-402` (Part 5)
- 현재 내용: D 전략의 Model State를 DP=2만으로 sharding해서 43.8GB로 계산하고, 각주에 "CP와 결합한 실제 Optimizer sharding group은 프레임워크에 따라 더 넓을 수 있다. 여기서는 명시된 DP degree만 사용한다고 가정했다"고 씁니다.
- 문제·부족한 점: CP rank들은 같은 Weight를 복제하고 서로 다른 Token에 대한 Gradient를 계산하므로, Gradient는 반드시 DP×CP 그룹 전체에서 reduce되어야 합니다. Megatron Core는 Gradient reduce와 Distributed optimizer sharding에 CP를 포함한 data-parallel 그룹(`with_context_parallel=True`)을 사용합니다. 따라서 D 전략의 실제 sharding degree는 4이고 Model State는 C 전략과 같은 30.6GB입니다. 지금 그래프는 "CP를 쓰면 Model State가 늘어난다"는 잘못된 인상을 주어서, 14.3절에서 D를 권장하는 이유와도 모순됩니다. Part 5에도 "CP는 Weight 관점에서 DP와 같다"는 설명이 없습니다.
- 보강 제안: 5.1절 비교표에 "Weight 상태: CP group 안에서 복제, Gradient는 DP×CP에서 reduce" 행을 추가합니다. 14.2절 D 막대를 30.6GB로 고치고, 각주를 "Megatron은 DP×CP 그룹으로 Optimizer를 sharding한다"로 바꿉니다. 12.4절 코드의 `ring_ar(grad, s.dp, …)`와 `memory_per_gpu`의 `12 / s.dp`도 `s.dp * s.cp`로 고칩니다.
- 확신도: 높음(Megatron 동작), 중간(다른 프레임워크까지 일반화할 경우)

#### [반영함] [우선순위 상] [설명 부족] 8K Sequence에서 CP=2를 권장하는 근거가 없고 3.1절 설명과 충돌함
- 위치: `:1796-1802` (14.3 권장 초기 실험 구성), `:233` (3.1 "Context length가 128K 이상으로 길어지면"), `:1602-1608` (12.4 실행 결과 미제시)
- 현재 내용: "Sequence length가 8192라면 다음을 초기 Benchmark 후보로 설정할 수 있다. TP=4, PP=4, CP=2, DP=2", "NVIDIA의 Megatron 공식 가이드에도 … 동일한 차원 구성이 예시로 제시되어 있다"고만 씁니다.
- 문제·부족한 점: 독자는 3.1절과 Part 5에서 CP를 Long-context용으로 배웠으므로 8K에서 CP=2를 쓰는 이유를 이해할 수 없습니다. 12.4절 코드를 그대로 실행하면 1위가 `dp=2, tp=4, pp=4, cp=2`(59.4s, 74.6GB)로 나오고, CP를 뺀 `dp=4, tp=4, pp=4, cp=1`은 84.3GB로 80GB를 넘어서 탈락합니다. 즉 이 비용 모델에서 CP=2가 선택된 이유는 Activation 재계산을 쓰지 않을 때 Activation memory를 절반으로 줄이기 위해서입니다. 이 근거가 본문에 없고, 코드 출력도 제시되지 않습니다. 또한 1~4위의 Step time 차이가 0.5% 이내(59.4s, 59.5s, 59.8s, 60.3s)라서 비용 모델 오차보다 작다는 교육적 포인트도 놓치고 있습니다.
- 보강 제안: 12.4절 뒤에 실행 출력 5줄을 그대로 싣고, 14.3절에서 "CP=2는 Long-context 때문이 아니라 Activation 재계산 없이 80GB에 맞추기 위한 선택이며, Selective recompute를 쓰면 CP=1, DP=4도 후보가 된다"고 설명합니다. 같은 NeMo/Megatron 예시 구성은 Virtual pipeline(VP=5 수준)도 함께 쓰므로 14.4절 명령에 `--num-layers-per-virtual-pipeline-stage`를 넣을지 검토합니다. 3.1절에는 "CP는 짧은 Sequence에서도 Activation memory를 나누는 용도로 쓸 수 있다"는 한 문장을 추가합니다.
- 확신도: 높음(코드 실행 결과), 중간(NeMo 예시 구성에 VP가 포함된다는 점)

#### [반영함] [우선순위 상] [설명 부족] Activation memory 공식과 1F1B in-flight Activation이 유도 없이 코드에만 등장함
- 위치: `:1513-1521` (12.4 `memory_per_gpu`: `34 * tokens * HIDDEN / s.tp`, `(LAYERS / s.pp) * s.pp`), `:1042` (9.3 Planner의 "Activation memory 가정" 슬라이더), `:361-385` (4.3)
- 현재 내용: 4.3절 계산기는 BF16 Tensor 하나만 계산하고, 9.3절 Planner는 Activation을 사용자가 직접 입력하게 합니다. 그런데 12.4절 코드에는 상수 34와 `(LAYERS / pp) * pp`가 설명 없이 등장합니다.
- 문제·부족한 점: 상수 34는 Korthikanti et al. (2022)의 Layer당 Activation 공식 `sbh(34 + 5as/h)` Byte에서 나온 값인데, 이 공식은 7장에도 없습니다(7장은 논문 제목만 언급합니다). `(LAYERS / pp) * pp`는 1F1B에서 첫 Stage가 Microbatch P개의 Activation을 동시에 보유하기 때문에 PP가 Activation memory를 줄여 주지 않는다는 핵심 사실을 표현한 것인데, 본문에는 이 설명이 전혀 없습니다. 독자는 "PP=4면 Activation도 1/4"이라고 오해하기 쉽습니다. 코드는 또 모든 항을 `/tp`로 나누므로 SP 사용을 전제하는데, 이 점도 밝히지 않습니다.
- 보강 제안: 9.3절 앞에 "9.2.1 Activation memory 공식" 소절을 둡니다. 내용은 (1) Layer당 `sbh(34 + 5as/h)` Byte, (2) TP만 쓸 때 `sbh(10 + 24/t + 5as/(ht))`, (3) TP+SP일 때 `sbh(34 + 5as/h)/t`, (4) FlashAttention을 쓰면 `5as/h` 항이 사라진다는 점, (5) 1F1B 첫 Stage는 `(L/P) × min(P, m)`개 Layer·Microbatch분을 보유하므로 결과적으로 약 L개 Layer분이 된다는 점(8장의 `O(min(m,p)A)`와 연결)입니다. 9.3 Planner에는 B·S·H·L을 받아 Activation을 자동 계산하는 옵션을 추가하고, 70B·8K·TP4·SP 기준 값(34×8192×8192/4×80 ≈ 45.6GB)을 예시로 보여 줍니다.
- 확신도: 높음

#### [반영함] [우선순위 상] [빠진 주제] CP 구현 방식 비교(Ring, All-Gather, Ulysses All-to-All, Hybrid) 누락
- 위치: `:452-458` (6.1 "모든 GPU의 KV를 All-Gather하면 구현은 간단하지만 메모리 사용량이 증가한다"), `:2238` (18장 표의 DeepSpeed-Ulysses)
- 현재 내용: CP 구현은 Ring Attention 하나만 설명합니다. Ulysses는 읽을 논문 표에만 있습니다.
- 문제·부족한 점: 실제 시스템은 여러 방식을 씁니다. Llama 3는 GQA로 KV가 작고 Document mask를 처리하기 쉽다는 이유로 All-Gather 기반 CP를 택했습니다. DeepSpeed-Ulysses는 All-to-All로 "Sequence 분할 ↔ Head 분할"을 바꾸므로 통신량이 CP degree와 무관하게 유지되지만, CP degree가 KV head 수를 넘을 수 없습니다. Megatron Core도 `cp_comm_type`으로 `p2p`, `all_gather`, `a2a`, `a2a+p2p`(계층형)를 고르게 합니다. 6.1절의 "All-Gather는 메모리가 증가한다"는 문장만 읽으면 All-Gather 방식은 쓰이지 않는 것처럼 오해합니다.
- 보강 제안: Part 6 뒤에 "6.6 Ring 외의 CP 방식" 절을 두고 다음 비교표를 넣습니다. 열은 통신 primitive, GPU당 통신량, Overlap 가능성, 제약(Head 수, Causal balancing, Variable length), 사용 사례입니다. 행은 Ring(P2P), All-Gather KV(Llama 3), Ulysses(All-to-All, `CP ≤ H_kv`), Hybrid(노드 안 Ulysses + 노드 간 Ring)입니다. 6.3절 CP 계산기에 방식 선택 radio를 추가하면 같은 조건에서 통신량을 비교할 수 있습니다.
- 확신도: 높음(Ulysses·Llama 3), 중간(Megatron `cp_comm_type` 옵션 이름)

#### [반영함] [우선순위 상] [사실 오류·오래된 정보 의심] Topology 논의가 8-GPU 노드만 가정하며 NVL72 같은 랙 단위 NVLink 도메인을 다루지 않음
- 위치: `:857-898` (8.1 대역폭 그래프와 16 GPU Topology 그림), `:900-913` (8.2), `:1492-1497` (12.4 `GPUS_PER_NODE = 8`), `:1747-1752` (14.1 클러스터)
- 현재 내용: "TP는 NVLink domain 내부"라는 원칙을 8 GPU 노드 기준으로만 설명하고, 대역폭 그래프는 B200 NVLink 900GB/s와 400Gbps IB까지만 보여 줍니다.
- 문제·부족한 점: 2026년 말 기준으로 GB200/GB300 NVL72(72 GPU가 하나의 NVLink 도메인)가 대규모 학습의 주류 구성입니다. 이 구성에서는 NVLink 도메인이 8이 아니라 72이므로, TP=8 상한, "EP는 노드 간 All-to-All"이라는 전제, PP를 노드 사이에 두는 배치가 모두 달라집니다(예: EP64를 한 NVLink 도메인 안에 둘 수 있습니다). 또 Scale-out NIC도 800Gbps(GPU당 약 100GB/s)가 보급되어 있습니다. 5장 161행이 "랙 단위 NVLink 도메인"을 언급하므로 10장에서 이어받을 연결점도 있습니다.
- 보강 제안: 8.1절 그래프에 "GB200 NVL72 (GPU당 900GB/s, 도메인 72 GPU)"와 "800Gbps NIC (100GB/s)" 막대를 추가합니다. 8.3절 뒤에 "NVLink 도메인이 72일 때의 Mapping" 소절을 넣어 `TP × EP`(또는 `TP × CP`)를 도메인 안에 두고 DP·PP만 Scale-out으로 보내는 예시를 보여 줍니다. 12.4절 코드는 `GPUS_PER_NODE`를 `NVLINK_DOMAIN`으로 바꾸고 72로 바꿔 실행해 보는 연습문제를 추가합니다. 또 GPU마다 NIC가 하나씩 붙는 Rail-optimized 구조(GPU 대 NIC 1:1)도 한 문단으로 설명하면 "IB는 포트 기준, NVLink는 GPU 기준"이라는 각주의 비교가 명확해집니다.
- 확신도: 높음

#### [지적 오류] [우선순위 상] [사실 오류·오래된 정보 의심] 15.2절 Expert 메모리 공식에서 PP 분할이 빠짐
- 위치: `:1954-1958` (15.2 Expert Parallelism의 메모리 모델)
- 현재 내용: `P_local ≈ P_d/TP + P_e/(E_T E_P)`
- 문제·부족한 점: 9.2절에서 "TP"를 T와 P의 곱으로 정의했으므로 Dense 항은 PP로 나누는데, Expert 항은 PP로 나누지 않습니다. PP를 적용하면 각 Stage가 L/P개 Layer의 Expert만 가지므로 Expert 항도 `P_e/(P · E_T · E_P)`가 되어야 합니다. 15.4절의 DeepSeek-V3 해석(PP16 × EP64)에 이 식을 그대로 쓰면 GPU당 Expert 파라미터가 16배 크게 계산됩니다.
- 보강 제안: 식을 `P_local ≈ P_d/(T·P) + P_e/(E_T·E_P·P)`로 고칩니다. 이어서 DeepSeek-V3 값으로 수치 예시를 넣습니다. Routed expert 파라미터는 약 `58 MoE layer × 256 × 3 × 7168 × 2048 ≈ 654B`이고, PP16·EP64·E_T=1이면 GPU당 약 0.64B입니다. 이 수치로 "671B 모델도 GPU당 상주 파라미터는 수 B 수준"이라는 감각을 줄 수 있습니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] 10.3절 TP 통신량을 시간으로 바꾸고 연산 시간과 비교하는 단계가 없음
- 위치: `:1149-1179` (10.3 TP 통신을 실제 숫자로 계산하기)
- 현재 내용: Microbatch당 GPU 송신량 35GiB까지만 계산하고 끝납니다.
- 문제·부족한 점: 도입부 질문 "TP는 왜 NVLink 내부에 배치하는가"에 정량적으로 답할 수 있는 자리인데, 통신량을 시간으로 환산하지 않아서 결론이 나오지 않습니다. 또 "80개 Layer를 모두 담당하는 TP-only 구성"은 70B 모델이 TP=8에서 GPU당 Model State 140GB가 되어 실제로는 들어가지 않는다는 점도 밝히지 않았습니다.
- 보강 제안: 같은 조건에서 다음 계산을 추가합니다. 연산: `6 × 70e9 × 4096 / 8 ≈ 2.15e14 FLOPs/GPU`, 989 TFLOPS × 55%이면 약 0.40s입니다. 통신: 35GiB ≈ 37.6GB를 NVLink 유효 300GB/s로 보내면 약 0.13s(연산의 약 31%), IB 유효 40GB/s로 보내면 약 0.94s(연산의 약 2.3배)입니다. 이 비교로 "TP를 노드 밖으로 내보내면 통신이 연산보다 길어진다"는 결론을 수치로 보여 줍니다. 또 이 구성은 통신량을 보기 위한 가정이며 메모리상으로는 성립하지 않는다는 단서를 붙입니다.
- 확신도: 높음

#### [우선순위 중] [설명 부족] Ring Attention의 통신·연산 Overlap 조건이 유도되지 않음
- 위치: `:522-570` (6.3 Ring Attention 통신량과 CP 계산기)
- 현재 내용: 송신량과 "대역폭 기준 통신 시간"만 계산하고, "GQA와 MLA가 분산 학습에서도 중요한 이유"를 한 문장으로 말합니다.
- 문제·부족한 점: Ring Attention의 핵심은 KV 전송이 다음 블록의 Attention 연산 뒤에 숨겨진다는 점인데, 언제 숨겨지는지 조건이 없습니다. 계산기도 통신 시간만 보여 주므로 "128K에서 수 ms"가 많은지 적은지 판단할 기준이 없습니다.
- 보강 제안: Step당 연산 `4·B·S_l²·H_q·d_h` FLOPs와 Step당 통신 `2·B·S_l·H_kv·d_h·b` Byte를 비교해서 `S_l ≥ F_eff · H_kv · b / (2 · H_q · BW)`라는 Overlap 조건을 유도합니다. 예시로 F_eff ≈ 500 TFLOPS, BW = 50GB/s, BF16이면 GQA(H_kv/H_q = 1/8)에서 S_l ≥ 약 1,250 Token, MHA에서 S_l ≥ 약 10,000 Token입니다. 이 결과로 GQA가 CP 확장성에 직접 기여한다는 문장에 근거가 생깁니다. CP 계산기에 "Step당 Attention 연산 시간" 카드와 "Overlap 가능 여부" 카드를 추가하고, Backward 통신(KV와 dKV·dV)이 Forward의 약 2배라는 점도 적습니다.
- 확신도: 높음(유도), 중간(F_eff 가정값)

#### [우선순위 중] [설명 부족] DualPipe의 동작 원리와 DeepSeek-V3가 TP를 쓰지 않은 이유가 설명되지 않음
- 위치: `:1964-1981` (15.3), `:2048-2081` (15.6 DualPipe가 중요한 이유)
- 현재 내용: DualPipe를 "양방향 Pipeline scheduling과 연산 분해"라고 한 문장으로 설명하고, 그림은 Forward Microbatch 두 개를 겹치는 모습입니다. TP를 쓰지 않은 이유는 "빈번한 TP Collective를 피하고"로만 설명합니다.
- 문제·부족한 점: DualPipe는 책 전체에서 이 절에만 등장합니다(8장, 9장은 이름만 언급). 실제 DualPipe는 한 Microbatch의 Forward chunk와 다른 Microbatch의 Backward chunk를 짝지어 겹치고(Attention·Dispatch·MLP·Combine 단위로 분해), Pipeline 양 끝에서 Microbatch를 동시에 흘려보내 Bubble을 줄이며, 그 대가로 파라미터 사본을 2벌 유지합니다. 지금 그림은 오히려 추론용 Two-batch overlap에 가깝습니다. 또 DeepSeek 보고서가 밝힌 "노드 간 EP 때문에 연산 대 통신 비율이 약 1:1"이라는 동기와, H800의 NVLink 대역폭이 H100보다 제한된다는 하드웨어 사정이 빠져 있어서 TP 미사용의 이유가 약합니다.
- 보강 제안: 15.6절에 (1) 연산 대 통신 비율 1:1이라는 문제 정의, (2) F chunk와 B chunk를 겹치는 그림(그림 제목을 "Forward–Backward chunk overlap"으로 바꿈), (3) 1F1B·ZB1P·DualPipe의 Bubble과 파라미터 메모리 비교표(DualPipe Bubble ≈ `(PP/2 − 1)(F&B + B − 3W)`, 파라미터 2×), (4) 8장의 Zero Bubble 절로 가는 역참조를 넣습니다. 15.3절에는 H800의 NVLink 제약과 SM 일부(20개 내외)를 통신 전용으로 쓴 점을 한 줄씩 추가합니다.
- 확신도: 중간(DualPipe Bubble 식과 SM 수치), 높음(F–B overlap과 2× 파라미터)

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] MoE Dispatch 계산기에 연산 시간 비교와 Node-limited dedup 효과가 없음
- 위치: `:2010-2046` (15.5 MoE 통신량 계산)
- 현재 내용: Dispatch+Combine 통신량과 통신 시간만 보여 주고, "Node-limited routing 및 낮은 Precision을 사용하여 통신량을 줄일 수 있다"고 말로만 씁니다.
- 문제·부족한 점: 기본값(Token 4096, Top-8, EP64, BF16, 50GB/s)에서 통신은 약 0.92GB, 18.5ms인데, 같은 Token의 Expert FFN Forward 연산은 `4096 × 8 × 3 × 7168 × 2048 × 2 ≈ 2.9e12 FLOPs`로 H100 60% 효율에서 약 5ms입니다. 통신이 연산의 약 3.8배라는 비교가 있어야 DualPipe와 Node-limited routing이 왜 필수인지 이해됩니다. 9장 18.1절이 Node-limited routing(최대 4개 노드)을 이미 설명했으므로 연결할 수 있습니다.
- 보강 제안: 계산기에 "Expert FFN 연산 시간"과 "통신/연산 비율" 카드를 추가합니다. "Node-limited (M 노드)" 옵션을 두고, 노드 간 전송을 Token당 최대 M회로 dedup한 IB 통신량(`N × M × H × b_dispatch`)과 노드 내 NVLink 재전달량을 분리해 보여 줍니다. Dispatch는 FP8, Combine은 BF16을 쓰는 DeepSeek 방식도 선택지로 넣습니다. 본문에서는 9장 18.1절을 역참조합니다.
- 확신도: 높음(계산), 중간(DeepSeek의 Dispatch FP8·Combine BF16 구분)

#### [우선순위 중] [챕터 간 연결] Rank 배치 순서가 절마다 다르고 Megatron 기본 순서와도 설명되지 않음
- 위치: `:157` (2.2 `r = (dP + p)T + t`, DP가 가장 바깥), `:1556-1557` (12.4 `group_bw(s.tp * s.cp * s.dp)`, PP가 가장 바깥), `:1804-1819` (14.3 배치 그림, DP가 가장 바깥)
- 현재 내용: 2.2절과 14.3절은 TP→PP→DP 순서로 rank를 배치하고, 12.4절 코드는 TP→CP→DP→PP 순서를 가정합니다. 어느 순서를 왜 고르는지는 설명하지 않습니다.
- 문제·부족한 점: Megatron Core의 기본 순서는 `tp-cp-ep-dp-pp`(PP가 가장 바깥)이고, Llama 3는 `[TP, CP, PP, DP]`(DP가 가장 바깥)를 썼습니다. 순서에 따라 DP All-Reduce와 PP P2P 중 어느 쪽이 노드 경계를 넘는지가 바뀌므로, Topology-aware mapping 절(Part 8)의 핵심 설계 변수인데 본문에 드러나지 않습니다. 독자는 2.2절 공식과 12.4절 코드를 함께 보면 혼란스러워집니다.
- 보강 제안: 8.3절에 "차원 순서(order)" 소절을 추가해 두 순서의 rank 표를 나란히 보여 주고, 각각 어떤 통신이 노드를 넘는지 비교합니다. 2.1절 시뮬레이터에 순서 선택(DP-outer / PP-outer)을 추가합니다. 12.4절 코드에는 어떤 순서를 가정했는지 밝히는 문장을 본문에 둡니다.
- 확신도: 중간(Megatron 기본 순서 문자열), 높음(Llama 3 순서)

#### [우선순위 중] [사실 오류·오래된 정보 의심] EP와 DP의 관계식이 EP를 DP 안에만 두는 구성으로 한정됨(MoE Parallel Folding 누락)
- 위치: `:250-297` (3.2 EP와 DP의 관계, 식 `N = T P C E_P D_expert`)
- 현재 내용: Expert 쪽을 `E_P × D_expert = D_dense`로 분해하고, "실제 프레임워크에서는 Expert Tensor Parallelism과 CP의 그룹 구성까지 달라질 수 있다"고 한 줄로 넘어갑니다.
- 문제·부족한 점: 이 식은 Expert TP가 Attention TP와 같고 EP가 DP 안에서만 만들어진다고 가정합니다. Megatron Core는 2025년부터 MoE Parallel Folding을 도입해 Attention 쪽 `TP × CP × DP`와 Expert 쪽 `ETP × EP × EDP`를 독립적으로 접을 수 있게 했습니다(예: Attention은 TP4·CP2, Expert는 ETP1·EP8). 이 개념이 없으면 15.2절의 "Dense 부분과 Expert 부분의 TP degree는 반드시 같을 필요가 없다"는 문장이 근거 없이 등장합니다.
- 보강 제안: 3.2절에 Attention mesh와 Expert mesh를 위아래로 나란히 그린 표(같은 8 GPU, Attention: TP2×DP4, Expert: ETP1×EP8)를 추가하고, 일반식 `T·C·D = E_T·E_P·E_D`(PP는 공통)를 제시합니다.
- 확신도: 중간

#### [우선순위 중] [설명 부족] 12.3절 탐색 알고리즘이 한 문장뿐임
- 위치: `:1443-1445` (12.3 탐색 알고리즘)
- 현재 내용: "Alpa의 자동 병렬화, FlexFlow의 전략 탐색, Galvatron의 Hybrid Parallelism 최적화 등이 있다."
- 문제·부족한 점: 절 제목이 "탐색 알고리즘"인데 알고리즘 설명이 없습니다. 12.4절 코드가 전수 탐색이라는 점, 탐색 공간 크기, 실제로는 측정 기반 보정이 핵심이라는 점이 연결되지 않습니다.
- 보강 제안: (1) 전수 탐색 + 제약 가지치기(12.4절 코드의 방식), (2) Alpa의 2단계 구조(Inter-op는 Stage 분할을 Dynamic programming으로, Intra-op는 연산별 sharding을 ILP로 풂), (3) 실무 방식(후보 3~5개를 비용 모델로 고른 뒤 짧은 실측으로 결정)을 각각 3~4문장으로 설명합니다. 12.4절 출력에서 상위 후보 차이가 0.5% 이내라는 점을 근거로 "비용 모델은 후보를 좁히는 데 쓰고, 최종 결정은 실측으로 한다"는 결론을 덧붙입니다.
- 확신도: 높음(Alpa 구조)

#### [우선순위 중] [예시·그림·시뮬레이터·실습 보강] 실제 4D 사례(Llama 3 405B)를 다루지 않음
- 위치: `:2240` (18장 표 "대규모 실제 4D Parallelism"), Part 14
- 현재 내용: Llama 3 논문은 읽을 논문 표에만 있고, 본문의 실제 사례는 64 GPU 70B 가정과 DeepSeek-V3뿐입니다.
- 문제·부족한 점: Dense 모델의 실제 대규모 4D 구성 사례가 없어서, 14장의 64 GPU 설계가 수천 GPU 규모로 어떻게 바뀌는지 알 수 없습니다.
- 보강 제안: 14장 끝에 Llama 3 405B 구성표를 추가합니다. 16K H100에서 8K Sequence일 때 TP8·CP1·PP16·DP128, 128K Sequence일 때 TP8·CP16·PP16·DP8이고, MFU는 약 38~43%입니다. 이 표로 (1) Sequence가 길어지면 CP를 늘리고 DP를 줄여 Global batch(Token 수)를 유지한다는 점, (2) DP는 FSDP로 구현했다는 점, (3) 차원 순서가 `[TP, CP, PP, DP]`라는 점을 연결합니다. 첫 번째 발견 사항(Global batch 상한)과도 직접 이어집니다.
- 확신도: 중간(구체 degree와 MFU 수치는 기억 기반이므로 원문 Table 4 확인 필요)

#### [우선순위 중] [설명 부족] Activation Checkpointing 절의 결론이 모호하고 Selective recompute가 빠짐
- 위치: `:1084-1104` (9.4 Activation Checkpointing과의 관계)
- 현재 내용: Full recompute로 33% 추가 연산을 계산한 뒤 "Checkpointing으로 Microbatch size를 증가시키거나 TP 통신을 줄일 수 있다면 전체 학습 속도가 오히려 향상될 수도 있다"고 씁니다.
- 문제·부족한 점: "TP 통신을 줄인다"는 말이 무엇을 뜻하는지(메모리 여유로 TP degree를 낮춘다는 뜻) 설명이 없습니다. 오히려 Full recompute는 Forward의 TP All-Reduce도 다시 실행하므로 TP 통신이 늘어난다는 점이 빠졌습니다. 또 Korthikanti et al.의 Selective recompute(Attention의 `5as/h` 항만 재계산해서 연산 오버헤드는 수 % 수준으로 두고 메모리는 크게 줄이는 방식)가 없습니다. 12.1절의 탐색 변수 R(Recompute strategy)도 이 절에서 선택지가 정의되지 않습니다.
- 보강 제안: Full / Selective / 없음 세 가지를 메모리 절감량, 추가 FLOPs, 추가 TP 통신으로 비교하는 표를 넣습니다. "재계산으로 확보한 메모리로 TP 8 → 4로 낮추면 TP 통신이 줄어든다"는 구체적인 예시를 추가합니다. 12.4절 코드에 `recompute` 선택지를 추가하는 연습문제도 제안합니다.
- 확신도: 높음

#### [우선순위 중] [독자 관점] 퀴즈가 1문항뿐이고 도입부 질문을 확인하지 않음
- 위치: `:2209-2225` (Part 17), `:16-23` (도입부 질문)
- 현재 내용: Q1 "64 GPU에서 TP=4, PP=4, CP=2라면 Dense DP degree는?" 하나뿐입니다. 1~7장은 8~14문항입니다.
- 문제·부족한 점: 도입부의 질문 6개 중 SP와 CP의 차이, 671B MoE의 GPU 할당 기준, 1.3배 Speedup의 이유, TP 배치 이유를 확인하는 문항이 없습니다.
- 보강 제안: 다음 문항을 추가합니다. (1) SP를 켜면 GPU 수가 늘어나는가(4.1절), (2) CP=8, H_kv=8, 128K에서 GPU당 Forward KV 송신량(6.3절 공식), (3) 671B MoE에서 메모리와 연산을 각각 결정하는 파라미터(15.1절), (4) Ring All-Reduce에서 algbw와 busbw의 관계(16.1절), (5) Activation checkpointing 시 MFU와 HFU의 변화 방향(11.2절), (6) Zigzag 분할에서 GPU 1이 맡는 Chunk(6.4절), (7) TP를 노드 밖으로 내보냈을 때 10.3절 조건의 통신 시간(위 발견 사항의 수치를 본문에 넣은 뒤).
- 확신도: 높음

#### [우선순위 중] [설명 부족] 기호 충돌: P, TP, M, E, N이 절마다 다른 뜻으로 쓰임
- 위치: `:94-98` (P = PP degree), `:1009-1027` (9.2 "여기서 TP는 Tensor Parallel degree와 Pipeline Parallel degree의 곱"), `:1404-1423` (12.1 M = Microbatch size, `M_microbatches`, `M_peak`), `:41`·`:1404` (E = Expert 수 / 탐색 변수), `:43`·`:1147` (N = 전체 GPU 수 / GPU당 입력 Token 수)
- 현재 내용: 같은 글자가 여러 의미로 쓰이고, 특히 "TP"는 기법 이름이자 `T × P` 곱으로 재정의됩니다.
- 문제·부족한 점: 9.2절의 `16P_m/(TPD_s)`는 독자가 "TP degree"로 읽기 쉽고, 15.2절 공식 오류(앞의 발견 사항)도 이 표기에서 생겼습니다. 12.1절에서는 `θ`에 E가 있는데 제약식 `N = DTPC`에는 E가 없어서 EP의 위치가 모호합니다.
- 보강 제안: 1.1절 기호표를 확장해 `T, P, C, D, E_P, D_s`(degree)와 `P_m`(파라미터 수), `B_μ`(Microbatch size), `m`(Microbatch 수), `N_tok`(Token 수)를 구분하고, 곱은 `T·P`처럼 가운뎃점으로 씁니다. 12.1절 제약식에 Expert 쪽 제약(`T·C·D = E_T·E_P·E_D`)을 추가합니다.
- 확신도: 높음

#### [우선순위 하] [설명 부족] 10.2절 FSDP 통신량이 All-Gather 한 번만 적혀 DP와 비교하기 어려움
- 위치: `:1136-1145` (10.2 Parallelism별 통신량 표)
- 현재 내용: "FSDP Parameter AG: `(D_s−1)W/D_s`"
- 문제·부족한 점: 바로 위 행의 DP가 Step 전체 통신량(`2(D−1)G/D`)인데, FSDP는 Forward AG 한 번만 적혀 있어서 FSDP가 DP보다 통신이 적은 것처럼 보입니다. 실제로 ZeRO-3/FSDP는 Forward AG, Backward AG, Gradient RS로 Step당 약 `3(D_s−1)/D_s · W`(DP의 1.5배)이고, ZeRO-1/2는 DP와 같습니다. 6장 Quiz에도 "1.5배"가 정답으로 나오므로 연결할 수 있습니다.
- 보강 제안: 표 단위를 "Step당 GPU 송신량"으로 통일하고 FSDP 행을 `3(D_s−1)W/D_s`로 바꾼 뒤 6장 해당 Quiz를 역참조합니다. HSDP는 6장 31절을 역참조합니다(13.2절과 16.3절에서 HSDP를 설명 없이 씀).
- 확신도: 높음

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] Zigzag 분할의 효과를 수치와 시뮬레이터로 보여 주지 않음
- 위치: `:572-625` (6.4 Causal Attention Load Balancing)
- 현재 내용: 시뮬레이터는 연속 분할만 보여 주고, Zigzag는 표로만 제시한 뒤 "훨씬 균등해진다"고 씁니다.
- 문제·부족한 점: 연속 분할에서 GPU별 유효 블록은 2, 6, 10, 14인데, Zigzag에서는 네 GPU 모두 정확히 8입니다. "훨씬 균등"이 아니라 "완전히 같아진다"는 점과, Ring의 Step마다도 부하가 균등해진다는 점이 드러나지 않습니다.
- 보강 제안: 시뮬레이터에 "연속 / Zigzag" radio를 추가해 같은 마스크 그림에서 색 배치와 막대가 바뀌게 합니다. 본문에 두 경우의 블록 수(2·6·10·14 vs 8·8·8·8)를 적습니다.
- 확신도: 높음

#### [우선순위 하] [예시·그림·시뮬레이터·실습 보강] Ring Attention 교육용 코드가 5.2절의 GQA Shape와 맞지 않음
- 위치: `:627-725` (6.5), `:432-440` (5.2 Shape 표)
- 현재 내용: 코드 docstring은 "MHA, causal attention, forward only"이고, 바로 앞 5.2절은 `H_q=64, H_kv=8` Shape를 보여 줍니다.
- 문제·부족한 점: 독자가 5.2절 Shape로 코드를 실행하면 `torch.matmul(q, k.transpose)`가 Head 수 불일치로 실패합니다. 코드 자체의 논리(src 계산, Causal mask, Online softmax 갱신, P2P 교환)는 올바르지만, 연속 분할이라서 rank가 클수록 계산량이 많다는 점(6.4절 불균형)을 코드로 확인할 수 있다는 연결도 없습니다.
- 보강 제안: 코드 앞에 "GQA라면 `k`, `v`를 `repeat_interleave(H_q // H_kv, dim=1)`로 확장하거나 KV head 단위로 묶어 계산한다"는 문장을 추가합니다. 1장 실습 체크리스트의 "Ring Attention 결과를 SDPA와 비교"와 연결해 `torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)`와 비교하는 짧은 검증 코드를 덧붙입니다.
- 확신도: 높음

#### [우선순위 하] [빠진 주제] 671B 추론 구성에서 Decode 배치와 단일 노드 서빙 예시가 빠짐
- 위치: `:2083-2103` (15.7 671B 모델의 Inference Cluster는 다르게 설계한다)
- 현재 내용: Prefill 배치(32 GPU, Attention TP4+DP8, MoE EP32)만 소개합니다.
- 문제·부족한 점: DeepSeek-V3 보고서는 Decode 배치(40 노드 320 GPU, Attention TP4+DP80, MoE EP320)도 공개했고, Prefill과 Decode의 배치가 다르다는 점이 "학습과 서빙의 목적 함수가 다르다"는 결론의 가장 좋은 근거입니다. 또 FP8 671B를 8×H200(141GB) 한 노드에서 서빙하는 흔한 구성은 "이론적 최소 GPU 수" 표와 바로 연결됩니다. 4장의 Prefill-Decode Disaggregation과도 연결할 수 있습니다.
- 보강 제안: Prefill/Decode 배치를 나란히 비교하는 표를 추가하고, 4장의 PD Disaggregation 절을 역참조합니다. 8×H200 FP8 서빙의 메모리 계산(1128GB − 671GB = KV Cache와 버퍼 여유)을 예시로 넣습니다.
- 확신도: 중간(Decode 구성 수치)

#### [우선순위 하] [빠진 주제] TP 통신 Overlap(Async TP, TP comm overlap)이 비용 모델에서 빠짐
- 위치: `:1202-1244` (10.4 Communication-Computation Overlap), `:1660-1677` (13.2 TorchTitan)
- 현재 내용: Overlap을 일반론으로만 설명하고, TP 통신은 항상 노출된다고 가정합니다(12.4절 코드도 동일).
- 문제·부족한 점: Megatron/Transformer Engine의 TP comm overlap과 PyTorch의 Async TP(SymmetricMemory 기반, TorchTitan 지원)는 AG/RS를 GEMM과 쪼개 겹쳐서 TP 통신 노출을 크게 줄입니다. 이 기법이 있어야 "TP=8까지는 NVLink 안에서 감당할 만하다"는 실무 판단이 설명됩니다.
- 보강 제안: 10.4절에 "AG + GEMM을 Chunk 단위로 겹치는" 그림 하나와 한 문단을 추가하고, 13.2절 TorchTitan 표에 Async TP·Float8·`torch.compile` 행을 추가합니다.
- 확신도: 중간

#### [우선순위 하] [빠진 주제] 대규모 학습의 장애·Checkpoint 비용이 클러스터 설계에서 빠짐
- 위치: `:1856-1893` (14.5 예상 학습 처리량), `:1889` ("Checkpoint, 장애, 평가 및 데이터 처리 시간은 제외했다")
- 현재 내용: 장애와 Checkpoint 시간을 계산에서 제외한다고만 씁니다.
- 문제·부족한 점: Llama 3 405B 학습에서는 54일 동안 400회 이상의 예기치 않은 중단이 있었다고 보고되었습니다. GPU 수가 늘수록 MTBF가 줄어 Effective training time이 MFU만큼 중요한 설계 변수가 됩니다. 계산기에서 15T Token을 고르면 64 GPU·MFU 40% 기준 약 2,880일이 나오는데, 이 숫자가 무엇을 의미하는지(Llama 3 70B 규모 학습에는 수천 GPU가 필요하다는 뜻) 해석도 없습니다.
- 보강 제안: 14.5절에 "Goodput = MFU × 유효 학습 시간 비율" 개념과 비동기·분산 Checkpoint(13.1절의 `dist_checkpointing`)를 짧게 연결하고, 계산기에 "유효 학습 시간 비율(%)" 슬라이더를 추가합니다.
- 확신도: 중간(Llama 3 중단 횟수는 기억 기반)

## Chapter 11 보강 분석

### 요약

- 이 장에서 가장 크게 보강해야 할 곳은 On-policy Distillation의 수학입니다. 8.4절은 "Token-level KL 미분"과 "Sequence-level Reverse KL Policy Gradient"가 다르다고만 말하고, 둘이 정확히 무엇에서 갈리는지(미래 Token의 reward-to-go 항, 샘플 Token 추정량과 전체 Vocabulary 추정량의 차이)는 설명하지 않습니다. 12.6절 코드와 14.6절 대역폭 계산도 이 구분에 따라 결과가 달라집니다.
- 2024~2026년 LLM Distillation의 주류 주제가 빠져 있습니다. Pretraining 규모의 Distillation(Gemma 2·3, Llama 3.2), Pruning과 Distillation의 결합(Minitron), Teacher–Student Capacity gap, Distillation Scaling Law, Cross-tokenizer Distillation, Qwen3처럼 실제 모델에 쓰인 On-policy Distillation 사례가 없습니다.
- Diffusion 절은 "4-step 모델을 이해한다"를 목표로 내걸었지만, 실제 few-step 상용 모델이 주로 쓰는 DMD와 Adversarial Distillation(ADD·LADD)은 표 한 줄로만 다룹니다. 또한 Flow Matching의 Velocity 정의와 시간 방향이 정해지지 않은 채로 수식이 진행됩니다.
- 퀴즈가 1문항뿐입니다. 1~7장, 12~13장은 7~15문항이 있으므로 이 장의 핵심 개념(Gradient, τ², KL 방향, On-policy와 Policy Gradient의 차이, Step Distillation)을 확인할 문항이 필요합니다.
- 서두의 "학습 범위" 표가 실제 Part 구성(1~21)과 맞지 않습니다.

### 발견 사항

#### [반영함] [우선순위 상] [6. 독자 관점] 퀴즈가 1문항뿐이며 핵심 개념을 확인하지 못함
- 위치: `chapters/11-knowledge-distillation.qmd:2708-2724` Part 19. 핵심 개념 이해도 테스트
- 현재 내용: "Q1. Dark Knowledge는 무엇인가?" 한 문항만 있습니다.
- 문제·부족한 점: `callout-tip collapse` 개수를 세어 보면 1장 8개, 2장 10개, 3장 14개, 4장 7개, 5~7장 10개, 12장 14개, 13장 15개인데, 8~11장은 각각 1개뿐입니다. 이 장에서 가장 어려운 Part 4~8(τ² 보정, Forward·Reverse KL Gradient, On-policy와 Policy Gradient의 차이)과 Part 11·13·14(Step Distillation, Logit 메모리, Top-K)는 확인할 문항이 하나도 없습니다.
- 보강 제안: 최소 8~10문항을 추가합니다. 예시는 다음과 같습니다.
  - τ=4일 때 Loss에 τ²를 곱하지 않으면 KD 항 Gradient가 대략 몇 배 작아지는가? (5.4절, 약 1/16)
  - `F.kl_div(log_q, p)`가 계산하는 KL의 방향은? (12.1절)
  - Teacher가 1%를 주는 Token에 Student가 30%를 주면 어느 KL이 더 크게 벌점을 주는가? (4.2절)
  - On-policy KD 코드(12.6절)가 Sequence-level Reverse KL의 정확한 Gradient가 아닌 이유는? (8.4절)
  - B=4, S=4096, V=128256, BF16 Logit 크기는? (13.3절, 약 3.91 GiB)
  - Top-K + Tail bucket KL이 전체 KL보다 크지 않은 이유는? (14.4절, Data Processing Inequality)
  - 28-step을 4-step으로 줄여도 전체 시간이 7배 빨라지지 않는 이유는? (11.8절)
  - Teacher 70B, Student 7B일 때 SFT 대비 KD 학습 FLOPs 배수는? (13.1절, 약 4.33×)
  - Teacher와 Student의 Tokenizer가 다르면 쓸 수 있는 방법은? (7.3절)
- 확신도: 높음

#### [반영함] [우선순위 상] [1. 설명 부족] Token-level On-policy KD와 Sequence-level Reverse KL Gradient가 정확히 어디서 갈리는지 설명하지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:993-1036` 8.4절·8.5절, `:1816-1872` 12.6절
- 현재 내용: 8.4절은 두 방법이 "같은 것이 아니다"라고 하고 REINFORCE 형태의 Gradient까지 유도합니다. 8.5절은 Token reward $r_t=\log p_T-\log q_\theta$를 정의합니다. 12.6절은 "Sampling 과정을 미분하지 않기 때문에 … 다르다"고 말합니다.
- 문제·부족한 점:
  1. 독자는 "그래서 Token-level 방법은 무엇을 빠뜨리는가?"에 대한 답을 얻지 못합니다. Sequence-level 식을 Token 단위로 분해하면 위치 $t$의 Gradient에는 그 위치 이후의 reward 합(reward-to-go) $\sum_{t'\ge t} r_{t'}$가 곱해집니다. Token-level KD는 이 미래 항을 버리고 현재 위치의 KL만 쓰는 것, 즉 RL 용어로 discount $\gamma=0$인 경우에 해당합니다. 이 한 줄이 두 방법의 차이를 정확하게 보여 줍니다.
  2. 8.5절의 $r_t$는 샘플된 Token 하나의 Log ratio(단일 샘플 추정량)인데, 12.6절 코드는 각 위치에서 Vocabulary 전체에 대한 Reverse KL(해석적 기댓값)을 계산합니다. 두 추정량의 관계(후자는 전자의 위치별 기댓값이고 분산이 작음)와 비용 차이(후자는 Teacher 전체 Logit이 필요함)를 설명하지 않습니다. 이 차이는 14.6절 대역폭 계산과 직접 연결됩니다.
  3. $r_t$ 안에 $\log q_\theta$가 들어 있으므로 reward가 학습 대상 파라미터에 의존한다는 점(일반 RL reward와 다름)도 짚지 않습니다.
  4. 8.4절의 $\mathbb E_{q_\theta}[\nabla_\theta\log q_\theta]=0$(score function 항등식)에는 근거가 없습니다. $\sum_y q_\theta\nabla\log q_\theta=\nabla\sum_y q_\theta=\nabla 1=0$ 한 줄을 넣으면 됩니다.
- 보강 제안: 8.4절 끝에 "Sequence-level Gradient의 Token 분해" 소절을 추가하여 $\nabla J=\mathbb E\left[\sum_t \nabla\log q_\theta(y_t|s_t)\sum_{t'\ge t} r_{t'}\right]$를 보이고, Token-level KD가 미래 항을 버린 근사라는 점을 명시합니다. MiniLLM이 이 분산을 줄이려고 쓴 장치(single-step 분해, Teacher-mixed sampling, 길이 정규화)를 한 줄씩 소개합니다. 12.6절에는 "전체 Vocabulary KL 방식"과 "샘플 Token Log ratio 방식"을 나란히 보여 주는 표를 둡니다(필요 Teacher 출력, 분산, 통신량).
- 확신도: 높음

#### [반영함] [우선순위 상] [3. 빠진 주제] Pretraining 규모 Distillation, Pruning+Distillation, Capacity gap, Distillation Scaling Law가 없음
- 위치: `chapters/11-knowledge-distillation.qmd:20-24` 서두 질문 목록, `:1153-1165` 9.5절, `:2499-2556` Part 16, `:2672-2685` 18.2절
- 현재 내용: 서두에서 "70B 모델의 능력을 7B 모델에 이전할 수 있을까?"를 묻지만 실제 공개 모델이 어떻게 그 일을 했는지는 다루지 않습니다. 9.5절은 "Distillation ≠ Weight Pruning"이라고만 정리합니다.
- 문제·부족한 점: 2024년 이후 작은 공개 LLM은 Logit Distillation을 Pretraining 단계에서 대규모로 씁니다. Gemma 2의 2B·9B는 next-token 예측 대신 KD로 학습했다고 보고서에 밝혔고, Llama 3.2의 1B·3B는 8B를 Pruning한 뒤 8B·70B의 Logit을 Token-level target으로 써서 학습했습니다. NVIDIA Minitron(2024)은 Pruning 후 Distillation으로 재학습하는 레시피를 체계화했습니다. 또한 "Teacher가 클수록 좋은가?"라는 실무 질문에 대한 답인 Capacity gap 문제(Cho & Hariharan 2019, Teacher Assistant KD: Mirzadeh et al. 2020)와 Distillation Scaling Law(Busbridge et al. 2025)가 없습니다. 이 때문에 9.5절의 "Distillation ≠ Pruning" 정리는 둘을 결합하는 실제 관행과 어긋나 보일 수 있습니다.
- 보강 제안: Part 9 뒤나 Part 16 안에 "Pretraining Distillation과 Pruning 결합" 절을 추가합니다.
  - Gemma 2·3, Llama 3.2, Minitron 사례를 표로 정리합니다(Teacher, Student, 사용한 신호, 학습 Token 수).
  - Capacity gap: Teacher와 Student 크기 차이가 너무 크면 Student 성능이 오히려 떨어질 수 있고, 중간 크기 Teacher Assistant나 Early-stopped Teacher가 대안이라는 점을 설명합니다.
  - Distillation Scaling Law: 주어진 Student 연산 예산에서 Teacher 크기·학습 Token 수를 어떻게 정할지에 대한 결론(Teacher를 이미 가지고 있을 때 KD가 유리한 영역)을 요약합니다.
  - 9.5절 "Distillation ≠ Weight Pruning"에 "둘은 다른 기법이지만 Pruning 후 Distillation으로 회복하는 조합이 흔하다"는 한 줄을 덧붙입니다.
- 확신도: 높음(Gemma 2, Llama 3.2, Minitron, TAKD), 중간(Distillation Scaling Law의 세부 결론)

#### [반영함] [우선순위 상] [3. 빠진 주제] DMD와 Adversarial Distillation의 작동 원리가 없음
- 위치: `chapters/11-knowledge-distillation.qmd:1298-1302` Part 11 도입, `:1478-1494` 11.6절, `:2591` 17.1 Planner, `:2687-2697` 18.3절
- 현재 내용: Part 11은 "FLUX.2 Klein 4B처럼 4-step 정도로 이미지를 생성하는 모델을 이해하는 데 필요한 내용"이라고 목표를 밝힙니다. 11.6절은 DMD를 "최종 생성 이미지의 분포가 일치하는지를 중점적으로 학습"한다고만 하고, Adversarial Distillation은 표의 한 행에만 있습니다.
- 문제·부족한 점: SDXL Turbo(ADD), SD3 Turbo와 FLUX.1 [schnell](LADD), DMD2 등 실제로 1~4 step을 달성한 모델 다수가 분포 매칭이나 Adversarial 목적 함수를 씁니다. 그런데 "분포를 어떻게 맞추는가?"에 대한 설명이 전혀 없어서 Part 11의 목표를 달성하지 못합니다. 또한 DMD의 목적 함수는 Student 생성 분포와 Teacher 분포 사이의 Reverse KL이며, Gradient가 "Teacher의 score − Student 출력으로 학습한 fake score"의 차이로 계산됩니다. 이것은 Part 4의 Reverse KL·Mode seeking과 바로 연결되는 좋은 사례인데 활용하지 않았습니다.
- 보강 제안:
  - 11.6절에 DMD 메커니즘을 추가합니다. Generator $G_\theta$, Teacher score(real score), 온라인으로 학습하는 fake score 모델, $\nabla_\theta D_{KL}(p_{\text{fake}}\|p_{\text{real}})\approx\mathbb E[(s_{\text{fake}}-s_{\text{real}})\,\partial G/\partial\theta]$, DMD1의 회귀 손실과 DMD2에서 회귀 손실을 빼고 GAN 손실을 넣은 변경점을 정리합니다. Part 4의 Reverse KL과 연결하는 문장을 넣습니다.
  - Adversarial Distillation 소절을 추가합니다. ADD(Sauer et al. 2023, SDXL Turbo)는 픽셀 공간 Discriminator와 Teacher score distillation을 결합했고, LADD(2024)는 Latent 공간에서 Teacher 자신의 Feature를 Discriminator로 씁니다. FLUX.1 [schnell]이 LADD로 학습되었다는 공개 정보를 사례로 넣습니다.
  - 18.3절 표에 ADD(2311.17042), LADD(2403.12015)를 추가합니다.
- 확신도: 높음(DMD·ADD·LADD 메커니즘, FLUX.1 [schnell]의 LADD 사용)

#### [우선순위 중] [6. 독자 관점] 서두의 학습 범위 표가 실제 Part 구성과 다름
- 위치: `chapters/11-knowledge-distillation.qmd:28-46` 이번 장의 학습 범위
- 현재 내용: 표는 Part 1~15로 되어 있고 Part 13 "분산 학습 및 시스템 최적화", Part 14 "성능 평가와 실무 설계", Part 15 "주요 논문 및 실습 프로젝트"로 끝납니다.
- 문제·부족한 점: 본문은 Part 13(GPU 메모리·연산량), 14(Offline Logit Cache·분산 시스템), 15(성능 평가), 16(다른 최적화 기법 비교), 17(실무 전략), 18(논문), 19(퀴즈), 20(실습), 21(정리)로 21개 Part입니다. 표를 보고 Part 번호로 찾아가면 다른 내용이 나옵니다.
- 보강 제안: 표를 실제 Part 1~21에 맞게 고칩니다. 3.3절(`:339`)에서 "Forward KL"이라는 용어를 Part 4에서 정의하기 전에 쓰는 부분도 "(Part 4에서 정의)"를 붙이거나 순서를 맞춥니다. 4.1절은 $x$를 샘플(Token·Sequence)로 쓰는데 Part 1·7·8에서는 $x$가 입력·Prompt이므로 기호를 $y$로 바꾸면 혼동이 줄어듭니다.
- 확신도: 높음

#### [우선순위 중] [1. 설명 부족] τ² 보정과 Logit MSE 근사의 전제 조건, 그리고 LLM에서의 Temperature 관행이 빠짐
- 위치: `chapters/11-knowledge-distillation.qmd:627-669` 5.4절·5.5절, `:2612-2625` 17.2절
- 현재 내용: 높은 τ에서 Taylor 전개로 Gradient가 $1/\tau^2$로 줄어듦을 보이고, $\tau^2 D_{KL}\approx\frac1{2V}\sum[\cdot]^2$를 결과만 제시합니다. 17.2절은 Temperature 후보로 1, 2, 4를 제시합니다.
- 문제·부족한 점:
  1. 5.5절 결과로 가는 핵심 단계인 "KL의 2차 근사 $D_{KL}(p\|q)\approx\frac12\sum_i (p_i-q_i)^2/p_i$"를 생략했습니다. 이 단계와 $p_i\approx1/V$를 대입하는 과정을 넣으면 독자가 직접 확인할 수 있습니다.
  2. "왜 Gradient 크기가 τ와 무관해야 하는가?"에 대한 답이 없습니다. Hard-label CE는 τ=1에서 계산되므로, τ를 바꿀 때마다 두 Loss의 상대 비중이 변하지 않게 하여 λ를 τ와 따로 조정할 수 있게 하려는 것이 이유입니다.
  3. Taylor 근사는 모든 $i$에 대해 $|z_i-\bar z|/\tau\ll1$일 때만 성립합니다. LLM Logit은 범위가 수십이고 V=128k이므로 실무 τ(1~4)에서는 이 조건이 거의 성립하지 않습니다. 따라서 τ²는 LLM에서 엄밀한 보정이 아니라 관례라는 점, 그리고 MiniLLM·GKD 등 LLM KD 연구 다수가 τ=1을 쓴다는 점을 밝혀야 17.2절 후보값을 해석할 수 있습니다. 큰 V에서 τ를 높이면 수많은 꼬리 Token에 확률이 퍼져 학습 신호가 잡음이 된다는 점도 함께 설명할 수 있습니다.
- 보강 제안: 5.5절에 2차 근사 유도 3줄을 추가하고, 5.4절 끝에 "근사가 성립하는 조건"과 "τ와 λ를 분리하려는 목적"을 한 문단씩 넣습니다. 17.2절 표에는 "분류 KD는 τ=2~4, LLM KD는 τ=1부터"처럼 영역별 시작값을 나눠 적습니다.
- 확신도: 높음(유도·조건), 중간(LLM 연구의 τ=1 관행)

#### [우선순위 중] [1. 설명 부족] Mode seeking 예시는 Sequence 수준인데 실제 구현은 Token 수준이라는 점을 구분하지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:484-503` 4.3절
- 현재 내용: Teacher가 DP 45%, Graph Search 35% 같은 "해결 전략"에 확률을 준다는 예시로 Reverse KL의 Mode seeking을 설명합니다.
- 문제·부족한 점: 이 예시는 전략 전체, 즉 Sequence 분포 수준의 이야기입니다. 하지만 12.2절 `reverse_kl`과 12.6절 코드는 각 위치의 다음 Token 분포에 Reverse KL을 적용합니다. Token 수준 Reverse KL이 Sequence 수준에서 같은 Mode seeking 효과를 내는지는 자명하지 않으며, Teacher-forcing 데이터 위에서 Token 수준 Forward·Reverse KL의 차이는 생각보다 작다는 보고도 있습니다(예: Wu et al. 2024 "Rethinking Kullback-Leibler Divergence in Knowledge Distillation for LLMs"). 독자는 4.3절 직관을 Token 수준 Loss에 그대로 적용할 위험이 있습니다.
- 보강 제안: 4.3절 끝에 "어느 수준의 분포에 적용하는가"를 구분하는 표를 추가합니다(Sequence 수준 Reverse KL = MiniLLM의 Policy Gradient, Token 수준 Reverse KL on 고정 Prefix = GKD형). Sequence 수준 효과는 On-policy 샘플링과 결합될 때 주로 나타난다는 점을 Part 8로 연결합니다.
- 확신도: 중간(Wu et al. 2024의 결론은 낮음~중간)

#### [우선순위 중] [3. 빠진 주제] Reasoning Distillation 사례가 DeepSeek-R1 한 단락에 그치고 핵심 수치와 발견이 빠짐
- 위치: `chapters/11-knowledge-distillation.qmd:1109-1165` 9.3절·9.5절
- 현재 내용: R1 Distilled 모델 크기(1.5B~70B)와 "Weight를 잘라내어 만든 것이 아니다"만 서술합니다.
- 문제·부족한 점: R1 사례에서 독자가 가져가야 할 핵심이 빠졌습니다. 약 80만 개 샘플(Reasoning 약 60만, 비Reasoning 약 20만)로 SFT만 했고 RL은 하지 않았다는 점, Student 기반 모델이 Qwen2.5-Math-1.5B·7B, Llama-3.1-8B, Qwen2.5-14B·32B, Llama-3.3-70B-Instruct로 Teacher와 Tokenizer·Architecture가 모두 다르다는 점(7.3절 Black-box KD의 좋은 사례), 같은 Qwen-32B에 대규모 RL을 한 것보다 Distillation이 더 좋았다는 비교 결과가 없습니다. 2025년 이후의 관련 발견도 없습니다: 수천 개 이하의 정제 샘플로도 Reasoning 형식이 전이된다는 결과(s1, LIMO), 작은 Student는 긴 CoT를 잘 배우지 못하고 짧은 CoT나 혼합이 낫다는 Learnability gap 결과("Small Models Struggle to Learn from Strong Reasoners", 2025).
- 보강 제안: 9.5절에 위 수치와 "Distillation vs RL" 비교 결과를 표로 넣습니다. 9.3절 "풀이 형식 모방 vs 일반화" 단락 뒤에 Learnability gap과 소량 고품질 데이터 결과를 짧게 추가하고, 17.3절 실패 사례 표의 "Reasoning 답변이 길어지기만 함" 행과 연결합니다.
- 확신도: 높음(R1 수치·Student 목록·Distill > RL 결과), 중간(s1·LIMO·Learnability gap 논문의 세부)

#### [우선순위 중] [2. 사실 오류·오래된 정보] On-policy Distillation의 최신 실무 사례와 논문 목록이 2024년에서 멈춤
- 위치: `chapters/11-knowledge-distillation.qmd:894-1070` Part 8, `:2672-2685` 18.2절
- 현재 내용: On-policy KD를 GKD·MiniLLM 중심으로 설명하고, 18.2절 표는 DistiLLM(2024)과 DeepSeek-R1(2025)로 끝납니다.
- 문제·부족한 점: 2025년 이후 On-policy Distillation은 실제 모델 학습 레시피로 자리 잡았습니다. Qwen3 기술 보고서(2025)는 작은 모델을 "Strong-to-Weak Distillation"(Off-policy 단계 후 On-policy 단계)으로 학습했고, 같은 크기에서 RL보다 적은 GPU 시간으로 더 좋은 결과를 냈다고 보고했습니다. Thinking Machines의 "On-Policy Distillation"(2025) 글은 샘플 Token의 Reverse KL을 Token별 advantage로 쓰는(discount 0) 단순한 형태로 RL 대비 연산 효율을 보였습니다. 이 사례가 없으면 독자는 Part 8을 이론적인 연구 주제로만 받아들일 수 있습니다.
- 보강 제안: 8.5절 뒤에 "실무 사례" 소절을 두어 Qwen3와 Thinking Machines 사례를 소개하고, 위 "Token 분해" 보강과 연결합니다. 18.2절 표에 Minitron(2024), Gemma 2(2024), Qwen3 Technical Report(2025), DistiLLM-2(2025), Distillation Scaling Laws(2025), DistillSpec(2023)을 추가합니다.
- 확신도: 중간~높음(Qwen3 Strong-to-Weak Distillation), 중간(Thinking Machines 글의 세부)

#### [우선순위 중] [3. 빠진 주제] Tokenizer가 다른 Teacher와 Student 사이의 Logit Distillation 방법이 없음
- 위치: `chapters/11-knowledge-distillation.qmd:876-892` 7.3절, `:1762-1789` 12.5절
- 현재 내용: "Tokenizer 일치: 직접 Logit KD에서 중요"라고 하고, Tokenizer가 다르면 Sequence-level KD를 쓰면 된다고만 말합니다.
- 문제·부족한 점: 실무에서는 Teacher와 Student Family가 다른 경우가 많아 "Logit은 쓰고 싶은데 Tokenizer가 다르다"는 상황이 흔합니다. 이를 위한 방법(정렬 없이 정렬된 확률 벡터 사이의 Wasserstein 거리를 쓰는 ULD loss, Boizard et al. 2024; 두 모델의 Hidden 공간을 투영해 같은 Vocabulary Head로 비교하는 Dual-Space KD, 2024; 편집 거리로 Token을 정렬하는 방법)이 언급되지 않습니다. 또한 외부 API가 Top-20 정도의 logprob을 반환하는 경우 Black-box와 White-box 사이의 "부분 Logit" Distillation이 가능하다는 점도 표의 이분법에서 빠집니다.
- 보강 제안: 7.3절 표 아래에 "Gray-box(Top-k logprob API)" 열을 추가하고, Cross-tokenizer KD 소절을 두어 Token 경계 정렬 문제(같은 Text가 서로 다른 개수의 Token으로 나뉨)를 그림으로 보여 준 뒤 대표 방법 2~3개를 표로 정리합니다.
- 확신도: 중간(논문 이름·연도)

#### [우선순위 중] [1. 설명 부족] Flow Matching의 Velocity 정의가 없고 시간 방향 표기가 절마다 다름
- 위치: `chapters/11-knowledge-distillation.qmd:1304-1418` 11.1~11.4절, `:1876-1919` 12.7절
- 현재 내용: 11.1·11.2절은 $x_T\rightarrow x_0$(T가 Noise), 11.3절 그림은 $x_t\rightarrow x_{t-\Delta}$, 11.4절은 $x_{t+h}=x_t+h\,v$(t 증가 방향)로 씁니다. 12.7절 코드 주석은 "reverse direction이면 음수"라고만 말합니다. 11.2절은 $\epsilon$-prediction만 정의하고 11.4절에서 갑자기 $v_\theta$가 등장합니다.
- 문제·부족한 점: $v$가 무엇을 예측하는 값인지(Rectified Flow 표기 $x_t=(1-t)x_0+t\epsilon$에서 target $v=\epsilon-x_0$) 정의하지 않아, 독자는 11.4절의 Teacher velocity가 어디서 왔는지 알 수 없습니다. 시간 방향이 절마다 달라 "h가 양수인가 음수인가"를 독자가 직접 맞춰야 합니다. 11.2절 VP 식에서 $\alpha_t^2+\sigma_t^2=1$ 조건도 빠져 "VP"라는 이름의 의미가 드러나지 않습니다.
- 보강 제안: 11.2절에 "VP Diffusion"과 "Rectified Flow / Flow Matching" 두 표기를 나란히 두고, Flow Matching의 학습 목적 $\|v_\theta(x_t,t)-(\epsilon-x_0)\|^2$를 추가합니다. 장 전체에서 "t=1 Noise, t=0 Data, Sampling은 t 감소 방향, h<0" 같은 하나의 관례를 정하고 11.3·11.4절과 12.7절을 그 관례에 맞춥니다.
- 확신도: 높음

#### [우선순위 중] [3. 빠진 주제] Trajectory 곧게 펴기(Reflow)와 Step 크기를 조건으로 받는 최신 few-step 방법이 없음
- 위치: `chapters/11-knowledge-distillation.qmd:1390-1476` 11.4절·11.5절, `:2687-2697` 18.3절
- 현재 내용: 11.4절은 "큰 Step으로 평균 이동을 학습한다"고 설명하고, 그림은 원호 궤적에서 Euler가 벗어나는 모습을 보여 줍니다. 11.5절은 Consistency loss 식만 제시합니다. 18.3절에 Rectified Flow는 있지만 본문 설명은 없습니다.
- 문제·부족한 점:
  - "왜 큰 Step에서 오차가 나는가?"의 답은 궤적의 곡률입니다. Rectified Flow의 Reflow(InstaFlow 등)는 궤적을 곧게 펴서 few-step을 가능하게 하는데, 18.3절에 논문만 있고 본문에서는 이 연결을 설명하지 않습니다.
  - 11.4절의 Student는 $(x_t,t)$만 입력으로 받으므로 학습한 Step 크기 2h에서만 맞습니다. Step 크기를 입력으로 받는 Shortcut Models(2024)와 평균 Velocity를 직접 학습하는 MeanFlow(2025)는 이 한계를 해결한 방법이며, 11.4절 설명의 자연스러운 다음 단계입니다.
  - 11.5절에는 Consistency Distillation(Teacher solver 사용)과 Consistency Training(Teacher 없이 학습)의 구분, 경계 조건 $f_\theta(x_\epsilon,\epsilon)=x_\epsilon$을 만족시키는 skip parameterization, 다단계 Consistency Sampling, LCM-LoRA, 연속 시간 Consistency Model(sCM, 2024)이 없습니다.
- 보강 제안: 11.4절 그림 아래에 "궤적 곡률과 Reflow" 단락을 추가하고, 11.4절 끝에 "Step 크기 조건부 Student" 소절(Shortcut·MeanFlow 식 한 줄씩)을 둡니다. 11.5절에 CD와 CT 비교 표를 추가합니다. 시뮬레이터 제안: 11.4절 그림에 "Step 수" 슬라이더와 "궤적 곡률" 슬라이더를 넣어, 곡률이 0이면 단순 Euler도 정확해지는 모습을 보여 줍니다.
- 확신도: 중간~높음(Reflow·CD/CT), 중간(Shortcut·MeanFlow·sCM 연도와 세부)

#### [우선순위 중] [1. 설명 부족] Fused KL과 TP Vocabulary Distillation에서 닫힌 형태의 Gradient를 활용한다는 핵심을 빠뜨림
- 위치: `chapters/11-knowledge-distillation.qmd:2102-2170` 13.4절·13.5절
- 현재 내용: 13.4절은 "custom autograd, fused linear loss 또는 적절한 chunk-wise backward 설계가 필요하다"고 말하고, 13.5절은 "실제 Backward에는 Autograd-aware collective 또는 직접 구현한 Gradient 처리가 필요하다"고 끝냅니다.
- 문제·부족한 점:
  - 5.2절에서 유도한 $\partial\mathcal L/\partial z=(q-p)/\tau$가 바로 해법의 핵심입니다. Logit에 대한 Gradient가 닫힌 형태이므로 Forward 중에 Chunk마다 $(q-p)/\tau$를 계산하고, 곧바로 LM head 입력 Hidden과 Weight에 대한 Gradient로 바꾼 뒤 그 Chunk의 Logit을 버릴 수 있습니다. Liger Kernel의 Fused Linear Cross-Entropy·JSD, Cut Cross-Entropy가 이 원리를 씁니다. 이 연결을 넣으면 Part 5의 유도가 시스템 최적화로 이어집니다.
  - 13.5절은 Student의 정규화만 다루지만, Teacher Logit도 Vocabulary로 Shard되어 있다면 $p_j$ 정규화에도 같은 max·sum All-Reduce가 필요합니다. 또한 Global $m$, $s$를 구한 뒤에는 Backward Gradient $(q_j-p_j)/\tau$가 각 Rank에서 Local로 계산되므로 추가 통신이 필요 없다는 점을 밝히면 "직접 구현한 Gradient 처리"가 무엇인지 구체적으로 드러납니다. Chapter 7의 21.1절(Vocabulary Parallel Cross-Entropy)과 같은 구조라는 점도 연결할 수 있습니다.
- 보강 제안: 13.4절에 "Forward 중 Gradient 계산" 의사 코드(Chunk loop 안에서 `grad_hidden += ((q-p)/τ) @ W_lm`)와 Liger Kernel·Cut Cross-Entropy 참고를 추가합니다. 13.5절에 Teacher 쪽 정규화 단계와 "Backward는 Local"이라는 문장을 추가하고 Chapter 7의 21.1절로 링크합니다.
- 확신도: 높음(원리), 중간(Liger Kernel의 구체적 함수 이름)

#### [우선순위 중] [1. 설명 부족] Top-K Cache의 편향과 샘플 Token 방식이 통신량에 주는 효과를 다루지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:2211-2297` 14.3절·14.4절, `:2320-2353` 14.6절
- 현재 내용: Top-K + Tail bucket으로 저장 공간을 줄이고, 14.6절에서 Full logits와 Top-K의 대역폭을 비교합니다.
- 문제·부족한 점:
  - Top-K 절단은 결정적으로 꼬리를 버리므로 Student가 꼬리 내부의 확률 배분에 대해 아무 신호도 받지 못하는 편향이 생깁니다. Teacher 분포에서 Token을 무작위로 샘플링해 저장하고 중요도 가중치를 쓰면 기댓값이 전체 KL과 같아지는 방법(Sparse Logit Sampling, 2025)이 있습니다. 또한 Logit만 저장하면 정규화 상수가 사라지므로 Log-probability나 logsumexp를 함께 저장해야 $p_{\text{tail}}$을 계산할 수 있다는 점을 본문에서 설명하지 않습니다(`:2244`에서 "제외했다"고만 함).
  - 그림의 예(40/25/15/20)에서 Top-3만 재정규화하면 50%/31.25%/18.75%로 바뀐다는 수치를 보여 주면 "분포가 변경된다"(`:2246`)가 구체적으로 이해됩니다.
  - 14.6절은 Full logits와 Top-K만 비교하지만, 8.5절의 샘플 Token Log ratio 방식(Thinking Machines·Qwen3식 Reverse KL)은 Token당 Teacher logprob 1개만 필요하므로 대역폭이 사실상 무시할 수준이 됩니다. 이 선택지가 빠져 있어 대규모 On-policy 시스템 설계의 중요한 Trade-off를 놓칩니다.
- 보강 제안: 14.3절에 "결정적 Top-K vs 샘플링 기반 Sparse target" 비교를 추가하고, 저장 형식에 logsumexp를 포함합니다. 14.6절 계산기에 "샘플 Token logprob만 전송(Token당 2~4 bytes)" 항목을 추가합니다.
- 확신도: 높음(편향·정규화·대역폭), 낮음~중간(Sparse Logit Sampling 논문의 이름과 연도)

#### [우선순위 중] [2. 사실 오류·오래된 정보] 12.5절 모델 로딩 코드의 API와 Vocabulary 크기 가정이 오래되었거나 일반화되지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:1762-1814` 12.5절, `:2779-2782` 20.2절
- 현재 내용: `torch_dtype=torch.bfloat16`으로 로딩하고, `teacher.config.vocab_size == student.config.vocab_size`를 assert합니다. 모델은 Qwen2.5 1.5B/0.5B입니다.
- 문제·부족한 점:
  - transformers는 2025년 중반(v4.56 무렵)부터 `torch_dtype` 인자를 `dtype`으로 바꾸고 기존 이름을 deprecated로 표시했습니다. 2026년 말 기준으로는 `dtype=`이 표준입니다.
  - 같은 Family여도 `config.vocab_size`는 Embedding padding 때문에 다를 수 있습니다. Qwen2.5는 0.5B·1.5B·3B가 151936, 7B 이상이 152064입니다. 독자가 Teacher를 7B로 바꾸면 Tokenizer는 같은데 assert가 실패하고, Logit 마지막 차원도 달라 `forward_kl`이 Shape 오류를 냅니다. 실무에서는 두 Logit을 실제 Tokenizer 길이 `len(tokenizer)`로 잘라 맞춥니다.
  - Qwen2.5는 2024년 9월 모델이므로 2026년 말 실습 예시로는 Qwen3(0.6B·1.7B 등) 같은 최신 Family가 적합합니다.
  - Chat 모델끼리 Distillation할 때 Chat template과 특수 Token이 같아야 한다는 점도 함께 적을 만합니다.
- 보강 제안: `dtype=`으로 바꾸고, assert 대신 `V = len(tokenizer); t_logits[..., :V]; s_logits[..., :V]`로 자르는 코드를 보여 준 뒤 이유를 한 문장으로 설명합니다. 실습 모델을 최신 Family로 바꾸거나 "모델 이름은 예시"라고 밝힙니다.
- 확신도: 중간(transformers 인자 이름 변경 시점), 중간~높음(Qwen2.5 vocab_size 값)

#### [우선순위 중] [5. 챕터 간 연결] Chapter 4 Speculative Decoding의 Draft Model과 Distillation의 연결이 이 장에는 없음
- 위치: `chapters/11-knowledge-distillation.qmd:2499-2512` Part 16 비교 표, Chapter 4 `chapters/04-model-serving.qmd:1330`
- 현재 내용: Chapter 4는 "이 기술은 Chapter 11의 Knowledge Distillation과도 연결된다"고 예고합니다. 하지만 Chapter 11의 Part 16은 Speculative Decoding을 "다른 축의 기법"으로만 표에 넣습니다.
- 문제·부족한 점: Chapter 4에서 다룬 채택 확률은 $\sum_x\min(p,q)=1-\mathrm{TV}(p,q)$이므로, Draft Model의 목표는 Target과의 Total Variation 거리를 줄이는 것입니다. DistillSpec(2023)은 Draft가 실제로 생성하는 Prefix 위에서 학습하는 On-policy KD와 적절한 Divergence 선택이 채택률을 높인다는 점을 보였습니다. EAGLE류 Draft head도 Target의 Feature를 맞추는 Feature Distillation의 일종입니다. Chapter 4의 예고를 이 장이 받아 주지 않아 연결이 끊깁니다.
- 보강 제안: Part 16에 "Distillation으로 Draft Model 만들기" 소절을 추가하여 채택률과 TV 거리의 관계 식, Divergence 선택(Forward KL/Reverse KL/TVD)과 On-policy 데이터의 효과, Chapter 4 링크를 넣습니다.
- 확신도: 높음

#### [우선순위 중] [4. 예시·그림·시뮬레이터] Forward/Reverse KL 최적해와 τ 효과를 직접 조작해 볼 시뮬레이터가 없음
- 위치: `chapters/11-knowledge-distillation.qmd:425-468` 4.2절, `:588-625` 5.3절
- 현재 내용: 4.2절은 두 최적해를 고정된 그림으로 보여 주고, 5.3절 Gradient 그림은 "Temperature=1 기준"으로 고정되어 있습니다.
- 문제·부족한 점: 4.2절 그림은 Student 평균·분산이 어떻게 정해졌는지 독자가 확인할 수 없습니다(Forward KL 최적해는 Moment matching이므로 평균 0, 분산 0.36+4라는 설명도 없음). 5.3절은 5.4절의 핵심인 "τ가 커질수록 Gradient가 $1/\tau^2$로 줄고 τ²를 곱하면 회복된다"를 시각적으로 보여 줄 기회를 놓칩니다.
- 보강 제안:
  - 4.2절: Student Gaussian의 μ, σ 슬라이더와 Forward KL·Reverse KL 수치 카드를 두고, "Forward 최적해로 이동", "Reverse 최적해로 이동" 버튼을 추가합니다. Forward 최적해가 Moment matching(평균 0, 분산 $0.36+4$)이라는 설명 한 줄도 넣습니다.
  - 5.3절: Logit 기반 예시로 바꾸고 τ 슬라이더와 "τ² 보정 적용" 토글을 추가하여 Gradient 막대 크기가 어떻게 변하는지 보여 줍니다.
- 확신도: 높음

#### [우선순위 중] [1. 설명 부족] Rejection sampling 데이터의 난이도 편향과 정답 1개당 비용을 다루지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:1121-1151` 9.4절
- 현재 내용: $1-(1-p)^N$과 "생성 Token 비용 약 N×"만 계산합니다.
- 문제·부족한 점: Verifier를 통과한 풀이만 남기면, Teacher가 거의 풀지 못하는 어려운 문제($p\approx0$)는 데이터에서 사라지고 쉬운 문제는 여러 풀이가 남습니다. 결과적으로 데이터 분포가 쉬운 문제로 치우칩니다. 또한 정답 풀이 1개를 얻는 기대 비용은 $1/p$회 생성이라는 점, 문제마다 $p$가 다르므로 고정 N보다 문제별로 N을 조정하는 편이 효율적이라는 점이 없습니다.
- 보강 제안: 시뮬레이터에 "정답 1개당 기대 생성 횟수 $1/p$" 카드와 "문제 난이도 분포(예: p가 Beta 분포)" 옵션을 추가해, N을 키울수록 어떤 난이도의 문제가 데이터에 남는지 히스토그램으로 보여 줍니다.
- 확신도: 높음

#### [우선순위 중] [3. 빠진 주제] Context Distillation이 언급만 되고 설명이 없음
- 위치: `chapters/11-knowledge-distillation.qmd:1272-1284` 10.3절
- 현재 내용: "새로운 데이터, Augmentation, Teacher가 활용하는 추가 Context, 검증 과정 등이 없다면 단순히 자신의 오류를 강화할 수도 있다"고 말합니다.
- 문제·부족한 점: "Teacher가 활용하는 추가 Context"는 LLM Self-Distillation의 대표 형태인 Context Distillation(긴 System prompt나 Few-shot 예시를 넣은 같은 모델을 Teacher로, Prompt 없는 모델을 Student로 학습; Askell et al. 2021, Snell et al. 2022)을 가리키지만 이름과 식이 없습니다. 이 방법은 Prompt를 Weight로 옮겨 추론 시 Context 길이(Chapter 3·4의 KV Cache 비용)를 줄인다는 점에서 이 책의 시스템 관점과도 잘 맞습니다.
- 보강 제안: 10.3절 뒤에 Context Distillation 소절을 추가하여 $\min_\theta D_{KL}(p_\theta(\cdot|c,x)\|p_\theta(\cdot|x))$ 형태의 식, 절약되는 Prefill·KV Cache 비용, Chapter 13 Context Engineering과의 연결을 넣습니다.
- 확신도: 중간(논문 연도)

#### [우선순위 하] [1. 설명 부족] Temperature 예시의 실제 확률 값을 보여 주지 않음
- 위치: `chapters/11-knowledge-distillation.qmd:211-235` 2.2절
- 현재 내용: $z=[20,10,5]$에서 τ=1이면 "거의 모든 확률이 집중"되고, τ=5이면 "상대적인 확률이 더 유의미하게 나타난다"고만 말합니다.
- 문제·부족한 점: 숫자를 보여 주지 않아 차이의 크기가 전달되지 않습니다.
- 보강 제안: τ=1일 때 약 [0.99995, 4.5×10⁻⁵, 3.1×10⁻⁷], τ=5일 때 약 [0.844, 0.114, 0.042]를 표로 추가합니다. 1.3절의 "Vocabulary 128,256"이 Llama 3 계열 값이라는 출처도 한 단어로 밝히면 13.3절 계산과 연결됩니다.
- 확신도: 높음

#### [우선순위 하] [2. 사실 오류·오래된 정보] `F.kl_div`의 reduction 함정과 GKD의 일반화 JSD가 빠짐
- 위치: `chapters/11-knowledge-distillation.qmd:1565-1646` 12.1절·12.2절
- 현재 내용: 인자 순서 주의만 설명하고, JSD는 β=0.5 고정 형태만 구현합니다.
- 문제·부족한 점: `F.kl_div`의 기본 `reduction="mean"`은 Vocabulary 원소 수까지 나누어 KL을 V배 작게 만듭니다. PyTorch 문서도 수학적 KL과 맞추려면 `batchmean`을 쓰라고 경고합니다. 본문 코드는 `reduction="none"`+`sum(dim=-1)`로 올바르게 처리했지만 이유를 설명하지 않아 독자가 기본값으로 바꾸면 조용히 틀립니다. 또한 GKD는 β로 Forward KL과 Reverse KL 사이를 보간하는 일반화 JSD를 쓰는데(17.2절 탐색 공간에도 연결 가능), 본문 구현은 β=0.5만 보여 줍니다.
- 보강 제안: 12.1절에 `reduction` 비교 표(none+sum, batchmean, mean)를 추가하고, 12.2절 `js_divergence`에 `beta` 인자를 넣어 $m=\beta p+(1-\beta)q$로 일반화합니다.
- 확신도: 높음

#### [우선순위 하] [5. 챕터 간 연결] 10.4절 KL Regularization이 LwF와 Chapter 12의 해당 절을 연결하지 않고 Temperature 표기가 다름
- 위치: `chapters/11-knowledge-distillation.qmd:1286-1296` 10.4절
- 현재 내용: "다음 Chapter의 Model Specialization 및 Continual Learning과 연결되는 핵심"이라고만 말합니다.
- 문제·부족한 점: 이 식은 Learning without Forgetting(Li & Hoiem 2016)이며, Chapter 12의 Part 6(`chapters/12-model-specialization.qmd:731`)이 바로 이 내용을 다룹니다. Chapter 12는 Temperature를 $T$로, 이 장은 $\tau$로 표기하고, 이 장 11.2절에서는 $T$가 Diffusion 시간 단계로 쓰입니다. 또한 Chapter 12의 900번대 줄에 Logit 메모리 계산기가 다시 나와 13.3절과 중복됩니다.
- 보강 제안: 10.4절에 "LwF"라는 이름과 Chapter 12 Part 6 링크를 넣고, 책 전체에서 Distillation Temperature 기호를 $\tau$로 통일하도록 Chapter 12와 조율합니다. RLHF의 KL penalty가 반대 방향 $D_{KL}(p_\theta\|p_{\text{ref}})$라는 점(Chapter 12 표 `:781`)도 한 줄 연결하면 방향 선택의 의미가 드러납니다.
- 확신도: 높음

#### [우선순위 하] [4. 예시·그림·시뮬레이터] Diffusion 속도 계산기에 CFG 배수와 실제 모델 사례가 없음
- 위치: `chapters/11-knowledge-distillation.qmd:1496-1561` 11.7절·11.8절
- 현재 내용: Teacher NFE 기본값 28, Student 4로 계산합니다. 11.7절은 Guidance Distillation이 두 Prediction을 한 번으로 줄인다고 설명합니다.
- 문제·부족한 점: CFG를 쓰는 Teacher는 Step당 모델 호출이 2회이므로 28-step이면 NFE가 56입니다. 계산기는 이 차이를 반영하지 않아 Guidance Distillation과 Step Distillation의 효과를 분리해서 볼 수 없습니다. 또한 공개된 실제 사례(FLUX.1 [dev]는 Guidance-distilled 모델로 Guidance scale을 입력으로 받음, FLUX.1 [schnell]은 1~4 step용 LADD 모델)를 넣으면 11.6·11.7절의 표가 구체화됩니다.
- 보강 제안: 계산기에 "Teacher CFG 사용(호출 2배)"와 "Student Guidance-distilled" 토글을 추가하고, 11.7절에 FLUX.1 [dev]·[schnell] 사례를 한 줄씩 넣습니다.
- 확신도: 높음

#### [우선순위 하] [1. 설명 부족] EMA momentum의 유효 기간과 시뮬레이터·코드 값의 차이
- 위치: `chapters/11-knowledge-distillation.qmd:1207-1270` 10.2절
- 현재 내용: "일반적으로 $m$은 1에 가까운 값"이라고 하고, 시뮬레이터는 0.5~0.99, 코드 기본값은 0.999입니다.
- 문제·부족한 점: $m$이 무엇을 의미하는지 정량적인 감각을 주는 "유효 평균 기간 $\approx1/(1-m)$ step"(0.999면 약 1000 step)이 없습니다. 시뮬레이터 범위가 코드 기본값을 포함하지 않습니다. EMA Teacher의 대표 사례(Mean Teacher, BYOL, DINO)도 이름이 없어 독자가 찾아볼 단서가 없습니다. 코드는 `parameters()`만 갱신하므로 buffer는 따로 복사해야 한다는 점을 본문(`:1270`)이 언급하지만 코드에 반영하지 않았습니다.
- 보강 제안: 유효 기간 식과 시뮬레이터 카드("평균 기간 ≈ N step")를 추가하고, 슬라이더 범위를 0.999까지 넓힙니다(log 스케일 권장). 대표 사례 3개를 한 줄로 소개합니다.
- 확신도: 높음

#### [우선순위 하] [2. 사실 오류·오래된 정보] 평가 Benchmark 목록이 포화된 지표 위주임
- 위치: `chapters/11-knowledge-distillation.qmd:2363-2376` 15.1절
- 현재 내용: GSM8K, MATH, HumanEval, MBPP, MMLU 등을 대표 지표로 제시합니다.
- 문제·부족한 점: 2026년 말 기준으로 GSM8K, HumanEval, MMLU는 작은 모델도 높은 점수를 내어 Teacher와 Student의 차이를 구분하기 어렵고 오염 문제도 큽니다. Reasoning Distillation 평가에는 AIME(연도별), MATH-500, GPQA-Diamond, LiveCodeBench(시점 분리), SWE-bench Verified 같은 지표가 주로 쓰입니다. 또한 Reasoning 모델은 pass@1을 여러 번 샘플링해 평균 내는 평가 방식과 출력 길이(Token 수) 대비 정확도도 함께 보아야 9.3절의 "풀이 형식 모방" 문제를 걸러낼 수 있습니다.
- 보강 제안: 표에 위 지표를 추가하고 "포화된 지표"를 구분 표시합니다. "정확도 / 평균 출력 Token 수" 같은 효율 지표를 Pareto 그림(15.3절)의 축 선택지로 추가합니다.
- 확신도: 중간

## Chapter 12 보강 분석

### 요약

- 이론 부분에서 가장 큰 빈틈은 Part 2의 Hessian $H_A$에서 Part 3의 Fisher로 넘어가는 연결 고리입니다. "곡률이 문제다"에서 "그래서 Fisher를 쓴다"로 건너뛰는데, 최적점 근처에서 $F\approx H$가 되는 이유(Gauss-Newton·Fisher 동치)가 없어 EWC의 동기가 끊어집니다. Fisher-KL 2차 근사 유도도 중간 단계가 생략되어 있습니다.
- 실무 관점에서는 망각을 좌우하는 가장 기본적인 변수(Learning Rate, Epoch 수, Early Stopping, Weight Interpolation)와 LLM 특유의 망각 유형(Safety Alignment 붕괴, Chat Template·지시 이행 손실, SFT 대비 RL·On-policy 데이터의 망각 차이)이 빠져 있습니다. 2026년 말 기준 독자가 가장 먼저 부딪히는 문제들입니다.
- 코드와 수치 사이의 불일치가 몇 군데 있습니다. Replay 비율 $\rho$(데이터 비율)와 `lambda_replay`(Loss 가중치)가 섞여 있고, LoRA 20M 가정은 본문 PEFT 설정(Qwen2.5-7B, r=16, 7개 모듈 = 약 40.4M)과 맞지 않으며, Gradient Projection 코드는 DDP에서 `torch.autograd.grad` 때문에 동기화되지 않습니다.
- Model Merging은 "같은 Base에서 출발해야 한다"는 결론만 있고 이유(Permutation Symmetry, Linear Mode Connectivity)가 없으며, 비교표에 있는 Fisher Merging·SLERP와 LoRA Adapter끼리 병합할 때의 함정이 설명되지 않습니다.
- Part 1~4를 하나로 묶는 2차원 Toy 시뮬레이터(Plain·L2-SP·EWC 학습 궤적과 $\mathcal L_A$, $\mathcal L_B$ 변화)가 있으면 이론 전반부의 이해도가 크게 올라갑니다.

### 발견 사항

#### [반영함] [상] [설명 부족] Hessian $H_A$와 Fisher Matrix의 연결이 빠져 있음
- 위치: `chapters/12-model-specialization.qmd:288-321` (2.3 기존 작업의 Gradient가 0이면 안전할까?) → `:323-345` (3.1 파라미터마다 중요도가 다르다)
- 현재 내용: 2.3절은 "$\frac{\eta^2}{2}g_B^\top H_Ag_B$, 곡률이 높은 방향이 위험하다"로 끝나고 "이것이 다음에 공부할 Fisher Information Matrix와 EWC의 핵심 동기다"라고만 씁니다. 3.1절은 Fisher를 "출력 분포의 민감도"로 새로 정의합니다.
- 문제·부족한 점: 독자는 손실의 Hessian $H_A$를 보호해야 한다고 배웠는데, 갑자기 Score Function의 Outer Product인 Fisher를 쓰는 이유를 알 수 없습니다. EWC가 결국 $\frac12\delta^\top H_A\delta$를 대각 Fisher로 근사한 것이라는 핵심 논리가 본문 어디에도 명시되지 않습니다. 4.4절 Laplace Approximation에서도 "Fisher를 precision matrix의 근사로 사용한다"고만 하고 왜 Hessian 대신 Fisher인지 말하지 않습니다.
- 보강 제안: 3.2절 끝이나 4.1절 앞에 짧은 절을 추가합니다. (1) NLL 손실의 Hessian은 $H=\mathbb E[-\nabla^2\log p]$이고, Softmax Cross Entropy에서는 Generalized Gauss-Newton 행렬이 Fisher와 같다는 점, (2) 모델이 데이터를 잘 맞춘 최적점 $\theta_A^*$에서는 $H_A\approx F$가 된다는 점, (3) Fisher는 항상 PSD라서 Hessian의 음의 고윳값 문제가 없고 Gradient 제곱만으로 계산할 수 있다는 실용적 이점을 씁니다. 그 뒤 "2.3절의 $\frac12\delta^\top H_A\delta$ ≈ $\frac12\delta^\top F\delta$ ≈ EWC Penalty"라는 한 줄 연결식을 둡니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] 망각을 좌우하는 기본 변수(Learning Rate, 학습 길이, Weight Interpolation)가 없음
- 위치: `chapters/12-model-specialization.qmd:729` (5.4 Replay 비율), `:1782-1790` (13.2 DAPT), `:2275-2290` (18.2 Hyperparameter 실험 후보), `:2113-2192` (Part 16 Pareto)
- 현재 내용: 망각 완화 수단으로 EWC, Replay, KL, LoRA, Merging, Gradient Surgery만 다룹니다. Learning Rate는 18.2절 표에 LoRA LR 후보로만 나오고, Epoch 수·Early Stopping·Warmup은 등장하지 않습니다.
- 문제·부족한 점: 실무에서 망각 정도를 가장 크게 바꾸는 것은 Learning Rate와 학습 토큰 수(이동 거리 $\|\theta-\theta_0\|$)입니다. 2.3절 수식에서도 손실 증가가 이동 거리의 제곱에 비례하므로 이 연결은 본문 수식만으로 설명할 수 있는데 빠져 있습니다. 또 가장 단순한 사후 보정인 Weight-space Interpolation(WiSE-FT, Wortsman et al. 2022: $\theta=(1-\alpha)\theta_0+\alpha\theta_{ft}$)이 없어서, Task Arithmetic 계수 $\lambda<1$로 단일 Task Vector를 줄이면 Pareto 곡선을 따라 움직일 수 있다는 점을 독자가 연결하지 못합니다.
- 보강 제안: Part 5 앞이나 Part 14에 "가장 먼저 조정할 것" 절을 추가합니다. 내용은 (1) LR과 학습 길이가 이동 거리를 정하고, 이동 거리가 망각을 정한다는 설명, (2) 일반 능력 Validation을 함께 보며 Early Stopping, (3) WiSE-FT 보간식과 "보간 계수 $\alpha$를 0→1로 움직이면 Part 16 그래프 위에 곡선이 그려진다"는 예시입니다. Part 16 시뮬레이터에 $\alpha$ 슬라이더를 추가해 보간 곡선과 기존 점들을 함께 보여 주면 좋습니다.
- 확신도: 높음 (WiSE-FT 논문 연도·내용)

#### [반영함] [상] [빠진 주제] LLM 특유의 망각: Safety Alignment, Chat Template, 지시 이행 능력
- 위치: `chapters/12-model-specialization.qmd:1765-1790` (13.1 목적 구분, 13.2 DAPT), `:1976-1991` (15.1 평가 Benchmark 구성)
- 현재 내용: 평가표에 "안전성: 별도 Safety Evaluation Set"이 한 줄 있고, DAPT는 Raw Corpus로 LM Objective를 계속 학습한다고만 설명합니다.
- 문제·부족한 점: (1) 무해한 데이터로 소량 Fine-tuning해도 Safety Alignment가 크게 무너진다는 결과(Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!", ICLR 2024)가 이 챕터의 주제와 정확히 맞는데 빠져 있습니다. (2) Instruct 모델에 Raw Corpus DAPT를 하면 Chat Template 준수와 지시 이행이 먼저 무너지는 현상, 그리고 그 대응책(Base 모델에 DAPT 후 Instruction Tuning을 다시 하거나, Chat Vector처럼 $\theta_{\text{instruct}}-\theta_{\text{base}}$를 DAPT 모델에 더하는 방법)이 없습니다. Chat Vector(Huang et al., 2023)는 Task Arithmetic의 대표적 실전 사례이고 비영어권 언어 적응에 쓰였으므로 한국어 독자에게 특히 유용합니다.
- 보강 제안: 13.2절 뒤에 "Instruct 모델을 전문화할 때"라는 절을 두고 Base→DAPT→SFT 경로와 Chat Vector 경로를 그림으로 비교합니다. 15.1절 표의 안전성 행에 Refusal Rate, Harmful Compliance Rate 같은 지표를 예시로 적고, Safety 데이터를 Replay에 넣어야 하는 이유를 5.2절 예시 목록(이미 "안전성 관련 데이터"가 있음)과 연결합니다.
- 확신도: 높음 (Qi et al. 2024), 중간 (Chat Vector 저자·연도)

#### [중] [설명 부족] 2.1절의 "Learning Rate가 작으면 1차항"과 2.3절의 2차항 논증이 단일 Step과 누적 이동을 섞음
- 위치: `chapters/12-model-specialization.qmd:205-217`, `:288-292`, `:294-319`
- 현재 내용: 한 번의 SGD Step $\theta'=\theta-\eta g_B$로 Taylor 전개를 하고, 2.3절에서는 2차항 $\frac{\eta^2}{2}g_B^\top H_Ag_B$로 큰 성능 저하를 설명합니다. 그림은 "파라미터 변화량 δ"를 축으로 씁니다.
- 문제·부족한 점: 단일 Step에서 $\eta^2$ 항은 매우 작으므로, 독자는 "그러면 망각은 무시할 만하지 않은가"라는 의문을 갖게 됩니다. 실제 망각은 수천 Step 동안 누적된 이동 $\delta=-\eta\sum_t g_B^{(t)}$에 대해 $\frac12\delta^\top H_A\delta$가 커지는 현상입니다. 그림의 δ가 누적 이동이라는 설명도 없습니다.
- 보강 제안: 2.3절에 "Fine-tuning 전체를 하나의 이동 $\delta=\theta_{\text{end}}-\theta_A^*$로 보면 $\Delta\mathcal L_A\approx g_A^\top\delta+\frac12\delta^\top H_A\delta$"라는 식을 추가하고, 그림의 x축이 이 누적 이동량이라고 밝힙니다. 이 식은 위 [상] 항목의 "LR·학습 길이가 망각을 정한다"는 논증의 근거가 됩니다.
- 확신도: 높음

#### [중] [설명 부족] Fisher-KL 2차 근사 유도의 중간 단계와 $F=-\mathbb E[\nabla^2\log p]$ 항등식이 생략됨
- 위치: `chapters/12-model-specialization.qmd:363-379` (3.2 Fisher Matrix와 KL Divergence의 관계)
- 현재 내용: 로그 확률 전개, $\mathbb E[s]=0$, $F=-\mathbb E[\nabla^2\log p]$를 차례로 나열한 뒤 "따라서" $D_{KL}\approx\frac12\delta^\top F\delta$라고 씁니다.
- 문제·부족한 점: 전개식을 KL 정의에 대입하는 단계($D_{KL}\approx-\mathbb E[s]^\top\delta-\frac12\delta^\top\mathbb E[H_{\log p}]\delta$)와, 왜 $\mathbb E[s]=0$인지($\sum_y\nabla p=\nabla\sum_y p=0$), 왜 $-\mathbb E[\nabla^2\log p]=\mathbb E[ss^\top]$인지($\nabla^2\log p=\frac{\nabla^2p}{p}-ss^\top$이고 첫 항의 기댓값이 0)가 빠져 있습니다. 두 항등식 모두 두세 줄이면 증명되므로 이 책의 "수식으로 확인한다"는 방침과 맞지 않습니다. 또 $H_{\log p}$라는 새 기호가 2장의 $H_A$(손실 Hessian)와 부호·대상이 다르다는 점도 표시되지 않습니다.
- 보강 제안: 접을 수 있는 callout으로 두 항등식의 증명을 추가하고, 대입 과정을 한 줄로 보여 줍니다. $H_{\log p}=-H_{\text{NLL}}$이라는 관계를 명시하면 위 [상] 항목(Hessian↔Fisher)과 자연스럽게 이어집니다.
- 확신도: 높음

#### [중] [설명 부족] Replay 비율 $\rho$(데이터 비율)와 `lambda_replay`(Loss 가중치)가 구분되지 않음
- 위치: `chapters/12-model-specialization.qmd:630-634` (5.1), `:696-729` (5.4 계산기), `:1856`, `:1889-1933` (14.2 `specialization_step`), `:1962-1964` (14.3)
- 현재 내용: 5.1절은 $\rho$를 Loss 가중치로, 5.4절 계산기는 "전체 학습 토큰 중 Replay 비율"로 씁니다. 14.2절 코드는 Domain Batch와 General Batch를 매 Step 하나씩 처리하며 `lambda_replay=0.2`를 곱하고, 14.3절은 "일반 데이터가 전체 Student 학습 토큰의 $\rho$"라고 가정합니다.
- 문제·부족한 점: 14.2절 코드에서 두 Batch 크기가 같다면 실제 일반 데이터 토큰 비율은 50%이고, 0.2는 Gradient 기여 비율만 줄입니다. 그래서 14.3절 연산량 식에 $\rho=0.2$를 넣으면 틀린 값이 나옵니다. 데이터 혼합 비율과 Loss 가중치는 평균 Gradient의 기댓값에서는 비슷해 보여도 연산량, Gradient 분산, 일반 데이터 노출량이 다릅니다. 18.3절이 "총 학습 토큰 고정 vs 전문 데이터 노출량 고정"을 구분하라고 강조하는 것과도 연결되는데 본문 코드가 이를 흐립니다.
- 보강 제안: 5.1절에 "혼합 방식 2가지: (a) Batch 안에 비율 $\rho$로 섞고 평균 Loss, (b) Batch를 따로 만들고 Loss에 가중치"를 표로 비교하고, (a)와 (b)가 Gradient 기댓값은 같게 만들 수 있지만 연산량이 다르다는 점을 씁니다. 14.2절 코드 아래에 "이 코드의 일반 데이터 토큰 비율은 General Batch 크기 / 전체 Batch 크기이며 `lambda_replay`와 다르다"는 설명을 추가하고, 14.3절 식의 $\rho$와 $N$(Student가 처리한 전체 토큰 수)을 정의합니다.
- 확신도: 높음

#### [중] [챕터 간 연결] LoRA 학습 파라미터 20M 가정이 본문 PEFT 설정과 맞지 않음
- 위치: `chapters/12-model-specialization.qmd:1093` (7.7 가정), `:1144-1179` (7.8 PEFT 코드), `:437` (3.3 표), `:1757` (12.5 Adapter 40MB)
- 현재 내용: "7B 모델, LoRA 학습 파라미터 20M"을 가정하고, 7.8절은 `Qwen/Qwen2.5-7B-Instruct`에 r=16, 7개 Projection 전체에 LoRA를 붙입니다.
- 문제·부족한 점: Qwen2.5-7B 구성(hidden 3584, intermediate 18944, 28 layers, KV head 4개 × head_dim 128)으로 계산하면 Layer당 $16\times[(3584+3584)\times2+(3584+512)\times2+(3584+18944)\times3]=1{,}441{,}792$, 28개 Layer 합계 약 40.4M입니다. 독자가 `print_trainable_parameters()`를 실행하면 본문 가정의 2배가 나와 혼란스럽습니다. 또 Qwen2.5-7B의 실제 파라미터 수는 약 7.6B입니다. 7.3절 계산기와 퀴즈 7번도 정사각 $d\times d$만 다루어 GQA의 K/V Projection이나 MLP처럼 직사각 행렬에서 $r(d_{in}+d_{out})$이 되는 일반식이 없습니다.
- 보강 제안: 7.3절에 일반식 $r(d_{in}+d_{out})$을 쓰고, 7.8절 코드 바로 뒤에 위 계산을 Worked Example로 넣습니다. 7.7절 가정을 40M(또는 q,v만 적용한 경우의 값)으로 맞추거나 "q_proj, v_proj에만 적용한 경우" 같은 조건을 밝힙니다. 12.5절의 Adapter 40MB도 같은 기준으로 맞춥니다.
- 확신도: 높음 (Qwen2.5-7B config 값은 중간~높음)

#### [중] [설명 부족] PCGrad 절에서 A·B의 역할이 Part 2와 반대로 바뀜
- 위치: `chapters/12-model-specialization.qmd:1467-1481` (11.1 PCGrad), `:1483-1528` (시뮬레이터), `:2596` (핵심 정리 표)
- 현재 내용: Part 2에서는 A가 기존 작업, B가 새 작업이었습니다. 11.1절 수식은 "$g_A$에서 $g_B$와 반대되는 성분을 제거"해 $g_A'$를 만듭니다. 바로 아래 시뮬레이터와 11.3절 코드는 새 Gradient를 기존 Gradient에 대해 투영합니다.
- 문제·부족한 점: 같은 기호를 이어서 읽는 독자는 "기존 작업의 Gradient를 수정한다"로 이해합니다. 지속학습 맥락에서는 새 Gradient를 수정해야 하므로 수식과 그림·코드가 서로 반대로 보입니다. 핵심 정리 표의 $g'=g-\frac{g^\top g_r}{\|g_r\|^2}g_r$에는 "$g^\top g_r<0$일 때만"이라는 조건도 빠져 있어, 항상 투영하는 것으로 오해할 수 있습니다. 원래 PCGrad가 여러 작업을 무작위 순서로 서로 투영한 뒤 합산한다는 절차도 한 줄로만 언급됩니다.
- 보강 제안: 11.1절은 MTL용 대칭 PCGrad를 $g_i, g_j$ 기호로 쓰고(무작위 순서 투영 후 $\sum_i g_i'$), 지속학습용 비대칭 투영은 $g_{\text{new}}, g_{\text{old}}$로 따로 씁니다. 핵심 정리 표에 조건부 투영($\min(0,\cdot)$)을 반영합니다.
- 확신도: 높음

#### [중] [사실 오류·오래된 정보 의심] Gradient Projection 코드는 DDP에서 Gradient가 동기화되지 않음
- 위치: `chapters/12-model-specialization.qmd:1554-1598` (11.3 PyTorch 구현), `:1600-1618` (11.4 분산 학습에서의 문제)
- 현재 내용: `torch.autograd.grad`로 `g_new`, `g_old`를 구하고 `p.grad`에 직접 넣습니다. 11.4절은 DDP에서 Global/Local Gradient를 고를 수 있다고 설명합니다.
- 문제·부족한 점: PyTorch DDP는 `.backward()`로 `.grad`에 누적될 때 실행되는 Hook으로 All-Reduce를 수행하므로, `torch.autograd.grad`를 쓰면 All-Reduce가 일어나지 않습니다(PyTorch 문서에 DDP가 `torch.autograd.grad()`와 함께 동작하지 않는다고 명시). 이 코드를 DDP로 감싸면 각 GPU가 Local Gradient로 서로 다른 업데이트를 하게 되어 파라미터가 조용히 어긋납니다. 11.4절이 "Global이냐 Local이냐"를 선택 문제로 다루지만, 이 코드에서는 선택 없이 Local로 고정되고 동기화조차 깨진다는 점이 빠져 있습니다. 또 Step당 Forward·Backward를 2번 하고 Gradient 2벌을 보관하는 비용(대략 연산 2배, Gradient 메모리 2배)도 정량화되지 않았습니다.
- 보강 제안: 11.4절에 "DDP를 쓸 때는 `model.no_sync()` 아래에서 `.backward()`로 각 Gradient를 구한 뒤 `dist.all_reduce`로 직접 평균을 내고 투영하거나, 투영 후 수동 All-Reduce를 해야 한다"는 구체적 절차를 추가합니다(6장 DDP Bucket·Hook 설명으로 역참조). 비용 비교(일반 Step 대비 연산·메모리)를 한 줄 표로 둡니다.
- 확신도: 높음

#### [중] [설명 부족] "LwF의 KL ≈ EWC Penalty" 동치가 입력 분포 차이를 무시함
- 위치: `chapters/12-model-specialization.qmd:739` (6.1 LwF), `:793-813` (6.4 EWC와 KL Regularization의 관계)
- 현재 내용: $D_{KL}(p_0\|p_\theta)\approx\frac12\sum_iF_i(\theta_i-\theta_{0,i})^2$이므로 "바로 EWC의 Regularization Term이다"라고 씁니다.
- 문제·부족한 점: Fisher는 어떤 입력 분포 $x$에서 기댓값을 내느냐에 따라 달라집니다. EWC의 $F$는 기존 작업 데이터에서, LwF의 KL은 새 작업 데이터(6.1절 설명대로)에서 계산됩니다. 따라서 두 항은 같은 형태일 뿐 서로 다른 행렬을 씁니다. 이 차이가 바로 11장 10.4절이 지적한 "새 Task 데이터에만 KL을 적용하면 일반 능력을 충분히 보존하지 못할 수 있다"의 원인인데, 12장에서는 이 연결이 드러나지 않습니다. 또 KL은 2차 근사가 아니라 정확한 출력 거리이므로 이동 거리가 커져도 유효하지만 EWC는 국소 근사라는 차이도 한 줄로 짚어야 합니다.
- 보강 제안: 6.4절에 "$F_{\mathcal D}=\mathbb E_{x\sim\mathcal D}[\cdot]$로 데이터 분포를 아래첨자에 표시"하고, EWC=$F_{\mathcal D_{old}}$, 새 데이터에 대한 LwF=$F_{\mathcal D_{new}}$, Replay 데이터에 대한 KL=$F_{\mathcal D_{old}}$라는 비교표를 추가합니다. 6.5절 끝의 "전문 데이터에는 Task Loss, Replay 데이터에는 KL" 전략의 근거로 연결합니다.
- 확신도: 높음

#### [중] [빠진 주제] EWC 실무 정보: 여러 작업의 누적, λ의 크기, LLM에서 Fisher 데이터 출처
- 위치: `chapters/12-model-specialization.qmd:443-620` (Part 4), `:616` (Empirical Fisher 설명), `:2290` (18.2)
- 현재 내용: 두 작업(A→B)만 다루고, 4.5절 코드는 batch_size=1 Empirical Fisher를 씁니다. 18.2절은 "Loss 정규화 방식에 따라 EWC Coefficient의 크기가 크게 달라진다"고만 씁니다.
- 문제·부족한 점: (1) 1.1절에서 Stage 1→2→3→4 시나리오를 제시했는데, 작업이 3개 이상일 때 Penalty를 작업마다 더하는지(원 논문), Online EWC처럼 Fisher를 지수 이동 평균으로 합치는지(Schwarz et al., Progress & Compress, 2018)가 없습니다. (2) Sequence 평균 Loss의 Gradient 제곱은 토큰 수에 반비례해 작아지므로 LLM에서 $F_i$ 값이 매우 작고, λ는 $10^3$~$10^6$ 범위까지 커지거나 Fisher를 평균·최댓값으로 정규화해야 합니다. 4.4절 Laplace 근사에서 Posterior Precision이 데이터 크기 $N$에 비례한다는 점을 쓰면 λ가 $N$을 흡수한다는 해석이 가능한데 이 연결이 없습니다. (3) LLM의 사전학습 데이터는 보통 접근할 수 없으므로 Fisher를 어떤 데이터로 계산할지(공개 일반 Corpus, 모델이 생성한 샘플)가 실무의 첫 질문인데 빠져 있습니다. (4) Empirical Fisher의 한계(Kunstner et al., 2019)와 True Fisher를 샘플링으로 구하는 코드(`y ~ Categorical(logits)`)가 설명만 있고 예시가 없습니다.
- 보강 제안: 4.6절 "EWC를 LLM에 적용할 때"를 추가해 (1)~(4)를 다룹니다. True Fisher 코드는 4.5절 코드에서 `labels`를 모델 샘플로 바꾸는 3~4줄 차이로 보여 줄 수 있습니다. Synaptic Intelligence, MAS 같은 다른 중요도 추정법은 이름과 한 줄 설명만 덧붙여도 충분합니다.
- 확신도: 높음 (Online EWC, Kunstner et al.), 중간 (λ의 구체적 범위)

#### [중] [빠진 주제] LoRA와 망각에 관한 실증 결과, $\alpha/r$ 스케일의 이유
- 위치: `chapters/12-model-specialization.qmd:939` (7.1 $\frac{\alpha}{r}BA$), `:1007-1025` (7.4 LoRA는 Catastrophic Forgetting을 해결하는가?)
- 현재 내용: LoRA가 망각을 보장하지 않는다는 원칙과 구조적 장점 목록이 있습니다. $\alpha/r$은 식에만 등장합니다.
- 문제·부족한 점: (1) "LoRA Learns Less and Forgets Less"(Biderman et al., 2024)는 LoRA가 Full Fine-tuning보다 망각이 적지만 목표 도메인 학습도 덜 된다는 점, 그리고 Full Fine-tuning의 가중치 변화가 일반적인 LoRA Rank보다 10~100배 높은 Rank를 가진다는 점을 보였습니다. 이 결과는 7.4절의 질문에 대한 직접적인 실증 답이고 Part 16의 가상 그래프(Full FT: 전문 87/보존 78, LoRA: 75/91)의 근거가 됩니다. (2) 왜 $\alpha/r$로 나누는지(Rank를 바꿔도 LR을 다시 튜닝하지 않도록 출력 크기를 맞추려는 의도)와, rsLoRA가 $\alpha/\sqrt r$을 제안한 이유가 없습니다. 18.2절에서 Rank를 8~64로 바꾸라고 하므로 이 스케일 설명이 필요합니다.
- 보강 제안: 7.4절에 Biderman et al. 결과를 2~3줄로 요약하고 Part 16 그래프의 가정과 연결합니다. 7.1절에 $\alpha/r$ 스케일 설명과 rsLoRA 한 줄을 추가합니다. 지속학습 맥락에서 이미 참고문헌에 있는 O-LoRA(직교 Subspace)를 본문에서 한 단락으로 설명하면 Part 11 Gradient Projection과도 연결됩니다.
- 확신도: 높음 (Biderman et al. 2024), 중간 (10~100배 수치)

#### [중] [빠진 주제] SFT 대비 RL·On-policy 데이터의 망각 차이 (11장 On-policy Distillation과 연결)
- 위치: `chapters/12-model-specialization.qmd:1773` (13.1 표 "작업 능력 향상: SFT, RL, Distillation"), `:785` (6.3 Reverse KL "Reference-policy Regularization")
- 현재 내용: RL은 표 한 칸과 Reverse KL 용도로만 등장합니다.
- 문제·부족한 점: 2025~2026년에 전문화의 주류는 RLVR(GRPO 계열)이고, 같은 성능 향상에서 RL이 SFT보다 망각이 적다는 결과들(예: "RL's Razor", Shenfeld et al. 2025; On-policy 데이터가 망각을 줄인다는 후속 연구)이 보고되었습니다. 핵심 직관은 "모델 자신의 분포에서 나온 데이터로 학습하면 기존 분포에서 KL 거리가 작게 이동한다"는 것이고, 이는 이 챕터의 Fisher·KL 관점과 11장의 On-policy Distillation으로 자연스럽게 설명됩니다. Self-Distillation Fine-tuning(정답 응답을 Base 모델이 자기 말투로 다시 쓰게 한 뒤 SFT)도 같은 원리의 간단한 실무 기법입니다.
- 보강 제안: Part 6 끝이나 Part 13에 "학습 데이터의 분포가 망각을 정한다" 절을 추가합니다. Off-policy SFT 데이터 vs On-policy 데이터 vs RL의 KL 이동량을 비교하는 개념도와 11장 On-policy Distillation 절로의 역참조를 둡니다.
- 확신도: 중간 (논문 이름·연도), 높음 (On-policy 데이터가 KL 이동을 줄인다는 일반 원리)

#### [중] [설명 부족] Model Merging이 같은 Base에서만 되는 이유와 2차항 $H$의 정체가 불명확함
- 위치: `chapters/12-model-specialization.qmd:1210-1228` (8.2 왜 이런 것이 가능한가?)
- 현재 내용: 함수의 1차 전개 $f_{\theta_0}+J\tau$를 쓰고, "2차항에는 $\tau_1^\top H\tau_2$ 상호작용이 존재한다"고 한 뒤, 같은 Base Checkpoint에서 출발해야 한다고 결론 냅니다.
- 문제·부족한 점: (1) 여기의 $H$는 함수 $f$의 2차 도함수인데, 2장에서 $H_A$는 손실의 Hessian이었으므로 독자가 같은 것으로 오해합니다. 출력이 벡터이므로 사실은 출력 차원마다 Hessian이 있다는 점도 숨겨져 있습니다. (2) 다른 초기화에서 학습한 모델을 평균하면 안 되는 근본 이유인 Permutation Symmetry(뉴런 순서를 바꿔도 같은 함수)와, 같은 사전학습 모델에서 Fine-tuning한 모델들은 같은 Loss Basin 안에 있어 선형 보간 경로에서 손실이 크게 오르지 않는다는 Linear Mode Connectivity 개념이 없습니다. Model Soup이 동작하는 이유도 바로 이것입니다.
- 보강 제안: 8.2절에서 $H$를 $\nabla^2_\theta f$로 명시하고 손실 Hessian과 구별합니다. "같은 Base가 필요한 이유" 절을 추가해 Permutation Symmetry를 2개 뉴런 예시로 보여 주고, Linear Mode Connectivity를 "두 모델 사이를 보간했을 때 손실 곡선" 그림(장벽이 있는 경우/없는 경우)으로 설명합니다. Task Arithmetic in the Tangent Space(Ortiz-Jimenez et al., 2023)의 Weight Disentanglement는 참고문헌으로 덧붙일 수 있습니다.
- 확신도: 높음

#### [중] [빠진 주제] Fisher Merging·SLERP 설명 없음, LoRA Adapter끼리 병합할 때의 함정
- 위치: `chapters/12-model-specialization.qmd:1446-1459` (10.3 Model Merging 방법 비교), `:2373` (참고문헌)
- 현재 내용: 비교표에 SLERP("구면 선형 보간")와 Fisher Merging("중요도 기반 가중 평균")이 한 줄씩 있지만 본문 설명·수식이 없습니다.
- 문제·부족한 점: (1) Fisher Merging $\theta=\frac{\sum_iF_i\odot\theta_i}{\sum_iF_i}$(Matena & Raffel, 2022)는 Part 3~4에서 공들여 설명한 Fisher를 Merging에 그대로 재사용하는 방법이라 챕터 내부 연결 효과가 큰데 빠져 있습니다. (2) SLERP는 MergeKit에서 가장 많이 쓰이는 두 모델 병합법인데 공식과 "왜 선형 보간 대신 구면 보간을 쓰는가(Norm 보존)"가 없습니다. (3) 이 챕터는 LoRA를 중심으로 다루므로, LoRA Adapter를 병합할 때 $A$와 $B$를 따로 평균하면 $\bar B\bar A\ne\frac1n\sum B_iA_i$가 되어 교차항이 생긴다는 함정이 중요합니다. PEFT `add_weighted_adapter`의 `combination_type`(linear, cat, svd, ties, dare_ties 등)이 이 차이를 다룹니다.
- 보강 제안: 10.4절 "Fisher Merging과 SLERP"를 추가해 두 공식을 쓰고, Fisher Merging은 3.3절 Diagonal Fisher 계산 코드를 재사용하는 예시를 둡니다. 10.5절 "LoRA Adapter 병합"에서 교차항을 2×2 예시로 보여 주고, $\Delta W_i=B_iA_i$를 먼저 계산해 Task Vector로 다루거나 Concat(Rank 합)하는 방법을 설명합니다.
- 확신도: 높음 (교차항 수학), 중간 (PEFT 옵션 이름의 최신 목록)

#### [중] [사실 오류·오래된 정보 의심] DARE의 적용 조건과 DARE-TIES 결합 코드가 표준 방식과 다름
- 위치: `chapters/12-model-specialization.qmd:1347-1371` (10.1), `:1432-1444` (DARE와 TIES 결합 코드)
- 현재 내용: DARE의 기댓값 보존과 분산 증가를 설명하고, `dare(drop_rate=0.5)`를 적용한 뒤 `ties_merge(density=0.5)`를 다시 적용하는 코드를 보여 줍니다.
- 문제·부족한 점: (1) DARE 논문(Yu et al., 2023)의 핵심 주장은 SFT로 생긴 Delta가 매우 작아서(절댓값이 대략 0.005 이하) 90~99%를 버려도 성능이 유지된다는 것이고, Delta가 큰 경우(Continued Pre-training 등)에는 잘 동작하지 않는다는 점도 함께 보고되었습니다. 본문은 "변화량의 중복성 활용"이라고만 해서 언제 쓸 수 있는지 판단할 근거가 없습니다. 10.1절의 분산 식 $\frac{p}{1-p}\tau_i^2$도 $\tau_i$가 작을 때 절대 분산이 작다는 해석으로 이어 주면 이 조건이 설명됩니다. (2) MergeKit 등의 DARE-TIES는 TIES의 Magnitude Trim 단계를 DARE의 Random Drop으로 대체하고 Sign Election·Disjoint Merge를 하는 방식입니다. 본문 코드처럼 DARE 후 다시 Top-k Trim을 하면 50% Drop된 벡터에서 상위 50%를 고르므로 Trim이 거의 아무 일도 하지 않거나, density를 다르게 주면 이중 희소화가 되어 표준 방법과 다른 결과가 나옵니다.
- 보강 제안: 10.1절에 DARE의 적용 조건(작은 SFT Delta)과 실패 조건을 추가합니다. 결합 코드를 `ties_merge`에 `trim` 함수를 주입하는 구조로 바꾸거나, 최소한 "표준 DARE-TIES는 Trim을 DARE로 대체한다"는 주석을 본문 설명으로 넣습니다.
- 확신도: 중간 (DARE 논문의 수치 범위), 높음 (MergeKit DARE-TIES 구성)

#### [중] [설명 부족] Adapter Routing: Router를 어떻게 학습하는지, 초기 Router Gradient가 0이 되는 문제
- 위치: `chapters/12-model-specialization.qmd:1626-1640` (12.1), `:1665-1681` (12.3 Router Gradient), `:1685-1733` (12.4 구현)
- 현재 내용: 12.1절 그림은 Request 단위 Router가 Adapter를 고르는 구조인데, 12.4절 구현은 Layer마다 Token 단위 Soft Router를 둡니다. Router Gradient 식을 유도합니다.
- 문제·부족한 점: (1) 12.1절처럼 Adapter를 독립적으로 학습한 뒤 Request를 고르는 Router는 어떤 데이터로 어떻게 만드는지(도메인 분류기, Embedding 유사도, 소형 LLM 분류 등)가 없습니다. 실무에서 가장 흔한 형태인데 비어 있습니다. (2) 12.4절 코드는 $B=0$으로 초기화하므로 모든 Adapter 출력 $a_i=0$이고, 12.3절 식에 따라 $\partial\mathcal L/\partial r_j=\pi_j\langle\nabla_y\mathcal L, a_j-\bar a\rangle=0$입니다. 즉 학습 초반에는 Router가 전혀 학습되지 않고, 이후에도 Load Balancing 없이 한 Adapter로 쏠리는 Collapse가 일어날 수 있습니다. 9장의 Load Balancing Loss와 바로 연결되는 지점인데 언급이 없습니다. (3) 7.5절과 달리 $\alpha/r$ 스케일과 Kaiming 초기화가 빠져 있어 두 구현이 왜 다른지 설명이 필요합니다.
- 보강 제안: 12.3절 끝에 "$B=0$ 초기화에서 Router Gradient가 0"임을 본문 식으로 직접 보여 주는 짧은 문단을 추가하고, 대응책(Adapter를 먼저 학습한 뒤 Router 학습, 9장 Auxiliary Loss 적용)을 씁니다. 12.1절에는 Request 단위 Router 구현 방법 2~3가지를 표로 정리합니다(LoRAHub, X-LoRA, LoraRetriever 같은 연구는 참고문헌으로).
- 확신도: 높음 (Gradient 0 계산), 중간 (연구 이름)

#### [중] [사실 오류·오래된 정보 의심] 평가 Benchmark 목록이 2026년 말 기준으로 포화·노후화됨
- 위치: `chapters/12-model-specialization.qmd:1976-1991` (15.1 평가 Benchmark 구성)
- 현재 내용: MMLU, HellaSwag, ARC, GSM8K, HumanEval, MBPP, LongBench, IFEval을 대표 Benchmark로 제시합니다.
- 문제·부족한 점: MMLU, HellaSwag, ARC, GSM8K, HumanEval은 7B급 최신 모델에서도 대부분 포화되어 망각 측정의 민감도가 낮고 Contamination 위험이 큽니다. 또 표에는 Log-likelihood 기반 객관식 평가와 생성 기반 평가의 차이가 없는데, Fine-tuning 후 망각은 객관식 정답률보다 생성 형식·지시 이행·대화 품질에서 먼저 나타나는 경우가 많습니다. LLM-as-a-Judge 기반 대화 평가(Arena-Hard, MT-Bench 계열)도 빠져 있습니다.
- 보강 제안: 표에 "포화 여부" 열을 두거나, 대안으로 MMLU-Pro, GPQA, MATH-500/AIME, LiveCodeBench, IFEval/IFBench, RULER(장문), KMMLU와 HAE-RAE 계열(한국어)을 제시합니다. "객관식 Log-likelihood vs 생성 평가" 비교 문단을 추가하고, Chat Template을 적용해서 평가해야 한다는 점을 씁니다.
- 확신도: 중간 (어떤 Benchmark가 2026년 말 표준인지는 변동이 큼), 높음 (MMLU·GSM8K·HumanEval 포화)

#### [중] [예시·그림·시뮬레이터·실습 보강] 2차원 Toy 문제로 망각과 EWC를 직접 재현하는 시뮬레이터
- 위치: `chapters/12-model-specialization.qmd:97-137` (1.2 Loss Landscape 그림), `:477-518` (4.3 EWC 시뮬레이터), `:2312-2317` (Level 1 체크리스트)
- 현재 내용: 1.2절 그림은 정적인 등고선과 화살표이고, 4.3절 시뮬레이터는 1차원 닫힌 해 $\theta^*=1/(1+\lambda F)$만 보여 줍니다.
- 문제·부족한 점: Part 1~4의 핵심 주장(곡률이 높은 방향으로 움직이면 망각이 크다, EWC는 곡률이 큰 방향만 붙잡는다, L2-SP는 모든 방향을 똑같이 붙잡는다)을 한 화면에서 확인할 수 있는 장치가 없습니다. 4.3절은 $\mathcal L_B$의 곡률을 1로 고정해 "EWC가 $\mathcal L_B$ 곡률과의 비율로 균형을 정한다"는 일반식 $\theta^*=\frac{h_B}{h_B+\lambda F}$도 보이지 않습니다.
- 보강 제안: 1.2절 등고선 그림을 재사용해 두 2차 손실 $\mathcal L_A$(비등방성, 예: 곡률 1과 9), $\mathcal L_B$를 두고, 방법 선택(Plain/L2-SP/EWC/Replay) + λ 슬라이더 + Step 수 슬라이더로 Gradient Descent 궤적을 그리는 시뮬레이터를 추가합니다. 카드로 최종 $\mathcal L_A$, $\mathcal L_B$를 표시하면 Part 16의 Pareto 개념까지 미리 보여 줄 수 있습니다. 순수 JS로 몇십 줄이면 구현됩니다.
- 확신도: 해당 없음

#### [중] [예시·그림·시뮬레이터·실습 보강] Gradient Cosine을 실제 LLM에서 측정하는 방법이 없음
- 위치: `chapters/12-model-specialization.qmd:229-276` (2.2 Gradient Cosine Similarity), `:2218-2219` (Part 17 단계 05), `:2316`, `:2269` (`analysis/gradient_cosine.py`)
- 현재 내용: 2.2절은 2차원 벡터의 각도 슬라이더만 있고, Part 17과 실습 체크리스트는 "Gradient Cosine Similarity 계산", "어떤 Layer와 작업에서 충돌하는지 분석"을 요구합니다.
- 문제·부족한 점: 수십억 차원에서 Mini-batch Gradient의 Cosine은 노이즈 때문에 0 근처에 몰리는 경향이 있어, 몇 개 Batch를 평균해야 하는지, Layer별로 나눠 봐야 하는지, Adam을 쓰는 경우 원시 Gradient와 실제 업데이트 방향 중 무엇을 봐야 하는지 같은 실무 판단이 필요합니다. 본문에 코드도 지침도 없어 체크리스트 항목을 수행할 수 없습니다.
- 보강 제안: 11.3절 코드의 `dot`, `norm_sq` 계산을 재사용해 Layer별 Cosine을 계산하는 짧은 함수와, "Batch $k$개 평균 Gradient를 쓴다", "Layer별 Heatmap으로 본다"는 지침을 2.2절이나 Part 17에 추가합니다. 예상 결과 그림(가상 데이터, Layer별 Cosine Heatmap)을 함께 두면 좋습니다.
- 확신도: 중간 (고차원 Cosine 노이즈 정도는 설정에 따라 다름)

#### [하] [빠진 주제] Multi-LoRA Serving 커널과 LoRA 병합 배포
- 위치: `chapters/12-model-specialization.qmd:1735-1761` (12.5 Serving 관점에서의 Multi-LoRA)
- 현재 내용: "Continuous Batching + Multi-LoRA Kernel, 공유 Base GEMM + 요청별 Low-rank 연산"이라는 그림과 메모리 계산이 있습니다. 4장은 Prefix Cache 절(`chapters/04-model-serving.qmd:984`)에서 LoRA adapter를 한 줄 언급합니다.
- 문제·부족한 점: 요청마다 다른 Adapter를 한 Batch에서 처리하는 방법(Punica의 SGMV/BGMV, S-LoRA의 Unified Paging, vLLM의 `--enable-lora`, `max_loras`)이 이름도 없고, Adapter 하나만 쓰는 경우 $W_0+sBA$를 미리 병합해 추가 지연을 없애는 선택지도 빠져 있습니다. QLoRA Adapter를 4-bit Base에 병합할 때 재양자화 오차가 생긴다는 점도 실무에서 자주 문제가 됩니다.
- 보강 제안: 12.5절에 "병합 배포 vs 비병합 Multi-LoRA" 비교표(지연, 메모리, Adapter 수)와 Grouped GEMM 형태의 SGMV 개념도를 추가하고, 4장 Continuous Batching 절로 역참조합니다.
- 확신도: 높음 (Punica, S-LoRA 존재), 중간 (vLLM 옵션 이름의 최신 상태)

#### [하] [빠진 주제] DAPT 실무 지침: LR Re-warming, Replay 비율 근거, Tokenizer 확장
- 위치: `chapters/12-model-specialization.qmd:1782-1790` (13.2 DAPT), `:729` (Replay 20%)
- 현재 내용: DAPT 목적식과 TAPT 한 줄 설명만 있습니다. 5.4절은 Replay 20%를 "시작하기 좋은 실험 후보"라고 씁니다.
- 문제·부족한 점: Continued Pre-training에서는 LR을 다시 Warmup하고 다시 Decay하는 스케줄과 소량 Replay가 망각을 크게 줄인다는 실증 결과(Ibrahim et al., "Simple and Scalable Strategies to Continually Pre-train Large Language Models", 2024; 분포 변화가 약하면 약 5%, 언어가 바뀔 정도로 강하면 약 25% Replay)가 Replay 비율 선택의 근거가 될 수 있습니다. 한국어·전문 용어 적응에서 Tokenizer 확장과 새 Embedding 초기화도 자주 마주치는 문제입니다.
- 보강 제안: 13.2절에 LR 스케줄 그림(Re-warm → Re-decay)과 위 실증 수치, Tokenizer 확장 한 단락을 추가하고, 5.4절의 20% 문장에서 이 결과를 참조합니다.
- 확신도: 중간 (논문 수치)

#### [하] [챕터 간 연결] Temperature·Task Vector 기호가 11장과 충돌함
- 위치: `chapters/12-model-specialization.qmd:759-775` (6.2 $T$), `:1202` (8.1 $\tau_i$)
- 현재 내용: 12장은 Temperature를 $T$로, Task Vector를 $\tau$로 씁니다. 11장은 Temperature를 $\tau$로 씁니다(`chapters/11-knowledge-distillation.qmd:160`, `:534`).
- 문제·부족한 점: 11장에서 바로 넘어온 독자는 6.2절의 $T^2$와 8장의 $\tau$를 오독할 수 있습니다. 또 6.2절은 $T^2$를 곱하는 이유를 설명하지 않고 결과 Gradient만 보여 주는데, 이유는 11장 Part 3(`:552-653`)에 있으므로 역참조가 필요합니다. 15.3절의 Accuracy Matrix $R_{i,j}$와 15.2절의 보존율 $R_i$, $R_{\text{general}}$도 같은 문자 $R$을 다른 뜻으로 씁니다.
- 보강 제안: 6.2절 첫머리에 "11장의 $\tau$와 같은 Temperature이며, 이 장에서는 $\tau$를 Task Vector에 쓰므로 $T$로 표기한다"는 문장과 11장 $\tau^2$ 보정 절로의 역참조를 넣습니다. 15장의 Accuracy Matrix는 $A_{i,j}$ 등으로 바꾸는 것을 검토합니다.
- 확신도: 높음

#### [하] [사실 오류·오래된 정보 의심] PEFT 예제 코드의 `torch_dtype` 인자와 모델 선택이 오래됨
- 위치: `chapters/12-model-specialization.qmd:1144-1158` (7.8 Hugging Face PEFT 구현)
- 현재 내용: `model_id = "Qwen/Qwen2.5-7B-Instruct"`, `from_pretrained(..., torch_dtype=torch.bfloat16)`을 씁니다.
- 문제·부족한 점: transformers는 2025년 중반 버전부터 `torch_dtype`을 `dtype`으로 바꾸고 기존 이름을 Deprecated로 처리했습니다. 2026년 말 기준 최신 버전에서는 경고가 나오거나 제거되었을 수 있습니다. 예제 모델도 Qwen3 계열 등 후속 모델이 표준이 된 상태입니다. 19.5절에 "최신 API 검증까지 수행한 것은 아니다"라는 문구가 있지만, 본문 실습 코드는 독자가 그대로 실행하므로 영향이 큽니다.
- 보강 제안: `dtype=`로 바꾸고, 예제 모델을 최신 소형 모델로 바꾸거나 "Qwen2.5-7B 기준" 버전 고정 문구(`transformers==x.y`, `peft==x.y`)를 둡니다. 모델을 바꾸면 위 20M/40M 항목의 계산도 함께 갱신합니다.
- 확신도: 중간

#### [하] [설명 부족] QLoRA 구성 요소의 수치 근거가 없음
- 위치: `chapters/12-model-specialization.qmd:1073-1089` (7.6 QLoRA), `:1103` (7.7 계산의 `0.5 * P`)
- 현재 내용: NF4, Double Quantization, Paged Optimizer를 표로 한 줄씩 설명하고, 메모리 계산은 이상적인 0.5 bytes/param을 씁니다.
- 문제·부족한 점: NF4가 "정규분포에 적합"하다는 말의 의미(정규분포의 분위수에 맞춘 16개 값), Block 크기 64마다 Scale을 두어 생기는 메타데이터 오버헤드(FP32 Scale 기준 약 0.5 bit/param), Double Quantization이 이를 약 0.127 bit/param으로 줄인다는 QLoRA 논문의 계산이 없어 "Double Quantization이 왜 필요한가"에 답하지 못합니다. 1장 Roofline과 연결해 Dequantization이 Memory-bound GEMV에서는 이득, Compute-bound 학습 GEMM에서는 오버헤드라는 설명도 한 줄만 있습니다.
- 보강 제안: 7.6절에 "4-bit Weight + Block Scale" 메모리 Worked Example(7B 기준 Scale 메타데이터 크기, Double Quantization 전후)을 추가하고, NF4 값 16개를 정규분포 위에 표시한 그림을 둡니다.
- 확신도: 높음 (QLoRA 논문의 0.5 → 0.127 bit 계산)

#### [하] [예시·그림·시뮬레이터·실습 보강] BWT와 Average Forgetting의 차이가 예시에서 드러나지 않음
- 위치: `chapters/12-model-specialization.qmd:2050-2099` (15.3 BWT, 15.4 Average Forgetting)
- 현재 내용: Accuracy Matrix 예시는 모든 열에서 성능이 단조 감소합니다. 15.4절은 "BWT는 처음 학습 직후와, Forgetting은 최고 성능과 비교한다"고 설명합니다.
- 문제·부족한 점: 예시 행렬에서는 최고 성능이 항상 대각 원소이므로 Average Forgetting = −BWT = 8.3이 되어 두 지표의 차이를 확인할 수 없습니다. Forward Transfer(새 작업을 배우기 전에 이미 얼마나 잘하는가) 지표도 Continual Learning 평가의 3대 지표 중 하나인데 빠져 있습니다.
- 보강 제안: 행렬 한 칸을 바꿔(예: Task C 학습 후 A가 92로 오른 뒤 최종 75) 두 지표가 갈라지는 예시를 두고, 셀을 편집할 수 있는 작은 시뮬레이터로 BWT, Forgetting, FWT를 함께 계산합니다. 퀴즈에 이 계산 문항을 하나 추가하면 15.4절 이해를 확인할 수 있습니다.
- 확신도: 해당 없음

## Chapter 13 보강 분석

### 요약

- 이 챕터는 "Agent를 늘리면 왜 좋아지거나 나빠지는가"를 정량적으로 판단하게 해 주는 부분이 가장 약합니다. Amdahl 식과 통신 횟수 표는 있지만 Agent 수에 비례하는 조정 비용, 단일 Agent로 충분한 경우의 판단 기준, 업계에서 보고된 Token 사용량 근거가 빠져 있습니다.
- 비용 모델이 Prefix Cache를 제외한 채 $O(T^2)$ 누적 입력량과 고정 입력량 계산기를 제시해서, 4장에서 배운 Prefix Caching과 Compaction 사이의 실제 Trade-off를 독자가 놓치게 됩니다.
- 2026년 말 기준으로 사실상 표준이 된 MCP·A2A, 그리고 Prompt Injection을 중심으로 한 보안 설계가 표 한두 개 수준으로만 다뤄집니다.
- MARL 절은 CTDE가 왜 필요한지(Non-stationarity)를 설명하지 않고, 평가 절은 확률적인 Agent 실행을 평가할 때 필요한 pass^k와 통계적 신뢰 구간을 다루지 않습니다.
- 프레임워크 절은 AutoGen 보관 상태를 언급하면서도 학습 순서·비교표·체크리스트·참고 자료에서 여전히 AutoGen을 주요 도구로 두고 있고, 0장에서 공부하라고 한 CrewAI는 다루지 않습니다.

### 발견 사항

#### [반영함] [상] [빠진 주제] Multi-Agent를 쓰지 말아야 할 때의 판단 기준과 업계 근거가 없음
- 위치: `chapters/13-multi-agent-systems.qmd:319-394` Part 3, `chapters/13-multi-agent-systems.qmd:2230-2246` 15.3 공정한 Ablation Study, `chapters/13-multi-agent-systems.qmd:2437-2448` 17.2
- 현재 내용: Multi-Agent의 정의와 구조를 설명한 뒤 곧바로 여섯 가지 Orchestration 구조로 넘어갑니다. 단일 Agent와의 비교는 15.3에서 "실험 B가 중요하다"는 형태로만 나옵니다.
- 문제·부족한 점: 독자가 가장 먼저 내려야 하는 결정은 "이 문제를 Multi-Agent로 풀어야 하는가"인데, 판단 기준이 본문 어디에도 정리되어 있지 않습니다. 2025년에 업계에서 공개된 대표적인 근거도 빠져 있습니다. Anthropic의 "How we built our multi-agent research system"(2025-06)은 Multi-Agent 연구 시스템이 일반 Chat보다 약 15배 많은 Token을 쓰며, BrowseComp 평가에서 성능 차이의 약 80%를 Token 사용량 하나로 설명할 수 있었다고 보고했습니다. 이 수치는 15.3의 "실험 B가 중요하다"는 주장을 직접 뒷받침합니다. 반대로 Cognition의 "Don't Build Multi-Agents"(2025-06)는 하위 Agent들이 서로의 암묵적 결정을 모른 채 일하면 결과가 충돌한다는 이유로, 쓰기 작업에서는 Context를 공유하는 단일 스레드 Agent를 권했습니다.
- 보강 제안: Part 3 끝이나 Part 4 앞에 "Single-Agent vs Multi-Agent 판단 기준" 절을 추가합니다. 내용은 다음과 같습니다. (1) 병렬화할 수 있고 서로 독립적인 하위 작업이 많은 읽기·탐색 작업(조사, 검색)은 Multi-Agent의 이득이 큽니다. (2) 결정이 서로 강하게 얽힌 쓰기 작업(하나의 코드베이스 수정)은 Context 공유 비용과 충돌 비용이 이득보다 클 수 있습니다. (3) 이득의 상당 부분이 "더 많은 Token"에서 온다는 보고가 있습니다. 두 글을 17.4 실무 학습 자료에 함께 넣고, 15.3에서 다시 참조합니다.
- 확신도: 중간 (두 글이 존재하고 주장의 방향이 이렇다는 점은 높음, 15배·80% 수치는 중간)

#### [반영함] [상] [설명 부족] Prefix Cache를 제외한 비용 모델이 실제 비용 구조를 왜곡함
- 위치: `chapters/13-multi-agent-systems.qmd:1156-1207` 9.3 Context Explosion, `chapters/13-multi-agent-systems.qmd:1220-1226` 9.4, `chapters/13-multi-agent-systems.qmd:1890-1925` 13.1 Agent 시스템의 전체 비용
- 현재 내용: 9.3은 누적 입력량이 $O(T^2)$로 늘어난다고 설명하고, 시뮬레이터 주석에서 "Prefix Cache 효과는 제외한다"고 밝힙니다. 13.1 계산기는 호출마다 Input Token이 고정이라고 가정하고 Cached Input을 다루지 않습니다.
- 문제·부족한 점: History를 뒤에 덧붙이기만 하는 Agent Loop는 매 호출의 앞부분이 직전 호출과 같으므로, 4장 6.5절의 Prefix Caching이 적용되면 새로 Prefill하는 양은 Step당 약 $m$ Token뿐입니다. 그러면 연산 기준 누적 Prefill은 $O(T)$에 가깝고, API 과금도 Cached Input 단가(보통 일반 입력 단가의 일부)로 크게 줄어듭니다. 반대로 9.4의 Compaction이나 Pruning으로 앞부분을 고쳐 쓰면 Prefix가 바뀌어 Cache가 깨집니다. 즉 "관리된 Context"가 항상 싸다는 9.3 시뮬레이터의 결론은 Cache를 고려하면 뒤집힐 수 있는데, 본문은 이 Trade-off를 설명하지 않습니다. 또 13.1 계산기는 9.3에서 설명한 Context 증가를 반영하지 않아 두 절의 비용 모델이 서로 맞지 않습니다.
- 보강 제안: (1) 9.3에 "Cache 적용 시"를 세 번째 계열로 추가합니다. 비용을 $c_{\text{cached}}\cdot(\text{재사용 Prefix}) + c_{\text{in}}\cdot(\text{새 Token})$으로 나누고, Compaction을 하면 그 Step에서 Cache가 무효화된다는 규칙을 넣습니다. (2) Decode 단계의 Attention 비용과 KV Cache 메모리는 Cache가 있어도 Context 길이에 비례해 늘어난다는 점을 함께 적어서, "Cache가 있으니 길어도 된다"는 반대 방향의 오해도 막습니다. (3) 13.1 계산기에 "Cache Hit 비율"과 "Cached Input 단가" 입력을 추가하고, 호출당 Input Token을 9.3의 $C_0+tm$ 모델과 연결합니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] 14.5 Security가 Prompt Injection의 구조와 방어 설계를 다루지 않음
- 위치: `chapters/13-multi-agent-systems.qmd:2147-2165` 14.5 Security와 Permission Boundary, `chapters/13-multi-agent-systems.qmd:2083` 14.2 표의 Security Failure 행
- 현재 내용: "Agent는 읽은 문서에서 악성 지시를 접할 수 있다", 권한 5단계 표, 승인 정책과 Git Worktree 권고가 전부입니다.
- 문제·부족한 점: Indirect Prompt Injection이 왜 LLM 내부에서 막기 어려운지(지시와 데이터가 같은 Token 흐름에 섞임)를 설명하지 않습니다. Multi-Agent 특유의 위험, 즉 한 Agent가 오염된 문서를 읽고 만든 메시지를 다른 Agent가 신뢰된 지시로 받아들이는 전파 경로도 다루지 않습니다. 2025년에 널리 쓰이게 된 "Lethal Trifecta"(비공개 데이터 접근, 신뢰할 수 없는 콘텐츠 노출, 외부로 내보내는 통신 수단이 한 Agent에 모이면 데이터 유출이 가능하다는 Simon Willison의 정리), MCP Tool 설명에 지시를 숨기는 Tool Poisoning, Confused Deputy 문제도 빠져 있습니다.
- 보강 제안: 14.5를 확장해 (1) 공격 경로 다이어그램(웹페이지 → Research Agent → 메시지 → Coding Agent → Tool 실행), (2) Lethal Trifecta 표와 "세 조건 중 하나를 끊는" 설계 원칙, (3) Agent 간 메시지도 신뢰할 수 없는 입력으로 다루는 규칙(7.2 메시지 스키마에 출처·신뢰 수준 필드 추가), (4) Dual LLM 패턴과 CaMeL(Google DeepMind, 2025)처럼 제어 흐름과 데이터 흐름을 분리하는 방어, (5) Sandbox의 네트워크 Egress 제한을 추가합니다.
- 확신도: 높음 (Lethal Trifecta, Tool Poisoning, CaMeL이 존재한다는 점), 중간 (각 발표 시점의 세부)

#### [반영함] [상] [빠진 주제] MCP와 A2A가 표 한 개로만 다뤄짐
- 위치: `chapters/13-multi-agent-systems.qmd:962-980` 7.3 MCP와 A2A
- 현재 내용: 프로토콜 4개를 "주된 목적" 한 줄씩으로 비교하고, 서로 다른 계층을 담당한다는 다이어그램과 공식 링크를 둡니다.
- 문제·부족한 점: 2026년 말 기준으로 MCP는 Agent와 Tool을 연결하는 사실상 표준이고, 16.2와 14.1(Tool Gateway에 MCP 표기)에서도 MCP를 쓰라고 하는데 독자는 MCP가 실제로 무엇을 주고받는지 알 수 없습니다. 2.3의 Tool Calling 원리와 MCP의 관계(MCP Server가 노출한 Tool 목록이 결국 Tool Schema로 Context에 들어간다는 점)도 연결되지 않습니다.
- 보강 제안: 7.3에 다음 내용을 추가합니다. MCP: Host·Client·Server 구조, JSON-RPC 2.0 메시지, Server가 제공하는 Tools·Resources·Prompts, Client가 제공하는 Sampling·Roots·Elicitation, stdio와 Streamable HTTP Transport(2025-03 사양에서 기존 HTTP+SSE를 대체), OAuth 기반 인가. `tools/list` → `tools/call` 요청·응답 JSON 예시 하나. A2A: Agent Card로 능력을 공개하고, Task 단위로 상태(submitted, working, input-required, completed 등)를 주고받으며, 결과를 Artifact로 반환하는 구조와 Streaming 방식. 거버넌스도 한 줄 적습니다(A2A는 2025년 Linux Foundation에 이관, MCP는 2025년 말 Linux Foundation 산하 Agentic AI Foundation에 기증). 마지막으로 Tool이 많아질 때 Tool Schema가 Context를 차지하는 문제를 9.1 그래프와 9.4 Progressive Disclosure에 연결합니다.
- 확신도: 중간 (기본 구조는 높음, 사양 버전 날짜와 재단 이관 시점은 중간)

#### [반영함] [상] [설명 부족] Agent 수에 비례하는 조정 비용이 빠져 "Agent를 늘리면 오히려 느려지는" 현상을 정량적으로 설명하지 못함
- 위치: `chapters/13-multi-agent-systems.qmd:647-676` 5.2 Amdahl's Law와 시뮬레이터, `chapters/13-multi-agent-systems.qmd:862-907` 7.1
- 현재 내용: $S(P)=1/((1-f)+f/P)$와 시뮬레이터를 보여 주고 "Agent 호출 비용, 통신 오버헤드 ... 는 제외한 이상적인 계산"이라고 적습니다.
- 문제·부족한 점: 이 식으로는 Speedup이 $P$에 대해 단조 증가하므로, 0장 829행과 이 챕터가 반복해서 강조하는 "Agent 수를 늘렸는데 성능이 떨어질 수 있다"는 현상이 식에서 드러나지 않습니다. Supervisor가 $P$개의 결과를 읽고 종합하는 비용은 $P$에 비례해 늘어나므로, 이것을 넣어야 최적 Agent 수가 생깁니다.
- 보강 제안: 정규화한 실행 시간을 $T(P)=(1-f)+f/P+cP$로 두고($c$: Agent 하나를 추가할 때 늘어나는 Dispatch·종합·통신 비용 비율), $dT/dP=0$에서 $P^*=\sqrt{f/c}$를 유도합니다. 예: $f=0.8$, $c=0.02$이면 $P^*\approx6.3$이고, $P=16$에서는 $P=6$보다 느립니다. 시뮬레이터에 $c$ 슬라이더와 $P$에 따른 곡선을 추가하고, 7.1의 Supervisor 왕복 비용 $2(N-1)M$과 연결해 $c$가 어디서 오는지 설명합니다. 5장의 Alpha-Beta 모델(5장 Part 6)과 같은 구조라는 점도 한 줄 언급합니다.
- 확신도: 높음

#### [반영함] [상] [설명 부족] MARL에서 CTDE가 왜 필요한지(Non-stationarity)와 Dec-POMDP 정의가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:1334-1358` 11.1 Markov Game, `chapters/13-multi-agent-systems.qmd:1381-1406` 11.3 CTDE, `chapters/13-multi-agent-systems.qmd:1519-1529` 11.7 표의 Independent Q-Learning 행
- 현재 내용: Markov Game은 전체 상태 $s$로 정의하고, CTDE는 "대표적인 접근 방식"이라고만 소개합니다. 11.4에서는 갑자기 개별 관측 $o_i$를 씁니다.
- 문제·부족한 점: Independent Learner가 왜 잘 안 되는지, 즉 다른 Agent의 Policy가 학습 중에 바뀌므로 각 Agent 입장에서 환경의 전이 확률이 고정되지 않는다는(Non-stationarity) 핵심 문제가 설명되지 않습니다. 이것이 Centralized Critic을 쓰는 이유인데, 이유 없이 해법만 나옵니다. 또 Markov Game은 완전 관측을 가정하므로 11.3·11.4의 $o_i$와 맞지 않습니다. 1.2에서 POMDP를 도입했으니 Multi-Agent 버전인 Dec-POMDP를 정의해야 연결됩니다.
- 보강 제안: 11.1 뒤에 Dec-POMDP $(\mathcal S,\{\mathcal A_i\},P,R,\{\Omega_i\},O,\gamma)$를 정의하고, 11.3 앞에 "Non-stationarity" 소절을 둡니다. Agent $j$의 Policy $\pi_j$가 바뀌면 Agent $i$가 보는 전이 확률 $P_i(s'|s,a_i)=\sum_{\mathbf a_{-i}}\pi_{-i}(\mathbf a_{-i}|s)P(s'|s,a_i,\mathbf a_{-i})$이 바뀐다는 식 한 줄이면 충분합니다. 11.6 REINFORCE 실습에서도 두 Agent가 서로의 변화에 맞춰 세 가지 균형 중 하나로 수렴한다는 실행 결과 해석을 덧붙이면 이 개념을 직접 확인할 수 있습니다.
- 확신도: 높음

#### [반영함] [상] [빠진 주제] 확률적으로 실행되는 Agent의 평가 방법(pass^k, 분산, 신뢰 구간)이 없음
- 위치: `chapters/13-multi-agent-systems.qmd:2169-2199` 15.1~15.2, `chapters/13-multi-agent-systems.qmd:2230-2279` 15.3~15.4
- 현재 내용: Task Success Rate를 "성공한 작업 수/전체 작업 수"로 정의하고, Ablation 표와 가상의 Pareto 그래프(예: D 72%, E 74%)를 보여 줍니다.
- 문제·부족한 점: LLM Agent는 같은 작업을 다시 실행하면 결과가 달라집니다. 15.5 표에 있는 τ-bench는 바로 이 점 때문에 "k번 모두 성공할 확률" pass^k를 제안했고, 운영 관점에서는 pass@k(한 번이라도 성공)보다 pass^k가 신뢰성을 나타냅니다. 또 작업 100개로 측정한 성공률의 표준오차는 $\sqrt{p(1-p)/n}\approx4.6\%p$($p=0.7$)이므로, 15.4 그래프의 72%와 74% 같은 차이는 통계적으로 구분되지 않습니다. 이 내용이 없으면 15.3의 "공정한 Ablation"을 독자가 실제로 판단할 수 없습니다.
- 보강 제안: 15.1에 pass@k와 pass^k 정의(독립 가정 시 pass^k $=p^k$, 예: $p=0.8$이면 pass^8 $\approx0.17$)를 추가합니다. 15.3에 "같은 작업 집합에서의 Paired 비교", 반복 실행 횟수, 이항 신뢰 구간 또는 Bootstrap을 추가합니다. 15.4 그래프에 오차 막대를 넣고, 시뮬레이터로 "작업 수 $n$을 바꾸면 신뢰 구간이 얼마나 줄어드는지"를 보여 줍니다.
- 확신도: 높음

#### [중] [사실 오류·오래된 정보] 프레임워크 현황이 절마다 다르게 서술되고, 비교 대상이 2026년 말 상황과 맞지 않음
- 위치: `chapters/13-multi-agent-systems.qmd:1752` 12.2 끝 안내문, `chapters/13-multi-agent-systems.qmd:1869-1886` 12.4 프레임워크 비교와 학습 순서, `chapters/13-multi-agent-systems.qmd:2417` 16.4 체크리스트, `chapters/13-multi-agent-systems.qmd:2465` 17.4, `chapters/00-overview.qmd:833-835`
- 현재 내용: 12.2 끝에서 AutoGen 저장소가 보관 상태라고 안내하면서도, 12.4 비교표와 학습 순서("… → LangGraph → AutoGen"), 16.4 체크리스트("LangGraph, AutoGen, Agents SDK 비교"), 17.4 자료 목록은 AutoGen을 주요 도구로 그대로 둡니다. 0장 833행은 CrewAI를 공부할 프레임워크로 제시하지만 13장에는 CrewAI가 없습니다. 1752행은 "16.4절의 프레임워크 비교"라고 쓰지만 16.4는 체크리스트이고 비교표는 12.4에 있습니다.
- 문제·부족한 점: 독자는 어떤 프레임워크를 실제로 익혀야 하는지 일관된 안내를 받지 못합니다. 또 2025년 이후 등장해 널리 쓰이는 Microsoft Agent Framework(AutoGen과 Semantic Kernel의 후속, Graph 기반 Workflow 포함), Google ADK(A2A와 함께 발표), Claude Agent SDK, CrewAI가 비교에서 빠져 있습니다. 제목에 "AI Swarm"을 쓰면서 OpenAI Swarm(2024년 공개된 실험적 Handoff 라이브러리이며 OpenAI Agents SDK의 전신)도 언급하지 않습니다.
- 보강 제안: 12.4 비교표에서 AutoGen 열을 "AutoGen(개념 학습용) / Microsoft Agent Framework(실무)"로 바꾸고, CrewAI(Role·Crew·Process 추상화)와 Google ADK를 최소한 한 행씩 추가합니다. 학습 순서와 16.4·17.4를 같은 기준으로 맞추고, 1752행의 절 번호 참조를 고칩니다. 3.2 또는 12.3에 OpenAI Swarm → Agents SDK의 계보를 한 문단 넣습니다.
- 확신도: 중간 (AutoGen이 유지보수 모드로 전환되고 Microsoft Agent Framework가 후속으로 발표된 것은 높음, 저장소가 실제로 archived 상태인지는 확인하지 못해 낮음)

#### [중] [설명 부족] 10.3 제목의 Evaluator-Optimizer가 정의되지 않고, Debate의 작동 방식과 Self-Consistency와의 관계가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:1309-1315` 10.3 Debate와 Evaluator-Optimizer, `chapters/13-multi-agent-systems.qmd:2429` 17.1 Self-Consistency, `chapters/13-multi-agent-systems.qmd:2441` 17.2 Multi-Agent Debate
- 현재 내용: Debate를 "서로의 답변을 검토하고 수정하는 과정"으로 한 문장 설명하고, 소수 의견이 동화될 수 있다는 한계와 테스트 기반 검증을 언급합니다. Evaluator-Optimizer는 제목에만 있습니다.
- 문제·부족한 점: (1) Evaluator-Optimizer(생성 Agent와 평가 Agent가 피드백 루프를 도는 패턴, Anthropic "Building Effective Agents"의 다섯 Workflow 패턴 중 하나)가 정의되지 않습니다. (2) Debate의 Round 구조(각 Agent가 답 → 다른 Agent의 답을 읽고 수정 → R Round 후 집계)와 비용($N\times R$회 호출, 매 Round마다 다른 Agent 답변을 입력으로 받음)이 없습니다. (3) 10.1의 Majority Voting은 단일 모델에서 여러 번 Sampling해 투표하는 Self-Consistency와 같은 구조인데, 17.1에 논문만 있고 본문에서 연결하지 않습니다. 그래서 15.3의 실험 C와 D가 어떻게 다른지 독자가 구분하기 어렵습니다. (4) LLM을 평가자로 쓸 때의 편향(자기 답 선호, 위치 편향, 긴 답 선호)도 빠져 있습니다.
- 보강 제안: 10.3을 "Self-Consistency → Debate → Evaluator-Optimizer" 순서로 나눠 각각의 호출 구조, 호출 횟수, 정보 흐름을 그림 한 장씩으로 보여 줍니다. Debate 이득의 상당 부분이 투표 효과에서 온다는 후속 연구가 있다는 점도 짧게 언급하고, LLM-as-Judge 편향 표를 추가합니다.
- 확신도: 높음 (정의와 구조), 낮음 (Debate 이득이 주로 투표에서 온다는 후속 연구의 구체 결과)

#### [중] [예시·그림·시뮬레이터·실습 보강] Majority Voting 시뮬레이터에 상관된 오류와 다지선다 상황을 넣어야 10.1과 10.2가 연결됨
- 위치: `chapters/13-multi-agent-systems.qmd:1232-1307` 10.1~10.2
- 현재 내용: 10.1 시뮬레이터는 독립 이진 문제만 계산하고, 10.2의 $N_{\text{eff}}$는 "Majority Voting 정확도 자체를 계산하는 공식은 아니다"라고 밝힙니다. "개별 정확도가 50%보다 낮으면 Majority Voting이 정확도를 떨어뜨릴 수 있다"고 적습니다.
- 문제·부족한 점: 독자는 상관계수 $\rho$가 실제로 Voting 정확도를 얼마나 깎는지 볼 수 없습니다. 또 실제 LLM 투표(수학 답, 코드 출력)는 오답이 여러 값으로 흩어지는 다지선다이므로, 정답 확률이 50% 미만이어도 오답들이 서로 다르면 Plurality Voting이 정확도를 높일 수 있습니다. 이진 가정에서 나온 50% 기준을 일반 규칙으로 오해하기 쉽습니다.
- 보강 제안: (1) Beta-Binomial 모델(각 문제의 Agent 정답 확률이 평균 $p$, 상관 $\rho$인 Beta 분포에서 뽑힘)로 $\rho$ 슬라이더를 추가해, $\rho$가 커질수록 Voting 곡선이 단일 Agent 정확도로 붙는 모습을 보여 줍니다. (2) "오답 후보 수" 슬라이더를 두고 Plurality Voting을 Monte Carlo로 계산해, $p=0.4$여도 오답이 고르게 흩어지면 정확도가 오르는 사례를 보여 줍니다. (3) 이 결과를 Condorcet Jury Theorem이라는 이름과 연결합니다.
- 확신도: 높음

#### [중] [빠진 주제] Task Decomposition을 누가 어떻게 생성하는지(LLM Planner → DAG)가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:606-752` Part 5
- 현재 내용: 사람이 그린 DAG를 전제로 Critical Path, Amdahl, 분해 기준, DAG Scheduler를 설명합니다.
- 문제·부족한 점: Agent 시스템에서는 DAG 자체를 LLM Planner가 생성하는데, 그 출력 형식, 검증(Cycle, 존재하지 않는 Dependency), 실행 중 실패 시 Replanning 과정이 설명되지 않습니다. LLMCompiler(Kim et al., 2023/ICML 2024)는 LLM이 함수 호출 DAG를 만들고 Executor가 병렬 실행하는 방식으로 5.4와 정확히 같은 구조를 다루며, Plan-and-Execute·ReWOO 같은 패턴도 같은 맥락입니다.
- 보강 제안: 5.4 앞에 "Planner가 생성하는 Task Graph" 소절을 추가합니다. Pydantic 스키마(`tasks: list[{id, description, deps, agent}]`) 예시, 5.4 Scheduler에 넘기기 전의 검증 단계, 실패 시 남은 하위 그래프만 다시 계획하는 Replanning 흐름도를 넣고, LLMCompiler를 17.1에 추가합니다.
- 확신도: 높음

#### [중] [설명 부족] Routing 절에서 Bandit Router와 Cascade가 설명되지 않고, Utility 식의 단위가 모호함
- 위치: `chapters/13-multi-agent-systems.qmd:799-812` 6.2 표, `chapters/13-multi-agent-systems.qmd:814-858` 6.3 Cost-aware Routing
- 현재 내용: 표에 Bandit Router를 "실행 결과를 통해 학습"으로 한 줄 적고, $U_i=Q_i-\lambda C_i-\mu L_i$를 정규화된 값으로 계산합니다.
- 문제·부족한 점: (1) Bandit Router가 무엇을 학습하는지(Exploration과 Exploitation, Contextual Bandit) 설명이 없어 표의 한 행이 이해되지 않습니다. (2) 실무에서 가장 흔한 비용 절감 방식인 Cascade(작은 모델로 먼저 시도하고 신뢰도가 낮거나 검증에 실패하면 큰 모델로 넘김, 예: FrugalGPT 2023)와, 선호 데이터로 강·약 모델 사이를 고르는 학습형 Router(RouteLLM 2024)가 빠져 있습니다. (3) $Q_i$는 성공 확률이고 $C_i$는 비용인데, $\lambda$가 "성공 1건의 가치 대비 비용"이라는 해석이 없어 독자가 $\lambda$를 어떻게 정할지 알 수 없습니다.
- 보강 제안: $U_i=V\cdot Q_i-C_i$(V: 성공 1건의 금전적 가치)에서 출발해 양변을 $V$로 나누면 $\lambda=1/V$가 된다는 유도를 추가합니다. Cascade의 기대 비용 $C_{\text{small}}+(1-q_{\text{accept}})C_{\text{large}}$ 식과 시뮬레이터 확장안(통과 임계값 슬라이더)을 넣고, Contextual Bandit은 Thompson Sampling 의사 코드 5줄 정도로 소개합니다.
- 확신도: 높음 (개념), 중간 (FrugalGPT·RouteLLM 발표 연도)

#### [중] [설명 부족] Tool Calling의 원리에서 Tool Schema가 모델에 전달되는 방식과 Constrained Decoding의 구현상 난점이 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:192-227` 2.3 Tool Calling의 내부 원리
- 현재 내용: Tool Calling은 Token을 함수 호출 형태로 해석하는 것이라 설명하고, 허용되지 않는 Token의 Logit을 $-\infty$로 막는 식을 제시합니다.
- 문제·부족한 점: (1) 모델이 Tool의 존재를 어떻게 아는지(Chat Template이 Tool Schema를 System 영역에 텍스트로 넣고, 모델은 Tool 호출 특수 Token과 형식을 Fine-tuning으로 학습함)가 없습니다. 이 내용이 있어야 9.1 그래프의 "Tool Schemas 15%"와 MCP Tool이 많을 때의 Context 비용이 이해됩니다. (2) 허용 Token 집합 $A_t$를 매 Step 계산하는 것이 왜 어려운지(BPE Token 하나가 Grammar 기호 여러 개에 걸치고, Vocabulary가 10만 개 이상이라 매 Step 전체를 검사하면 느림)와, 이를 해결하는 방법(Outlines의 FSM 기반 Index, XGrammar의 사전 계산 Mask, vLLM·SGLang 통합)이 빠져 있습니다. 이 책의 다른 장에서도 Constrained Decoding을 다루지 않으므로 여기가 유일한 설명 위치입니다. 2.4 코드의 `"strict": True`가 바로 이 기능이라는 연결도 없습니다.
- 보강 제안: 2.3에 Chat Template에 Tool Schema가 들어간 실제 Prompt 예시를 하나 넣고, Constrained Decoding 소절에 "Token-Grammar 경계 불일치" 예시(`"{"` 같은 Token이 여러 기호를 포함하는 경우)와 Mask 사전 계산 아이디어를 추가합니다. 2.4 코드 설명에서 `strict`를 2.3과 연결합니다.
- 확신도: 높음

#### [중] [예시·그림·시뮬레이터·실습 보강] 병렬 Agent 지연 시간에서 Straggler와 Batching에 따른 TPOT 증가가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:1927-1984` 13.2 시뮬레이터, `chapters/13-multi-agent-systems.qmd:1999-2003` 13.3
- 현재 내용: 모든 Worker가 같은 시간에 끝난다고 가정해 Ideal Parallel을 $\max_i T_i=T_i$로 계산하고, 13.3에서 Batching으로 TPOT가 늘 수 있다고 정성적으로만 언급합니다.
- 문제·부족한 점: 실제 Agent 실행 시간은 출력 길이와 Tool 실행 시간 때문에 분산이 큽니다. 병렬 실행 시간은 $N$개 중 가장 늦은 Worker가 결정하므로 $N$이 커질수록 기댓값이 늘어나는데(Straggler), 독자는 이 효과를 볼 수 없습니다. 또 같은 Serving Engine을 쓰면 동시 요청 수가 늘수록 TPOT가 늘어나므로, 시뮬레이터의 "Ideal Parallel"은 4장의 결론과도 어긋납니다.
- 보강 제안: 시뮬레이터에 "출력 길이 변동 계수"를 추가해 Lognormal 분포에서 Monte Carlo로 $E[\max_i T_i]$와 P95를 계산합니다. 또 "같은 GPU 공유" 옵션을 두고 TPOT를 동시 요청 수 $B$의 함수(4장 Roofline 기반 Decode 모델, 예: $\text{TPOT}(B)=\max(t_{\text{mem}}, B\cdot t_{\text{comp}})$)로 바꿔, 병렬 Agent 수가 늘면 각 Agent가 느려지는 지점을 보여 줍니다.
- 확신도: 높음

#### [중] [빠진 주제] Agent 워크로드에 특화된 Serving 문제(Tool 대기 중 KV Cache, 병렬 하위 Agent의 Prefix 공유)가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:2005-2021` 13.4 GPU Serving과 Multi-Agent의 결합
- 현재 내용: Request Router → Inference Engine → GPU Cluster 계층도를 보여 주고 "Chapter 1~12의 기술이 모두 이 구조에 들어간다"고 정리합니다.
- 문제·부족한 점: 계층도만 있고 Agent가 일반 Chat과 다른 부하를 만드는 지점이 설명되지 않습니다. (1) Tool 실행을 기다리는 동안 요청의 KV Cache를 GPU에 유지할지, 버릴지, CPU로 내릴지의 선택(InferCept 등 2024년 연구가 다룬 문제), (2) Supervisor가 같은 Prefix로 여러 하위 Agent를 띄울 때 4장의 RadixAttention이 Prefix를 공유하는 효과, (3) 하위 Agent의 짧은 호출이 많아 TTFT 비중이 커지는 특성이 빠져 있습니다.
- 보강 제안: 13.4에 "Agent 워크로드의 Serving 특성" 표(호출 간 대기, Prefix 공유 구조, 짧은 출력)를 추가하고, Tool 대기 시간 동안 KV Cache를 유지·폐기·Swap하는 세 선택지의 비용을 4장 Preemption 설명과 연결해 비교합니다.
- 확신도: 중간 (InferCept의 이름과 시기는 중간, 문제 자체는 높음)

#### [중] [챕터 간 연결] 13.5 Behavior Cloning에 11장의 Exposure Bias·On-policy Distillation 연결이 없음
- 위치: `chapters/13-multi-agent-systems.qmd:2023-2039` 13.5 Distillation을 이용한 Agent 최적화
- 현재 내용: 성공 Trajectory로 $\mathcal L_{\text{BC}}$를 최소화해 작은 Agent를 만든다고 설명합니다.
- 문제·부족한 점: Agent의 Behavior Cloning은 다단계 의사결정이라 Student가 한 번 Teacher와 다른 행동을 하면 학습 데이터에 없는 상태로 들어가 오류가 누적됩니다(Compounding Error). 이것은 11장 8.1절 Exposure Bias와 같은 현상이고, 해법인 DAgger(Student가 방문한 상태에서 Teacher에게 행동을 다시 묻는 방식)는 11장 Part 8 On-policy Distillation과 같은 아이디어입니다. 이 연결이 없으면 독자는 BC만으로 충분하다고 오해할 수 있습니다.
- 보강 제안: 13.5에 "BC의 한계: Compounding Error" 문단과 DAgger 의사 코드를 추가하고, 11장 8.1절과 Part 8을 명시적으로 참조합니다. 오류가 Step당 $\epsilon$이면 $T$ Step 후 누적 오차가 $O(\epsilon T^2)$까지 커질 수 있다는 고전적 결과(Ross & Bagnell)를 한 줄로 넣습니다.
- 확신도: 높음

#### [중] [빠진 주제] MARL 절과 2025~2026년 LLM Agent 학습 방식 사이의 연결이 없음
- 위치: `chapters/13-multi-agent-systems.qmd:1330-1541` Part 11, 특히 `chapters/13-multi-agent-systems.qmd:1515-1517`, `chapters/13-multi-agent-systems.qmd:1541`
- 현재 내용: 고전 MARL(MADDPG, QMIX, COMA, MAPPO)을 설명한 뒤, 실제 LLM Multi-Agent 학습에는 Reward Model, PPO 계열, 분산 Rollout이 추가된다고 한 줄로 정리합니다.
- 문제·부족한 점: 현재 LLM Agent 학습의 주류는 고전 MARL이 아니라, 검증 가능한 보상(테스트 통과, 정답 일치)으로 여러 Turn의 Tool 사용 Trajectory를 학습하는 Agentic RL(PPO·GRPO 계열)입니다. 11.4의 Token 단위 로그 확률 분해가 바로 이 방식의 출발점인데, 독자는 Part 11이 실무와 어떻게 이어지는지 알 수 없습니다. Tool 출력 Token은 정책이 만든 것이 아니므로 Loss에서 Mask해야 한다는 실무상 핵심 처리도 빠져 있습니다.
- 보강 제안: 11.7 뒤에 "LLM Agent의 강화학습" 소절을 추가합니다. Multi-turn Trajectory 구조(모델 Token / Tool 출력 Token 구분과 Loss Mask), Outcome Reward와 Credit Assignment(11.5와 연결), GRPO의 그룹 내 상대 Advantage(11장 RL 기반 Distillation과 연결)를 다루고, Rollout 생성에 4장 Serving 엔진을 쓰는 구조를 그림으로 보여 줍니다.
- 확신도: 중간

#### [중] [설명 부족] LangGraph의 실행 모델(Super-step)과 Reducer가 필요한 이유, Handoff의 구현 방식이 설명되지 않음
- 위치: `chapters/13-multi-agent-systems.qmd:1557` 12.1, `chapters/13-multi-agent-systems.qmd:1633-1635`, `chapters/13-multi-agent-systems.qmd:1781-1783` 12.3
- 현재 내용: "`operator.add` Reducer는 두 Node가 생성한 `findings`를 합친다", "Handoff는 다른 Agent에게 실행 제어권을 넘긴다"고 설명합니다.
- 문제·부족한 점: (1) LangGraph는 같은 Super-step에서 실행되는 Node들의 갱신을 Step 끝에 한꺼번에 반영하는데, 같은 Key에 두 Node가 동시에 쓰면 Reducer 없이는 충돌 오류가 납니다. 이것은 8.2의 Lost Update와 같은 문제이며 Reducer가 그 해법이라는 연결이 없습니다. (2) Handoff가 실제로는 `transfer_to_<agent>` 형태의 Tool 호출로 구현되고, 넘겨받은 Agent가 이전 대화 기록을 얼마나 받는지(Input Filter)가 설계 변수라는 점이 없습니다. 이 점이 Cognition 글의 Context 공유 문제와도 이어집니다.
- 보강 제안: 12.1에 Super-step 실행 순서 그림(START → {research, critic} 동시 실행 → 갱신 병합 → synthesize)과 "Reducer가 없으면 어떤 오류가 나는가"를 추가합니다. 12.3에 Handoff를 Tool Schema로 표현한 예시와 대화 기록 전달 범위를 설명합니다.
- 확신도: 높음 (LangGraph의 Pregel·Super-step 모델과 동시 갱신 오류), 중간 (Agents SDK의 세부 이름)

#### [중] [빠진 주제] PostgreSQL Blackboard에서 작업 할당 경쟁과 Worker 장애 처리가 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:1002-1074` 8.2~8.3, `chapters/13-multi-agent-systems.qmd:2088-2123` 14.3 Idempotency
- 현재 내용: 상태 갱신의 Lost Update를 Version 기반 OCC로 해결하고, Idempotency Key를 `run_id`, `task_id`, `tool_name`, `arguments`의 Hash로 만듭니다.
- 문제·부족한 점: (1) 여러 Worker가 `pending` 작업을 동시에 가져가는 경우가 Blackboard에서 가장 흔한 경쟁인데, `SELECT ... FOR UPDATE SKIP LOCKED`로 작업을 선점하는 표준 방식이 없습니다. (2) Worker가 작업을 잡은 채 죽으면 작업이 영원히 `running`에 남는 문제와 Lease·Heartbeat·Timeout 재할당이 없습니다. (3) Idempotency Key에 LLM이 생성한 `arguments`를 넣으면, 재시도할 때 LLM이 인자를 조금 다르게 생성하는 순간 Key가 달라져 중복 실행을 막지 못합니다. Key는 행동 의도를 처음 기록할 때 한 번 만들고 재시도 시 재사용해야 합니다.
- 보강 제안: 8.3에 작업 선점 SQL과 `lease_until` 칼럼, 만료된 Lease를 회수하는 쿼리를 추가합니다. 14.3에 "Key는 언제 생성하는가"를 설명하고, Event Store(8.4)에 의도 Event를 먼저 기록한 뒤 실행하는 순서(Outbox 패턴과 같은 흐름)를 그림으로 보여 줍니다.
- 확신도: 높음

#### [중] [설명 부족] Context를 관리해야 하는 이유가 비용뿐이고, 긴 Context에서 품질이 떨어지는 현상이 빠짐
- 위치: `chapters/13-multi-agent-systems.qmd:1088-1154` 9.1~9.2, `chapters/13-multi-agent-systems.qmd:1156-1168` 9.3
- 현재 내용: Context Engineering을 Knapsack 문제와 MMR로 모델링하고, Context Explosion을 Token 누적량으로 설명합니다.
- 문제·부족한 점: Context가 길어지면 모델이 중간에 있는 정보를 덜 활용하는 현상(Lost in the Middle, Liu et al. 2023)과, 관련 없는 정보가 늘수록 성능이 떨어지는 현상(흔히 Context Rot이라고 부름)이 빠져 있습니다. 이 현상이 Context Isolation과 하위 Agent 분리의 품질 측면 근거인데, 독자는 Context 관리를 비용 절감 문제로만 이해하게 됩니다. 또 9.2에서 "중복성이 있으면 단순 합산보다 복잡하다"고만 적고, 중복을 고려한 가치 함수가 Submodular라서 Greedy 선택이 근사 보장을 갖는다는 핵심 결과를 생략했습니다.
- 보강 제안: 9.3 앞에 "긴 Context의 품질 저하" 소절과 위치별 정확도가 U자 모양이 되는 그림을 추가하고, 이를 9.4의 Context Isolation과 Part 4의 하위 Agent 분리 근거로 연결합니다. 9.2에 Submodularity 정의 한 줄과 Greedy의 $(1-1/e)$ 근사 보장을 추가하고, MMR이 이 Greedy의 한 형태라고 설명합니다.
- 확신도: 높음 (Lost in the Middle), 중간 (Context Rot 용어의 정착 정도)

#### [중] [설명 부족] 통신 비용 모델이 "메시지 한 번 전달"만 세고, Group Chat에서 대화 기록을 공유하는 비용을 놓침
- 위치: `chapters/13-multi-agent-systems.qmd:862-907` 7.1 Communication Topology와 계산기
- 현재 내용: Topology별 한 Round 메시지 수에 메시지 크기 $M$을 곱해 Token 수를 계산합니다. "Supervisor 왕복 $2(N-1)$"은 $N$에 Supervisor가 포함된다는 가정인데 계산기 슬라이더 이름은 "Agent 수"입니다.
- 문제·부족한 점: 12.2의 RoundRobinGroupChat처럼 실제 Group Chat은 모든 Agent가 공유된 대화 기록 전체를 매 Turn 다시 읽습니다. 그러면 비용은 메시지 수가 아니라 9.3의 누적 Context 모델을 따르며, $R$ Round 동안 $N$명이 발언하면 대략 $O(N\cdot(NR)^2 M)$ 규모의 입력이 생깁니다. 7.1의 결론("메시지 전달 자체가 추가 Prefill을 만든다")은 맞지만, 표의 수치는 이 효과를 반영하지 않아 Full Mesh보다 Broadcast Group Chat이 더 비싼 상황을 독자가 예상하지 못합니다. 5장 Alpha-Beta 모델과 비교하면 Agent 메시지의 Alpha(고정 지연)가 μs가 아니라 LLM 호출 한 번(초 단위)이라는 점도 설명할 가치가 있습니다.
- 보강 제안: 7.1 표에 "Shared Transcript Group Chat" 행을 추가하고 9.3 식과 연결한 계산을 넣습니다. Supervisor 행의 $N$ 정의를 명시하고, 5장 Part 6과 Alpha·Beta 값을 나란히 비교하는 표를 둡니다.
- 확신도: 높음

#### [하] [설명 부족] 14.2 Failure 분류에 참고 문헌의 MAST 분류가 반영되지 않음
- 위치: `chapters/13-multi-agent-systems.qmd:2073-2086` 14.2 Failure Handling, `chapters/13-multi-agent-systems.qmd:2448` 17.2
- 현재 내용: 인프라·의미·상태·자원·보안·조정 실패 6종 표를 제시하고, 17.2에 "Why Do Multi-Agent LLM Systems Fail?"(2025)을 참고 문헌으로 둡니다.
- 문제·부족한 점: 해당 논문은 실제 Multi-Agent 실행 기록을 분석해 실패를 명세·시스템 설계 문제, Agent 간 불일치, 검증·종료 실패의 세 범주로 나눈 MAST 분류를 제시했는데, 본문 표와 연결되지 않습니다. 특히 "검증 부족과 조기 종료"가 큰 비중을 차지한다는 결과는 10.3과 14.4의 Verifying 상태 설계를 뒷받침합니다.
- 보강 제안: 14.2 표 옆에 MAST 세 범주와 대표 실패 유형 몇 개를 대응시키고, 각 유형을 이 챕터의 어느 장치(Message Schema, Verifier, Step Limit)가 막는지 표시합니다.
- 확신도: 중간

#### [하] [예시·그림·시뮬레이터·실습 보강] 5.1 DAG에 작업 시간을 넣은 계산 예시와 Greedy 상한이 없음
- 위치: `chapters/13-multi-agent-systems.qmd:608-645` 5.1 작업을 Graph로 표현하기
- 현재 내용: API 개발 DAG 그림과 $W$, $L$, $T_P\ge\max(W/P,L)$를 제시하지만 그림의 Node에 시간 값이 없습니다.
- 문제·부족한 점: 식이 그림과 연결되지 않아 독자가 Critical Path를 직접 찾아보지 못합니다. 또 하한만 있고, Greedy Scheduler가 $T_P\le W/P+L$를 보장한다는 상한(Graham/Brent)이 없어 5.4 Scheduler가 얼마나 좋은지 판단할 기준이 없습니다.
- 보강 제안: 그림의 각 Node에 분 단위 시간(예: 요구사항 10, 설계 15, DB 10, Backend 40, Test 20, 통합 15, 문서 10)을 붙이고 $W=120$, $L=10+15+10+40+15+10=100$을 계산하게 합니다. 이 예에서는 Worker를 늘려도 100분 아래로 내려가지 않는다는 점을 보여 주고, 상한 식을 추가합니다. Node 시간을 바꾸는 간단한 시뮬레이터를 붙이면 퀴즈 4번의 이해도도 올라갑니다.
- 확신도: 높음

#### [하] [독자 관점] 저자 개인 환경을 전제한 문장이 독자에게 맥락 없이 나옴
- 위치: `chapters/13-multi-agent-systems.qmd:1074` 8.3, `chapters/13-multi-agent-systems.qmd:2360` 16.2, `chapters/13-multi-agent-systems.qmd:2364-2381` 16.3
- 현재 내용: "PostgreSQL을 중심으로 홈서버 인프라를 구성해 왔던 환경이라면", "RTX 3090 24GB를 활용할 수 있다면", "개발 기술 동향을 수집하는 기존 Trends API"
- 문제·부족한 점: 독자는 "기존 Trends API"가 무엇인지 알 수 없고, `GET /v1/daily` 같은 Endpoint도 설명 없이 나옵니다. 교재 독자에게는 실습 입력이 무엇인지 재현할 방법이 없습니다.
- 보강 제안: 16.3의 입력을 "공개 RSS·GitHub Trending·arXiv API처럼 하루 단위로 기사를 모으는 수집기"로 일반화하고 입력 JSON 예시를 넣습니다. 8.3과 16.2는 "24GB급 GPU 한 장"처럼 조건으로 표현합니다.
- 확신도: 높음

#### [하] [사실 오류·오래된 정보] 출처 없이 나오는 연구 언급
- 위치: `chapters/13-multi-agent-systems.qmd:450` 4.1, `chapters/13-multi-agent-systems.qmd:558` 4.6, `chapters/13-multi-agent-systems.qmd:1880` 12.4
- 현재 내용: "2026년 Multi-Agent Orchestration 관련 Survey에서도 …", "고전적인 Contract Net Protocol에서는 …", "이를 비교하는 연구도 진행되고 있다."
- 문제·부족한 점: 독자가 원문을 확인할 수 없습니다. 특히 "2026년 Survey"는 어떤 논문인지 특정할 수 없습니다. Contract Net Protocol은 Smith(1980)라는 명확한 출처가 있습니다.
- 보강 제안: 해당 Survey와 프레임워크 비교 연구의 제목·링크를 넣거나, 특정할 수 없다면 문장을 삭제합니다. Contract Net Protocol에는 Smith(1980)를 붙이고, LLM이 스스로 추정한 비용을 입찰값으로 쓰면 보정이 안 되어 있다는 한계를 한 줄 추가합니다.
- 확신도: 높음 (출처가 없다는 점), 낮음 (해당 Survey의 존재 여부)

#### [하] [설명 부족] ReAct 예시에 Reasoning 단계가 보이지 않고, 2.4 코드가 오류를 모델에게 돌려주지 않음
- 위치: `chapters/13-multi-agent-systems.qmd:176-190` 2.2 ReAct, `chapters/13-multi-agent-systems.qmd:288-309` 2.4
- 현재 내용: ReAct 예시 표는 Step, Action, Observation 열만 있습니다. 2.4 코드는 Tool 이름을 확인하지 않고 항상 `add`를 실행하며, `model_validate_json`이 실패하면 예외로 루프 전체가 끝납니다.
- 문제·부족한 점: ReAct의 핵심은 Thought와 Action을 번갈아 생성하는 것인데, 표에서는 Reasoning이 보이지 않아 일반 Tool Loop와의 차이가 드러나지 않습니다. 2.4는 2.3에서 강조한 "형식·의미·권한 검증"을 코드로 보여 줄 좋은 위치인데, 검증 실패를 `function_call_output`으로 모델에게 돌려주어 스스로 고치게 하는 기본 패턴이 빠져 있습니다. Tool이 2개 이상이 되면 독자가 Dispatch를 어떻게 해야 할지도 알 수 없습니다.
- 보강 제안: 표에 Thought 열(예: "502는 Upstream 문제일 수 있으니 컨테이너를 확인한다")을 추가합니다. 2.4 코드에 `TOOLS = {"add": (CalculatorArgs, add)}` 형태의 Dispatch와, `ValidationError`를 잡아 오류 메시지를 `output`으로 반환하는 분기를 추가합니다.
- 확신도: 높음

#### [하] [챕터 간 연결] 기호 재사용으로 인한 혼동
- 위치: `chapters/13-multi-agent-systems.qmd:868-876` 7.1, `chapters/13-multi-agent-systems.qmd:1128` 9.2, `chapters/13-multi-agent-systems.qmd:1933` 13.2, `chapters/13-multi-agent-systems.qmd:1364` 11.2
- 현재 내용: $N$이 Agent 수(3.1, 7.1, 10.1), 정보 개수(9.2), 출력 Token 수 $N_{\text{out}}$(13.2)로 쓰이고, $k$가 Top-k(6.1), Sparse Graph 차수(7.1, 정의 없음), $K$가 Action 수(11.2)로 쓰입니다. 7.1 표의 $O(Nk)$에서 $k$는 정의되지 않습니다.
- 문제·부족한 점: 한 챕터 안에서 같은 기호가 다른 뜻으로 쓰여 식을 오가며 읽을 때 혼동됩니다. 특히 7.1의 $k$는 정의가 없습니다.
- 보강 제안: 7.1에 "$k$: Agent당 연결 수"를 정의하고, 9.2의 정보 개수는 $n$ 또는 $|D|$로 바꿉니다. 챕터 끝 핵심 수식 정리 표에 기호 정의 열을 추가합니다.
- 확신도: 높음

