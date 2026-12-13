> 이 문서는 기존 0~13장 원고에 대한 2026-12-10 처리 기록이다. 이관 후 새 1~26장의 반영 여부를 나타내지 않으며, 파일명·절 번호·줄 번호는 당시 원고 기준이다.

# 중·하 보강 항목 처리 보고

2026-12-10 기준 Chapter 0~13의 중·하 검토 항목을 원고와 대조한 결과입니다. 각 담당자의 보고를 모았으며, 후속 수정(attempt 2)은 해당 장 보고에 반영했습니다. 장·절·줄 번호는 담당자가 편집하던 시점을 기준으로 하므로 이후 통합 시 달라질 수 있습니다. 최초 검토 지적과 처리 결과가 다르면 후속 수정 부분을 우선합니다.


## 담당 1: Chapter 0~1

- 작업 회차: attempt 1에서 Chapter 0·1의 `[중]`·`[하]` 항목을 반영했고, attempt 2에서 후속 지적 3건(GPU 배치 계산기의 조건부 표현, 24 GB/GiB/16 GB 단위, FlashAttention I/O 문장)을 수정했다.
- 담당 파일: `chapters/00-overview.qmd`, `chapters/01-gpu-roofline.qmd`
- 기준 문서: `docs/content-review.md` (2026-12-10 상태)
- 작업 원칙: 담당 Chapter 0·1의 `[중]`·`[하]` 항목을 전부 현재 원고와 대조하고, 이미 반영된 항목은 재수정하지 않았다. 근거가 확인된 보강만 반영했고, 근거가 부족하거나 특정 버전에 종속된 세부 제안은 보류·범위 축소했다. 담당 파일 밖의 원고는 수정하지 않았다.
- 금지 사항 준수: 렌더링, 배포, 커밋, 다른 에이전트 실행을 하지 않았다.

## 1. 결과 요약

| 구분 | 건수 |
|---|---:|
| Chapter 0 `[중]` | 12 |
| Chapter 0 `[하]` | 10 |
| Chapter 1 `[중]` | 12 |
| Chapter 1 `[하]` | 7 |
| **합계** | **41** |
| 이미 반영되어 재수정하지 않음 | 22 |
| 이번에 반영 | 19 |
| 지적 오류로 확인 | 0 |
| 항목 단위 보류 | 0 |

세부 제안 가운데 4건은 항목 전체를 보류한 것이 아니라, 근거·범위 문제로 적용 범위를 줄였다. 이유는 5절에 적었다.

## 2. Chapter 0 항목별 대조

줄 번호는 이번 편집 후 `chapters/00-overview.qmd` 기준이다.

| # | 우선순위 | 검토 항목 | 상태 | 근거·메모 |
|---:|---|---|---|---|
| 1 | 중 | 증류 손실 기호가 11장과 다르고 T² 설명이 없음 | 이미 반영 | `00:158-166`에 $\lambda$, $\tau$, $p^{(\tau)}$, $q^{(\tau)}$와 $\tau^2$ 보정 설명이 있다. 11장 `11:620-638`의 기호와 일치한다. |
| 2 | 중 | TP 그림이 Column Parallel마다 All-Gather가 필요한 것처럼 보임 | 이미 반영 | `00:531-566`에 Column→Row 짝짓기 MLP 그림, Layer당 Forward/Backward All-Reduce 각 2회, 통신 크기 $B\times S\times h$가 있다. |
| 3 | 중 | Pipeline 설명 순서와 Bubble 비율·스케줄 개선 대상이 없음 | 이미 반영 | `00:596-630`에 Micro-batch 투입 설명, $(p-1)/(m+p-1)=3/7$, GPipe·1F1B·Interleaved·Zero Bubble 개선 대상 표가 있다. |
| 4 | 중 | MoE의 총 파라미터·활성 파라미터와 기호 정의가 빠짐 | 이미 반영 | `00:685-696`에 671B/37B 예, $G(x)=W_gx$, Top-K 재정규화 $g_i$, Dispatch/Combine All-to-All 2회, Auxiliary-Loss-Free가 있다. |
| 5 | 중 | Decode가 Memory-bound인 이유가 수치 없이 서술됨 | 이미 반영 | `00:396`에 Batch 1의 $I\approx1$, H100 Ridge Point 295, Linear와 Attention의 Batch 의존성 차이가 있다. |
| 6 | 중 | Collective 비용과 All-Reduce 분해가 빠짐 | 이미 반영 | `00:885-889`에 Reduce-Scatter+All-Gather 분해, Ring 송신량 $2(N-1)/N\cdot M$, $T=\alpha+\beta M$이 있다. |
| 7 | 중 | Gradient Interference를 정의하지 않음 | 이미 반영 | `00:255-263`에 1차 Taylor 전개와 내적·코사인 유사도 조건이 있다. |
| 8 | 중 | Multi-Agent 구조가 13장과 다르고 MCP·A2A가 빠짐 | 이미 반영 | `00:917-984`에 6가지 구조, MCP/A2A, Context Engineering, Multi-Agent Debate, 실패 유형 논문이 있다. |
| 9 | 중 | Quantization 전담 장이 없고 9절 예시가 설명되지 않음 | 이미 반영 | `00:473`에 범위 안내, `00:1054`에 W4/Compute-bound/역양자화 비용 설명이 있다. |
| 10 | 중 | DP·TP·PP·EP 비교 표가 모호함 | 이미 반영 | `00:709-716`에 GPU당 보유 가중치, 통신 빈도, 권장 배치, 주요 목적이 정리되어 있다. |
| 11 | 중 | 사전학습·Post-training이 책 범위 밖이라는 안내가 없음 | 이미 반영 | `00:47`과 `00:1046`에 범위 밖 안내가 있다. |
| 12 | 중 | 6ND와 MFU가 없음 | 이미 반영 | `00:485`에 $6.3\times10^{24}$ FLOPs, H100 40% MFU로 약 505년 계산이 있다. |
| 13 | 하 | Logit 증류의 Vocabulary 제약과 On-policy·Reverse KL이 빠짐 | 반영 | `00:184`에 Vocabulary 일치 조건, 불일치 시 Sequence 증류, MiniLLM의 Reverse KL·On-policy를 추가했다. `00:199-200`에 GKD와 DeepSeek-R1 논문을 추가했다. |
| 14 | 하 | FLUX.2 Klein을 Step Distillation 사례로 든 범위가 넓음 | 반영 | `00:186`을 "FLUX.2 [klein]의 Step-distilled 변형"으로 좁히고, 4-step 증류 변형과 Base 변형이 함께 제공된다는 점, 공식 블로그 링크를 넣었다. denoising 정의는 기존 문장에 이미 있었다. |
| 15 | 하 | 범용 벤치마크가 포화·오염됨 | 반영 | `00:325`에 MMLU-Pro, GPQA, LiveCodeBench, IFEval과 "망각은 Instruction Following·안전성·출력 형식에서 먼저 드러남"을 추가하고 출처 링크를 달았다. |
| 16 | 하 | KV Cache 계산기의 가정 모델과 변수 이름이 불명확함 | 반영 | `00:410-439`에 Llama-3-8B 유사 구성(가중치 BF16 약 16 GB), 토큰당 128 KiB, MHA/GQA 토글, 가중치 제외 여유 8 GB 대비, $H_{\text{KV}}$·$d_h$ 표기, "2는 K와 V" 설명, 24 GB=RTX 3090 근거를 반영했다. attempt 2에서 총량을 GB로 통일했다. |
| 17 | 하 | 서빙 구조 그림의 GPU 0~3이 Replica인지 TP Shard인지 모호함 | 반영 | `00:368`에 "Replica 2개 × TP 2" 해설을 추가했고, `00:489`에 추론에서 TP·EP·DP를 조합한다는 문장을 넣었다. |
| 18 | 하 | Mixed Precision 설명이 BF16 수준에 머묾 | 반영 | `00:831`을 "BF16 기본, Hopper 이후 FP8, Blackwell 이후 MXFP8·NVFP4"로 보강하고 Chapter 9·10을 연결했다. |
| 19 | 하 | LoRA를 "일부 파라미터만 학습"으로 설명한 것이 부정확함 | 반영 | `00:269`를 "저랭크 행렬 $BA$를 추가해 학습($W'=W+BA$)"으로 고쳤고, `00:331`에 Biderman et al.(2024)을 추가했다. |
| 20 | 하 | 3D Parallelism 그림에서 Rank 배치와 Topology의 관계가 드러나지 않음 | 반영 | `00:759`에 Rank 순서가 통신 경로를 결정한다는 원칙을 넣고, `00:774`에 노드당 GPU 수 입력, `00:792-794`에 조건부 TP 그룹·Replica 배치 카드를 추가했다. attempt 2에서 `00:801`에 "TP→PP→DP 연속 Rank, 노드 내 NVLink/NVSwitch, 노드 간 InfiniBand" 가정과 "노드당 GPU 수만으로 실제 토폴로지를 확정하지 않는다"는 조건을 명시했다. |
| 21 | 하 | 로드맵에 장 번호·하드웨어 요구·참고 구현이 없음 | 반영 | `00:1063-1120`의 단계 제목에 Chapter 1~13과 GPU 요구를 붙였고, 1단계에 "Attention과 KV Cache 직접 구현"을 추가했다. 분산 학습 항목에는 다중 GPU/CPU gloo 표시를 붙였고, `00:1143`에 nano-vllm·Picotron·Nanotron·Ultra-Scale Playbook을 연결했다. |
| 22 | 하 | 80GB GPU 고정 기준이 2026년 하드웨어와 거리가 있음 | 반영 | `00:773-798`에 24/80/141/180/288GB 선택지를 추가하고, `00:1018`의 8절 기준도 "80GB(A100·H100)"로 명시하며 H200·B200의 용량 차이를 덧붙였다. B200은 Chapter 1 표와 맞춰 180GB를 썼다. |

## 3. Chapter 1 항목별 대조

줄 번호는 이번 편집 후 `chapters/01-gpu-roofline.qmd` 기준이다.

| # | 우선순위 | 검토 항목 | 상태 | 근거·메모 |
|---:|---|---|---|---|
| 1 | 중 | Peak FLOPS가 SM·코어·Clock에서 나오는 계산 예가 없음 | 이미 반영 | `01:686-690`에 $P_{\text{peak}}$ 식과 RTX 3090 35.6 TFLOPS, Tensor Core 142/71 TFLOPS 예가 있다. |
| 2 | 중 | 정밀도 형식과 실행 경로가 빠짐 | 이미 반영 | `01:289-302`에 FP32·TF32·FP16·BF16·FP8·FP4 표와 PyTorch TF32 설정, 세대별 지원이 있다. |
| 3 | 중 | "토큰당 2P"의 근거와 Attention 제외 조건이 없음 | 이미 반영 | `01:1440`에 FMA 1회=2 FLOPs 유도, Embedding·Attention 제외, 학습 6P가 있다. |
| 4 | 중 | Prefill의 Arithmetic Intensity와 최적화 목록이 없음 | 이미 반영 | `01:1405-1418`에 $I_{\text{prefill}}\approx2L/b_w$, L>140 예, Prefill/Decode 최적화 표가 있다. |
| 5 | 중 | 11.1절 양자화가 정량적이지 않고 도입 질문과 어긋남 | 반영 | `01:1690-1698`에 (a) Memory-bound W8A16, (b) Compute-bound W8A16, (c) W8A8 세 경우 표를 넣었다. 7B 기준 14GB+4GB=18GB → 7GB+4GB=11GB로 약 1.6배 예, 10.3절 계산기가 Weight-only 가정임을 명시했다. |
| 6 | 중 | FlashAttention의 I/O 감소량과 최신 버전 정보가 없음 | 반영 | `01:1756`에 N=8192·d=128에서 S 128 MiB, 표준 구현 Head당 약 512 MiB, Q·K·V·O 각 2 MiB, Tile 재읽기와 SRAM 크기 $M$ 의존, $\Theta(N^2d^2/M)$를 추가했다. attempt 2에서 "Q·K·V·O만 읽는" 인상을 주던 문장을 "K·V Tile을 다시 읽으며 SRAM이 작을수록 재읽기가 늘어난다"로 고쳤다. `01:1758`에 Decode의 한계, Flash-Decoding·Split-K, PyTorch SDPA Backend 선택, FlashAttention-3를 추가했다. |
| 7 | 중 | Kernel Launch Overhead와 Wave Quantization이 정량화되지 않음 | 이미 반영 | `01:1074-1082`에 보정식, 4K Vector Add 예, 132/133 Block Wave 예가 있다. |
| 8 | 중 | Latency Hiding에 필요한 Warp 수 근거(Little's Law)가 없음 | 이미 반영 | `01:608-610`에 $BW\times\text{Latency}$, H100 2MB, SM당 15KB, 3,800 Load 예가 있다. |
| 9 | 중 | 메모리 계층 표에 대역폭·지연·PCIe가 없음 | 이미 반영 | `01:346-355`에 지연/대역폭 열, PCIe 4.0/5.0, NVLink-C2C가 있다. |
| 10 | 중 | Sector 용어 정의와 Warp 32개 기준 설명이 없음 | 이미 반영 | `01:653-659`에 32B Sector, 128B Line, Warp 32×4B, Stride 8의 8배 트래픽, 실효 대역폭 식이 있다. |
| 11 | 중 | SM의 구체적 수치가 없어 Occupancy를 계산할 수 없음 | 이미 반영 | `01:237-246`에 H100 SM 표, `01:604`에 Register 64개→32 Warp→50% 예가 있다. |
| 12 | 중 | Hierarchical Roofline이 이름만 나옴 | 이미 반영 | `01:2238-2242`에 DRAM/L2/Shared Memory 기준 다중 Roofline과 16×16 Tile 예가 있다. |
| 13 | 하 | "Block은 일반적으로 하나의 SM"이 부정확함 | 반영 | `01:477`을 "Block 하나는 반드시 하나의 SM에서 실행되며 이동하지 않는다"로 고치고, Shared Memory·`__syncthreads()` 범위와 Thread Block Cluster 예외를 설명했다. |
| 14 | 하 | Warp Divergence가 Warp 경계 분기에서는 생기지 않는다는 점이 빠짐 | 반영 | `01:530-563`에 "Warp 경계에 맞춘 분기" 패턴을 추가하고, 같은 Warp 안에서만 비용이 생긴다는 설명과 Volta 이후 Independent Thread Scheduling을 넣었다. |
| 15 | 하 | 벤치마크 Warmup 이유와 재현성 주의가 부족함 | 반영 | `01:1869`에 GPU Clock Boost, cuBLAS 알고리즘 선택, `nvidia-smi -lgc`, 중앙값·분산, L2 비우기를 추가했다. |
| 16 | 하 | 이해도 확인에 계산형 문제가 적고 Tiling·Decode 일반식 문제가 없음 | 반영 | `01:2419-2459`에 Q9(13B INT4, 2TB/s → 약 308 tokens/s), Q10(Ridge 300·INT4 → B*=75), Q11(FP32 16×16 Tiling → Memory-bound)을 추가했다. |
| 17 | 하 | 13.7절과 도입 질문의 연결이 약함 | 반영 | `01:2297`에 Communication Intensity, Chapter 5 Part 15, Chapter 10 Part 11, MoE의 Expert 활성화 증가를 연결했다. |
| 18 | 하 | "Triton Profiler"가 실제 도구 이름이 아님 | 반영 | `01:2123-2125`를 Proton(`triton.profiler`)으로 고치고, Python Context·Kernel Launch·GPU 지표를 기록한다는 설명을 넣었다. |
| 19 | 하 | 추가 학습 자료에 LLM Roofline 자료가 없음 | 반영 | `01:2534-2549`에 FlashAttention-3, Horace He의 "Making Deep Learning Go Brrrr", Google DeepMind의 "How to Scale Your Model"을 추가했다. |

## 4. 지적 오류

없음. 이번에 대조한 Chapter 0·1의 `[중]`·`[하]` 항목 가운데 검토 문서의 사실 주장이 틀렸다고 확인된 항목은 없었다. 다만 아래 5절처럼 검토 문서의 세부 제안 가운데 근거가 부족하거나 범위를 줄인 것이 있다.

## 5. 보류·범위 축소한 세부 제안과 이유

1. **Chapter 0 3D Rank: "Megatron-LM 기본 순서는 TP가 가장 안쪽, PP가 가장 바깥"이라는 단정**
   - 검토 문서 자체가 확신도 중간으로 표시했다. Megatron-LM의 Rank 순서는 버전과 `RankGenerator` 설정에 따라 달라질 수 있어, 특정 기본값을 원고에 단정하지 않았다.
   - 대신 "어느 축을 연속 Rank에 두는지가 통신 경로를 결정한다"는 원칙과 노드당 GPU 수 입력을 넣었다. attempt 2에서는 노드당 GPU 수만으로 NVLink/InfiniBand 존재나 실제 Rank 배치를 확정할 수 없다는 점을 캡션에 명시하고, 결과 카드를 "TP→PP→DP 연속 Rank / 노드 내 NVLink / 노드 간 IB" 가정 아래의 조건부 판정으로 바꿨다.

2. **Chapter 1 FlashAttention-4**
   - FlashAttention-3(Hopper, arXiv 2407.08608)는 원문을 확인했지만, FlashAttention-4의 공개 논문·버전·지원 범위는 이번에 신뢰할 원문을 확인하지 못했다.
   - 따라서 원고에는 FlashAttention-3까지만 쓰고, FA-4는 보류했다.

3. **Chapter 1 11.1절의 W8A8 계산기 선택지**
   - 세 경우 표와 7B 숫자 예로 핵심을 설명했다. 10.3절 계산기에 W8A8 선택지를 추가하면 Weight 정밀도와 Compute 정밀도가 독립적으로 선택되어 서로 모순되는 조합(예: 4-bit Weight + W8A8)이 가능해진다.
   - 계산기 구조를 바꾸지 않고, `01:1698`에 "10.3절 계산기는 Weight-only 가정"이라고 명시했다.

4. **Chapter 0 Pipeline m 슬라이더**
   - 기존 원고에 이미 정적 그림, $(p-1)/(m+p-1)$ 식, 스케줄 표가 있어 항목의 핵심은 충족되어 있다.
   - 슬라이더는 선택적 시뮬레이터 개선이라 이번에는 넣지 않았다.

5. **Chapter 1 8.5절 MI300X 행**
   - 해당 항목은 우선순위 `[상]`으로 이미 반영된 상태였다. 지시대로 이미 수정된 항목을 재수정하지 않았고, 기존 표(A100·H100·H200·B200)는 그대로 두었다. MI300X 추가는 후속 작업으로 남긴다.

6. **B200 용량 180GB vs 192GB**
   - 검토 문서는 180~192GB로 범위를 적었다. Chapter 1 8.5절 표가 HGX B200 180GB를 쓰므로, Chapter 0 선택지도 180GB로 맞춰 챕터 간 일관성을 우선했다.

## 6. 변경 파일

- `chapters/00-overview.qmd`
  - 증류 제약·MiniLLM·GKD·DeepSeek-R1, FLUX.2 [klein] 범위, 벤치마크 대안, LoRA 정의·Biderman, 서빙 그림 해설, KV Cache 계산기(Llama-3-8B·128KiB·MHA 토글), Mixed Precision, Rank 배치, 3D 계산기 GPU 메모리·노드 입력, 로드맵 장 번호·GPU 요구·참고 구현, 8절 80GB 기준 보강.
- `chapters/01-gpu-roofline.qmd`
  - Block-SM 문장, Warp 경계 분기 시뮬레이터, 양자화 세 경우 표, FlashAttention I/O 수치·Decode 한계·FA3, Warmup 재현성, Proton, 13.7 Forward Reference, 계산형 퀴즈 3문항, 추가 학습 자료.
- `담당 보고서`
  - 이 보고서.

`git status --short` 기준 저장소에서 수정된 파일은 위 두 `.qmd`뿐이다. 보고서는 저장소 밖 지정 경로에만 썼다.

## 7. 검증과 미검증

### 검증한 것

- **산술 재계산**
  - KV Cache(GQA, 2K, 13 Seq, FP16): $2\times32\times8\times128\times2048\times13\times2=1,744,830,464$ B $\approx1.74$ GB. 24 GB의 7.3%, 가중치 16 GB를 뺀 8 GB의 21.8%.
  - 3D 계산기 기본값(70B, TP=4, PP=2, 16B/param): $70\times16/(4\times2)=140$ GB, 80GB의 175%.
  - Q9: $13\times10^9\times0.5=6.5$ GB, $2\times10^{12}/6.5\times10^9=307.7$ tokens/s.
  - Q10: $300\times0.5/2=75$.
  - FlashAttention: $8192^2\times2=134,217,728$ B = 128 MiB, Q/K/V/O 각 $8192\times128\times2=2,097,152$ B = 2 MiB.
- **챕터 간 일관성**
  - Chapter 11의 $\lambda$, $\tau$, $p^{(\tau)}$, $q^{(\tau)}$ 표기와 Chapter 0을 맞췄다.
  - Chapter 12의 LoRA 정의와 Biderman et al.(2024) 인용을 확인했다.
  - Chapter 3의 Decode Attention Arithmetic Intensity, Chapter 5 Part 15, Chapter 10 Part 11, Chapter 8의 Bubble 공식과 연결되는지 확인했다.
- **구조 검사**
  - 두 파일의 코드 펜스 수가 짝수인지 확인했다(00: 68개, 01: 134개).
  - 중복 제목이 없는지 확인했다.
  - OJS에서 새로 쓴 `par_gpu`, `par_node`, `kv_heads`가 사용 블록 앞에 정의되어 있는지 확인했다.
- **출처 확인**
  - FLUX.2 [klein]의 4-step distilled/Base variant, Proton, FlashAttention-3, GKD, DeepSeek-R1, LoRA Learns Less and Forgets Less, MMLU-Pro·GPQA·LiveCodeBench·IFEval, "How to Scale Your Model", Horace He 블로그, B200/B300 용량을 웹 원문으로 확인했다. 링크는 8절에 적었다.

### 검증하지 못한 것

- **Quarto 렌더링**: 지시대로 렌더링을 실행하지 않았다. Mermaid 레이아웃, OJS 실행 결과, PDF/HTML 출력은 확인하지 못했다.
- **OJS 브라우저 실행**: 계산기 카드의 실제 표시와 슬라이더 동작은 브라우저에서 실행해 보지 않았다. 코드 수준 검토만 했다.
- **GPU 실측**: Chapter 1의 벤치마크 코드와 RTX 3090/4090/H100 수치는 기존 원고와 공개 사양을 대조했을 뿐, 이번에 GPU에서 다시 실행하지 않았다.
- **전체 링크 크롤링**: 새로 넣은 주요 링크와 기존 인용의 일부만 확인했다. 모든 외부 링크의 응답 코드를 전수 검사하지는 않았다.
- **전체 원고 빌드**: `_quarto.yml` 기준 전체 책 빌드와 상호 참조 검사는 하지 않았다.

## 8. 출처

- FLUX.2 [klein] 공식 블로그: <https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence>
- FLUX.2 [klein] 9B 모델 카드(4-step distilled): <https://huggingface.co/black-forest-labs/FLUX.2-klein-9B>
- Triton Proton 문서: <https://triton-lang.org/main/dialects/ProtonGPUOps.html>
- Triton Proton 소스: <https://github.com/triton-lang/triton/tree/main/third_party/proton>
- FlashAttention-3: <https://arxiv.org/abs/2407.08608>
- GKD(On-Policy Distillation): <https://arxiv.org/abs/2306.13649>
- DeepSeek-R1: <https://arxiv.org/abs/2501.12948>
- LoRA Learns Less and Forgets Less: <https://arxiv.org/abs/2405.09673>
- MMLU-Pro: <https://arxiv.org/abs/2406.01574>
- GPQA: <https://arxiv.org/abs/2311.12022>
- LiveCodeBench: <https://arxiv.org/abs/2403.07974>
- IFEval: <https://arxiv.org/abs/2311.07911>
- How to Scale Your Model: <https://jax-ml.github.io/scaling-book/>
- Horace He, Making Deep Learning Go Brrrr From First Principles: <https://horace.io/brrr_intro.html>
- nano-vllm: <https://github.com/GeeeekExplorer/nano-vllm>
- Picotron: <https://github.com/huggingface/picotron>
- Nanotron: <https://github.com/huggingface/nanotron>
- Ultra-Scale Playbook: <https://huggingface.co/spaces/nanotron/ultrascale-playbook>
- NVIDIA HGX AI Factory Components(B200 180GB, B300 288GB): <https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html>
- Lenovo Press HGX B200 사양표(Chapter 1 기존 표 기준): <https://lenovopress.lenovo.com/LP2226>

## 9. 후속 수정(attempt 2)

후속 지적 3건을 다음과 같이 수정했다.

1. **GPU 배치 계산기의 조건부 표현**
   - `00:774`의 입력 라벨을 "노드당 GPU 수 (가정)"으로 바꿨다.
   - `00:792-794`의 결과 카드를 "TP 그룹 배치 (조건부)", "Replica(TP×PP) 배치 (조건부)"로 바꾸고 값에 "(가정)"을 붙였으며, "판정 가정" 카드에 "TP→PP→DP 연속 Rank / 노드 내 NVLink / 노드 간 IB"를 표시했다.
   - `00:801`의 캡션에 Rank 연속 배치, 노드 경계와 Rank 블록의 일치, 노드 내 NVLink/NVSwitch, 노드 간 InfiniBand 가정을 명시하고, 노드당 GPU 수만으로 실제 NVLink/InfiniBand 존재나 Rank 배치를 확정하지 않는다고 적었다. 실제 토폴로지는 Chapter 10의 Rank 배치·Topology 설명으로 넘긴다.
2. **24 GB/GiB/16 GB 단위 혼용**
   - `00:421-433`에서 KV 총량을 `bytes / 1e9`의 GB로 계산하고, 카드를 "24 GB GPU 대비", "가중치 16 GB 제외 여유 8 GB 대비"로 통일했다.
   - 캡션에 "24 GB - 16 GB = 8 GB"를 같은 GB 단위로 계산했다고 명시했다. Chapter 0에서 `GiB` 표기는 제거했다. 토큰당 128 KiB는 KV Cache의 관례적 단위라 유지했다.
3. **FlashAttention I/O 문장**
   - `01:1756`에서 "Q·K·V·O 읽기·쓰기 중심"이라는 인상을 주던 문장을 "Q·K·V·O를 Tile로 나눠 읽고, 각 출력 Tile마다 K·V Tile을 다시 읽으므로 I/O는 Q·K·V·O 크기만으로 정해지지 않고 SRAM 크기 $M$과 Tile 크기에 의존한다. SRAM이 작을수록 K·V 재읽기가 늘어난다"로 고쳤다.
   - N×N S·P를 VRAM에 쓰지 않는 점과 $\Theta(N^2d^2/M)$ 분석은 유지했다.

영향받은 검증:
- KV Cache 기본값은 1.74 GB로 표시되며 24 GB의 7.3%, 8 GB의 21.8%다.
- 배치 카드는 이제 조건부이며, 실제 토폴로지 확인은 Chapter 10의 Rank 배치·Topology 설명으로 넘긴다.
- FlashAttention 문장은 Q·K·V·O의 고정 크기만으로 I/O를 단정하지 않고 Tile 재읽기와 SRAM 크기에 의존한다고 표현한다.



## 담당 2: Chapter 2~3

## 범위와 원칙

- 담당 파일: `chapters/02-cuda-triton.qmd`, `chapters/03-transformer.qmd`
- `docs/content-review.md`의 Chapter 2·3 `[중]`·`[하]` 항목을 현재 원고와 전부 대조했다. 이미 본문에 반영된 항목은 재수정하지 않았다.
- 새 주제와 시뮬레이터는 원고의 분석 틀(수식, Shape, Roofline, Tile)에 직접 연결되는 경우에만 넣었다.
- 최신 도구·논문 정보는 원문 또는 공식 문서를 확인한 뒤 출처를 붙였다. 확인하지 못한 API·버전 세부는 본문에 쓰지 않았다.
- 렌더링, 배포, 커밋, 다른 에이전트 실행은 하지 않았다. 담당 파일 2개와 이 보고서 외에는 쓰지 않았다.
- attempt 2에서 Pipeline Stage 정상상태 모델과 Vectorized Load·`convert_layout`의 조건부 표현을 후속 검토에 맞게 수정했다(아래 "후속 검토(attempt 2) 반영").

## 변경 파일

| 파일 | 변경 |
|---|---|
| `chapters/02-cuda-triton.qmd` | 234줄 추가, 4줄 수정 |
| `chapters/03-transformer.qmd` | 147줄 추가, 37줄 수정 |

`git status` 기준 수정된 파일은 위 2개뿐이다.

## 결과 요약

- Chapter 2·3의 `[상]` 10건은 모두 이미 반영되어 있어 건드리지 않았다.
- `[중]`·`[하]` 39건 가운데 **19건을 새로 반영**, **20건은 이미 반영**되어 재수정하지 않았다.
- 항목 단위 보류는 0건이다. 다만 항목 안의 세부 제안 5건은 근거·중복·비용 문제로 채택하지 않았고 아래에 따로 적었다.
- 지적 오류로 판단한 세부 제안 2건은 올바른 식·예제로 대체하거나, 이미 반영된 본문의 설명을 유지했다.

## Chapter 2 항목별 처리

| # | 리뷰 항목 | 상태 | 처리와 근거 |
|---:|---|---|---|
| 1 | Pipeline Stage가 2개보다 많이 필요한 이유 | **반영** | `02-cuda-triton.qmd:1641`에 Latency와 대역폭 점유 시간의 구분, 정상상태 주기 $P=\max(C,L,\Lambda/(S-1))$, $U_{\text{compute}}=C/P$, $S_{\text{need}}=\lceil\Lambda/\max(C,L)\rceil+1$을 유도했다. `:1665`의 Calculator는 $\Lambda,L,C,S$를 입력받아 $P$, Compute/Load 활용률, 필요 Stage를 보여 준다. `cp.async`의 `commit_group`/`wait_group`과 `num_stages`도 연결했다. |
| 2 | Shared Memory Transpose 코드의 핵심 논리 | **이미 반영** | `:933` 6.4절에 Naive Kernel, Sector 효율 12.5%, 좌표 교환, 인덱스 뒤집기, 세 버전 비교표가 이미 있다. 재수정하지 않았다. |
| 3 | TTGIR Blocked Layout 예시를 실제 원소 배치로 풀어 주기 | **반영** | `:1823`에서 `[1×4×4, 4×8×1]=[16,32]`, 128 Thread, Thread당 4원소를 계산했다. 128-bit Load는 16 Byte 정렬과 Compiler의 Vectorization 선택이 있을 때 생성될 수 있다고 조건부로 적었고, `convert_layout`도 Layout·Backend에 따라 Shared Memory 왕복, Warp Shuffle, 즉시 변환이 될 수 있다고 고쳤다(`:1827`~`:1829`). 색칠 시뮬레이터는 넣지 않았다(아래 보류 참고). |
| 4 | Occupancy 계산기와 본문 정의·제약의 불일치 | **이미 반영** | `:576` 4.3절에 Occupancy 식, 1 KiB 예약, 66.7% 예시, Launch 불가, Achieved Occupancy, `__launch_bounds__`, 48 KiB Opt-in이 이미 있다. |
| 5 | Warp Scheduling 시뮬레이터의 Latency Hiding 조건 | **이미 반영** | `:496` 4.2절에 Warp/Latency/ILP 입력, Issue Slot 활용률, Little's Law, Volkov 인용이 이미 있다. |
| 6 | Swizzling과 FP16·128-bit Bank 분석 | **이미 반영** | `:1088` 6.5절에 XOR Swizzling, FP16 Bank 식, 128-bit Phase 분석이 이미 있다. |
| 7 | FP32 Accumulation을 수치로 보여 주기 | **이미 반영** | `:1421` 8.4절에 FP16 2,048/BF16 256 정지 실험, 형식별 최대값·Epsilon 표가 이미 있다. 리뷰가 제안한 `torch.cumsum` 예제는 재현되지 않아 Loop 예제를 유지했다(아래 지적 오류 참고). |
| 8 | FP8 Scaling, MX, NVFP4 | **이미 반영** | `:1466`에 Block Scaling, MXFP8/6/4와 NVFP4 표, Hopper FP8 누적 사례, Ada FP8 지원이 이미 있다. |
| 9 | RTX 3090 FP32 누산 71 TFLOPS와 Chapter 1의 140 | **이미 반영** | `:1462`에 GeForce의 FP16/FP32 누산 처리량 차이와 71 TFLOPS 기준 해석이 이미 있다. |
| 10 | Compute Capability 표 최신화와 Binary 호환 규칙 | **이미 반영** | `:216` 2.3절에 H200/B300/RTX 5090, `-gencode`, Cubin/PTX/`sm_90a` 호환 규칙, CUDA 13 지원 제거가 이미 있다. |
| 11 | Fusion과 Launch Overhead의 실제 수치 | **반영** | `:2284`에 $\tau=3\sim5$ μs, Eager CPU Overhead 5~20 μs, $N^*=2\tau BW/16\approx6.3\times10^5$, $N=2^{24}$에서 0.42 ms 대 0.14 ms 예상을 추가했다. |
| 12 | Profiling 명령이 Kernel을 지정하지 않고 Stall 목록이 없음 | **반영** | `:2888`의 `ncu`에 `-k regex:matmul_kernel --launch-skip 3`을 넣고 NVTX Range 사용법을 추가했다. `:2925`에 Long/Short Scoreboard, Barrier, MIO/LG/Math Pipe Throttle, Wait, Not Selected 표를 넣었다. |
| 13 | Triton 인자 특수화와 Auto-tuning `key` | **반영** | `:2629`에 `M_BUCKET` Key 예시, 1/16 배수 특수화, `do_not_specialize`, `reset_to_zero`/`restore_value`, `TRITON_PRINT_AUTOTUNING=1`을 추가했다. |
| 14 | Reduction(Warp Shuffle)과 Softmax 실습 근거 | **반영** | `:2424`에 `__shfl_xor_sync` 5단계 Butterfly, Warp 간 Shared Memory 합, Fused/Unfused RMSNorm의 HBM 왕복 차이를 추가했다. `:3250`에서 Fused Softmax를 Chapter 3 12절과 연결했다. |
| 15 | Grouped Ordering의 Program ID 매핑 코드 | **반영** | `:2228`에 Triton Tutorial의 `group_id`/`first_pid_m`/`group_size_m`/`pid_m`/`pid_n` 8줄과 1차원 Grid, Wave 기준 해석을 추가했다. |
| 16 | GPU 없이 Triton을 실행·디버깅하는 방법 | **반영** | `:1839`에 `TRITON_INTERPRET=1`, `tl.device_print`/`static_print`/`static_assert`, `compute-sanitizer`, `TRITON_CACHE_DIR`를 넣었다. |
| 17 | 2025~2026 Kernel DSL 생태계 | **반영** | `:1718`에 CUTLASS 4 CuTe DSL, Triton Gluon, cuTile Python, TileLang, ThunderKittens, Helion 표를 넣고 각 도구의 제어 범위를 구분했다. 출처는 아래에 적었다. |
| 18 | PyTorch FP32 matmul의 TF32 기본값 | **이미 반영** | `:1458`에 `allow_tf32` 기본값과 `set_float32_matmul_precision`이 이미 있다. |
| 19 | `torch.compile` Mode와 Graph Break | **반영** | `:2674`에 `default`/`reduce-overhead`/`max-autotune`/`max-autotune-no-cudagraphs` 표, `TORCH_LOGS="graph_breaks,recompiles"`, Chapter 4 Part 7 참조를 추가했다. |
| 20 | 이해도 테스트의 계산 문항과 Q6 해설 | **반영** | `:3077`의 끊긴 Q6 해설을 "센다"로 고쳤다. `:3139`~`:3177`에 Occupancy 66.7%, Tile Intensity 64 FLOP/B, M=1 GEMM Memory-bound 문항을 추가했다. |

## Chapter 3 항목별 처리

| # | 리뷰 항목 | 상태 | 처리와 근거 |
|---:|---|---|---|
| 1 | FLOPs 공식이 Layer 하나 기준인지와 $D=H_qd_h$ 가정 | **이미 반영** | `:436` 3.6절과 `:1972` 11.3절에 "Layer 하나 기준"과 $4BH_qS^2d_h$ 원형, Qwen3-32B 예외가 이미 있다. |
| 2 | Pre-Norm을 쓰는 이유, Final Norm, QK-Norm | **이미 반영** | `:1637` 9.5절에 Identity 경로와 Final RMSNorm, `:1661` 9.6절에 QK-Norm과 Logit 상한이 이미 있다. |
| 3 | SwiGLU 2/3 규칙과 I=14336 | **이미 반영** | `:1412` 8.5절에 2/3 규칙, Llama 2 11008, Llama 3 14336의 `ffn_dim_multiplier=1.3`, `:1438`의 $D^2$ 비교가 이미 있다. |
| 4 | RoPE Context 확장 기법 | **이미 반영** | `:901` 6.5절에 주파수별 1회전 Token 수, Position Interpolation, NTK-aware/YaRN, Llama 3 Base 500,000이 이미 있다. |
| 5 | FlashAttention Backward, 버전, Flash-Decoding | **이미 반영** | `:2255` 12.6절에 Recomputation, GEMM 5개, Split-KV 병합식, FA2/FA3가 이미 있다. `:3698`에 FA2·Flash-Decoding·YaRN 논문 행을 보강했다. |
| 6 | Prefill과 Decode 시간을 같은 GPU에서 비교 | **이미 반영** | `:2860` 부근에 8B 모델, Prompt 2,048, RTX 3090 기준 462 ms 대 17 ms, Decode 0.23 ms 대 17 ms 표가 이미 있다. |
| 7 | 하드웨어 기준이 RTX 3090 하나뿐 | **이미 반영** | `:2672` 14.4절과 `:2830` 부근 Estimator에 A100/H100/B200 선택지와 Ridge Point 표가 이미 있다. |
| 8 | 16.2 SDPA Backend 비교 코드가 실행되지 않음 | **반영** | `:3310`을 독립 실행 코드로 바꿨다. $B=1,H=32,S=8192,d=128$, BF16, Backend별 Peak 측정, 정확도 비교, `enable_gqa`/dtype/Head Dimension 조건을 넣었다. |
| 9 | 13장 메모리 분석이 Weight에서 끝남 | **이미 반영** | `:2376` 13.3절 뒤에 Korthikanti Activation 식, FlashAttention 적용 시 $34sbh$, Logits $[B,S,V]$ 예제, Chapter 6 참조가 이미 있다. |
| 10 | 다음 Token 선택(Sampling) | **이미 반영** | `:84` 1.2절에 Greedy, Temperature, Top-k, Top-p와 시뮬레이터, `:3115`의 `generate` 연결이 이미 있다. |
| 11 | 6PN 법칙의 출처, Recomputation, 예제 | **이미 반영** | `:2376` 13.3절에 Kaplan 2020, 8B×15T 계산, MFU 40%, $8PN$이 이미 있다. `:3694`에 Kaplan 논문 행을 보강했다. |
| 12 | `is_causal=True`가 Decode에서 틀리는 이유 | **이미 반영** | `:3115` 15.2절에 Top-left와 Bottom-right Mask 표가 이미 있다. 시뮬레이터 Mode 추가는 중복으로 판단해 넣지 않았다. |
| 13 | Softmax 포화와 시뮬레이터 표준편차 | **반영** | `:398`에 Jacobian $\operatorname{diag}(p)-pp^T$와 Gradient 소실 설명을 넣었다. `:428`의 표준편차 카드를 실제 `d3.deviation(scores)` 값(약 0.78)으로 고쳤다. |
| 14 | MQA/GQA 품질 Trade-off, Uptraining, TP 연결 | **반영** | `:645`에 MQA의 품질·학습 불안정, GQA 논문의 평균 Pooling Uptraining(원 학습량 약 5%), TP에서 KV Head 복제와 MLA DP Attention, Chapter 7 7.2절 참조를 추가했다. |
| 15 | RoPE 이외 위치 표현 | **반영** | `:809`에 Sinusoidal, Learned Absolute, ALiBi, RoPE, NoPE 비교표와 NoPE 연구(Haviv et al., 2022)를 추가했다. |
| 16 | 기호 N, P, M의 중복 | **반영** | `:170` 기호 표에 $P$(Parameter), $N$(학습 Token), $T$(생성 Token)를 넣고, $P$/$N$/$M$의 절별 의미를 명시했다. `:1996` 11.4절 Prompt 길이를 $P$에서 $S_p$로 바꿨고, `:797` 6.1절 Permutation Matrix를 $\Pi$로 바꿔 충돌을 없앴다. |
| 17 | Online Softmax 시뮬레이터와 코드 보완 | **반영** | `:2139`에 전체 Softmax 정답 카드, Tile별 보정 계수, 처리 완료 시 일치 확인을 추가했다. `:2188`과 `:2251`에 모든 Score가 $-\infty$일 때 NaN 처리 방법을 넣었다. |
| 18 | RMSNorm의 이유와 구현 차이 | **반영** | `:1549`에 Re-centering 생략의 실험 근거, Reduction 1회, Bias 제거, HF Llama의 dtype 복원과 Gemma의 $(1+\gamma)$ 차이를 추가했다. |
| 19 | 이해도 테스트와 참고 자료 | **반영** | `:3627`~`:3681`에 Batch 76, MLA 9.2 GB, Online Softmax 보정, GQA AI 문항을 추가했다. `:3690`~`:3703`에 Online Softmax, Kaplan, FA2, Flash-Decoding, YaRN, DeepSeek-V3 행을 추가했다. |

## 지적 오류로 판단한 세부 제안

1. **Chapter 2 FP32 Accumulation의 `torch.cumsum` 예제** — 리뷰는 `torch.ones(4096, dtype=torch.float16).cumsum(0)`이 2,048에서 멈추는 것으로 확인하라고 제안했다. 그러나 PyTorch의 `cumsum`은 내부적으로 더 넓은 형식으로 누적하므로 이 코드로는 순차 FP16 누적의 정지가 재현되지 않는다. 현재 본문(`:1429`)의 Python Loop 예제가 맞고, 이 설명을 유지했다.
2. **Chapter 2 Fusion 교차점의 계수** — 리뷰 제안의 $N^*=3\tau BW/24$는 두 식 $3\tau+24N/BW$와 $\tau+8N/BW$를 같다고 놓은 유도와 맞지 않는다. 올바른 식은 $N^*=2\tau BW/16$이다. $\tau=5$ μs, $BW=1$ TB/s에서는 우연히 같은 $6.25\times10^5$이 나오지만, 계수를 정확한 식으로 적었다(`:2284`).

## 채택하지 않은 세부 제안과 이유

- **`prune_configs_by` 소개(Chapter 2 Auto-tuning)** — Triton 공식 문서에서 인자 이름과 동작을 확인하지 못해 넣지 않았다. `do_not_specialize`, `reset_to_zero`, `restore_value`, `TRITON_PRINT_AUTOTUNING`은 넣었다.
- **TTGIR Layout 색칠 시뮬레이터(Chapter 2 10.3)** — Layout 네 값을 격자에 색칠하는 OJS 시뮬레이터는 교육 효과에 비해 구현·검증 비용이 크다고 판단했다. 대신 16×32 유도와 128-bit Load 계산을 본문에 넣었다.
- **`ncu --set full`(Chapter 2 16.2)** — 측정 시간이 크게 늘고 필요한 Section은 이미 나열되어 있어, `--section` 목록과 `-k`/`--launch-skip`만 보강했다.
- **`is_causal`용 Decode Mode 시뮬레이터(Chapter 3 4.2)** — 15.2절의 Top-left/Bottom-right 표가 같은 내용을 더 직접적으로 보여 주므로 중복으로 판단했다.
- **Blackwell용 FlashAttention-4 세부(Chapter 3 12.6)** — 모델명·버전·성능 수치를 원문으로 확인하지 못해 구체적으로 쓰지 않았다. 현재 문장처럼 "후속 버전이 발표되었으나 세부는 다루지 않는다"로 두었다.

## 다른 장과의 일관성 확인

- Chapter 2의 Ridge Point 140 FLOP/B, 71 TFLOPS FP32 누산, 936 GB/s 기준과 Chapter 3의 75.9 FLOP/B를 그대로 맞췄다.
- Chapter 2 9.2절의 Pipeline 하한을 $\max(NL,NC)$로 적어 Chapter 1 Roofline의 $\max(Q/BW,F/P)$와 같은 구조임을 드러냈다.
- Chapter 2 13.4절에서 Softmax를 Chapter 3 12절로 넘기고, Chapter 3 12.4절에서 보정 계수를 Chapter 2의 Reduction·Pipeline 설명과 충돌 없이 설명했다.
- Chapter 3 5.4절의 GQA와 TP 연결은 Chapter 7 7.2절을 참조하고, 14.6절의 MLA 242 FLOP/B와 7.6절 계산을 유지했다.
- Chapter 3 11.4절의 Prompt 길이를 $S_p$로 바꾸면서 13.3절의 $P$(Parameter), 14.1절의 $N$(GEMM 출력 열)과 구분했다. 6.1절 Permutation Matrix는 $\Pi$로 바꿨다.
- Chapter 2 15.1절의 CUDA Graph 제약은 Chapter 4 Part 7을 참조한다.

## 후속 검토(attempt 2) 반영

### 1. Pipeline Stage 정상상태 모델 재유도

- 지적: 기존 계산의 `stall = Λ - (S-1)C`는 Load를 하나씩 순서대로 기다리는 모델이라, 여러 Load를 미리 발행하는 Pipeline의 정상상태 처리율을 과소평가한다.
- 수정: `chapters/02-cuda-triton.qmd:1647`~`:1663`에서 정상상태 주기를 다시 유도했다. Load $S-1$개를 동시에 진행시킬 수 있으므로 Compute($P\geq C$), Load 대역폭($P\geq L$), Latency($(S-1)P\geq\Lambda$)를 모두 만족해야 하고, 따라서 $P_{\text{steady}}=\max(C,L,\Lambda/(S-1))$이다. Compute 활용률은 $C/P$, 필요 Stage는 $\lceil\Lambda/\max(C,L)\rceil+1$이다.
- 예시: $\Lambda=600$, $L=100$, $C=200$에서 $S=2$는 $P=600$·33%, $S=3$은 $P=300$·67%, $S=4$는 $P=200$·100%다. 기존의 "매 Tile 400 Cycle 대기"는 $S=2$에만 해당하므로 그 범위로 한정했다.
- 가정: Load Engine 하나, $\Lambda\geq L$, Load를 가능한 한 일찍 발행, $N$이 충분히 큼, 다른 Stall 없음. $\Lambda=L$, $S=2$이면 $P=\max(L,C)$가 되어 9.2절의 $L+C+(N-1)\max(L,C)$와 일치한다.
- Calculator도 $\Lambda,L,C,S$ 입력과 $P$, Compute/Load 활용률, 필요 Stage, Tile당 유휴 Cycle을 표시하도록 바꿨다(`:1665`).

### 2. Vectorized Load와 `convert_layout`의 조건부 표현

- 지적: 128-bit Load 생성과 `convert_layout`의 Shared Memory 왕복은 정렬·Layout·Backend에 따라 달라지는데 필연적으로 서술했다.
- 수정: `:1827`에서 "주소가 16 Byte 경계에 정렬되어 있고 Compiler가 Vectorization을 선택하면 생성될 수 있다"로, Mask·Stride로 연속성이나 정렬이 보장되지 않으면 더 작은 Load로 나뉠 수 있다고 고쳤다.
- `:1829`에서 `convert_layout`은 "Layout 조합에 따라 Shared Memory 왕복을 만들 수 있다"로, Warp Shuffle이나 즉시 변환으로 처리되는 경우도 있으며 비용은 Layout·Backend에 따라 다르다고 고쳤다.

## 검증

- `git diff --check` 통과(공백 오류 없음).
- 수정 파일 확인: `git status --short` 결과 `chapters/02-cuda-triton.qmd`, `chapters/03-transformer.qmd` 2개만 변경.
- OJS 구문 검사: Chapter 2 31개 Block, Chapter 3 39개 Block을 Node `new Function`으로 검사해 오류 0건. Chapter 2의 기존 `coal = { ... }` reactive assignment 1개는 OJS 문법이라 검사 대상에서 제외했다.
- 수식 구분자 `$$` 개수: Chapter 2 134개, Chapter 3 432개로 모두 짝수.
- 새 수치를 Python으로 재계산해 본문과 대조했다: $N^*=6.25\times10^5$, 정상상태 $P$ 600/300/200, 필요 Stage 4, Tile AI 64, Occupancy 66.7%, MLA 9.21 GB, Score 4 GiB, RTX 3090 Ridge 75.9, Batch 76.

## 미검증

- Quarto 렌더링은 금지되어 수행하지 않았다. OJS 카드와 표의 실제 화면 배치는 렌더링 후 확인이 필요하다.
- GPU에서 Triton/CUDA 코드, `ncu`, SDPA Backend Peak Memory를 실행하지 않았다. SDPA 코드의 8 GiB대 Peak와 Backend 지원 여부는 실제 GPU·PyTorch 버전에서 확인해야 한다.
- `TRITON_PRINT_AUTOTUNING`, `do_not_specialize`, `reset_to_zero`는 공식 문서와 널리 쓰이는 사용례를 기준으로 적었으나, 설치된 Triton 버전에 따른 차이는 실행 확인이 필요하다.
- Pipeline 정상상태 모델과 Calculator는 해석 모델이다. 실제 Kernel의 동시 Load 한도, Memory Controller, Shared Memory 용량, Bank Conflict는 반영하지 않았으므로 실측 처리율과 다를 수 있다.
- ThunderKittens 2.0, Helion 1.0 등 2026년 이후 세부 버전 변화는 본문에서 다루지 않았다.

## 출처

- NVIDIA CUDA 13.1 CUDA Tile/cuTile Python: <https://developer.nvidia.com/blog/nvidia-cuda-13-1-powers-next-gen-gpu-programming-with-nvidia-cuda-tile-and-performance-gains>, <https://github.com/NVIDIA/cutile-python>
- CUTLASS 4.0 CuTe DSL: <https://github.com/NVIDIA/cutlass>
- Triton Gluon(2025): <https://github.com/triton-lang/triton>
- TileLang: <https://arxiv.org/abs/2504.17577>
- ThunderKittens: <https://arxiv.org/abs/2410.20399>, <https://github.com/HazyResearch/ThunderKittens>
- Helion(PyTorch, 2025): <https://github.com/pytorch/helion>
- GQA Uptraining: <https://arxiv.org/abs/2305.13245>
- NoPE: <https://arxiv.org/abs/2204.13317>
- PyTorch SDPA(`enable_gqa`, Backend 조건): <https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>
- RTX 3090 FP16/FP32 누산 수치: NVIDIA GA102 백서 <https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf>


## 담당 3: Chapter 4~5

- 이 문서는 attempt 1 보고서를 갱신한 것이다. attempt 2에서 Chapter 5의 Channel–SM 점유 표현과 DP/TP Peak 기준을 조건부 근사로 바로잡았다.

- 담당 파일: `chapters/04-model-serving.qmd`, `chapters/05-distributed.qmd`
- 검토 기준: `docs/content-review.md`의 Chapter 4·5 `[중]`, `[하]` 항목 전체
- 원칙: `[상]` 항목과 이미 본문에 반영된 항목은 재수정하지 않음. 새로 반영한 부분은 현재 원고의 문체·기호·절 구조를 따름.
- 결과 요약: Chapter 4 19건 + Chapter 5 19건 = 38건 대조. 새로 반영 26건(그중 Chapter 5 Tree 항목 1건은 원 제안의 지적 오류를 바로잡아 반영), 이미 반영 12건. 별도로 세부 주장을 보류·부분 보류한 3건이 있다. attempt 2에서 Chapter 5의 SM 점유와 Peak 기준 2건을 조건부 근사로 정밀화했다.

## 1. 변경 파일

- `chapters/04-model-serving.qmd`
- `chapters/05-distributed.qmd`
- 이 보고서(`담당 보고서`)만 담당 파일 밖에 작성했다.

attempt 2의 후속 수정은 `chapters/05-distributed.qmd`만 변경했다.

렌더링, 배포, 커밋, 다른 에이전트 실행은 하지 않았다.

## 2. Chapter 4 항목별 결과

| # | 우선순위 | 항목 | 상태 | 근거·변경 위치 |
|---|---|---|---|---|
| 1 | 중 | Part 10·12 엔진 현황(vLLM V1, TensorRT-LLM PyTorch 기본) | 이미 반영 | 10.4절의 V1 Recompute·KV Connector 설명, 12.1절의 V1 기준 문단, 12.3절의 TensorRT-LLM 1.0 PyTorch 기본·1.2 Engine Build 제거 설명이 이미 있음. TensorRT-LLM 1.0/1.2 Release Notes로 사실 확인 |
| 2 | 중 | Decode Roofline Simulator GPU 선택·메모리 초과 표시 | 이미 반영 | 2.4절에 A100/H100/H200/B200 프리셋, HBM 초과 경고, 최대 Batch 카드가 이미 있음 |
| 3 | 중 | KV 전송 비용의 비교 대상·대역폭 표기 | 이미 반영 | 9.3절에 같은 Prompt의 Prefill 시간 열, NVLink 4 방향당 450GB/s 표기, 400Gbps RDMA 기준, TP Shard 병렬 전송 설명이 이미 있음 |
| 4 | 중 | Pool 크기 산정의 SLO 의존성 | 이미 반영 | 9.4절이 $C_d(\mathrm{SLO}_{TPOT})$, $C_p(\mathrm{SLO}_{TTFT})$로 정의하고 TPOT 20ms/30ms 예시와 DistServe 연결을 이미 포함 |
| 5 | 중 | CUDA Graph Launch Overhead·Padding·Piecewise | 이미 반영 | 7.1절의 Kernel 수×Launch 비용 추정, 7.3절의 Padding 더미 Slot·25% 비용·piecewise 설명이 이미 있음 |
| 6 | 중 | 10.5절 Scheduler의 Chunked Prefill·FCFS·Preemption | 이미 반영 | 10.5절 코드가 `min(req.pending_tokens, budget)`, Preempt 분기, waiting `break`로 이미 수정되어 있음 |
| 7 | 중 | Multi-GPU·클러스터 단위 Serving | 반영 | `9.5 클러스터 단위 Serving` 신설. 인스턴스 내부 TP/EP/DP Attention(Chapter 7 §23, Chapter 9 §22 참조), Prefix-aware Routing, KV 계층 저장(LMCache·SGLang HiCache·Mooncake Store)을 추가 |
| 8 | 중 | Serving 양자화·Structured Output | 반영 | `12.5 Serving에서의 양자화`와 `12.6 Structured Output` 신설. Weight-only/W8A8/KV FP8/FP4 비교표와 Roofline 해석, Grammar Logit Mask 설명 추가. 2.4절 시뮬레이터에 `KV Cache Precision`(BF16/FP8) 추가 |
| 9 | 중 | M/M/1 기호 정의·Little's Law 용량 계획 | 이미 반영 | 11.4절에 $\mu$, $\rho$, $W=1/[\mu(1-\rho)]$, Little's Law→KV 메모리→GPU 수 예시가 이미 있음 |
| 10 | 중 | 14.2절 Benchmark의 Goodput·KV 지표 | 반영 | 14.2절 명령에 `--goodput ttft:500 tpot:50` 추가, `/metrics`에서 KV·Preemption 확인하는 `curl` 예시, `prefix_repetition` Dataset 예시, `--request-rate`의 Poisson 가정 설명 추가 |
| 11 | 중 | Persistent Batch·Selective Batching·Teacher Forcing·Async Scheduling 정의 | 반영 | 7.4절 `CPU 오버헤드를 줄이는 다른 기법` 신설(Persistent Batch, Async Scheduling), 4.4절에 Orca Selective Batching 연결, 8.2절에 Teacher Forcing 한 줄 정의 추가 |
| 12 | 중 | Speculative Decoding과 Continuous Batching의 상호작용 | 반영 | 8.4절에 Paged KV Rollback(`num_computed_tokens` 되돌림, Slot 덮어쓰기, Block 반환)과 요청별 Query 길이·CUDA Graph 영향 추가. 8.6절에 Tree Attention Mask, EAGLE-3·MTP·n-gram 현황 추가 |
| 13 | 하 | 3.2절 External Fragmentation 그림·논문 수치 | 반영 | 3.2절에 External Fragmentation Mermaid 그림과 PagedAttention 논문 수치(기존 20.4~38.2%, vLLM 96.3%, 낭비 4% 미만) 추가. arXiv:2309.06180 |
| 14 | 하 | 3.4절 20 GiB KV 공간의 근거 | 반영 | 3.4절에 A100 80GB·utilization 0.9 예산 분해표(가중치 14GB, Activation/Graph 약 5GB, KV 약 53GB, Block 약 27,000, Context 2K 요청 약 200) 추가. 20GiB는 보수적 예시임을 명시 |
| 15 | 하 | Chapter 3과 기호 불일치($S$, $H_{KV}$) | 반영 | 3.3절에 "$S$는 Block Size이며 Chapter 3의 시퀀스 길이 $S$와 다르다", $H_{kv}$와 $H_{KV}$는 같은 값이라는 설명 추가 |
| 16 | 하 | 기준 GPU가 A100뿐 | 반영 | 2.3절에 A100/H100/B200의 dense BF16·HBM·Ridge Point 비교표와 "세대가 바뀌어도 Decode는 Memory-bound" 해석 추가. NVIDIA 사양서 링크 |
| 17 | 하 | 8.5절 시뮬레이터 아래 고정 문장 | 이미 반영 | 현재는 시뮬레이터가 빠르다/느리다를 동적으로 출력하고, 정적 "빠르다" 문장은 없음 |
| 18 | 하 | Part 15 논문 목록 보강 | 반영 | Splitwise, Mooncake, Medusa, vAttention, Flash-Decoding, EAGLE-2, EAGLE-3, FlashInfer, Chen et al. Speculative Sampling 추가 |
| 19 | 하 | Quiz가 CUDA Graph·Scheduling·Little's Law·계산을 다루지 않음 | 반영 | Chapter 4 Quiz에 계산·개념 문항 4개 추가: 4K×50 KV=25GiB, $\alpha=0.8,k=4$ 기대 3.36, CUDA Graph가 Decode에 유리한 이유, $\lambda=20,W=3$이면 $L=60$ |

## 3. Chapter 5 항목별 결과

| # | 우선순위 | 항목 | 상태 | 근거·변경 위치 |
|---|---|---|---|---|
| 1 | 중 | NVLink·NVSwitch 세대 사양·NVL72 | 이미 반영 | 2.4절에 NVLink 3~6 세대표와 단방향/양방향 구분, 2.5절에 HGX 8-GPU와 NVL72 설명이 이미 있음. NVLink 6 Link 수는 "확인하지 않음"으로 보수적으로 둠 |
| 2 | 중 | Tree 시뮬레이터가 파이프라이닝 없는 Tree만 비교 | 반영(지적 오류 수정 포함) | 8.2절 시뮬레이터에 Pipelined Tree($k^*$, $T^*$) 곡선·카드 추가, 8.4절에 Recursive Halving/Doubling 시간식 추가. 다만 원 제안의 "N=256에서 16배"는 산술 오류다. 단순 Tree의 대역폭 항 $2\lceil\log_2N\rceil M/B$는 $N=256$에서 $16M/B$, Ring은 $2M/B$이므로 비율은 8배다. 본문은 8배로 유지·명시 |
| 3 | 중 | NCCL Protocol(Simple·LL·LL128)의 차이 | 반영 | 9.6절 표에 동기화 방식·유효 대역폭 추가. Simple≈100%, LL 25~50%, LL128≈93.75%, LL128의 128B 원자성 조건 설명. Demystifying NCCL(arXiv:2507.04786)과 NCCL #281 인용 |
| 4 | 중 | Channel=Thread Block(SM)과 SM 점유 | 반영(조건부 근사로 수정) | 9.5절에 "Channel 하나가 CTA 하나에 대응하는 것은 일반적이지만 CTA 수와 점유 SM 수는 같지 않다"고 명시. 여러 CTA가 같은 SM에 상주할 수 있으므로 점유 SM은 CTA당 Thread/Register/Shared Memory와 Occupancy에 따라 달라지고, CTA가 SM을 가득 채울 때만 Channel 수가 점유 SM 수의 상한에 가까워진다. 10.1절 Slider는 Channel 수에서 유도하지 않고 통신 CTA가 점유하는 SM 용량 비율 $s$를 가정한 조건부 근사로 설명 |
| 5 | 중 | TP Decode의 One-shot/Two-shot All-Reduce | 반영 | 13.3절에 One-shot·Two-shot 시간식과 8KiB·TP=4/8 비교표(약 9.03/3.03/1.55μs, 21.03/3.03/1.63μs) 추가. 15.2절 시뮬레이터에 Ring/One-shot 선택 추가 |
| 6 | 중 | 서버 1대 `NCCL_ALGO=Tree` 실험의 한계 | 이미 반영 | 14.6절이 "서버 1대에서는 Tree가 Chain이 된다"는 조건과 서버 2대 Ring/Tree 비교 명령을 이미 포함 |
| 7 | 중 | α=5μs, B=50GB/s 가정의 하드웨어·α 구성 | 이미 반영 | 6.1절에 α 구성 요소표, NVLink/InfiniBand 구분, 서버 간 400Gbps NIC 기준 명시가 이미 있음. 7.6절도 서버 간/NVLink 재계산을 포함 |
| 8 | 중 | Communication Intensity 실제 Parallelism 예 | 반영(Peak 조건 명시) | 15.1절에 DP($I\approx3T/b_g$, BF16 1.5T, GPU당 약 13,000 Token)와 TP($I\approx6H/[(N-1)b]$, H=4096·N=4에서 약 4,096 FLOPs/Byte) 계산 추가. 먼저 $P_{\text{peak}}$ 100%, Overlap 0, 이상적 $B$ 기준선을 제시하고, 실제로는 $I_{\text{comm}}\gtrsim P_{\text{peak}}\eta_c(1-o)/B_{\text{eff}}$로 비교해야 함을 명시 |
| 9 | 중 | Hang 진단 도구·NCCL 호출의 CPU 비동기성 | 반영 | 14.7절에 "Collective는 CPU에서 비동기" 설명, `init_process_group(timeout=...)`, `TORCH_NCCL_ASYNC_ERROR_HANDLING`, `TORCH_NCCL_TRACE_BUFFER_SIZE`, `TORCH_NCCL_DUMP_ON_TIMEOUT`, `TORCH_DISTRIBUTED_DEBUG=DETAIL`, Flight Recorder Sequence 비교 절차 추가. PyTorch 문서 링크 |
| 10 | 하 | Variable-size All-to-All의 수신 크기 교환 | 반영 | 5.7절에 `send_counts`→`recv_counts` 교환 All-to-All 코드와 `.tolist()` CPU 동기화 비용, Chapter 9 Dispatch 연결 추가 |
| 11 | 하 | 5.6절 그림과 7.4절 Reduce-Scatter Chunk 위치 | 반영 | 7.4절에 "시뮬레이터는 Rank $r$이 Chunk $(r+1)\bmod N$을 갖도록 시작 위치를 잡았다. API 의미대로 Rank $i$가 Chunk $i$를 갖게 하려면 시작 Chunk를 한 칸 옮기면 된다"는 설명 추가 |
| 12 | 하 | GPUDirect RDMA 동작 조건·PCIe 거리 | 반영 | 3.5절에 PIX/PXB vs PHB/SYS, `nvidia-peermem`/DMA-BUF, `NCCL_NET_GDR_LEVEL`, 12.1절 연결 추가. 14.6절 환경변수 표에 `NCCL_NET_GDR_LEVEL` 추가 |
| 13 | 하 | torchrun 환경변수·Rendezvous | 반영 | 4.1절에 `RANK`·`LOCAL_RANK`·`WORLD_SIZE`·`LOCAL_WORLD_SIZE`·`MASTER_ADDR`·`MASTER_PORT` 표와 TCPStore Handshake, `device_id` 권장 설명 추가 |
| 14 | 하 | Ring All-Reduce 대역폭 최적성 논증 | 이미 반영 | 8.6절 첫머리에 "GPU만 덧셈을 한다"는 가정의 하한 논증과 In-network Reduction에서 하한이 깨지는 설명이 이미 있음 |
| 15 | 하 | 1.1절 80GB GPU 예시가 2026년 기준 약함 | 반영 | 1.1절에 H200 141GB/B200 180GB/B300 288GB 표와 "용량이 늘어도 405B·MoE·KV Cache·학습 16B/Param 때문에 분산이 필요하다"는 설명 추가 |
| 16 | 하 | PCIe Gen6 미다룸 | 반영 | 2.2절 표에 Gen6 64GT/s·x16 128GB/s(Raw)·256GB/s(Raw) 추가, PAM4/FLIT 때문에 128b/130b 식을 쓸 수 없다는 설명, 800Gbps NIC가 Gen5 x16(63GB/s)을 넘는다는 계산 추가. PCI-SIG 링크 |
| 17 | 하 | 기호·기준 수치 불일치($M$, HBM, Gradient dtype) | 반영(일부는 주석 방식) | 6.1절 메모리 접근량을 $Q$로 바꿔 Part 15와 통일, 2.6절 HBM을 H100 3.35TB/s로 표기, 15.1(3TB/s)과 15.2(2TB/s)의 가정 차이를 명시, 13.1절에 FP32 Gradient면 49GB·약 980ms로 2배가 된다는 조건 추가 |
| 18 | 하 | 핵심 참고 문헌 누락 | 반영 | Thakur et al.(2005), Sanders et al.(2009), SHARP(2016), Horovod(2018), PyTorch DDP(VLDB 2020), Demystifying NCCL(2025) 추가 |
| 19 | 하 | Quiz가 busbw·$M_{critical}$·서버 간 링크를 확인하지 않음 | 반영 | Chapter 5 Quiz에 3문항 추가: 16 GPU algbw 40GB/s→busbw 75GB/s, $\alpha=2\mu s$·B=400GB/s→800KB, 서버 2대 Ring의 병목은 NIC(50GB/s) |

## 4. 지적 오류

1. **Chapter 5 중 "Tree 시뮬레이터" 항목의 "N=256에서 Ring보다 약 16배 느리다"**
   - 원 제안의 산술이 틀렸다. 파이프라이닝하지 않은 Tree의 대역폭 항은 $2\lceil\log_2N\rceil M/B$이고, $N=256$이면 $16M/B$다. Ring의 대역폭 항은 $2M/B$이므로 비율은 16이 아니라 8이다.
   - 현재 원고는 8.1절에서 "Ring의 $2M/B$보다 $\lceil\log_2N\rceil$배 크다. $N=256$이면 8배"라고 이미 정확히 서술하고 있었다. 이번 편집에서는 8배를 유지하고, Pipelined Tree 비교를 추가했다.

2. **Chapter 4 하 "B200 Ridge Point 약 280"**
   - 오류는 아니지만 SKU·대역폭 가정에 따라 280~292로 달라진다. 2.3절 표는 B200 HGX의 2.25 PFLOPS/7.7TB/s로 약 292를 썼고, "SKU와 전력 설정에 따라 다르다"고 명시했다.

3. **Chapter 5 중 "LL 유효 대역폭 약 50%"**
   - 원 제안은 LL을 약 50%로 단정했지만, 문헌은 25~50% 범위로 본다. 9.6절 표는 25~50%로 보수적으로 적었다.

## 5. 보류·부분 보류와 이유

1. **Chapter 4 중 Multi-GPU Serving의 프레임워크 기능·시장 현황**
   - 구조(인스턴스 내부 TP/EP/DP Attention, Prefix-aware Routing, KV 계층 저장)는 반영했다.
   - NVIDIA Dynamo, llm-d, SGLang Router의 2026년 기능 비교·도입률·수치는 1차 문서를 충분히 대조하지 못해 수치 없이 이름만 예시로 남겼다. 특정 버전의 기능을 단정하지 않았다.

2. **Chapter 5 중 NVLink 6/Rubin의 Link 수·출시 시점**
   - 2.4절 표의 NVLink 6는 "발표 사양, Link 수 확인하지 않음"으로 유지했다. 대역폭 3.6TB/s(양방향)는 NVIDIA 발표 값이지만, Link 수와 제품 출시 시점은 공급사 자료 확인이 필요해 보류했다.

3. **Chapter 5 하 기호·HBM 기준의 전면 통일**
   - 6.1절 $M\to Q$, 2.6절 H100 3.35TB/s, 15.1/15.2의 가정 차이 주석, 13.1절 Gradient dtype 조건으로 불일치를 해소했다.
   - 다만 2.6(3.35TB/s), 15.1(3TB/s), 15.2(2TB/s)를 하나의 GPU 사양으로 전면 통일하지는 않았다. 각 절이 서로 다른 설명 목적(A100 vs H100 vs 상대 비교)을 갖고 있어, 한 값으로 바꾸면 다른 절의 계산 예제가 어긋나기 때문이다. 대신 각 절에 가정을 명시하는 방식을 택했다.

## 6. attempt 2 후속 수정

1. **Chapter 5 9.5절 Channel=CTA와 SM 점유**
   - 기존: "Channel 하나 = CTA 하나이므로 Channel 수가 곧 점유 SM 수"라는 단정.
   - 수정: Channel 하나가 CTA 하나에 대응하는 것은 일반적이지만, CTA 하나가 SM 자원을 모두 쓰지 않으면 여러 CTA가 같은 SM에 동시에 상주할 수 있다고 명시했다. 점유 SM 수는 CTA 수, CTA당 Thread/Register/Shared Memory, SM당 CTA 수용량, Occupancy에 따라 결정된다. CTA가 SM을 가득 채우는 구성에서만 Channel 수가 점유 SM 수의 상한에 가까워진다.
   - 10.1절 Overlap 시뮬레이터의 $s$는 Channel 수에서 직접 유도한 값이 아니라, 통신 CTA가 점유하는 SM 용량 비율을 가정한 조건부 근사임을 명시했다. $T_c/(1-s)$도 SM 용량에 Compute가 비례한다는 단순화다.

2. **Chapter 5 15.1절 DP/TP Peak 기준**
   - 기존: $P_{\text{peak}}/B$만으로 20,000, 2,222, 20,000을 계산해 실제 조건과 혼동할 여지가 있었다.
   - 수정: 먼저 $P_{\text{peak}}$ 100%, Overlap $o=0$, 이상적 $B_{\text{eff}}=B$ 기준선임을 밝혔다. 실제 비교식은 $I_{\text{comm}}\gtrsim P_{\text{peak}}\eta_c(1-o)/B_{\text{eff}}$이며, 달성 효율 $\eta_c$(MFU)와 Overlap $o$는 요구 Intensity를 낮추고 유효 대역폭 $B_{\text{eff}}<B$는 높인다. 예로 $\eta_c=0.4$, $o=0.5$, $B_{\text{eff}}=40$GB/s이면 DP 기준이 20,000에서 5,000으로 낮아진다. 본문의 13,000 Token과 4,096 FLOPs/Byte는 이상적 기준선임을 명시했다.

## 7. 검증

- `git diff --check` 통과(공백 오류 없음).
- 두 파일의 코드 Fence 수가 짝수임을 확인(04: 132, 05: 180).
- 수정한 OJS Block의 괄호·중괄호·대괄호 개수가 맞는지 Python으로 확인.
- 새로 넣은 수치를 다시 계산했다.
  - 4K×50 KV Cache: $512\text{ MiB}\times50=25\text{ GiB}$.
  - $\alpha=0.8,k=4$: $(1-0.8^5)/0.2\approx3.36$.
  - Little's Law: $20\times3=60$.
  - One-shot/Two-shot/Ring 8KiB: TP=4에서 약 1.55/3.03/9.03μs, TP=8에서 약 1.63/3.03/21.03μs.
  - 16 GPU busbw: $40\times2\times15/16=75$GB/s.
  - $M_{critical}$: $2\mu s\times400$GB/s $=800{,}000$B.
  - DP Communication Intensity: $1.5T\ge20{,}000$ → $T\ge13{,}333$.
  - TP Communication Intensity: $6\times4096/(3\times2)=4{,}096$ FLOPs/Byte.
  - 조건부 DP 기준: $1000\times0.4\times0.5/40=5{,}000$ FLOPs/Byte(이상적 50GB/s이면 4,000).
- 주요 최신 정보는 원문을 확인했다.
  - vLLM `bench serve`의 `--goodput`, `prefix_repetition`: https://docs.vllm.ai/en/stable/cli/bench/serve
  - PagedAttention 수치: Kwon et al., SOSP 2023, https://arxiv.org/abs/2309.06180
  - NVIDIA A100/H100/Blackwell 사양: NVIDIA Data Center 페이지 및 Blackwell Datasheet
  - PCIe 6.0: https://pcisig.com/pci-express-6.0-specification
  - PyTorch NCCL 환경변수: https://docs.pytorch.org/docs/main/torch_nccl_environment_variables.html
  - NCCL 환경변수: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
  - NCCL Protocol: Demystifying NCCL, https://arxiv.org/abs/2507.04786 및 NCCL #281
  - vLLM V1 Persistent Batch: https://vllm.ai/blog/2025-01-27-v1-alpha-release
  - TensorRT-LLM 1.0/1.2 Release Notes: https://github.com/NVIDIA/TensorRT-LLM/releases
  - EAGLE-3: https://arxiv.org/abs/2503.01840
  - DeepSeek-V3 MTP: https://arxiv.org/abs/2412.19437

## 8. 미검증

- Quarto 렌더링과 OJS 시뮬레이터 실행은 금지되어 하지 않았다. 따라서 새 Slider·카드·Mermaid 그림의 실제 브라우저 동작은 미검증이다.
- 실제 GPU, vLLM, nccl-tests를 실행하지 않았다. 14.2절 명령, `prefix_repetition` Dataset, `/metrics` Metric 이름은 문서 기준이며 환경·버전에 따라 다를 수 있다.
- Chapter 4 Multi-GPU Serving의 프레임워크 현황과 Chapter 5 NVLink 6/Rubin 세부 사양은 일부만 확인했다.
- GPU SKU별 TFLOPS·HBM 대역폭·용량은 제조사 표기와 전력 설정에 따라 달라질 수 있다.
- 절 번호와 line number는 편집 후 기준이며, 이후 편집에서 달라질 수 있다.


## 담당 4: Chapter 6~7

- 담당: Chapter 6(`chapters/06-data-parallelism.qmd`), Chapter 7(`chapters/07-tensor-parallelism.qmd`)
- 기준 문서: `docs/content-review.md`의 Chapter 6·7 `[중]`, `[하]` 항목 전부
- 원칙: `[반영함]`(우선순위 상) 항목은 재수정하지 않았고, 중·하 항목 중 이미 본문에 반영된 것은 그대로 두었습니다.
- 변경 파일: 위 두 파일만. 렌더링·배포·커밋·다른 에이전트 실행은 하지 않았습니다.
- attempt 1의 편집을 유지하고, 후속 검토 2건(HSDP Shard 가정, GQA 균등 분할 조건)을 반영했습니다. 상세는 8절.

## 1. 결과 요약

| 구분 | 항목 수 | 반영 | 이미 반영 | 보류·부분 | 별도 메모(지적 오류) |
|---|---:|---:|---:|---:|---:|
| Chapter 6 중·하 | 18 | 12 | 6 | 0 | 1(퀴즈 수치, 반영 항목에 포함) |
| Chapter 7 중·하 | 19 | 18 | 0 | 1 | 0 |
| 합계 | 37 | 30 | 6 | 1 | 1 |

- 상태 합계는 30 + 6 + 1 = 37입니다. Chapter 6 #16은 "반영"이면서 검토안 수치 하나를 고친 경우라 별도 메모로 표시했습니다.

- Chapter 6은 3.2~3.5절, 25절 Offloading, 31.1절 일부가 이미 보강되어 있어 해당 항목은 재수정하지 않았습니다.
- Chapter 7은 중·하 항목 대부분이 아직 반영 전이어서, 수식·표·계산기·퀴즈를 중심으로 보강했습니다.
- `docs/content-review.md`가 제안한 퀴즈 수치 하나(70B, 1,024 GPU, 3M tokens/s)는 MFU 124%가 되어 물리적 상한을 넘습니다. 그대로 쓰지 않고 1.2M tokens/s(약 50%)로 고쳐 반영하고 이유를 남겼습니다.

## 2. Chapter 6 항목별 대조

| # | 검토 항목(우선순위) | 상태 | 조치와 근거 |
|---:|---|---|---|
| 1 | 3.2절 BF16 예시가 BF16만의 문제가 아님(중) | 이미 반영 | ULP 정의, $2^{-8}$/$2^{-11}$/$2^{-24}$ 표, Stochastic Rounding·Kahan Summation이 이미 있음(`06:229-253`). 수정하지 않음 |
| 2 | Loss Scaling과 FP32 유지 연산(중) | 이미 반영 | 3.4절에 Dynamic Loss Scaling, `GradScaler`, FP32 Reduction, `reduce_dtype`·`logits.float()` 이유가 있음(`06:345-353`). 수정하지 않음 |
| 3 | 16 Bytes/Param 변형 표(중) | 이미 반영 | AMP·Megatron·FSDP2·8-bit Adam·순수 BF16 비교 표가 있음(`06:332-341`). 수정하지 않음 |
| 4 | FP8 학습과 저정밀 Optimizer State(중) | 이미 반영 | 3.5절에 E4M3/E5M2, Per-tensor/Block-wise Scaling, DeepSeek-V3, MXFP8, FP8 All-Gather, 8-bit Adam, NVFP4 언급이 있음(`06:357-368`). 수정하지 않음 |
| 5 | CPU Offloading Step당 비용 정량화(중) | 이미 반영 | 25절에 7B 기준 D2H/H2D 28GB, PCIe 1.12초, CPU Adam 1.31초, GPU 3.48초, Delayed Parameter Update가 있음(`06:2074-2075`). 수정하지 않음 |
| 6 | HSDP 통신 시간을 Global FSDP와 정량 비교(중) | 반영 | 31.1절 계산기를 70B·64GPU·8Node 기준으로 확장해 Node 내부/Node 간/합계/Global FSDP 시간 카드를 추가(`06:2737-2780`). Shard는 Node당 8 GPU의 약수인 2·4·8로 제한하고, 범위를 벗어나면 계산 대신 이유를 표시하는 가드를 넣었습니다. 7B·2Node 예시(0.79초 vs 0.12초)도 본문에 추가. Ring 근사, NVLink 450GB/s, IB 50GB/s/GPU, $\alpha$ 제외를 명시 |
| 7 | 2026년 기준 하드웨어 수치(중) | 이미 반영 | VRAM 선택지 192/288GB, HBM 2,000~8,000GB/s, NVLink-C2C 행, DDP 계산기의 900GB/s 선택지가 이미 있음(`06:1197`, `06:2026`, `06:742`). GPU-GPU NVLink 5 상세 표는 Chapter 7 14절이 담당하므로 Chapter 6에 중복 추가하지 않음 |
| 8 | Meta Device 초기화와 Sharded Loading(중) | 반영 | 40절에 `torch.device("meta")` → `fully_shard` → `to_empty` → `reset_parameters` 흐름과 DCP/Rank 0 Broadcast 안내를 추가(`06:3294-3312`). 27.2절 실습 모델과 70B의 차이도 설명 |
| 9 | FSDP1 Deprecated 상태와 Import 최소 버전(하) | 반영 | 18.3절 표에 `현재 상태` 행을 추가하고, FSDP1 Deprecated·FSDP2 권장, `fully_shard` 공개 API PyTorch 2.6부터, 이전 `_composable.fsdp` 경로를 명시(`06:1561`). PyTorch 공식 문서로 확인 |
| 10 | $L$, $A$, $B$ 기호 재사용(하) | 반영 | 20절 FSDP Group 수를 $L$에서 $N_g$로 변경(`06:1666-1668`). 22.1절 $B$가 Microbatch임을 명시(`06:1727`). Layer당 Activation은 이미 $M_a$를 써서 $A$(Head 수)와 충돌하지 않음 |
| 11 | Activation 저장 이유를 $G_W=G_Y^TX$와 연결(하) | 반영 | 1.2절에 "$G_W$에 $X$가 필요하므로 저장", "$G_X$에 $W$가 필요하므로 FSDP가 재복원", GELU 미분의 입력 의존을 추가(`06:93`) |
| 12 | DDP 실무 옵션(하) | 반영 | 6.2절 표를 추가해 `find_unused_parameters`, `static_graph`, `broadcast_buffers`, `gradient_as_bucket_view`, Communication Hook, SyncBatchNorm, DDP의 World Size 평균을 정리(`06:632-642`) |
| 13 | Loss 정규화 예고와 Token 수 All-Reduce 비용(하) | 반영 | 4.1절·8.1절에 37.1절 참조를 추가(`06:433`, `06:813`). 37.1절에 Token 수 All-Reduce 코드와 Gradient Accumulation Window 주의, Hugging Face 사례를 추가(`06:3142-3161`) |
| 14 | ZeRO++·DiLoCo·Fault Tolerance(하) | 반영 | 44절을 추가해 ZeRO++(qwZ/hpZ/qgZ), DiLoCo·Streaming DiLoCo, torchrun Elastic·TorchFT를 논문 링크와 함께 정리(`06:3643-3655`) |
| 15 | 참고 논문 목록 보강(하) | 반영 | 42절에 Micikevicius et al. 2017(Mixed Precision), Micikevicius et al. 2022(FP8 Formats)를 추가(`06:3622-3626`). Korthikanti·Goyal·McCandlish는 이미 있었음 |
| 16 | 퀴즈에 계산 문항 추가(하) | 반영(지적 오류 1건 수정) | 11~13번 계산 문항 추가(`06:3540-3584`). 13B·ZeRO-2=37.4GB, 70B·1.2M tokens/s·1,024 GPU=약 50%, IB 50GB/s에서 7,900 Token. 검토안의 "3M tokens/s"는 124%가 되어 불가능하므로 1.2M로 고침 |
| 17 | MFU 절 중복과 Attention 항 누락(하) | 반영 | Chapter 6에는 정의·계산기를 유지하되, Token당 Attention FLOPs $12n_{\text{layer}}d_{\text{model}}S$와 7B·8K에서 6P의 약 30%라는 예를 추가하고 Chapter 10 Part 11로 연결(`06:2947`). 계산기 중복은 Chapter 6의 학습 흐름상 유지 |
| 18 | 8절 의사코드 `target` 오류와 DeepSpeed Device(하) | 반영 | `for inputs, target in micro_batches`로 수정(`06:800`). DeepSpeed 예시에 `.to(engine.device)`를 추가하고 `engine.backward()`의 1/K Scaling·Step 처리 설명 추가(`06:2641-2657`) |

### Chapter 6 지적 오류·보류

- **지적 오류(퀴즈 수치):** 검토안의 "70B, 1,024 GPU, 3M tokens/s, 989 TFLOPS"는 MFU $\approx124\%$로 물리적 상한을 넘습니다. 1.2M tokens/s로 바꿔 약 50%가 되도록 했고, 해설에 3M일 때 124%가 되는 이유를 적었습니다.
- **보류 없음.** 하드웨어 표를 Chapter 6에 새로 만들지 않은 것은 "공통 수치는 한 챕터에만 둔다"는 기존 원칙에 따른 것으로, 누락이 아닙니다.

## 3. Chapter 7 항목별 대조

| # | 검토 항목(우선순위) | 상태 | 조치와 근거 |
|---:|---|---|---|
| 1 | SP용 통신 연산자(All-Gather ↔ Reduce-Scatter)가 f/g 체계에 없음(중) | 반영 | 9절 표에 $\bar g$(Forward AG, Backward RS), $\bar f$(Forward RS, Backward AG)를 추가하고 Adjoint 규칙을 유도(`07:816-819`). 10.2절에 `GatherFromSequenceParallel`·`ReduceScatterToSequenceParallel` 설명 추가(`07:934`) |
| 2 | SP 적용 시 복제 Parameter Gradient 합산(중) | 반영 | 15.2절 통신 표에 "복제 Parameter Gradient All-Reduce" 행을 추가하고, RMSNorm $\gamma$가 Rank별 토큰으로 Gradient를 계산하는 이유, Megatron `sequence_parallel` 속성, DTensor `SequenceParallel`의 `Replicate()` Weight를 설명(`07:1628-1634`) |
| 3 | $g$의 Backward가 Identity인 이유를 수식으로(중) | 반영 | $Y=\sum_iP_i$, $\partial L/\partial P_i=\partial L/\partial Y$로 Identity를 유도하고, Loss를 $p$개 합으로 보면 $p$배가 되는 대조, $f$의 All-Reduce를 다변수 연쇄 법칙으로 설명(`07:819-823`). 17.1절 DTensor 설명과 연결 |
| 4 | Column → Row 순서를 택하는 이유(중) | 반영 | Row→Row, Column→Column, Column→Row의 Forward 통신 횟수 비교 표와 $\operatorname{ReLU}(-1+2)\ne\operatorname{ReLU}(-1)+\operatorname{ReLU}(2)$ 예를 추가(`07:431-439`) |
| 5 | Head 경계와 Column 분할, Fused QKV/Gate-Up 함정(중) | 반영 | 6.1절에 $W_Q$ 열 구간과 Head 대응, $\operatorname{Concat}$과 $W_O$ 행 순서, Fused `qkv_proj`/`gate_up_proj`의 연속 분할 함정, Megatron Interleave·vLLM `QKVParallelLinear`/`MergedColumnParallelLinear`를 추가(`07:514-517`) |
| 6 | TP+FSDP Weight 분할 차원이 FSDP2와 다름(중) | 반영(사실 오류 수정) | 15.1절을 수학 표기 $[K,N]$과 PyTorch 표기 $[N,K]$로 나란히 고쳤습니다. TP=4 Column은 PyTorch dim 0을 나눠 `[2048,8192]`, FSDP2=2는 이를 다시 나눠 `[1024,8192]`가 되며, All-Gather는 TP Shard `[2048,8192]`까지만 복원합니다(`07:1595-1617`). `_StridedShard`도 언급 |
| 7 | 추론 TP 실무: Custom All-Reduce, DP Attention, 정량 비교(중) | 반영 | 7.3절에 MQA/MLA의 KV Cache 복제 문제와 DP Attention(요청 차원 분할, MoE/MLP는 TP·EP, SGLang `--attn-dp-size`), Pope et al. 2022의 Batch 축 KV 분할을 추가(`07:690-692`). 23.2절에 70B·TP=8·H100 기준 Weight 읽기 5.2ms 대비 통신 1.6ms(약 30%)와 One-shot/Two-shot·NVLS·RMSNorm 융합을 추가(`07:2526-2528`). 23.3절에 TP vs Replica KV Cache 계산기 추가(`07:2553-2594`) |
| 8 | Vocabulary Parallel의 입력 Embedding·Padding·Backward(중) | 반영 | 21.1절에 입력 Embedding의 Mask+All-Reduce, Vocab Padding(`--make-vocab-size-divisible-by` 기본 128, Llama 3 128,256), CE Backward $\partial L/\partial z_j=\mathrm{softmax}(z)_j-\mathbf1[j=y]$, Logits All-Gather 2.0GB vs Scalar 96KiB를 추가(`07:2316-2324`) |
| 9 | SP 실습에 모델 단위 Plan과 `loss_parallel`(중) | 반영 | 19절에 `tok_embeddings`(Replicate→Shard(1)), `norm`(SequenceParallel), `output`(Shard(1)→Shard(-1), `use_local_output=False`), `loss_parallel()` 모델 Plan을 추가(`07:2093-2123`). 17절 API 표에 `PrepareModuleInput`·`PrepareModuleOutput`·`loss_parallel` 추가 |
| 10 | SP Backward의 Weight Gradient용 All-Gather(중) | 반영 | 10.3절에 $dW=X^\top dY$에 전체 $X$가 필요해 Backward에서 All-Gather가 한 번 더 발생하고, $dX$ GEMM과 겹칠 수 있음을 추가(`07:981`). "전송량 동일"은 Activation Gradient 경로 한정임을 명시 |
| 11 | 12절 송신량을 연산 시간과 비교(중) | 반영 | 68.45B, B=2, S=4096, TP=8에서 GPU당 $4.2\times10^{14}$ FLOPs, 600 TFLOPS로 0.70초, 70GiB/400GB/s=0.19초, 통신 비중 약 21%를 추가(`07:1220`). 계산기에 연산 시간·통신 비율 카드 추가(`07:1231-1258`) |
| 12 | TP 구간의 Dropout RNG 관리(중) | 반영 | 20절에 "TP와 난수" 표를 추가해 Model 초기화(같은 전체 Weight/`seed+tp_rank`), 복제 Activation Dropout(같은 Mask), 분할 Activation Dropout(다른 Mask), 입력(같은 Sample)을 구분(`07:2222-2236`). 17.2절 `manual_seed(1)` 이유를 주석으로 명시 |
| 13 | 1절 비교표 "Activation, Gradient"가 모호(하) | 반영 | "Activation, Activation Gradient"로 수정하고, Weight Gradient는 TP 그룹에서 통신하지 않으며 SP 복제 Norm Weight는 예외라고 보충(`07:84-86`) |
| 14 | Activation Recomputation 시 All-Reduce 증가(하) | 반영 | 12.2절에 Full Recomputation이면 Block당 6회, $V_{\text{train,recompute}}=12L\frac{p-1}{p}BSHb$가 되고, Selective Recomputation은 추가 통신이 없음을 추가(`07:1195-1201`) |
| 15 | 기호·단위 불일치와 Chapter 10 SP 중복(하) | 부분 반영 / 보류 | Chapter 3의 $M_{\text{KV}}$와 $C_{\text{KV}}$ 관계, $2$=K/V, $b$=Byte를 명시(`07:708`). 10.4절에 Chapter 10 Part 5~6 전방 참조 추가. **Chapter 10의 SP 설명 중복 제거는 담당 파일 밖이므로 보류** |
| 16 | GQA 분할 가능 조건과 계산기 KV 복제(하) | 반영 | 7.2절에 균등 Head 분할 구현의 조건 $n_Q\bmod p=0$ 그리고 ($n_{KV}\bmod p=0$ 또는 $p\bmod n_{KV}=0$)을 추가하되, 이것이 일반적인 TP 불가 조건이 아님을 명시(`07:626-634`). TP=6은 이 계산기에서 표현할 수 없고, DP Attention 등 다른 전략은 7.3절을 참고. 계산기에 TP=6 선택지와 표현 불가 안내를 추가(`07:637-651`) |
| 17 | 3.2절 Shape 예시에서 M과 H가 모두 4096(하) | 반영 | 표에 `M=`, `K=`, `N=`, `N/4=` 기호를 붙여 구분(`07:223-227`) |
| 18 | 이해도 테스트가 유도·계산을 다루지 않음(하) | 반영 | $g$ Backward를 All-Reduce로 구현하면 $p$배가 되는 문항, $I_{\text{network}}=6{,}144$ 계산 문항을 추가(`07:2911-2941`) |
| 19 | 2D TP, Checkpoint 재분할, FP8과 TP(하) | 반영 | 25.1절 "더 나아가기"에 Optimus/Tesseract(2D·3D TP), Pope et al. 2D Weight-stationary, Megatron/DCP Checkpoint Resharding, FP8 amax의 TP 그룹 동기화를 추가(`07:2755-2765`). 28절에 Pope et al. 2022 추가 |

### Chapter 7 지적 오류·보류

- **부분 반영/보류:** Chapter 10 Part 4가 Chapter 7 10절의 SP 설명을 거의 반복하는 문제는 `chapters/10-multidimensional-parallelism.qmd`를 고쳐야 해결됩니다. 담당 파일이 아니므로 수정하지 않았고, Chapter 7 10.4절에 Chapter 10 Part 5~6 전방 참조만 넣었습니다.
- **부분 반영(코드 예시):** 9절의 SP 연산자는 표와 Adjoint 유도, Megatron Function 이름·동작까지 넣었지만 전체 `autograd.Function` 코드는 싣지 않았습니다. Megatron 내부 Helper(`_gather_along_first_dim` 등)에 의존해 검증 없이 코드를 쓰면 실행되지 않는 예제가 될 수 있기 때문입니다. 9절의 기존 f/g 코드 형식과 27절 `sequence_parallel.py` 실습 체크리스트로 연결했습니다.
- **검토안 수치 해석:** 23.2절의 "통신이 약 23%"는 (통신+Weight 읽기) 대비 값입니다. 본문은 Weight 읽기 대비 약 30%로 적고, 분모를 명시했습니다. 계산 자체는 맞습니다.

## 4. 주요 수치 검증

Python으로 다시 계산한 값입니다.

| 계산 | 결과 | 본문 반영 |
|---|---|---|
| 7B, 2Node×8GPU, Global FSDP 16: $3\cdot15/16\cdot14/50$ | 0.7875초 | 0.79초 |
| 7B HSDP(Shard 8): $3\cdot7/8\cdot14/450+2\cdot1/2\cdot(14/8)/50$ | 0.1167초 | 0.12초(Global의 약 15%) |
| 70B HSDP 계산기(Shard 8, 8Node) | 내부 0.82초 + 간 0.61초 = 1.43초 | 계산기 카드 |
| 70B Global FSDP(IB 50GB/s) | 8.27초 | 계산기 카드 |
| 13B ZeRO-2, 16GPU: $13(2+14/16)$ | 37.375GB | 퀴즈 37.4GB |
| 70B, 1024GPU, 1.2M tokens/s, 989 TFLOPS | 49.77% | 퀴즈 약 50% |
| IB 50GB/s, $uF/W=0.4\cdot989\text{T}/50\text{G}$ | 7,912 Token | 7.1절·퀴즈 7,900 |
| 7B, L=32, d=4096, S=8192 Attention 항 / 6P | 30.7% | MFU 절 약 30% |
| 68.45B, B=2, S=4096, TP=8: 연산/통신 | 0.701초 / 0.188초, 21.1% | 12.2절 0.70초·0.19초·21% |
| $I_{\text{network}}=3\cdot28672/(7\cdot2)$ | 6,144 | 13.1절·퀴즈 |
| Vocab Logits 8192×128000×2 vs Scalar 3×8192×4 | 2.097GB vs 96KiB | 21.1절 2.0GB·96KiB |

## 5. 출처 확인

최신 정보·외부 사실은 다음 원문을 확인했습니다.

- PyTorch FSDP2 튜토리얼: FSDP1 Deprecated, FSDP2 권장 — https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html
- PyTorch 2.6에서 `torch.distributed.fsdp.fully_shard` 공개 API — https://github.com/pytorch/pytorch/pull/141868
- Megatron-LM `--make-vocab-size-divisible-by` 기본값 128 — https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/arguments.py
- SGLang DP Attention 문서 — https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide
- ZeRO++ — https://arxiv.org/abs/2306.10209
- DiLoCo — https://arxiv.org/abs/2311.08105
- Streaming DiLoCo — https://arxiv.org/abs/2501.18512
- TorchFT — https://github.com/pytorch/torchft
- Optimus — https://arxiv.org/abs/2104.05343
- Tesseract — https://arxiv.org/abs/2105.14500
- Pope et al., Efficiently Scaling Transformer Inference — https://arxiv.org/abs/2211.05102
- Micikevicius et al., Mixed Precision Training — https://arxiv.org/abs/1710.03740
- Micikevicius et al., FP8 Formats for Deep Learning — https://arxiv.org/abs/2209.05433

## 6. 검증과 미검증

### 검증한 것

- 두 파일의 코드 펜스 수가 짝수인지 확인했습니다(Chapter 6 184개, Chapter 7 148개).
- 새로 넣은 모든 수치를 Python으로 재계산해 본문과 일치시켰습니다(4절).
- OJS 계산기의 변수 참조(`hsdp_shard`, `gqa_tp`, `tpr_*`, `comm_tflops`)와 조기 반환 경로를 눈으로 대조했습니다.
- 수정 전 본문과 `docs/content-review.md` 항목을 1:1로 대조해, 이미 반영된 6개 항목을 재수정하지 않았음을 확인했습니다.
- `git status`로 변경 파일이 두 개뿐임을 확인했습니다.

### 검증하지 못한 것

- **렌더링 미실시:** 지시에 따라 `quarto render`를 실행하지 않았습니다. OJS/Plot/Mermaid의 실제 브라우저 렌더링, 표 정렬, 한글 조판은 확인하지 못했습니다.
- **GPU 코드 미실행:** Chapter 6·7의 분산 학습 코드와 새 계산기는 CPU/GPU에서 실행하지 않았습니다. 특히 `to_empty()`·`reset_parameters()` 조합은 PyTorch 버전별 동작을 확인해야 합니다.
- **Transformer Engine FP8 amax API 미확인:** 25.1절은 개념 수준으로 서술했고, `fp8_group` 등 구체 API 이름은 검증하지 않았습니다.
- **NCCL 실측 미확인:** HSDP·TP 통신 시간은 Ring 근사와 가정 대역폭이며, 실제 NCCL 알고리즘 선택·busbw와 다를 수 있습니다.
- **PyTorch 2.6 이전 Import:** `_composable.fsdp` 경로의 정확한 버전 범위는 문서 수준으로만 확인했습니다.

## 7. 변경 파일

- `chapters/06-data-parallelism.qmd` (+177 / -35)
- `chapters/07-tensor-parallelism.qmd` (+258 / -35)

두 파일 외에는 수정하지 않았습니다. 이 보고서(`report-4.md`)만 담당 파일 밖에 새로 작성했습니다.

## 8. 후속 검토 반영(attempt 2)

### 8.1 HSDP 계산기의 Node 내부 가정

- **지적:** Shard 수가 Node당 GPU 수(8)를 넘거나 8을 나누지 못하면, 모든 Shard가 NVLink Node 내부에 있다는 가정과 충돌한다.
- **조치:** 31.1절 계산기에 `gpusPerNode = 8`과 허용 조건 `shard <= gpusPerNode && gpusPerNode % shard === 0`을 넣었습니다. 선택지는 2·4·8로 제한하고, 조건을 벗어나면 계산 대신 "지원하지 않는 Shard 크기"와 이유를 카드로 보여 줍니다.
- **문서화:** 계산기 아래에 "Node당 GPU 8개, 8 Node를 가정하며, Shard Group이 Node 경계를 넘으면 이 근사가 성립하지 않는다. Node당 GPU 수가 다르면 `gpusPerNode`와 `nodes`를 바꿔야 한다"는 문단을 추가했습니다.
- **의도:** Shard 16 이상을 억지로 같은 식에 넣지 않고, 실제 Group/Topology가 달라지는 영역은 이 단순 모델의 범위 밖임을 명시했습니다.

### 8.2 GQA 분할 조건의 일반화

- **지적:** $n_Q \bmod p=0$, $n_{KV}\bmod p=0$ 또는 $p\bmod n_{KV}=0$은 특정 균등 Head 단위 구현의 제약인데, 일반적으로 TP가 불가능하다고 단정하게 읽힌다.
- **조치:** 7.2절을 "Head를 GPU마다 정수 개씩 균등하게 나누는 가장 단순한 구현에서는"으로 한정하고, 조건 아래에 "이 조건은 Head 단위 균등 분할 구현의 제약이지 TP=6 같은 구성이 일반적으로 불가능하다는 뜻이 아니다"를 명시했습니다. KV Head 분할·비균등 배분·DP Attention·Fused QKV 구간 분할 등 다른 구현에서는 제약이 달라진다고 덧붙였습니다.
- **계산기:** 불가 메시지를 "이 구성은 사용할 수 없다"에서 "이 계산기로는 표현할 수 없다"로 바꾸고, 대안 카드에 "KV 복제·비균등 분할·DP Attention(7.3절)"을 표시했습니다. 18절 코드의 "균등 분할만 지원" 단서와도 일관됩니다.

### 8.3 attempt 2 검증

- HSDP 선택지 2·4·8은 모두 8의 약수이므로 기존 수치(0.79초 vs 0.12초, 70B 계산기 1.43초 등)는 그대로 유효합니다. 가드 조건을 Python으로 확인했습니다: `8 % 2 == 0`, `8 % 4 == 0`, `8 % 8 == 0`.
- GQA 계산기의 TP=6 경로는 조기 반환하며, TP=8·16의 기존 표시(Q/GPU, KV/GPU, 복제 배수)는 바뀌지 않았습니다.
- 코드 펜스 수는 Chapter 6 184개, Chapter 7 148개로 짝수입니다.
- 렌더링과 OJS 실행은 여전히 하지 않았습니다. 새 가드와 조기 반환 카드의 실제 브라우저 표시는 미검증입니다.


## 담당 5: Chapter 8~9

- 작성일: 2026-12-10
- 담당 파일: `chapters/08-pipeline-parallelism.qmd`, `chapters/09-expert-parallelism.qmd`
- 대조 기준: `docs/content-review.md`의 Chapter 8·9 `[중]`, `[하]` 항목 전부
- 원칙: 이미 반영된 항목은 재수정하지 않았고, 새로 반영한 항목만 해당 파일에 추가·수정했다. 렌더링·배포·커밋·다른 에이전트 실행은 하지 않았다.

## 0. 후속 검토(attempt 2) 반영

1. **Load Balancing Loss의 $f_e\approx P_e$ 가정**: 일반적으로 성립하지 않으므로 "균등 Routing이 항상 1로 최소"라는 서술을 삭제했다. $f_e\approx P_e$인 국소 근사에서만 $E\sum P_e^2\ge1$이고, 일반적으로는 $f$와 $P$가 어긋나 Loss가 1보다 작을 수도 있으며, 이 Loss만으로 균등 Load가 보장되지 않는다고 수정했다. Top-K Collapse 값 $E/K$는 유지했다.
2. **Functional Collective API**: PyTorch 2.15.0 소스를 확인한 결과, 2.15에는 public `torch.distributed.functional_collectives`가 없고 `torch.distributed._functional_collectives.all_to_all_single`이 Autograd를 지원한다. `torch.distributed.nn.functional.all_to_all_single`은 deprecated다. 최신 main의 public 모듈은 2.15와 구분해 서술했다.
3. **PyTorch 2.15 문서**: `https://docs.pytorch.org/docs/2.15/distributed.pipelining.html`은 실재하며, 2026-09-22 갱신본에서도 Alpha 표기와 `ScheduleDualPipeV`를 확인했다. 본문의 갱신 날짜를 2026-09-22로 고쳤다.
4. **Megatron `--order` CLI**: `megatron/training/arguments.py`에서 `--order` CLI 인자를 찾지 못했다. `initialize_model_parallel(order=...)`의 함수 인자로만 서술하고, CLI 옵션 이름·노출 여부는 버전마다 다르다고 고쳤다.
5. **PP Serving 표의 일반화**: "동시 요청이 충분하면 PP가 유리", "노드 간 연결이면 PP가 유리" 같은 단정을 PP가 유리할 수 있는 조건과 불리할 수 있는 조건의 2열 표로 바꿨다. "TP에 가까운 처리량" 표현도 제거하고, 모델이 한 GPU에 들어가면 PP 없이 DP/TP가 나을 수 있다고 명시했다.

## 1. 결과 요약

| 챕터 | `[중]` 항목 | `[하]` 항목 | 이번에 반영 | 이미 반영/검증 | 보류·일부 보류 |
|---|---:|---:|---:|---:|---:|
| Chapter 8 | 13 | 9 | 8 | 14 | 2건(일부) |
| Chapter 9 | 9 | 9 | 9 | 9 | 1건(일부) |

- Chapter 8 `[중]` 13건은 모두 현재 원고에 이미 반영되어 있어 재수정하지 않았다.
- Chapter 8 `[하]` 9건 중 8건을 반영했고, 프레임워크 API 항목은 공식 문서로 현행성을 확인한 뒤 검증 메모만 추가했다.
- Chapter 9 `[중]` 9건 중 8건은 이미 반영, 1건(MoE Parallel Folding)을 새로 반영했다.
- Chapter 9 `[하]` 9건 중 8건을 반영했고, 19절 Overlap/DualPipe 항목은 이미 본문에 설명이 있어 재수정하지 않았다.
- 총 변경: 2개 파일, 140 insertions / 22 deletions.

## 2. 확인한 원문과 수치 검증

### 2.1 원문 확인

- PyTorch 2.15 Pipeline Parallelism 문서(2026-09-22 갱신): `torch.distributed.pipelining`이 여전히 Alpha이고, `ScheduleDualPipeV`를 포함한 Schedule 클래스를 제공한다.
  - https://docs.pytorch.org/docs/2.15/distributed.pipelining.html
- PyTorch 2.15.0 소스: `torch.distributed.nn.functional.all_to_all_single`은 deprecated이며 `torch.distributed._functional_collectives.all_to_all_single`을 안내한다. 2.15에는 public `torch.distributed.functional_collectives`가 없고, 최신 main에만 있다. 2.15의 `_functional_collectives.all_to_all_single`은 `_c10d_functional::all_to_all_single`에 Autograd를 등록해 Backward에서 Split 크기를 뒤집은 All-to-All을 수행한다.
  - https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/nn/functional.py
  - https://github.com/pytorch/pytorch/blob/v2.15.0/torch/distributed/_functional_collectives.py
  - https://github.com/pytorch/pytorch/blob/main/torch/distributed/functional_collectives.py
- PyTorch `batch_isend_irecv` 문서: 한 목록 안의 Send/Recv 상대 순서는 무시되며, 같은 상대와 같은 방향의 복수 연산만 순서가 중요하다.
  - https://docs.pytorch.org/docs/2.15/distributed.html
- Megatron-Core `parallel_state.initialize_model_parallel`: 기본 `order="tp-cp-ep-dp-pp"`.
  - https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
- Megatron-Core MoE README: Virtual Stage에 `--num-layers-per-virtual-pipeline-stage`를 사용하고, MoE Parallel Folding의 Attention/MoE 축을 설명한다.
  - https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/README.md
- NVIDIA GB200 NVL72 사양: 72 GPU, GPU 메모리 13.4 TB, NVLink 130 TB/s, GPU당 NVLink 5 양방향 1.8 TB/s.
  - https://www.nvidia.com/en-us/data-center/gb200-nvl72/
- NVIDIA GB300 NVL72 사양: 72 GPU, GPU 메모리 20 TB, NVLink 130 TB/s.
  - https://www.nvidia.com/en-us/data-center/gb300-nvl72/
- DeepSeek-V3 Technical Report: Sigmoid Router, MTP, FP8, Node-limited Routing, 연산:통신 ≈ 1:1, DualPipe.
  - https://arxiv.org/abs/2412.19437
- DeepSeek-V3 Hugging Face 모델 카드·Config: 전체 685B(671B Main + 14B MTP), `routed_scaling_factor=2.5`, `num_nextn_predict_layers=1`, FP8 Block Scale 128×128.
  - https://huggingface.co/deepseek-ai/DeepSeek-V3
  - https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json

### 2.2 계산 검증

Python으로 다음을 확인했다.

- 용량 환산: 24 GB≈22.4 GiB, 40 GB≈37.3 GiB, 80 GB≈74.5 GiB, 141 GB≈131.3 GiB, 180 GB≈167.6 GiB, 288 GB≈268.2 GiB.
- Load Balancing Loss: $f_e\approx P_e$인 국소 근사에서 균등할 때 `E·Σ(1/E)²=1`, Top-K Collapse일 때 `E/K` (E=8, K=1→8, K=2→4). 일반적으로 $f_e=P_e$는 성립하지 않으므로 1은 보편적 최솟값이 아니다.
- MoE Parallel Folding 예: `TP4×CP2×DP8×PP4=256`, `ETP1×EP64×EDP1×PP4=256`.
- 1F1B Warmup: PP=8에서 `w_i = [7,6,5,4,3,2,1,0]`.
- DeepSeek-V3 Checkpoint: `671+14=685B`, FP8 Main 671 GB > H100 80 GB×8=640 GB.
- Dispatch Matrix: 행 합 `[9,8,8,7]`, 열 합 `[10,9,7,6]`.

## 3. Chapter 8 `[중]` 항목 대조

| ID | 리뷰 항목 | 상태 | 현재 원고/조치와 근거 |
|---|---|---|---|
| 8-M1 | Chapter 10이 "1F1B가 Bubble을 줄인다"고 서술해 충돌 | 이미 반영(8장) | 5.1절이 "일반적인 1F1B는 이상적인 Bubble 비율을 개선하지 않고 Activation Memory를 개선하며, 같은 메모리로 m을 키울 때 간접적으로 Bubble이 줄어든다"고 명시한다. Chapter 10은 담당 파일이 아니어서 수정하지 않았다. |
| 8-M2 | 1F1B의 실질적 이점(같은 메모리로 m 증가)과 출처 | 이미 반영 | 5.1절에 PP=8, 메모리 8 Microbatch 한도에서 GPipe 46.7%, 1F1B m=64 9.9% 예시가 있고, 5.4절에 PipeDream-Flush/DAPPLE 출처가 있다. |
| 8-M3 | Interleaved 효율 시뮬레이터가 m<p에서 틀림 | 이미 반영 | 3절 시뮬레이터가 `eff_m < eff_p`이면 `v=1`로 계산하고 경고 문구를 띄우며, 6.2절에 "$m\ge p$일 때 성립" 조건과 m=1 예외를 명시한다. |
| 8-M4 | Embedding·LM Head·Tied Embedding Stage 불균형 | 이미 반영 | 18.1절에 Logits 4 GiB, LM Head를 Layer 2.7/1.3개로 환산, Llama 3의 첫/마지막 Layer 축소, Megatron 플래그가 있고, 1절 표 아래에 Tied Embedding All-Reduce 예외가 있다. |
| 8-M5 | "PP가 노드 사이에 적합"의 정량 비교 | 이미 반영 | 9.3절에 Stage Forward 26.4 TFLOP→66 ms, PP 경계 64 MiB→1.3 ms(약 2%), TP=8 Forward All-Reduce 1.75 GiB(약 28배) 비교가 있다. |
| 8-M6 | P2P가 Warmup·Cooldown Critical Path에 들어감 | 이미 반영 | 10절 "PP에서 통신을 숨길 수 없는 구간"에 $(p-1)(t_f+t_b+2t_{\text{comm}})$와 Interleaved 확장, 1F1B 정상상태 노출 주기 계산이 있다. |
| 8-M7 | DualPipe 등 최신 Schedule 연결 | 이미 반영 | 22절 기술 발전 과정 5번에 DualPipe/DualPipeV와 Chapter 10 연결이 있고, 16.1 표에 `ScheduleDualPipeV`가 있다. |
| 8-M8 | Zero Bubble의 Optimizer Step 동기화(Post-validation) | 이미 반영 | 7.3절에 Gradient Norm Clipping/NaN 검사 All-Reduce가 만드는 Step 끝 Bubble과 Post-validation, 20절 Profiling 표 연결이 있다. |
| 8-M9 | ZB-V 그림 색이 Forward/Backward로 오해됨 | 이미 반영 | ZB-V 그림이 Chunk 0/1을 별도 색으로 구분하고, "색은 Forward/Backward가 아니라 Chunk"라고 명시한다. V자 배치의 두 이점도 설명한다. |
| 8-M10 | 22절 "Naive PP Activation 낮음"이 틀림 | 이미 반영 | 22절 표가 Naive PP를 "$O(mA)$ (Batch 전체)"로 고쳤고, "Global Batch 고정 시 GPipe와 같고 차이는 Bubble"이라는 주석이 있다. |
| 8-M11 | GPipe 원 논문의 Re-materialization 누락 | 이미 반영 | 4.2절에 Stage 입력만 저장하는 $mA_{\text{boundary}}+A_i$ 식과 재계산 비용, 8.3절 연결이 있다. |
| 8-M12 | TP+PP 경계 Layout의 수신 측 처리·Scatter-Gather | 이미 반영 | 11.2절에 SP 수신 측 LayerNorm 처리, SP 없이 $1/t$ Scatter+NVLink All-Gather, Rail-optimized NIC 병렬 사용이 있다. |
| 8-M13 | $m^*=\arg\min T_{\text{step}}(m)$ 구체화 | 이미 반영 | 3절에 $t(B_\mu)=t_0+kB_\mu$, U자 곡선 시뮬레이터, $t_0$/PP/Batch 슬라이더, DP를 늘릴 때 m이 줄어드는 3D 상충 설명이 있다. |

## 4. Chapter 8 `[하]` 항목 대조

| ID | 리뷰 항목 | 상태 | 조치·근거 |
|---|---|---|---|
| 8-L1 | Warmup 개수 $p-i-1$의 직관 | 반영 | 5.2절에 Stage $i$와 마지막 Stage 사이 $p-i-1$개 경계의 왕복, 마지막 Stage $w_i=0$, Cooldown 개수도 같은 $w_i$라는 설명을 추가했다. |
| 8-L2 | 메모리 예산 단위와 GPU 세대 | 반영 | 12절 선택지를 24/40/80/141/180/288 GB와 GiB 환산으로 바꾸고, H100 80 GB≈74.5 GiB, B200/B300 선택지를 넣었다. 캡션에 10진 GB→GiB 근사임을 명시했다. |
| 8-L3 | 통신 계산기 대역폭 선택지가 낮음 | 반영 | 9.2절에 100 GB/s(800 Gb/s NIC), 450 GB/s(H100 NVLink 4 단방향), 900 GB/s(B200 NVLink 5 단방향)를 추가하고 200 GB/s를 제거했다. 캡션에 실제 Effective Bandwidth는 더 낮을 수 있음을 적었다. |
| 8-L4 | 프레임워크 API·옵션 현황 | 반영(검증 메모) | PyTorch 2.15 문서(2026-09-22 갱신)도 Alpha이고 `ScheduleDualPipeV`를 제공함을 확인했다. Megatron은 `--num-layers-per-virtual-pipeline-stage`를 계속 쓰므로 현재 본문·표를 유지하고, 문서 링크와 버전 확인 문장만 추가했다. `--num-virtual-stages-per-pipeline-rank`로 바꾸자는 제안은 공식 README에서 확인되지 않아 보류했다. `--order` CLI는 `megatron/training/arguments.py`에서 확인되지 않아 본문에서 제거하고 함수 인자 설명으로 바꿨다. |
| 8-L5 | LLM Serving PP 절이 얕음 | 반영(표) | 21절에 "PP가 유리할 수 있는 조건 / 불리할 수 있는 조건" 2열 표를 추가했다. 단일 요청 Latency, 다중 요청 Throughput, 이상적인 $p$개 요청, 노드 간 연결, 메모리, Stage Balance를 조건부로 적고, "TP에 가까운 처리량" 같은 단정은 삭제했다. Stage를 채우는 타임라인 그림은 5.1절 1F1B 타임라인과 구조가 같아 중복을 피해 넣지 않았다. |
| 8-L6 | $\beta$와 $P$ 기호 충돌 | 반영 | 3절에 $\beta$가 Chapter 5의 Byte당 전송 비용과 다르고 Chapter 10은 $f_{\text{bubble}}$을 쓴다는 주석, 9.2절에 $\beta=1/BW$ 재확인, 8.1절에 $P$(Parameter)와 $p$(PP Degree), Chapter 10의 $P/P_m$ 구분을 추가했다. |
| 8-L7 | 3D·MFU 중복, HFU, Rank 순서 | 반영 | 19절 끝에 재계산 FLOPs는 MFU가 아니라 HFU에 들어가며 Chapter 10 11.2절에서 유도한다고 추가했다. 11.1절에 Megatron `initialize_model_parallel`의 기본 `order="tp-cp-ep-dp-pp"`를 함수 인자로 설명하고, CLI 옵션 이름·노출 여부는 버전마다 다르다고 적었다. |
| 8-L8 | PP와 Gradient Accumulation의 Gradient Dtype | 반영 | 8.1절 표 아래에 BF16 누적의 정밀도 문제, FP32 Gradient Buffer 사용 시 18 Bytes/Parameter, Distributed Optimizer의 DP 샤딩을 추가했다. |
| 8-L9 | 수동 PP 코드의 정답 검증·1F1B 버전 | 반영 | 15절에 코드가 GPipe 순서임을 밝히고, 같은 Seed의 Full Model Shard와 `torch.testing.assert_close`로 Loss/Gradient를 비교하는 절차를 추가했다. 15.2절에 Stage $i$/$i+1$의 `P2POp` 목록과 `batch_isend_irecv`의 순서 규칙을 보강했다. |

## 5. Chapter 9 `[중]` 항목 대조

| ID | 리뷰 항목 | 상태 | 현재 원고/조치와 근거 |
|---|---|---|---|
| 9-M1 | Capacity의 정적 Shape 동기와 Drop 처리 | 이미 반영 | 5.1절에 TPU/XLA 정적 Shape, All-to-All Buffer, Dropless/CUDA Graph 구분이 있고, 5.3절에 Drop된 항이 0이 되는 Residual 식과 Serving의 Dropless 동작이 있다. |
| 9-M2 | Router z-loss와 FP32 Router | 이미 반영 | 6.7절에 ST-MoE z-loss 식, 계수 $10^{-3}$, `.float()` 이유가 있고, 7절 코드와 25절 논문 목록에 반영되어 있다. |
| 9-M3 | 18절이 8-GPU 노드만 가정 | 이미 반영 | 18.2절에 NVL72 NVLink 도메인, EP64/72, NVLink 900 GB/s와 InfiniBand 50 GB/s 비교표가 있다. |
| 9-M4 | DeepSeek-V3 37B 활성 Parameter 계산 | 이미 반영 | 15.1절에 MLA 11.41B, Dense FFN 1.19B, Embedding/LM Head 1.85B, Router 0.11B를 더해 671.03B/37.55B를 맞추는 표가 있다. |
| 9-M5 | Dense vs MoE 비교 기준 | 이미 반영 | 3.3절에 같은 Token당 FLOPs/같은 품질의 두 비교 축, Mixtral 46.7B/12.9B 계산, Fine-grained Scaling Law 연결이 있다. |
| 9-M6 | Node-limited/Group-limited Routing 선택 방법 | 이미 반영 | 18.1절에 노드 점수 $s_m$, Top-$(K/T)$ 합, $M=8$/$K=8$/$T=4$, `n_group=8`/`topk_group=4`, 의사 코드와 접근 노드 수 실측이 있다. |
| 9-M7 | Load Balancing 범위와 Expert Choice | 이미 반영 | 6.5절에 Sequence/Microbatch/Global Batch 범위 표, Qwen3/DeepSeek-V3 사례가 있고, 6.6절에 Token/Expert Choice 비교와 Decode 인과성 문제가 있다. |
| 9-M8 | 2025~2026 MoE 모델 사례 | 이미 반영 | 15.3절에 Qwen3-235B-A22B, Kimi K2, gpt-oss-120b 비교표와 Sparse Upcycling이 있다. |
| 9-M9 | $DP=EP\times EDP$를 일반 규칙처럼 제시 | 반영 | 20.1절에 고전 분해의 한계(EP≤DP)와 MoE Parallel Folding의 Attention $TP\times CP\times DP\times PP$, MoE $ETP\times EP\times EDP\times PP$, GPU 수 등식, 256 GPU 예시(EP 8→64)를 추가했다. Megatron MoE README와 MoE Parallel Folding 논문을 인용했다. |

## 6. Chapter 9 `[하]` 항목 대조

| ID | 리뷰 항목 | 상태 | 조치·근거 |
|---|---|---|---|
| 9-L1 | Load Balancing Loss의 곱 형태와 균등 최소 근거 | 반영(조건부) | 6.2절 뒤에 $f_e$가 미분 불가능하고 $\mathcal L=E\sum f_eP_e$가 두 분포의 내적이라는 설명을 넣었다. $f_e\approx P_e$인 국소 근사에서만 Cauchy-Schwarz로 $E\sum P_e^2\ge1$, 등호 조건 $P_e=1/E$가 성립한다고 명시했다. 일반적으로 $f_e=P_e$는 성립하지 않아 Loss가 1보다 작을 수 있고, 이 Loss만으로 균등 Load가 보장되지 않는다고 적었다. Top-K Collapse $E/K$는 유지했다. |
| 9-L2 | 10.1절 Dispatch Matrix가 완전히 균등 | 반영 | 행렬을 $[[5,2,1,1],[3,3,1,1],[1,2,4,1],[1,2,1,3]]$로 바꿔 행 합 $[9,8,8,7]$, 열 합 $[10,9,7,6]$이 되게 했다. GPU 0/3의 Send/Receive와 병목 GPU를 본문에 쓰고, 시뮬레이터에 GPU별 Send/Recv 카드를 추가했다. |
| 9-L3 | PyTorch의 Autograd 지원 All-to-All 누락 | 반영(API 보정) | 12.1절 끝에 PyTorch 2.15의 `torch.distributed._functional_collectives.all_to_all_single`이 Autograd를 지원하고, `torch.distributed.nn.functional.all_to_all_single`은 deprecated라고 적었다. public `torch.distributed.functional_collectives`는 2.15에 없고 최신 main에만 있으므로 버전에 맞춰 import 경로를 확인하라고 명시했다. |
| 9-L4 | 7절 코드에서 `top_k=1`이면 Router Gradient가 사라짐 | 반영 | `MoE.forward`와 `ExpertParallelMoE.forward`에서 `if self.top_k > 1:`일 때만 재정규화하도록 고쳤다. 7.1절에 top_k 1/2의 Router Gradient Norm 비교 실습을 추가했다. |
| 9-L5 | DeepSeek-V3 Sigmoid Affinity 이유 | 반영 | 14절 첫머리에 DeepSeek-V2 Softmax와 V3 Sigmoid의 차이, Expert 독립 점수, 256 Expert에서 확률이 작아지지 않는 이유, Combine 재정규화를 설명하고 비교표를 넣었다. `routed_scaling_factor=2.5`도 추가했다. |
| 9-L6 | 19절 Overlap과 DualPipe 연결 | 이미 반영(텍스트) | 19절이 "Expert GEMM만으로 통신을 다 가릴 수 없을 때 다른 Microbatch의 Attention/Shared Expert까지 겹치고, Chapter 10 DualPipe가 Pipeline 단위로 확장한다"고 이미 설명한다. 그림 자체는 재작성하지 않았다. |
| 9-L7 | $q$/$E_P$ 기호와 71/140 TFLOPS | 반영 | 9절에 Chapter 10의 $E_P$와 같은 개념임을, 16.1절 캡션에 71 TFLOPS는 BF16/FP32 누산, Chapter 1의 140 TFLOPS는 FP16/FP16 누산 기준임을 추가했다. |
| 9-L8 | Grouped GEMM의 Backward Shape과 구현 | 반영(일부 보류) | 8.4절에 Forward/Input Backward는 M축, Weight Backward는 K축 $n_e$가 가변이라는 표와 설명, CUTLASS/DeepGEMM 사용을 추가하고 24절 표에 CUTLASS를 넣었다. PyTorch Grouped MM의 정확한 API 이름·도입 버전은 버전 의존적이어서 보류했다. |
| 9-L9 | DeepSeek-V3 MTP와 FP8 Checkpoint 정보 | 반영 | 15.2절에 Main 671B, MTP 14B, Checkpoint 685B, FP8 671GB가 H100 80GB×8=640GB에 들어가지 않는다는 계산과 Block Scale/KV Cache 추가를 적었다. 3.4절의 671B 예시에 DeepSeek-V3임을 밝혔다. |

## 7. 지적 오류·보정한 제안

1. **PyTorch Autograd All-to-All API**: 리뷰는 `torch.distributed.nn.functional.all_to_all_single`을 쓰라고 제안했지만, PyTorch 2.15.0 소스에서 이 모듈은 deprecated이고 `torch.distributed._functional_collectives.all_to_all_single`을 안내한다. public `torch.distributed.functional_collectives`는 2.15에 없고 최신 main에만 있다. 제안 방향은 맞지만 버전별 API 이름을 구분해 반영했다.
2. **Chapter 8 프레임워크 API의 Alpha 표기**: 리뷰는 "2026년 말 기준 Alpha 표기가 바뀌었을 수 있다"고 했지만, PyTorch 2.15 문서(2026-09-22 갱신)도 여전히 Alpha다. 따라서 Alpha 문장은 고치지 않았다.
3. **Megatron `--num-virtual-stages-per-pipeline-rank`**: 리뷰가 추가 확인을 권한 옵션은 공식 MoE README에서 확인되지 않았고, 현재 문서는 `--num-layers-per-virtual-pipeline-stage`를 사용한다. 기존 본문을 유지했다.
4. **Megatron `--order` CLI**: `megatron/training/arguments.py`에서 `--order` CLI를 찾지 못했다. `initialize_model_parallel(order=...)`의 함수 인자로만 서술하고, CLI 이름·노출 여부는 버전마다 다르다고 고쳤다.
5. **PP Serving 표의 일반화**: "동시 요청이 충분하면 PP가 유리", "노드 간 연결이면 PP가 유리"는 조건 없이 성립하지 않는다. "PP가 유리할 수 있는 조건 / 불리할 수 있는 조건" 2열 표로 바꾸고, 모델이 한 GPU에 들어가면 PP 없이 DP/TP가 나을 수 있다고 명시했다.
6. **Load Balancing Loss의 보편 최솟값**: $f_e\approx P_e$는 일반 가정이 아니므로 "균등 Routing이 항상 1로 최소"라는 서술을 조건부로 바꿨다.
7. **Chapter 8 `[중]` Chapter 10 충돌**: 8장은 이미 올바르고, Chapter 10은 담당 파일이 아니므로 수정하지 않았다. 8장만 재확인했다.

## 8. 보류·일부 보류 항목과 이유

| 항목 | 보류 내용 | 이유 |
|---|---|---|
| Chapter 8 21절 Serving 타임라인 | Stage를 요청 묶음이 채우는 별도 타임라인 그림을 넣지 않음 | 5.1절의 1F1B 타임라인과 구조가 같아 중복이고, 21절 표가 Latency/Throughput/이상적인 $p$개 요청/연결/메모리/Stage Balance의 조건을 모두 담는다. |
| Chapter 8 16.1 프레임워크 API | `--num-virtual-stages-per-pipeline-rank`로 바꾸지 않음 | 공식 Megatron MoE README에서 확인되지 않음. 현재 문서는 `--num-layers-per-virtual-pipeline-stage`를 사용한다. |
| Chapter 9 8.4 PyTorch Grouped MM API | 정확한 함수명과 도입 버전을 쓰지 않음 | PyTorch 버전에 따라 이름과 지원 범위가 달라 원문 확인 없이 단정하면 틀릴 수 있다. CUTLASS/DeepGEMM과 "버전 문서 확인" 안내로 대체했다. |
| Chapter 9 19절 Overlap 그림 | 그림에 Attention 블록을 추가하지 않음 | 본문이 이미 Attention/Shared Expert까지 겹치는 실제 시스템과 DualPipe 연결을 설명한다. 그림은 두 Microbatch의 개념도로 유지하는 편이 읽기 쉽다. |
| Chapter 8 `[중]` Chapter 10 문장 | Chapter 10을 수정하지 않음 | 담당 파일 밖이다. 8장의 올바른 설명과 5.1절 간접 효과로 8장 내 일관성은 확보했다. |

## 9. 변경 파일과 검증

### 9.1 변경 파일

- `chapters/08-pipeline-parallelism.qmd`
  - 5.2 Warmup 직관, 8.1 P/p 구분·Gradient Dtype, 9.2 β 의미·대역폭 선택지, 11.1 Rank 순서, 12 메모리 예산, 15 GPipe 명시·Gradient 검증, 15.2 P2POp 양쪽 목록, 16.1 API 검증 메모, 19 HFU, 21 Serving 비교표.
- `chapters/09-expert-parallelism.qmd`
  - 3.4 모델명, 6.2 Load Balancing Loss 근거, 7/12.2 top_k=1 분기, 8.4 Grouped GEMM Backward, 9 q/E_P, 10.1 Dispatch Matrix와 Send/Recv 카드, 12.1 Autograd Collective, 14 Sigmoid 설명·표·Scaling Factor, 15.2 MTP/FP8, 16.1 TFLOPS 주석, 20.1 MoE Parallel Folding, 24 CUTLASS.

### 9.2 검증한 것

- `git diff --check` 통과(공백 오류 없음).
- 두 파일의 코드 펜스 수 짝수, OJS 블록 39/37개, Python 블록 13/14개, 중복 Heading 없음.
- OJS 블록의 괄호 균형을 정적 검사했다(문자열 내부를 완전히 구문 분석한 것은 아님).
- 수식·예시 수치를 Python으로 재계산했다(2.2절).
- PyTorch, Megatron, NVIDIA, DeepSeek 원문을 확인했다(2.1절).

### 9.3 검증하지 못한 것

- Quarto 렌더링과 브라우저에서의 OJS 실행은 하지 않았다(렌더링 금지 조건 준수). 따라서 새 표·카드의 실제 레이아웃과 OJS 런타임 동작은 미검증이다.
- Multi-GPU 코드(`manual_pp.py`, `train_ep.py`)를 실제 GPU에서 실행하지 않았다. 코드 분기와 문서 의미만 검토했다.
- B200 180 GB, B300 288 GB는 제조사 표기와 랙 단위 사양의 반올림 차이가 있어 `≈`로 표시했다. GB200 NVL72는 13.4 TB/72≈186 GB, GB300 NVL72는 20 TB/72≈278 GB로 발표되어, 선택지 값은 "약"으로 해석해야 한다.
- `torch.distributed._functional_collectives`와 public `functional_collectives`의 경로 차이는 PyTorch 2.15.0 소스와 main 소스를 기준으로 했다. 설치된 2.15 이외 버전에서는 import 경로가 다를 수 있다.
- DeepSeek-V2가 Softmax Router를 썼다는 비교는 DeepSeek-V3 보고서의 "V2와 달리 V3는 Sigmoid" 서술에 근거했다. V2 Config를 별도로 열어 재확인하지는 않았다.
- Megatron `--order` CLI가 없다는 판단은 main의 `megatron/training/arguments.py` 검색 결과다. 다른 버전이나 별도 래퍼 스크립트에 동명 옵션이 있을 가능성은 배제하지 못했다.
- Chapter 10 15.6절의 "1F1B가 Bubble을 줄인다" 문장은 담당 밖이라 수정하지 않았고, 전체 책의 교차 장 일관성은 이번 범위에서 재검증하지 않았다.



## 담당 6: Chapter 10~11

- 담당 파일: `chapters/10-multidimensional-parallelism.qmd`, `chapters/11-knowledge-distillation.qmd`
- 기준 문서: `docs/content-review.md`의 Chapter 10·11 `[중]`, `[하]` 항목
- attempt 1 완료 후 후속 검토(6절)를 반영했다.
- 원칙: 이미 본문에 반영된 항목은 재수정하지 않고, 남은 항목만 보강했다. 수식·예제·코드 조건은 장 안의 다른 절과 Chapter 6·7·8의 표기와 맞췄다.

## 1. Chapter 10 항목별 처리

| # | 우선순위 | 항목 | 상태 | 근거·처리 |
|---|---|---|---|---|
| 1 | 상 | Global batch 상한 때문에 DP만으로 확장 불가 | 이미 반영 | 1.2절 표·하한식, 11.4절, 12.1절 제약식에 이미 있음. 재수정 없음. |
| 2 | 상 | CP group의 Gradient/Optimizer sharding 누락, D 전략 43.8GB | 이미 반영 | 14.2절이 30.6GB로 고쳐져 있고, 12.4절 코드도 `s.dp * s.cp`를 사용. 재수정 없음. |
| 3 | 상 | 8K에서 CP=2 권장 근거 | 이미 반영 | 14.3절에 Activation memory와 84.3→61.4GB 계산이 있음. 재수정 없음. |
| 4 | 상 | Activation memory 공식과 1F1B 첫 Stage | 이미 반영 | 9.3절에 `34SBH` 유도, `34LSB/(TC)`, 계산기까지 있음. 재수정 없음. |
| 5 | 상 | Ring 외 CP 방식 비교 | 이미 반영 | 6.6절에 Ring/All-Gather/Ulysses/Hybrid 표와 수치가 있음. 재수정 없음. |
| 6 | 상 | NVL72 72-GPU NVLink 도메인 | 이미 반영 | 8.4절에 `T·C·E_P ≤ D_NVL`, 800Gb/s NIC, Rail-optimized 설명이 있음. 재수정 없음. |
| 7 | 상 | 15.2절 Expert 메모리 공식에 PP 누락 | 지적 오류 | 원 식 `P_e/(E_T·P·E_P)`에 PP가 이미 들어 있음. 검토 문서 스스로도 지적 오류로 정리했으며, 본문은 그대로 두었다. |
| 8 | 중 | 10.3절 TP 통신량을 시간으로 환산 | 반영 | 10.3절에 GPU당 `6·70e9·4096/8 ≈ 2.15e14` FLOPs, 0.40초, NVLink 0.13초(31%), IB 0.94초(2.3배)를 추가. TP-only 70B는 메모리상 불가능하다는 단서도 넣음. |
| 9 | 중 | Ring Attention 통신·연산 Overlap 조건 | 반영 | 6.3절에 `S_l ≥ F_eff·H_kv·b/(2H_q·BW)`를 유도하고 GQA 1,250 / MHA 10,000 Token, Causal 2배, Backward 2배를 설명. |
| 10 | 중 | DualPipe 실제 원리 | 반영(부분) | 15.6절을 F/B Chunk 짝짓기, 양방향 Schedule, Parameter 2벌, 연산:통신 1:1 동기로 다시 씀. 논문의 Bubble 식은 기호 정의가 필요해 넣지 않음(아래 보류 참고). |
| 11 | 중 | MoE Dispatch 계산기의 연산 비교·dedup | 반영 | 15.5절에 Expert FFN 4.9ms, 통신 18.5ms, 비율 3.8× 카드를 추가. Node-limited routing의 최대 4회, Dispatch FP8 절반을 문장으로 설명. |
| 12 | 중 | Rank 배치 순서가 절마다 다름 | 반영 | 8.3절에 Megatron `tp-cp-ep-dp-pp`와 Llama `[TP,CP,PP,DP]`의 Rank 식·Stride·노드 경계 영향을 표로 추가. 2.1/14.3과 12.4의 가정 차이도 명시. |
| 13 | 중 | EP/DP 관계식이 MoE Parallel Folding을 놓침 | 반영(근거 중간) | 3.2절에 Attention/Expert 격자를 분리하는 `T·C·D_dense = E_T·E_P·E_D`와 8 GPU 예시 표를 추가. Megatron option 이름·버전은 원문 확인을 못 해 일반 원리로만 서술. |
| 14 | 중 | 12.3절 탐색 알고리즘 설명 부족 | 반영 | 전수 탐색+제약 가지치기, Alpa의 Inter-op DP/Intra-op ILP, 실무의 3~5개 후보 실측 보정을 3문단으로 추가. |
| 15 | 중 | Llama 3 405B 실제 4D 사례 | 반영 | Part 14 끝에 8K/128K 구성표(TP8, CP1/16, PP16, DP128/8, 16M Token, FSDP, `[TP,CP,PP,DP]`)를 추가. MFU 수치는 1차 확인을 못 해 넣지 않음. |
| 16 | 중 | Activation Checkpointing 결론 모호·Selective 누락 | 반영 | 9.5절에 없음/Full/Selective 비교표, Forward TP All-Reduce 재실행, TP 8→4 예시, Korthikanti Selective와 FlashAttention 차이를 추가. |
| 17 | 중 | 퀴즈 1문항 | 반영 | 7문항을 추가해 총 8문항. SP 재사용, CP KV 송신량, MoE 메모리/연산, algbw/busbw, MFU/HFU, Zigzag, TP off-node 시간을 확인. |
| 18 | 중 | 기호 충돌(P, TP, M, E, N) | 이미 반영 | 1.1절 기호표, 9.2절 `T·P`, 12.1절 `E_P`, MoE 제약식이 이미 반영되어 있음. 재수정 없음. |
| 19 | 하 | 10.2절 FSDP 통신량이 AG 한 번만 적힘 | 반영 | 표를 "Step당 GPU 송신량"으로 명시하고 FSDP 행을 `3(D_s−1)W/D_s`로 고침. ZeRO-1/2는 DP와 같고 FSDP는 1.5배라는 설명 추가. HSDP 역참조는 선택 사항이라 넣지 않음. |
| 20 | 하 | Zigzag 분할 효과 수치·시뮬레이터 | 반영 | 6.4절 시뮬레이터에 연속/Zigzag radio를 추가하고, 2·6·10·14 vs 8·8·8·8을 카드와 본문에 표시. |
| 21 | 하 | Ring Attention 코드가 GQA Shape와 불일치 | 반영 | 6.5절에 MHA 가정 명시, `repeat_interleave` 예시, SDPA와 비교 검증 방법을 추가. |
| 22 | 하 | 671B Decode 배치·단일 노드 서빙 누락 | 반영 | 15.7절에 Prefill 32 GPU(TP4+DP8, EP32) / Decode 320 GPU(TP4+DP80, EP320) 표를 추가. DeepSeek-V3 3.4절로 확인. 8×H200 FP8의 457GB 여유 계산도 추가. |
| 23 | 하 | TP 통신 Overlap(Async TP) 누락 | 반영 | 10.4절에 AG/RS와 GEMM Chunk 겹침, TorchTitan Symmetric Memory, Megatron `tp_comm_overlap` 계열을 한 문단으로 추가. |
| 24 | 하 | 장애·Checkpoint 비용 누락 | 반영 | 14.5절 계산기에 "유효 학습 시간 비율" 슬라이더와 Goodput 카드를 추가. Llama 3 405B의 54일/419회 중단, 유효 시간 90% 이상을 근거로 적음. |

## 2. Chapter 11 항목별 처리

| # | 우선순위 | 항목 | 상태 | 근거·처리 |
|---|---|---|---|---|
| 1 | 상 | 퀴즈 1문항 | 이미 반영 | 현재 Q1~Q10. 재수정 없음. |
| 2 | 상 | Token-level vs Sequence-level Gradient | 이미 반영 | 8.4~8.6절에 Score function 항등식, reward-to-go 분해, 작은 예시가 있음. 재수정 없음. |
| 3 | 상 | Pretraining Distillation·Pruning·Capacity gap·Scaling Law | 이미 반영 | 16.2~16.4절에 Minitron, Llama 3.2, Gemma 2·3, TAKD, Busbridge et al.이 있음. 재수정 없음. |
| 4 | 상 | DMD·ADD·LADD 원리 | 이미 반영 | 11.6절에 DMD score 차이, DMD2, ADD/LADD, FLUX.1 schnell 사례가 있음. 재수정 없음. |
| 5 | 중 | 학습 범위 표가 Part 1~15로 어긋남 | 이미 반영 | 현재 표가 Part 1~21. 재수정 없음. |
| 6 | 중 | τ² 보정·2차 근사·적용 조건 | 이미 반영 | 5.4절에 근사 조건과 λ/τ 분리 목적, 5.5절에 `1/2Σ(p−q)²/p` 유도가 있음. 재수정 없음. |
| 7 | 중 | Mode seeking의 Sequence/Token 수준 구분 | 이미 반영 | 4.3절에 적용 수준 표와 Wu et al. 주의가 있음. 재수정 없음. |
| 8 | 중 | R1 Reasoning Distillation의 핵심 수치 누락 | 반영 | 9.5절에 80만 샘플(Reasoning 60만/비Reasoning 20만), Student 목록, SFT만으로 같은 Qwen-32B RL보다 높은 성능, Tokenizer/Architecture 불일치를 추가. s1/LIMO·Learnability 결과는 이름만 언급. |
| 9 | 중 | On-policy 최신 사례가 2024년에서 멈춤 | 이미 반영 | 8.6절과 16.3절에 Qwen3 Strong-to-Weak, 1,800 vs 17,920 GPU-hour, Thinking Machines가 있음. 재수정 없음. |
| 10 | 중 | Cross-tokenizer Logit KD 누락 | 이미 반영 | 7.3절 Gray-box, 7.4절 ULD/DSKD/MinED 표와 Token 분할 그림이 있음. 재수정 없음. |
| 11 | 중 | Flow Matching Velocity 정의·시간 방향 불일치 | 반영 | 11.2절에 VP의 `α²+σ²=1`, 선형 경로 `x_t=(1−t)x0+tε`, `v=ε−x0`, `v_θ` 변환, `t=1 Noise/t=0 Data/h<0` 관례를 추가. |
| 12 | 중 | Reflow·Shortcut·MeanFlow·CD/CT 누락 | 반영(부분) | 11.4절에 곡률과 Reflow(InstaFlow), Shortcut `x_{t−d}=x_t−d·v(x_t,t,d)`(d>0, t 감소 방향), MeanFlow 평균 Velocity와 이동식 `x_r=x_t−(t−r)u`를 추가. 11.5절에 CD/CT 비교표, skip parameterization, LCM-LoRA, sCM을 추가. 곡률 슬라이더는 넣지 않음. |
| 13 | 중 | Fused KL의 닫힌 형태 Gradient 누락 | 반영 | 13.4절에 `(q−p)/τ`를 Chunk마다 Hidden/Weight Gradient로 바꾸는 의사 코드와 Liger/Cut Cross-Entropy를 추가. 13.5절에 Teacher Shard 정규화와 Backward Local 계산, Chapter 7 연결을 추가. |
| 14 | 중 | Top-K Cache 편향·logsumexp·샘플 Token | 반영 | 14.3절에 40/25/15/20→50/31.25/18.75 예, Tail bucket vs Sampling target, logsumexp 저장 필요성을 추가. 14.6절 계산기에 샘플 Token logprob(Mbps) 카드를 추가. |
| 15 | 중 | 12.5절 `torch_dtype`·vocab 가정 | 반영 | `dtype=`으로 수정하고 config assert를 제거. 공통 구간의 ID→Token 문자열을 전부 비교해 하나라도 다르면 `ValueError`로 중단하는 코드와 Qwen2.5 151,936/152,064 차이를 설명. 모델을 Qwen3로 교체하지는 않고 안내만 넣음. |
| 16 | 중 | Speculative Decoding Draft와 Distillation 연결 | 반영 | 16.1절에 `Pr(accept)=1−TV(p,q)`, DistillSpec의 On-policy KD/Divergence 선택, EAGLE Feature KD, Chapter 4 연결을 추가. |
| 17 | 중 | Forward/Reverse KL·τ 시뮬레이터 | 이미 반영 | 4.2절 μ/σ 슬라이더·최적해 버튼, 5.4절 τ 슬라이더·τ² 토글이 있음. 재수정 없음. |
| 18 | 중 | Rejection sampling 난이도 편향·1/p | 반영 | 9.4절에 `1/p` 기대 생성 횟수 카드와 쉬운 문제 과대표/어려운 문제 소실, 문제별 N 조정 필요성을 추가. |
| 19 | 중 | Context Distillation 설명 누락 | 반영 | 10.3절에 `min D_KL(p(·|c,x)||p(·|x))`, Prefill/KV Cache 절감, Chapter 13 연결을 추가. |
| 20 | 하 | Temperature 실제 확률값 | 반영 | 2.2절에 τ=1/5의 0.99995·4.54e−5·3.06e−7 vs 0.844·0.114·0.042 표를 추가. |
| 21 | 하 | `F.kl_div` reduction 함정·GJS | 반영(부분) | 12.1절에 none+sum / batchmean / mean 비교표와 1/V 문제를 추가. GJS의 β 일반화는 넣지 않음(현재 β=0.5 구현 유지). |
| 22 | 하 | 10.4절 LwF·Chapter 12 연결·기호 | 반영 | LwF(Li & Hoiem 2016) 이름, Chapter 12 Part 6, τ/T 기호 차이, RLHF KL 방향 차이를 추가. |
| 23 | 하 | Diffusion 속도 계산기 CFG 누락 | 반영 | 11.8절에 "Teacher CFG 사용" 토글과 실제 호출 수 카드를 추가. FLUX.1 dev/schnell 사례도 적음. |
| 24 | 하 | EMA 유효 기간·슬라이더 범위 | 반영(부분) | 슬라이더를 0.999까지 넓히고 `1/(1−m)` 카드, Mean Teacher/BYOL/DINO, Buffer 복사 주의를 추가. 코드 자체에 Buffer 복사는 넣지 않음. |
| 25 | 하 | 평가 Benchmark 포화 | 반영 | 15.1절 표를 MMLU-Pro/GPQA/AIME/MATH-500/LiveCodeBench/SWE-bench 중심으로 바꾸고, 포화·오염과 정확도/출력 Token 수를 함께 볼 것을 추가. |

## 3. 변경 파일

- `chapters/10-multidimensional-parallelism.qmd`
- `chapters/11-knowledge-distillation.qmd`

그 외 파일은 수정하지 않았다. `docs/content-review.md`도 읽기만 했다.

## 4. 검증한 것

- 수식·수치는 Python으로 다시 계산했다.
  - TP 연산 0.395초, 35GiB=37.58GB, NVLink 0.125초(31%), IB 0.940초(2.38배)
  - Ring Overlap 임계값 GQA 1,250 / MHA 10,000 Token
  - CP KV 512MiB, 송신 448MiB
  - MoE 통신 0.925GB/18.50ms, Expert FFN 4.86ms, 비율 3.80×
  - 64 GPU 70B 15T Token: 2,880일, Goodput 90%에서 3,200일
  - Temperature τ=1/5 확률, Logit 3.91GiB, KD/SFT 4.33×, D 전략 30.625GB
- Qwen2.5 config의 `vocab_size`가 1.5B=151,936, 7B=152,064임을 Hugging Face 원본 config로 확인했다.
- DeepSeek-V3의 Prefill 32 GPU(TP4+DP8, EP32) / Decode 320 GPU(TP4+DP80, EP320)를 arXiv HTML 3.4절로 확인했다.
- DualPipe가 Parameter 2벌을 요구하고 Bubble 식이 `(PP/2−1)(F&B+B−3W)`임을 arXiv HTML 3.2.1절 표로 확인했다.
- Llama 3 405B의 8K/128K 구성(TP8, CP1/16, PP16, DP128/8)과 54일/419회 중단, 유효 학습 시간 90% 이상을 2차 자료와 논문 인용으로 교차 확인했다.
- 장 내부 일관성: Chapter 10의 989 TFLOPS, 16 Bytes/param, `T·P` 표기, 34 상수, 14.2/14.3의 30.6GB·61.4GB와 새 수치가 어긋나지 않는지 확인했다. Chapter 11의 τ 표기, 8.6절 reward-to-go, 12.6절 전송량, 13.1절 4.33×와 새 설명이 맞는지 확인했다.
- Shortcut 부호: `h=-d`를 11.4절 Euler 식에 대입해 `x_{t-d}=x_t-d\,v`가 되는 것을 확인하고, MeanFlow 이동식도 같은 방향으로 맞췄다.
- Tokenizer 검증 코드: mock Tokenizer 두 개로 ID→Token이 같은 경우와 1번 ID에서 다른 경우를 실행해, 통과와 `ValueError` 중단이 의도대로 동작하는 것을 확인했다. 실제 Qwen Tokenizer 파일로는 실행하지 못했다.

## 5. 검증하지 못한 것·보류

- **렌더링·빌드**: 지시에 따라 렌더링하지 않았다. OJS 블록의 실제 실행과 Quarto 콜아웃 렌더링은 확인하지 못했다. 코드 펜스 수와 OJS 변수명 중복은 정적으로 확인했다.
- **DualPipe Bubble 식**: 원문 표로 확인했지만 `F&B`, `B`, `W`의 정의를 책에 새로 도입해야 해서 본문에 넣지 않았다. 대신 메커니즘과 Parameter 2벌만 서술했다.
- **Llama 3 MFU 38~43%**: 1차 원문 Table 4에서 직접 확인하지 않아 넣지 않았다. 병렬화 구성과 Global batch만 기존 1.2절 수치와 함께 실었다.
- **MoE Parallel Folding**: 개념과 일반식은 확인했지만 Megatron Core의 정확한 Option 이름·버전은 확인하지 못해 "일반 원리" 수준으로만 썼다.
- **2025 Reasoning 논문 세부**: s1, LIMO, "Small Models Struggle to Learn from Strong Reasoners"는 이름만 언급하고 수치·결론을 단정하지 않았다. 원문 대조가 필요하다.
- **Sparse Logit Sampling**: 구체 논문명·연도를 확정하지 못해 "계열 연구"로만 썼다.
- **Liger Kernel·Cut Cross-Entropy**: 원리와 함수 계열만 언급하고 API 이름을 단정하지 않았다.
- **Shortcut/MeanFlow**: 식은 단순화한 형태이며, 원 논문의 전체 학습 목적·가중치까지 재현하지 않았다.
- **GJS β 일반화**: 12.2절 구현을 바꾸지 않았다. 현재 β=0.5 구현과 17.2절 탐색 공간의 관계만 남겨 두었다.
- **EMA Buffer 코드**: 본문 설명만 보강하고 `update_ema` 코드에 Buffer 복사를 추가하지 않았다.
- **12.5절 모델 교체**: Qwen3로 실습 모델을 바꾸지 않고 "최신 Family를 쓰려면" 안내만 넣었다. 기존 실습의 재현성을 유지하기 위한 선택이다.
- **Tokenizer ID→Token 매핑 실행**: 이 환경에서 transformers와 Tokenizer 파일을 내려받아 실제 매핑을 실행하지는 못했다. 본문 코드는 매핑이 다르면 `ValueError`로 중단하도록 했지만, Qwen2.5 1.5B/0.5B에서 실제로 통과하는지는 실행 전 확인이 필요하다.
- **10.3절 TP-only 70B**: 통신량 비교를 위한 가정이며 메모리상 성립하지 않는다는 단서를 붙였다.

## 6. 후속 검토 반영 (attempt 2)

### 6.1 Tokenizer Vocabulary 자르기의 전제 검증

- 위치: `chapters/11-knowledge-distillation.qmd` 7.4절, 12.5절
- 문제: `V = min(len(tokenizer), len(student_tokenizer))`는 두 Tokenizer가 같은 ID에 같은 Token을 배정한다는 전제를 검증하지 않았다. 크기만 같아도 ID 의미가 다르면 위치별 Logit 비교가 조용히 틀린다.
- 수정: 12.5절에 `get_vocab()`을 뒤집어 ID→Token 문자열 사전을 만들고, 공통 구간 `range(V)`의 모든 ID에서 두 문자열이 같은지 검사하는 코드를 넣었다. 하나라도 다르면 첫 불일치 ID와 양쪽 Token을 보여 주는 `ValueError`를 발생시키고 학습을 시작하지 않는다. 7.4절의 "공통 Token 범위로 자른다"는 문장도 "12.5절의 ID→Token 매핑 검증을 통과할 만큼 Vocabulary가 겹칠 때"로 한정했다.
- 남은 제한: 이 검사는 ID→Token 문자열의 동일성만 확인한다. Normalization·특수 Token 정책이 다르면 같은 Text가 다른 위치로 Tokenize될 수 있으므로, 실제 Batch의 `input_ids`가 같은지도 확인해야 한다는 문장을 덧붙였다. 검사 자체는 이 환경에서 실행하지 못했다.

### 6.2 Shortcut 식의 부호 검산

- 위치: `chapters/11-knowledge-distillation.qmd` 11.4절
- 문제: 이 장의 관례는 `t=1` Noise, `t=0` Data, `h<0`이다. `v=dx_t/dt`는 t가 증가하는 Noise 방향이므로, `t`에서 `t-d`(d>0)로 가려면 `x_{t-d}=x_t-d\,v`가 되어야 한다. 기존 `x_t+d\,v`는 부호가 반대였다.
- 수정: 식을 `x_{t-d}=x_t-d\,v_\theta(x_t,t,d)`로 고치고 `d>0`과 방향을 명시했다. 같은 관례로 MeanFlow의 `u`가 증가 방향 평균임을 밝히고 `x_r=x_t-(t-r)u`를 추가했다.
- 검산: `h=-d`를 11.4절 Euler 식 `x_{t+h}=x_t+h\,v`에 대입하면 `x_{t-d}=x_t-d\,v`로 같다. Teacher 두 Step `x_2=x_t+2h\,v`와 Target `(x_2-x_t)/(2h)=v`도 같은 방향으로 일관된다.

### 6.3 Chapter 10 EP 통신 예의 단정 표현

- 위치: `chapters/10-multidimensional-parallelism.qmd` 15.5절
- 문제: "이 비율이 DualPipe와 Node-limited routing이 왜 필수인지를 보여 준다"는 표현은 한 예시의 비용 비율로 설계 선택을 필수라고 단정했다.
- 수정: "이 비율은 DualPipe와 Node-limited routing을 검토할 동기를 보여 주는 한 사례다. 실제 선택은 Cluster 대역폭, EP 크기, Routing 분포에 따라 달라진다"로 바꿨다.

## 7. 금지 사항 준수

렌더링, 배포, 커밋, 다른 에이전트 실행은 하지 않았다. 담당 두 파일과 이 보고서 외에는 쓰지 않았다.


## 담당 7: Chapter 12~13

- 담당: `chapters/12-model-specialization.qmd`, `chapters/13-multi-agent-systems.qmd`
- 기준 문서: `docs/content-review.md`의 Chapter 12·13 **중/하** 항목 전체
- 원칙: 이미 반영된 항목은 재수정하지 않고, 현재 원고와 대조해 남은 부분만 보강. 다른 파일은 수정하지 않음.
- 결과: 중/하 43건 중 **새로 반영 27건**, **이미 반영 15건**, **부분 반영 1건**(보류 사유 기록). 검토 문서의 사실 지적 자체가 틀린 것으로 확인된 항목은 없음.
- 변경 파일: `chapters/12-model-specialization.qmd`(+278/−38), `chapters/13-multi-agent-systems.qmd`(+167/−31). `git status`에서 이 2개 파일만 수정됨.

---

## 0. Attempt 2 후속 수정 (2026-12-10)

후속 검토 3건을 반영했다.

1. **Ch12 8.2 Linear Mode Connectivity 과장 수정.** "같은 Base Fine-tuning이면 같은 Loss Basin/LMC가 보장된다"로 읽히던 문장을 "여러 실험에서 보고된 경향"으로 바꾸고, LMC가 보장이 아님을 명시했다. 같은 Base에서도 LR·데이터 순서·정규화·Full FT/LoRA·Task Vector 크기에 따라 손실 장벽이 생길 수 있으며, 병합 전에 $\theta(\alpha)=(1-\alpha)\theta_1+\alpha\theta_2$ 경로의 손실·검증 성능을 측정해 장벽이 작은지 확인하고, 크면 병합을 보류하거나 Permutation Alignment를 적용하라고 조건을 붙였다.
2. **Ch12 4.6 Fisher의 $1/N$ 일반화 수정.** 평균 Loss의 Fisher를 $F_{\text{mean}}=\frac1{N^2}\sum_t\sum_u\mathbb E[\nabla\ell_t\nabla\ell_u^\top]$로 명시하고, Token Gradient가 독립일 때만 $F_{\text{mean}}\approx\frac1N\bar F$가 된다고 한정했다. Token 합 기준이면 $1/N^2$, Token 평균 기준이면 $1/N$이며, 실제 LLM은 Token 간 상관과 Empirical Fisher 추정 방식에 따라 달라져 "$\lambda$를 $N$배"라는 일반 규칙이 없다고 수정했다. 검토 문서가 제안한 $10^3$~$10^6$ 범위도 근거가 확인되지 않아 삭제하고, 문헌별 λ 차이는 정규화 관례 차이로만 설명했다.
3. **Ch13 5.1 DAG 재검산.** 화살표를 다시 따라가며 ES/EF를 계산했다. R(10)→D(15)→DB(10)→BE(40)→IT(15)→DOC(10)이 100분으로 최장이고, D→BE 직행 경로는 90분, D→T(20)→IT 경로는 85분이다. 기존 $L=100$은 화살표와 일치했고, 재검산 근거를 본문에 한 문장으로 추가했다.

세 수정 모두 담당 2개 파일 안에서만 했고, 보고서의 해당 항목·검증 절도 아래와 같이 갱신했다.


---

## 1. Chapter 12 항목별 결과

| # | 검토 항목(요약) | 상태 | 근거·위치 |
|---|---|---|---|
| 1 | 2.1 단일 Step과 2.3 누적 이동의 혼동 | 이미 반영 | `2.4`(421행~)에 $\delta=\theta_T-\theta_A^*$와 $\Delta L_A\approx\frac12\delta^\top H_A\delta$, LR·Step 수·Early Stopping 연결이 이미 있음. 재수정하지 않음. |
| 2 | Fisher-KL 2차 근사의 중간 단계·항등식 생략 | 이미 반영 | `3.2`(480행~)에 KL 대입식, $\mathbb E[s]=0$·$F=-\mathbb E[\nabla^2\log p]$ 증명 callout, $H_{\log p}$와 $H_A$의 부호 차이가 이미 있음. |
| 3 | Replay 비율 $\rho$와 `lambda_replay` 혼동 | **반영** | `5.1`(862행~)에 Batch 혼합 vs Loss 가중 비교표 추가. `14.2`(2386행)에 코드의 일반 Token 비율은 Batch 크기로 정해지고 `lambda_replay`는 Loss 가중치임을 명시. `14.3`(2402행~)에서 $\rho$(Batch 혼합 비율)와 $N$(Student 전체 Token)을 정의. |
| 4 | LoRA 20M 가정이 40.4M 설정과 불일치 | 이미 반영 | `7.3`(1234행~) 일반식 $r(d_{in}+d_{out})$, `7.7`(1290행~) 40.4M 가정, `7.8`(1462행~) Qwen2.5-7B 계산·5.0M 대안·7.6B 근사가 이미 있음. |
| 5 | PCGrad에서 A·B 역할이 Part 2와 반대 | **반영(보완)** | 이전 attempt가 설명 일부만 추가해 수식은 여전히 $g_A$를 $g_B$에 투영하고 시뮬레이터·코드는 새 Gradient를 기존에 투영하는 불일치가 남아 있었음. `11.1`(1813행~)을 MTL 대칭형 $g_i'=g_i-\min(0,\cdot)g_j$와 지속학습 비대칭형 $g_{new}'=g_{new}-\min(0,\cdot)g_{old}$로 분리해 시뮬레이터·11.3 코드와 일치시킴. 조건부 투영 $\min(0,\cdot)$도 명시. |
| 6 | Gradient Projection 코드가 DDP에서 동기화되지 않음 | 이미 반영 | `11.4`(1946행~)에 `torch.autograd.grad`와 DDP Hook, 수동 All-Reduce 절차, FSDP Shard 내적, Adam 적용 시 보장 약화가 이미 있음. |
| 7 | LwF의 KL ≈ EWC가 입력 분포 차이를 무시 | **반영** | `6.4`(1040행~)에 $F_{\mathcal D}$ 정의, EWC=$F_{\mathcal D_{old}}$, LwF(새 데이터)=$F_{\mathcal D_{new}}$, Replay KL=$F_{\mathcal D_{old}}$ 비교표 추가. KL은 정확한 출력 거리이고 EWC는 국소 근사라는 차이, 6.5절 전략과의 연결도 명시. |
| 8 | EWC 실무: 다중 작업 누적, $\lambda$ 크기, Fisher 데이터 출처 | **반영(attempt 2 수정)** | `4.6`(819행~) 신설. 다중 작업 Penalty 합산과 Online EWC(1806.00420), 평균 Loss Fisher의 $1/N^2$ 합 구조와 독립 가정에서만 성립하는 $1/N$ 관계, 정규화·추정 방식에 따라 $\lambda$가 달라진다는 조건, 공개 Corpus/모델 Sample로 Fisher를 계산하는 선택, True Fisher 코드, SI·MAS 언급. "$\lambda$를 $N$배" 일반 규칙과 실측 λ 범위 단정은 삭제. |
| 9 | LoRA 망각 실증과 $\alpha/r$ 스케일 | 이미 반영 | `7.1`(1200행~)에 $\alpha/r$·rsLoRA, `7.4`(1264행~)에 Biderman et al. 표·10~100배 Rank·O-LoRA가 이미 있음. |
| 10 | SFT 대비 RL·On-policy 데이터의 망각 차이 | **반영** | `13.5`(2278행~) 신설. Off-policy SFT / On-policy RL / On-policy Distillation을 데이터 분포 축으로 비교, RL's Razor(2509.04259, ICLR 2026), Self-Distillation Fine-Tuning(ACL 2024) 연결. |
| 11 | Model Merging이 같은 Base에서만 되는 이유, $H$의 정체 | **반영(attempt 2 수정)** | `8.2`(1519행~)에 $H=\nabla_\theta^2 f$(손실 Hessian과 구분), Permutation Symmetry 2뉴런 예시, LMC를 "보장"이 아니라 "보고된 경험적 경향"으로 한정, 병합 전 보간 경로 손실·검증 성능 측정과 Permutation Alignment 조건, Ortiz-Jimenez et al.(2305.12827) 추가. |
| 12 | Fisher Merging·SLERP 설명, LoRA Adapter 병합 함정 | **반영** | `10.4`(1774행~)에 Fisher Merging 식(2111.09832)과 SLERP 식·Norm 보존, `10.5`(1788행~)에 $\bar B\bar A\ne\frac1n\sum B_iA_i$ 교차항, $\Delta W_i$ 선계산·Rank Concat, PEFT `combination_type` 설명. |
| 13 | DARE 적용 조건과 DARE-TIES 코드 불일치 | **반영** | `10.1`(1682행~)에 SFT Delta 0.002~0.005·90~99% 제거·Continued Pre-training 실패 조건 추가. `10.2`(1757행~)에 표준 DARE-TIES는 Trim을 DARE로 대체하며, 현재 코드는 이중 희소화가 됨을 명시. |
| 14 | Adapter Routing: Router 학습법, $B=0$ 초기 Gradient 0 | **반영** | `12.1`(1998행~)에 요청 단위 Router 4가지 구현표, `12.3`(2042행~)에 $B=0$이면 $\partial L/\partial r_j=0$이 되는 계산과 3가지 대응책(선학습·난수 초기화·Load Balancing). |
| 15 | 평가 Benchmark 포화·노후화 | **부분 반영** | `15.1`(2418행~)에 MMLU-Pro·GPQA·MATH-500/AIME·LiveCodeBench·IFBench·RULER·HAE-RAE와 포화 메모 열, Log-likelihood vs 생성 평가, LLM-as-a-Judge 편향·Chat Template 평가 문단 추가. **보류:** "2026년 말 표준 Benchmark"를 특정 목록으로 단정하는 것과 benchmark별 포화 수치 인용은 변동이 커서 하지 않음. |
| 16 | 2차원 Toy 문제로 망각·EWC를 재현하는 시뮬레이터 | **반영** | `1.2`(139행~)에 $\mathcal L_A=\frac12(\theta_1^2+9\theta_2^2)$, $\mathcal L_B$ 2차 손실, Plain/L2-SP/EWC/Replay 선택, $\lambda$·Step 슬라이더, 궤적·최종 손실·이동 거리 카드 추가. |
| 17 | 실제 LLM에서 Gradient Cosine 측정법 | 이미 반영 | `2.2`(285행~)에 $k$개 Batch 평균, 같은 작업 기준선, Layer별 계산 코드, Adam 업데이트 방향 주의가 이미 있음. Layer별 Heatmap 예상 그림은 없으나 코드·지침 항목은 충족. |
| 18 | Multi-LoRA Serving 커널과 병합 배포 | **반영** | `12.5`(2132행~)에 Punica SGMV/BGMV, S-LoRA Paged, vLLM `--enable-lora`/`--max-loras`/`--max-lora-rank`, 병합 vs 비병합 비교표, QLoRA 재양자화 오차, Prefix Cache Key 분리 추가. |
| 19 | DAPT 실무: LR Re-warming, Replay 근거, Tokenizer 확장 | **반영** | `13.2`(2174행~)에 Ibrahim et al.(2403.08763, TMLR) LR re-warm/re-decay, 약한 변화 5%·강한 변화 25% Replay(1%도 완화), 총 Token 고정 vs 노출량 고정, Tokenizer 확장·새 Embedding·Chat Vector 제약 추가. |
| 20 | Temperature·Task Vector 기호 충돌 | **반영** | `6.2`(992행)에 Chapter 11의 $\tau$와 같은 값이며 이 장은 Task Vector에 $\tau$를 쓰므로 $T$로 표기한다는 문장, $T^2$ 보정 이유와 Chapter 11 역참조 추가. |
| 21 | PEFT 코드의 `torch_dtype` 노후화 | **반영** | `7.8`(1460행)에 `dtype=torch.bfloat16`으로 수정(transformers 4.56에서 `torch_dtype` deprecated), 4.56 미만 호환·버전 고정 주의 추가. |
| 22 | QLoRA 수치 근거 부족 | **반영** | `7.6`(1359행~)에 NF4 16개 Codebook의 정규분포 분위수 정의, Block 64 FP32 Scale 0.5 bit/param, Double Quantization 0.127 bit/param, 7B 기준 3.94GB→3.61GB(약 0.33GB 절감) 계산 추가. |
| 23 | BWT와 Average Forgetting 예시가 구분되지 않음 | **반영** | `15.3`(2495행~) Matrix를 A: 90→87→92→85로 바꿔 BWT $-4.7$%p, Forgetting $5.3$%p로 갈라지게 하고 OJS 카드에 둘 다 표시. `15.4`(2540행~)에 FWT 정의·식 추가. 퀴즈 15번(BWT $-5$%p, Forgetting $7$%p) 추가. |

### Chapter 12 보류·미검증 메모

- **15.1 Benchmark**: "2026년 말 표준"이라는 단정과 benchmark별 정확한 포화율은 근거가 유동적이어서 쓰지 않았다. 대신 포화 가능성과 대안 목록, 평가 방식 차이만 서술.
- **4.6 $\lambda$ 크기**: 검토 문서의 "$10^3$~$10^6$"을 실측값으로 인용하지 않는다. Attempt 2에서 $\lambda$를 $N$배 키우는 규칙도 삭제하고, 평균 Loss Fisher의 $1/N^2$ 합 구조·Token 독립 가정에서만 $1/N$이 되는 조건·추정 방식 의존성을 명시했다. 문헌별 λ 차이는 정규화 관례 차이로만 설명한다.
- **2D 시뮬레이터**: OJS 문법은 검사했지만 브라우저 렌더링은 하지 않았다(렌더링 금지). 수치가 원리 확인용 가상값임을 본문에 명시.
- **Qwen2.5-7B 구성값**(hidden 3584, 28 Layer, KV head 4): 기존 본문·모델 카드 기반이며 이번에 재확인하지 않았다. 40.4M 계산은 `2×114,688+2×65,536+3×360,448=1,441,792`, ×28=40,370,176으로 검산했다.

---

## 2. Chapter 13 항목별 결과

| # | 검토 항목(요약) | 상태 | 근거·위치 |
|---|---|---|---|
| 1 | 프레임워크 현황이 절마다 다르고 AutoGen·CrewAI·ADK 비교 누락 | 이미 반영 | `12.2`(2126행~) AutoGen 유지보수 모드·Microsoft Agent Framework 안내, `12.4`(2338행~) LangGraph/MAF/Agents SDK/CrewAI/Google ADK 비교표, 학습 순서, `16.4` 체크리스트, `17.4` 자료 목록이 이미 일관됨. 1752행의 "16.4" 참조도 "12.4"로 이미 수정됨. **범위 밖:** 0장의 CrewAI 항목은 담당 파일이 아니어서 수정하지 않음. |
| 2 | Evaluator-Optimizer 미정의, Debate 구조·Self-Consistency 연결 | 이미 반영 | `10.3`(1709행~)에 세 방식 비교표, Debate $N\times R$·정보 흐름, Evaluator-Optimizer 정의·Max Steps, Self-Consistency 연결, LLM-as-Judge 편향이 이미 있음. |
| 3 | Majority Voting 시뮬레이터의 상관 오류·다지선다 | 이미 반영 | `10.1`(1608행~)에 Plurality Monte Carlo 표($p=0.4$, $K=1/4/10$), `10.2`(1667행~)에 Beta-Binomial $\rho$ 표가 이미 있음. **부분:** $\rho$ 슬라이더형 시뮬레이터는 없고 정적 표만 있음. |
| 4 | Task Decomposition을 LLM Planner가 생성하는 과정 | 이미 반영 | `5.3`(789행~)의 "Planner가 생성하는 Task Graph"에 Pydantic 스키마, Cycle·미등록 Agent·없는 Dependency 검증, Replanning, LLMCompiler·Plan-and-Execute·ReWOO가 이미 있음. |
| 5 | Bandit Router·Cascade 설명, Utility 단위 | 이미 반영 | `6.2`(956행~)에 Thompson Sampling 코드, `6.3`(987행~)에 $U_i=VQ_i-C_i$에서 $\lambda=C_{max}/V$ 유도, Cascade 기대 비용·RouteLLM이 이미 있음. **부분:** 통과 임계값 슬라이더는 없고 수치 예시만 있음. |
| 6 | Tool Schema 전달 방식, Constrained Decoding 난점 | 이미 반영 | `2.3`(192행~)에 Chat Template 예시, Token-Grammar 경계, Outlines FSM·XGrammar 사전 Mask, `strict` 연결이 이미 있음. |
| 7 | 병렬 Agent의 Straggler·Batching TPOT 증가 | **반영** | `13.2`(2465행~)에 Log-normal 최댓값·$E[\max T_i]$ 설명, 변동계수 슬라이더 Monte Carlo(3000회)와 E[max]/P95 카드, $\text{TPOT}(B)\approx\max(t_{mem},B t_{comp})$ 예시(20ms/2ms, B=16→32ms) 추가. |
| 8 | Agent 워크로드 Serving 특성(Tool 대기 KV, Prefix 공유, TTFT) | **반영** | `13.4`(2532행~)에 일반 Chat vs Agent 비교표(호출 간 대기, Prefix 공유, 짧은 출력, 도착 패턴)와 KV Cache 유지·Swap·폐기 판단, RadixAttention/Prefix Cache, 4장 Preemption 연결 추가. |
| 9 | 13.5 Behavior Cloning의 Compounding Error·DAgger | **반영** | `13.5`(2555행~)에 $O(\epsilon T^2)$ 오류 누적, DAgger 3단계 의사 코드, Chapter 11 8.1 Exposure Bias·Part 8 On-policy Distillation 역참조 추가. |
| 10 | MARL 절과 LLM Agent RL(Agentic RL) 연결 | **반영** | `11.8`(1982행~) "LLM Agent의 강화학습" 신설. 모델 Token/Tool 출력 Token 구분과 Loss Mask, Verifiable Reward, GRPO Group-relative Advantage, Rollout Serving·Weight 동기화 비용, 11.5 Credit Assignment 연결. |
| 11 | LangGraph Super-step·Reducer, Handoff 구현 | **반영(보완)** | `12.1`(2097행~)에 Pregel Super-step, 같은 Snapshot·Step 끝 병합, Reducer 없을 때 `InvalidUpdateError`, 8.2 Lost Update 연결 추가. `12.3`(2247행~)에 `transfer_to_<agent>` Tool 구현, `input_filter`로 전달 기록 범위 조절, Cognition Context 문제 연결 추가. |
| 12 | PostgreSQL Blackboard 작업 선점·Lease·Idempotency Key | 이미 반영 | `8.3`(1331행~)에 `FOR UPDATE SKIP LOCKED`, `lease_until`, 만료 Lease 회수 SQL, `14.3`(2638행~)에 Key 생성 시점·Event Store/Outbox가 이미 있음. |
| 13 | 긴 Context의 품질 저하(Lost in the Middle, Context Rot) | 이미 반영 | `9.3`(1477행~) "긴 Context의 품질 저하"에 Liu et al. 2023, U자 곡선, Context Isolation·하위 Agent 분리 근거가 이미 있음. `9.2`의 Submodular·Greedy $(1-1/e)$도 이미 있음. |
| 14 | Group Chat이 공유 Transcript를 매 Turn 다시 읽는 비용 | 이미 반영 | `7.1`(1043행~)에 $N_{input}=TC_0+MT(T-1)/2$, $N=8,R=3$ 예시(138k vs 84k), Prefix Cache와 $\alpha$-$\beta$ 모델 비교가 이미 있음. |
| 15 | 14.2 Failure 분류에 MAST 반영 | **반영** | `14.2`(2625행~)에 MAST 3범주·14유형, v3 비중(약 44/32/24%), 이 장의 대응 장치 표 추가. Cemri et al.(2503.13657) 출처 링크. |
| 16 | 5.1 DAG에 작업 시간·Greedy 상한 | **반영(attempt 2 재검산)** | `5.1`(688행~) mermaid Node에 10/15/10/40/20/15/10분 표기. 재검산: 최장 경로는 요구사항→설계→DB→Backend→통합 Test→문서화 $10+15+10+40+15+10=100$분이고, 설계→Backend 직행은 90분, 설계→Test 작성 경유는 85분이다. $W=120$, $P=1→2$에서 20분만 단축, $P=4$도 100분, Graham 상한 $T_P\le W/P+L$ 추가. **부분:** Node 시간을 바꾸는 대화형 시뮬레이터는 넣지 않음. |
| 17 | 저자 개인 환경 전제 문장 | **반영** | `8.3`(1390행) "이미 PostgreSQL을 운영 중인 환경이라면", `16.2`(3062행) "24GB급 GPU 한 장", `16.3`(3070행~) 공개 RSS·GitHub Trending·arXiv 수집기와 입력 JSON 예시로 일반화. `GET /v1/daily` 제거. |
| 18 | 출처 없는 연구 언급 | **반영** | `4.1`(517행)의 "2026년 Survey" 단정을 일반 문장으로 바꿈(특정 Survey 확인 불가). `4.6`(625행) Contract Net에 Smith(1980) DOI와 LLM 입찰 비용 보정 한계 추가. `12.4`(2348행) "비교 연구 진행 중"을 직접 비교 권고로 수정. |
| 19 | ReAct Thought 누락, 2.4 코드가 오류를 모델에 안 돌려줌 | **반영** | `2.2`(178행~) 표에 Thought 열·설명 추가. `2.4`(260행~)에 `TOOLS` Dispatch, `ValidationError`·미등록 Tool을 `function_call_output` 오류로 반환하는 분기 추가. |
| 20 | 기호 재사용($N$, $k$) | **반영** | `7.1`(1056행)에 Sparse Graph $k$=Agent당 평균 연결 수, Supervisor 행의 $N$ 정의 명시. `9.2`(1443행) 정보 개수를 $n$으로 바꾸고 Agent 수 $N$과 다름을 명시. |

### Chapter 13 보류·미검증 메모

- **3번 $\rho$ 슬라이더**, **5번 Cascade 임계값 슬라이더**, **16번 Node 시간 시뮬레이터**는 정적 표·수식·예시로 핵심을 전달했지만 대화형 UI는 추가하지 않았다. 이미 본문에 동일 결론의 수치가 있어 중복 구현을 피했다.
- **18번 "2026년 Survey"**: 검토 문서가 특정 논문을 지목하지 않았고 원문을 확인할 수 없어, 존재를 가정한 인용을 만들지 않고 문장을 일반화했다. 이는 "출처를 넣거나 문장을 삭제" 제안의 후자에 해당.
- **AutoGen archived 여부**: 검토 문서도 확신도 낮음으로 표시했다. 현재 원고의 "유지보수 모드" 표현을 유지했고 "archived"라고 단정하지 않았다. 저장소 상태는 이번에 직접 확인하지 않았다.
- **MCP/A2A 사양 날짜**: `7.3`의 2026-07-28 MCP 사양과 A2A 페이지는 원문을 열어 존재를 확인했다(아래 출처). 다만 원고의 모든 세부 주장(예: Roots/Sampling deprecated)을 항목별로 재검증하지는 않았다. 이 항목은 [상]으로 이미 반영된 범위라 재수정하지 않았다.
- **13.2 Straggler 시뮬레이터**: Log-normal 최댓값 근사와 Monte Carlo는 이론·코드 검산만 했고 브라우저 실행은 하지 않았다.

---

## 3. 지적 오류로 확인된 항목

- **없음.** 검토 문서의 Chapter 12·13 중/하 항목 중 사실 자체가 틀렸다고 확인된 것은 없었다.
- 다만 아래 3개는 "근거 불충분"으로 판단해 제안을 그대로 적용하지 않았다.
  1. Ch12 15.1: 2026년 말 표준 benchmark 목록·포화율 단정.
  2. Ch12 4.6: $\lambda=10^3$~$10^6$을 특정 모델의 실측값처럼 제시하는 것. Attempt 2에서 해당 수치와 "$N$배" 규칙을 삭제하고 정규화 의존성만 남김.
  3. Ch13 18: "2026년 Multi-Agent Orchestration Survey"의 특정 논문 인용.

---

## 4. 일관성·수식·코드 검증

### 검증한 것

- **변경 범위**: `git status`에서 담당 2개 파일만 수정. `docs/`, `_quarto.yml`, 다른 챕터는 변경 없음.
- **코드 펜스**: Ch12 118개, Ch13 180개로 짝이 맞음.
- **OJS 문법**: `viewof`가 없는 OJS 블록 전체를 `node -e "new Function(...)"`로 파싱. Ch12 35개, Ch13 28개 블록 모두 문법 오류 없음.
- **수치 검산**:
  - LoRA: $2(114{,}688)+2(65{,}536)+3(360{,}448)=1{,}441{,}792$, ×28=40,370,176.
  - QLoRA: 4.5 bit×7B/8=3.94GB, 4.127 bit×7B/8=3.61GB, 차이 0.33GB.
  - DAG 재검산: R(10)→D(15)→DB(10)→BE(40)→IT(15)→DOC(10)=100, R→D→BE→IT→DOC=90, R→D→T(20)→IT→DOC=85. $W=120$, $L=100$, $P=2$에서 $\max(60,100)=100$, $P=4$에서 $\max(30,100)=100$. 화살표와 최장 경로가 일치.
  - Fisher 정규화: 평균 Loss의 Fisher가 $\frac1{N^2}\sum_t\sum_u$ 구조이고, Token 독립일 때만 $F_{\text{mean}}\approx\frac1N\bar F$가 됨을 확인. Token 합 기준 $1/N^2$, 평균 기준 $1/N$로 서술을 한정.
  - BWT: $((-5)+(-6)+(-3))/3=-4.67$; Forgetting: $(7+6+3)/3=5.33$.
  - Beta-Binomial/Plurality 표는 기존 원고 수치를 그대로 두었고 재계산하지 않았다.
- **상호 참조**: Ch12 6.4→Chapter 11 On-policy, 13.5→Chapter 11, Ch13 11.8→11.4/11.5, 13.5→Chapter 11 8.1·Part 8, 14.2→5.3/10.3/14.4, 12.1→8.2가 실제 절과 일치하는지 grep으로 확인.
- **PCGrad 일관성**: 11.1 수식, 시뮬레이터(`gNew`를 `gOld`에 투영), 11.3 코드(`a - coef*b`, `coef=min(...,0)`)가 모두 비대칭 $g_{new}$ 투영으로 일치.
- **LMC 표현**: "같은 Base면 같은 Loss Basin/LMC"로 읽히는 단정이 없는지 grep으로 확인하고, "경향·보장 아님·보간 경로 검증" 조건으로 바꿈.
- **Fisher 문장**: "$N$배" 일반화와 실측 λ 범위 단정이 남아 있지 않은지 grep으로 확인.

### 검증하지 못한 것

- **Quarto 렌더링**: 지시대로 렌더링·배포를 하지 않았다. Mermaid, OJS 위젯, LaTeX 표가 실제 HTML에서 어떻게 보이는지는 미확인.
- **OJS 실행 결과**: 브라우저에서 슬라이더를 움직여 궤적·카드가 갱신되는 것은 확인하지 않았다. 문법과 산식만 확인.
- **PyTorch/GPU 코드 실행**: PEFT, EWC True Fisher, DAgger, Agent Runtime 코드는 실행하지 않았다. API·라이브러리 버전에 따른 동작 차이는 미확인.
- **외부 링크 전체**: 새로 넣은 arXiv/DOI 링크 중 이번에 직접 연 것은 Ibrahim, MAST, DARE, RL's Razor, SDFT, MCP, A2A, transformers 이슈. Online EWC(1806.00420), Matena(2111.09832), Ortiz-Jimenez(2305.12827), Smith(1980) DOI, Graham(1969), Ross & Bagnell은 서지 지식으로 넣었고 원문을 다시 열지는 않았다.
- **13.2 Straggler 근사**: $\exp(\sigma\sqrt{2\ln N})$는 극값 근사이며 상수항을 생략한 표현이다. 본문에서 "대략 … 비례"로 한정했지만, 정확한 근사식은 아니다.
- **LMC·Fisher의 경험적 근거**: LMC는 원문 실험을 재현하지 않았고, "경향"으로만 서술했다. Fisher의 $1/N$ 관계도 Token 독립 가정의 계산이며, 실제 LLM에서 상관이 어느 정도인지 측정하지 않았다.
- **Chapter 13 기존 [상] 영역**: MCP/A2A 사양의 세부 조항, AutoGen 저장소 archived 여부, Anthropic 15배·80% 수치의 원문 재검증은 이번 범위에서 하지 않았다.

---

## 5. 출처

이번에 원문을 확인한 자료:

1. Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train Large Language Models*, TMLR 2024. https://arxiv.org/abs/2403.08763 — LR re-warming/re-decaying, 약한 변화 5%·강한 변화 25% Replay, 기본 5% 권고.
2. transformers 4.56의 `torch_dtype` → `dtype` 변경. https://github.com/vllm-project/vllm/issues/54187 , https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/modeling_utils.py — 4.56에서 deprecated, 4.56 미만은 `torch_dtype` 유지.
3. Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*, NeurIPS 2025 D&B. https://arxiv.org/abs/2503.13657 — MAST 14유형·3범주, v3 비중 44.2/32.3/23.5%.
4. Yu et al., *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*, ICML 2024. https://arxiv.org/abs/2311.03099 — SFT Delta 0.002~0.005, 90~99% 제거, 큰 Delta(Continued Pre-training)에서 실패.
5. Shenfeld et al., *RL's Razor: Why Online Reinforcement Learning Forgets Less*, ICLR 2026. https://arxiv.org/abs/2509.04259 — 동일 신규 성능에서 RL이 SFT보다 망각이 적고, 새 작업 분포의 Base Policy와의 KL로 설명.
6. *Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning*, ACL 2024. https://arxiv.org/abs/2402.13669 — 모델이 정답을 자기 분포로 다시 쓴 뒤 SFT.
7. MCP Specification 2026-07-28. https://modelcontextprotocol.io/specification/2026-07-28 — Stateless 요청, Elicitation, Tools/Resources/Prompts, Transport.
8. A2A Protocol. https://a2a-protocol.org/latest/specification/ — Agent Card, Task 상태, Artifact, AAIF 합류 안내.

서지 지식으로 인용하고 원문을 다시 열지 않은 자료:

- Schwarz et al., *Progress & Compress*, ICML 2018. https://arxiv.org/abs/1806.00420
- Matena & Raffel, *Merging Models with Fisher-Weighted Averaging*, NeurIPS 2022. https://arxiv.org/abs/2111.09832
- Ortiz-Jimenez et al., *Task Arithmetic in the Tangent Space*, NeurIPS 2023. https://arxiv.org/abs/2305.12827
- Smith, *The Contract Net Protocol*, IEEE Trans. Computers, 1980. https://doi.org/10.1109/TC.1980.1675516
- Graham, *Bounds on Multiprocessing Timing Anomalies*, SIAM J. Appl. Math., 1969.
- Ross & Bagnell, *Efficient Reductions for Imitation Learning*, 2010 / DAgger, 2011.
- Frankle et al., *Linear Mode Connectivity and the Lottery Ticket Hypothesis*, ICML 2020; Entezari et al., *The Role of Permutation Invariance in Linear Mode Connectivity*, ICLR 2022.

---

## 6. 요약

- Chapter 12는 이론(4.6, 6.4, 8.2, 10.4~10.5, 13.5), 실무 코드·수치(7.6, 7.8, 12.1, 12.3, 12.5, 13.2, 14.2~14.3), 평가(15.1, 15.3~15.4), 시뮬레이터(1.2)를 보강했다.
- Chapter 13은 실행·서빙(2.2, 2.4, 5.1, 11.8, 12.1, 12.3, 13.2, 13.4, 13.5, 14.2)과 기호·출처(4.1, 4.6, 7.1, 9.2, 12.4, 16.2~16.3)를 보강했다.
- 이미 반영된 15건은 중복 수정하지 않았고, 부분 반영 1건과 보류 3건은 이유를 위에 기록했다.
- Attempt 2에서 Ch12 LMC 과장, Ch12 Fisher $1/N$·λ 일반화, Ch13 DAG $L=100$ 재검산 3건을 후속 수정·확인했다.
- 렌더링·배포·커밋·다른 에이전트 실행은 하지 않았다.
