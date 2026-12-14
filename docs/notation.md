# 기호 표

여러 장에 걸쳐 쓰는 기호를 통일한 표입니다. 2026-12-11에 확정했습니다. 새로 쓰거나 고치는 원고는 이 표의 기호를 따릅니다.

이전 원고 가운데 장 전체의 기호를 표로 정해 둔 곳은 이전 원고 10장(다차원 Parallelism)과 03장(Transformer) 두 곳뿐입니다. 이전 원고는 책을 26개 장으로 다시 구성하기 전의 00~13장이며, 저장소 Git 기록의 커밋 66af58d까지 `_legacy/`에 있습니다. 이 표는 이전 원고 10장의 표를 기준으로 삼고, 이전 원고 03장의 Transformer 기호를 더했습니다. 이전 원고 10장이 Parallelism 기호를 가장 많이 정의했고, "같은 글자가 다른 뜻으로 쓰이지 않도록 degree와 크기를 나타내는 기호를 따로 둔다"는 원칙을 이미 밝혔기 때문입니다.

## 1. 기호

### 1.1 모델 구조

| 기호 | 의미 | 출처 |
|---|---|---|
| $B$ | Batch size (전역 또는 문장에서 밝힌 범위) | 이전 원고 03·10장 |
| $S$ | Sequence length | 이전 원고 03·10장 |
| $H$ | Hidden dimension | 이전 원고 06·07·08·09·10장 |
| $L$ | Transformer Layer 수 | 이전 원고 03·10장 |
| $H_q,\ H_{kv}$ | Query Head 수, Key/Value Head 수 | 이전 원고 03장 |
| $d_h$ | Head dimension | 이전 원고 03장 |
| $I$ | FFN Intermediate dimension | 이전 원고 03·10장 |
| $V$ | Vocabulary size | 이전 원고 03장 |
| $E$ | MoE Expert 수 | 이전 원고 09·10장 |
| $P_m$ | 모델 Parameter 수 | 이전 원고 10장 |
| $b$ | 원소 하나의 저장 Byte 수 | 이전 원고 03장 |
| $N_{\text{tok}}$ | Token 수. 범위(GPU당, 전체 학습 등)는 문장에서 밝힘 | 이전 원고 10장 |
| $N_{\text{in}}$, $N_{\text{out}}$ | 요청 하나의 입력 Token 수와 출력 Token 수. Reasoning 모델의 추론 Token은 $N_{\text{think}}$, 답 Token은 $N_{\text{ans}}$ | 책 재구성 때 추가. 3장의 Prompt 길이 $P$, 생성 Token 수 $T$를 대체 |
| $N_{\text{step}}$ | 학습 Step 수. 최소 Step 수는 $N_{\text{step,min}}$ | 책 재구성 때 추가. 15장 Critical Batch Size 절의 Step 수 $S$를 대체 |

### 1.2 Parallelism

| 기호 | 의미 | 출처 |
|---|---|---|
| $N$ | 전체 GPU 수 | 이전 원고 05·06·10장 |
| $D,\ T,\ P,\ C$ | DP, TP, PP, CP degree | 이전 원고 10장 |
| $E_P,\ E_T,\ E_D$ | Expert Parallel, Expert Tensor Parallel, Expert Data Parallel degree | 이전 원고 10장 |
| $D_s$ | FSDP Sharding degree | 이전 원고 10장 |
| $B_\mu$ | Microbatch 크기 | 이전 원고 08·10장 |
| $m$ | Microbatch 수 | 이전 원고 08·10장 |

- 곱은 $T\cdot P$처럼 가운뎃점으로 쓰고, $TP$처럼 붙여 쓴 글자는 기법 이름으로만 씁니다. 이전 원고 10장의 규칙입니다.

### 1.3 그 밖의 기호

| 기호 | 의미 | 출처 |
|---|---|---|
| $\tau$ | Softmax Temperature | 이전 원고 00·11장 |
| $\alpha,\ \beta$ | 통신 비용 모델의 지연시간과 Byte당 전송 시간 | 이전 원고 05장 |
| $BW$ | 대역폭. $\beta=1/BW$. 구간은 $BW_{\text{intra}}$, $BW_{\text{inter}}$처럼 아래첨자로 구분 | 책 재구성 때 추가. 14장의 대역폭 $B$를 대체 |
| $t$ | 시간. $t_{\text{comm}}$, $t_{\text{compute}}$처럼 아래첨자로 구분 | 책 재구성 때 추가. 이전 원고 07장의 $T$는 TP degree와 겹침 |

- $\alpha$, $\beta$는 통신 비용 모델이 나오는 14~21장에서는 이 뜻으로만 씁니다. 다른 장에서 계수로 쓰려면 절 안에서 정의합니다.
- 표에 없는 기호는 절 안에서 처음 쓸 때 정의하고, 그 절 밖으로 가져가지 않습니다.
- GEMM의 행렬 크기는 관례대로 $X\in\mathbb R^{M\times K}$, $W\in\mathbb R^{K\times N}$으로 쓰고, 절 안에서 정의합니다. 이때 $N$은 GPU 수가 아닙니다.
- $P_{\text{attn}}$, $P_{\text{GPU}}$처럼 아래첨자가 붙은 기호는 절 안에서 정의한 뜻으로 쓰고, 아래첨자 없는 $P$는 PP degree로만 씁니다.

## 2. 이전 원고에서 확인한 충돌

정의 문장을 직접 읽고 확인한 것만 적었습니다. 괄호 안은 그 기호를 쓴 이전 원고의 장 번호입니다.

| 양 | 이전 원고의 기호 | 통일한 기호 |
|---|---|---|
| Hidden dimension | $D$ (03장), $d$ (01장, "$d=H_qd_h$는 Hidden 크기"), $H$ (06·07·08·10장) | $H$ |
| Batch size | $B$가 Batch size (03·10장)인 곳과 Microbatch size (06·07장)인 곳이 섞임 | Batch는 $B$, Microbatch는 $B_\mu$ |
| TP degree | $p$ (07장), $T$ (10장) | $T$ |
| DP degree | $d$ (08장), $D$ (10장) | $D$ |
| Parameter 수 | $P$ (01·06장), $P_m$ (10장) | $P_m$. $P$는 PP degree와 겹침 |
| 학습 Token 수 | $T$ (06장) | $N_{\text{tok}}$. $T$는 TP degree와 겹침 |
| Attention Head 수 | $H_q$ (03장), $A$ (06·07장), $n_Q$ (07장) | $H_q$, GQA에서는 $H_{kv}$도 씀 |
| $N$ | 전체 GPU 수 (05·06·10장), 전체 Token 수 (09장, "$N=BS$") | GPU 수로만 씀 |
| $p$ | Amdahl's Law의 병렬화 비율 (05장), TP Size (07장), Softmax 확률 (11장) | 표에 넣지 않음. 절 안에서 정의 |

- 이 표는 주요 양만 조사한 결과입니다. 장 하나 안에서만 쓰는 기호와 계수($\lambda$ 등)는 조사하지 않았습니다.
