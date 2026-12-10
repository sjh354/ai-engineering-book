# AI Engineer 학습 노트

LLM을 학습하고, 가볍게 만들고, 서비스하는 데 필요한 시스템 지식을 정리한 [Quarto](https://quarto.org) 책입니다. GPU 하드웨어와 CUDA부터 Transformer 연산, Model Serving, 분산 학습(Data·Tensor·Pipeline·Expert Parallelism), Knowledge Distillation과 모델 특화, Multi-Agent 시스템까지 14개 장으로 구성되어 있습니다. 이 저장소는 책 원고를 보관합니다.

## 폴더 구조

```
.
├── _quarto.yml     책 설정 (챕터 순서, HTML 형식, 공통 CSS)
├── index.qmd       서문 (책의 첫 페이지)
├── chapters/       챕터 원고 00~13 (.qmd)
└── images/         챕터에 넣은 사진
```

렌더링 결과인 `_book/`과 Quarto 캐시인 `.quarto/`는 Git에 넣지 않습니다.

| 챕터 | 파일 |
| --- | --- |
| 0. AI Engineer 학습 과정 개요 | `chapters/00-overview.qmd` |
| 1. GPU 아키텍처와 Roofline Model | `chapters/01-gpu-roofline.qmd` |
| 2. CUDA와 Triton의 연산 실행 원리 | `chapters/02-cuda-triton.qmd` |
| 3. Transformer와 LLM의 내부 연산 구조 | `chapters/03-transformer.qmd` |
| 4. Model Serving Engine 내부 구조 | `chapters/04-model-serving.qmd` |
| 5. Distributed Computing & NCCL | `chapters/05-distributed.qmd` |
| 6. Data Parallelism, DDP, FSDP와 ZeRO | `chapters/06-data-parallelism.qmd` |
| 7. Tensor Parallelism | `chapters/07-tensor-parallelism.qmd` |
| 8. Pipeline Parallelism | `chapters/08-pipeline-parallelism.qmd` |
| 9. Mixture of Experts와 Expert Parallelism | `chapters/09-expert-parallelism.qmd` |
| 10. 3D 및 다차원 Parallelism 설계 | `chapters/10-multidimensional-parallelism.qmd` |
| 11. Knowledge Distillation | `chapters/11-knowledge-distillation.qmd` |
| 12. Model Specialization과 Catastrophic Forgetting | `chapters/12-model-specialization.qmd` |
| 13. AI Swarm & Multi-Agent Systems | `chapters/13-multi-agent-systems.qmd` |

## 준비

- Quarto 1.11.9 이상이 필요합니다. `quarto --version`으로 확인합니다.
- 그림은 Mermaid, 시뮬레이터는 Observable JS(`{ojs}`)로 작성했기 때문에 브라우저에서 실행됩니다. Python·Jupyter·R은 필요하지 않습니다.

## 띄우기

### 원고를 고치면서 볼 때

```bash
quarto preview --port 4200 --no-browser
```

브라우저에서 `http://localhost:4200`을 엽니다. `.qmd` 파일을 저장하면 해당 페이지를 다시 렌더링하고 브라우저도 새로고침합니다. WSL에서는 브라우저가 자동으로 열리지 않는 경우가 많아서 `--no-browser`를 붙였습니다. 포트는 비어 있는 번호로 바꿔도 됩니다.

### 빌드한 결과만 볼 때

```bash
quarto render
```

```bash
python3 -m http.server 8000 --directory _book
```

`quarto render`는 책 전체를 `_book/`에 HTML로 만듭니다(약 35초). 그다음 `http://localhost:8000`을 엽니다. `_book/` 폴더는 정적 파일이라서 다른 웹 서버나 정적 호스팅에 그대로 올릴 수 있습니다.

## 챕터 추가·수정

1. `chapters/`에 `NN-이름.qmd` 파일을 만듭니다. 챕터 제목만 `#`로 쓰고, 나머지 제목은 `##`부터 씁니다.
2. `_quarto.yml`의 `book.chapters` 목록에 `chapters/NN-이름.qmd`를 순서에 맞게 추가합니다.
3. 사진은 `images/`에 넣고, 챕터에서는 `../images/파일명`으로 참조합니다.
