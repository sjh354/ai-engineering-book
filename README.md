# AI Engineer 학습 노트

LLM을 학습하고, 가볍게 만들고, 서비스하는 데 필요한 시스템 지식을 정리한 [Quarto](https://quarto.org) 책입니다. 기초편 10개 장과 심화편 16개 장, 모두 26개 장으로 구성합니다. 이 저장소는 책 원고를 보관합니다.

책의 장 구성과 장마다 다루는 주제는 [docs/book-structure.md](docs/book-structure.md)에 있고, 26개 장 모두 원고가 있습니다. 원고를 쓰고 고치는 기준은 [docs/writing-guide.md](docs/writing-guide.md), 장 사이에서 같은 뜻으로 쓰는 수식 기호는 [docs/notation.md](docs/notation.md)를 따릅니다.

## 폴더 구조

```
.
├── _quarto.yml     책 설정 (챕터 순서, HTML 형식, 도식·시뮬레이터 CSS)
├── styles.css      본문 간격 CSS (제목 여백, 줄 간격, 문단 여백)
├── index.qmd       서문 (책의 첫 페이지)
├── chapters/       장 원고 01~26 (.qmd)
├── docs/           책 구성안, 집필 지침, 기호 표
├── scripts/        publish.sh (빌드 결과를 GitHub Release로 게시)
└── images/         챕터에 넣은 사진
```

렌더링 결과인 `_book/`과 Quarto 캐시인 `.quarto/`는 Git에 넣지 않습니다.

`scripts/publish.sh [태그]`는 `quarto render`로 빌드한 `_book/`을 `book.tar.gz`로 묶어 GitHub Release에 올립니다. 커밋하지 않은 변경이 있거나 HEAD가 원격에 없으면 멈춥니다. 태그를 생략하면 `YYYY.MM.DD-HHMM` 형식으로 만듭니다. sjh354.xyz 관리 화면의 Books에서 Sync를 누르면 이 Release가 `/books/ai-engineering-book/`에 반영됩니다.

| 편 | 장 | 파일 |
| --- | --- | --- |
| 기초편 | 1. GPU 하드웨어와 Roofline Model | `chapters/01-gpu-roofline.qmd` |
| 기초편 | 2. Transformer 구조 | `chapters/02-transformer.qmd` |
| 기초편 | 3. LLM 추론의 원리와 비용 | `chapters/03-llm-inference.qmd` |
| 기초편 | 4. 학습과 모델 적응의 기초 | `chapters/04-training-basics.qmd` |
| 기초편 | 5. LLM API, Prompt, RAG | `chapters/05-llm-api-rag.qmd` |
| 기초편 | 6. Tool과 단일 Agent | `chapters/06-tools-agents.qmd` |
| 기초편 | 7. AI 서비스를 만드는 소프트웨어 기본기 | `chapters/07-software-basics.qmd` |
| 기초편 | 8. 코딩 에이전트로 일하기 | `chapters/08-coding-agents.qmd` |
| 기초편 | 9. LLM 기능 평가 | `chapters/09-evaluation.qmd` |
| 기초편 | 10. AI 기능 제품 결정과 협업 | `chapters/10-product.qmd` |
| 심화편 | 11. CUDA Kernel과 Triton | `chapters/11-cuda-triton.qmd` |
| 심화편 | 12. 확장 모델 구조: Attention 변형, VLM, Diffusion | `chapters/12-extended-architectures.qmd` |
| 심화편 | 13. Serving Engine 내부 | `chapters/13-serving-engine.qmd` |
| 심화편 | 14. 분산 계산의 기초: Network, Collective, NCCL | `chapters/14-distributed-basics.qmd` |
| 심화편 | 15. Data Parallelism과 FSDP | `chapters/15-data-parallelism.qmd` |
| 심화편 | 16. Tensor Parallelism과 Sequence Parallelism | `chapters/16-tensor-parallelism.qmd` |
| 심화편 | 17. Pipeline Parallelism | `chapters/17-pipeline-parallelism.qmd` |
| 심화편 | 18. MoE와 Expert Parallelism | `chapters/18-expert-parallelism.qmd` |
| 심화편 | 19. 다차원 Parallelism 설계 | `chapters/19-multidimensional-parallelism.qmd` |
| 심화편 | 20. 분산 학습 운영과 성능 분석 | `chapters/20-distributed-operations.qmd` |
| 심화편 | 21. 클러스터 Serving과 용량 산정 | `chapters/21-cluster-serving.qmd` |
| 심화편 | 22. Knowledge Distillation | `chapters/22-knowledge-distillation.qmd` |
| 심화편 | 23. 모델 특화와 Post-training | `chapters/23-model-specialization.qmd` |
| 심화편 | 24. LLM 애플리케이션 심화: 검색, Multimodal, Voice | `chapters/24-advanced-llm-apps.qmd` |
| 심화편 | 25. Multi-Agent 시스템 | `chapters/25-multi-agent.qmd` |
| 심화편 | 26. Agent 실행 환경, 보안, 운영 | `chapters/26-agent-operations.qmd` |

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

1. `chapters/`에 `NN-슬러그.qmd` 파일을 만듭니다. NN은 책 전체에서 이어지는 두 자리 장 번호입니다. 장 제목만 `#`로 쓰고, 나머지 제목은 `##`부터 씁니다. 자세한 형식은 [docs/writing-guide.md](docs/writing-guide.md)를 따릅니다.
2. `_quarto.yml`의 `book.chapters` 아래 해당 `part`(기초편 또는 심화편)의 `chapters` 목록에 `chapters/NN-슬러그.qmd`를 순서에 맞게 추가합니다.
3. 사진은 `images/`에 넣고, 챕터에서는 `../images/파일명`으로 참조합니다.
