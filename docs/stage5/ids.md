# 5단계 새 절 id 표

주제마다 대표 `##` 절에 붙일 id입니다. 새 `##` 절을 만들면 이 id를 붙입니다. 주제를 기존 `##` 절에 보강하는데 그 절에 id가 없으면 이 id를 붙이고, 이미 id가 있으면 기존 id를 그대로 두고 이 id는 쓰지 않습니다. `###` 이하 소절에 id가 필요하면 같은 접두어로 새로 짓습니다(예: `sec-coding-...`).

다른 장의 새 id는 아직 그 절이 없을 수 있으므로 참조하지 않습니다. 다른 장은 이미 있는 id(`chapters/*.qmd`에서 grep으로 확인)만 참조합니다.

| 장 | 접두어 | 주제 # | 주제 | id |
|---|---|---|---|---|
| 1 | gpu | 3 | 실제 가속기 사양과 하드웨어 선택 | sec-gpu-accelerator-selection |
| 2 | tf | 14 | Token 입출력: Tokenization, Embedding, Sampling | sec-tf-token-io |
| 4 | train | 31 | Deep Learning 학습 기초 | sec-train-dl-basics |
| 4 | train | 26 | Pretraining과 Scaling Law | sec-train-pretraining-scaling |
| 4 | train | 27 | SFT와 Preference Optimization | sec-train-sft-preference |
| 4 | train | 76 | Fine-tuning 데이터 구축 | sec-train-finetune-data |
| 4 | train | 33 | 실험 관리와 Reproducibility | sec-train-experiment-tracking |
| 5 | rag | 81 | LLM API 사용과 비용 | sec-rag-llm-api-cost |
| 5 | rag | 82 | 모델 선택과 Open-weight 생태계 | sec-rag-model-selection |
| 5 | rag | 97 | Model Routing·LLM Gateway | sec-rag-model-routing |
| 5 | rag | 83 | Prompt Engineering | sec-rag-prompt-engineering |
| 5 | rag | 90 | RAG 기본 | sec-rag-rag-basics |
| 5 | rag | 92 | Vector DB와 ANN Index | sec-rag-vector-db |
| 6 | agent | 87 | Structured Output과 Tool Calling | sec-agent-structured-output |
| 6 | agent | 88 | Tool 설계와 MCP | sec-agent-tool-design-mcp |
| 7 | sw | 111 | AI 애플리케이션 Backend | sec-sw-ai-backend |
| 7 | sw | 113 | 신뢰성 패턴 | sec-sw-reliability |
| 7 | sw | 114 | Software Testing 기본기 | sec-sw-testing |
| 7 | sw | 115 | Container와 CI/CD | sec-sw-container-cicd |
| 8 | coding | 116 | 코딩 에이전트의 Context와 비용 관리 | sec-coding-context-cost |
| 8 | coding | 117 | 명세와 계획 | sec-coding-spec-plan |
| 8 | coding | 118 | 자동 검증 | sec-coding-auto-verify |
| 8 | coding | 119 | 코딩 에이전트의 안전장치와 권한 | sec-coding-safety-permission |
| 8 | coding | 120 | 에이전트 결과 검토 | sec-coding-review |
| 8 | coding | 121 | 코딩 에이전트 설정과 확장 | sec-coding-config-extension |
| 8 | coding | 122 | Agent 친화적 코드베이스 | sec-coding-agent-friendly-codebase |
| 8 | coding | 123 | 여러 코딩 에이전트 운용 | sec-coding-multi-agent |
| 9 | eval | 101 | 공개 Benchmark 읽기 | sec-eval-public-benchmark |
| 9 | eval | 102 | 자체 평가 세트와 LLM-as-a-Judge | sec-eval-custom-set-judge |
| 9 | eval | 103 | 평가 통계와 Online 실험 | sec-eval-statistics-online |
| 9 | eval | 104 | 오류 분석 루프와 회귀 테스트 | sec-eval-error-analysis |
| 10 | product | 112 | LLM 기능의 UX | sec-product-llm-ux |
| 10 | product | 124 | 빌드 루프와 AI 기능 제품 결정 | sec-product-build-loop |
| 10 | product | 125 | 기술 소통과 리딩 | sec-product-communication |
| 11 | kernel | 12 | Kernel DSL 생태계 | sec-kernel-dsl-ecosystem |
| 12 | arch | 22 | VLM 구조 | sec-arch-vlm |
| 12 | arch | 30 | Diffusion과 Flow Matching | sec-arch-diffusion-flow |
| 12 | arch | 23 | DiT 구조와 Diffusion 추론 최적화 | sec-arch-dit-inference |
| 15 | dp | 32 | 대규모 학습 Hyperparameter | sec-dp-large-scale-hparams |
| 20 | ops | 34 | 학습 데이터 Pipeline | sec-ops-data-pipeline |
| 20 | ops | 35 | 학습 안정성과 Fault Tolerance | sec-ops-stability-fault-tolerance |
| 20 | ops | 67 | 학습 Job Scheduling과 GPU 자원 관리 | sec-ops-job-scheduling |
| 21 | cluster | 40 | Disaggregation과 클러스터 Serving | sec-cluster-disaggregation |
| 21 | cluster | 41 | Agent·Reasoning Workload | sec-cluster-agent-reasoning-workload |
| 21 | cluster | 45 | Multi-GPU Inference 병렬화 | sec-cluster-multi-gpu-inference |
| 21 | cluster | 110 | Self-hosting과 API 사용 결정 | sec-cluster-self-hosting-decision |
| 21 | cluster | 4 | AI Datacenter 제약과 Token 비용 | sec-cluster-datacenter-constraints |
| 23 | spec | 28 | Reinforcement Learning | sec-spec-rl |
| 24 | apps | 91 | RAG 고급과 평가 | sec-apps-rag-advanced |
| 24 | apps | 80 | Embedding 모델 학습 | sec-apps-embedding-training |
| 24 | apps | 84 | Prompt 자동 최적화 | sec-apps-prompt-optimization |
| 24 | apps | 86 | Multimodal 입력 애플리케이션 | sec-apps-multimodal-input |
| 24 | apps | 85 | Voice·Realtime 애플리케이션 | sec-apps-voice-realtime |
| 25 | mas | 96 | Agent Framework 비교 | sec-mas-framework-comparison (이미 25장에 있는 id. 그 절을 보강) |
| 25 | mas | 98 | Production Agent와 장시간 실행 | sec-mas-production-agent |
| 26 | aops | 99 | Agent 실행 환경 | sec-aops-runtime-env |
| 26 | aops | 100 | Computer Use와 Browser Agent | sec-aops-computer-use |
| 26 | aops | 107 | Agent 보안 | sec-aops-security |
| 26 | aops | 108 | Content Safety와 Red Teaming | sec-aops-content-safety |
| 26 | aops | 106 | Tracing, 버전 관리, 품질 모니터링 | sec-aops-tracing-monitoring |
| 26 | aops | 109 | 개인정보·AI 규제 대응 | sec-aops-privacy-regulation |
