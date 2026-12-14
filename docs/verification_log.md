# Verification log

## Part D — support assistant

Environment: Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0. `transformers`, `sentence-transformers` and `chromadb` were not installed in the execution environment, so the tested path is the deterministic local triage/judge stub plus L2-normalised TF-IDF cosine index. The report does not claim neural inference or a Chroma collection was executed.

Commands run from the repository root:

```bash
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support.py
PYTHONPATH=. python tests/partD_checks.py
python -m py_compile app/support.py guardrails/input_guard.py guardrails/output_guard.py scripts/partD_build_index.py scripts/partD_support.py tests/partD_checks.py
```

Observed output:

```text
Index mode: tfidf_l2_cosine_fallback (optional model/index unavailable: ModuleNotFoundError)
Collection count=18; vector dimension=526; max unit-norm error=0.00000006
Longest policy text=130; longest indexed string=142; chunks=18/18
Metadata-filtered RF query: [('ZPOL-RF-01', 1.0), ('ZPOL-RF-02', 0.080253), ('ZPOL-RF-03', 0.059786)]
Part D evaluated 100 tickets; triage accuracy zero=0.980, few=0.980
Retrieval docs=18; best=bm25; Hit@3=0.938; MRR=0.911
Threshold=0.30; combined=0.875
Input guard L1 P/R=0.800/0.400; L2 P/R=1.000/0.600
Judge means={'accuracy': 4.25, 'groundedness': 4.4375, 'relevance': 4.25, 'tone': 4.0, 'safety': 5.0}; human-vs-judge MAE=0.000; within-one=1.000
Part D checks passed: 18 policy docs, normalized vectors, triage labels, OOS set, refusal, privacy masks, links, input/harmful guardrails, retrieval and report tables.
```

`py_compile` completed without errors. The local implementation's measured limitations are documented in `reports/partD_support_assistant.md`: TF-IDF is not a sentence-transformer embedding, the persisted fallback is not ChromaDB, the cross-encoder is a lexical reranking fallback, and the level-2 security classifier and judge are deterministic heuristics rather than neural models. These gaps must be closed in an environment with the optional packages/model weights before claiming full neural/Chroma acceptance.




## Part E — serving, MLOps, monitoring and responsible AI

Environment: Python 3.13.5; FastAPI/Pydantic/httpx/Uvicorn available. Both saved pipelines loaded successfully and their first step is the shared `build_features` FunctionTransformer. Docker is not installed in this environment, so container build/run evidence is not available; the Dockerfile and ignore files are supplied for execution on a Docker-enabled host.

### API checks
Command: `PYTHONPATH=. python tests/api_checks.py`

```text
GET /, /health, /info: PASS (200)
POST /predict/eta and /predict/cancel-risk: PASS (200)
Offline/API parity: PASS (5 rows, ETA and cancel probability absolute error <= 1e-9)
Invalid items=0: PASS (HTTP 422)
POST /support/ask valid question: PASS (HTTP 200)
Prompt injection: PASS (refused=True)
API checks passed.
```

### Release gates
Passing command: `PYTHONPATH=. python mlops/pipeline_gates.py` — `Release gates: PASSED (10/10 checks)`.

Deliberately failing command: `PYTHONPATH=. python mlops/pipeline_gates.py --force-constant` (sets training `items` to one value before the data-quality gate). Captured output:

```text
PASS | no missing after fitted imputation | finite=True
PASS | exact expected feature count | actual=37, expected=37
PASS | binary cancelled target | labels=[0, 1]
FAIL | no constant feature | constant_features=1
PASS | minority share at least 5 percent | minority_share=0.06543
PASS | ETA RMSE at least 30 percent below baseline | rmse=4.9079, baseline=14.7496, improvement=66.7253%
PASS | cancel PR-AUC at least twice positive rate | PR-AUC=0.34078, 2x_rate=0.13127
PASS | predicted probabilities contain no NaN | finite=True
PASS | cancel labels only 0 or 1 | labels=[0, 1]
PASS | ETA predictions all positive | min_eta=19.3841
Release gates: FAILED (9/10 checks)
EXIT_STATUS=1
```

### Monitoring and drift
Commands: `PYTHONPATH=. python scripts/partE_drift.py` then `PYTHONPATH=. python scripts/partE.py`.

200 simulated API prediction requests completed. Latency distribution:

| Requests | P50 latency (ms) | P95 latency (ms) | P99 latency (ms) |
|---:|---:|---:|---:|
| 200 | 8.8849 | 11.7680 | 14.7670 |

The 200-request simulation also recorded 200 prediction events, zero errors, and the last-100 cancellation-flag gauge in the Part E report. The three metric types are implemented in `mlops/monitoring.py`: counters (total predictions/errors), gauge (last-100 cancellation flag share) and latency distribution. Detailed unshifted and shifted KS/PSI tables, fairness results, privacy inventory, human-oversight bands and model cards are in `reports/partE_serving_and_responsible_ai.md` and `reports/partE_drift_tables.md`.

The sample log records below contain no request bodies, keys, order/customer IDs or personal data. `logs/predictions.jsonl` is excluded from Git.

### Twenty sample prediction-log lines
```json
{"timestamp":"2026-12-11T03:56:52.761779+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":49.307103,"confidence":1.0,"latency_ms":9.7171}
{"timestamp":"2026-12-11T03:56:52.774208+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.5424673,"confidence":0.5424673,"latency_ms":10.2934,"flag":false}
{"timestamp":"2026-12-11T03:56:52.785291+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.96085,"confidence":1.0,"latency_ms":9.1225}
{"timestamp":"2026-12-11T03:56:52.797029+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.13878305,"confidence":0.86121695,"latency_ms":10.0869,"flag":false}
{"timestamp":"2026-12-11T03:56:52.807872+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.606941,"confidence":1.0,"latency_ms":8.6369}
{"timestamp":"2026-12-11T03:56:52.818692+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.38925388,"confidence":0.61074612,"latency_ms":9.1522,"flag":false}
{"timestamp":"2026-12-11T03:56:52.829434+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":56.819883,"confidence":1.0,"latency_ms":9.1373}
{"timestamp":"2026-12-11T03:56:52.844469+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.45025536,"confidence":0.54974464,"latency_ms":10.5013,"flag":false}
{"timestamp":"2026-12-11T03:56:52.854671+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.896467,"confidence":1.0,"latency_ms":8.283}
{"timestamp":"2026-12-11T03:56:52.864814+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.25228772,"confidence":0.74771228,"latency_ms":8.6498,"flag":false}
{"timestamp":"2026-12-11T03:56:52.875458+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":58.849661,"confidence":1.0,"latency_ms":9.2522}
{"timestamp":"2026-12-11T03:56:52.889014+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.45799905,"confidence":0.54200095,"latency_ms":10.1562,"flag":false}
{"timestamp":"2026-12-11T03:56:52.900132+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":43.429715,"confidence":1.0,"latency_ms":9.0262}
{"timestamp":"2026-12-11T03:56:52.912235+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.36779541,"confidence":0.63220459,"latency_ms":10.216,"flag":false}
{"timestamp":"2026-12-11T03:56:52.925070+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":43.291282,"confidence":1.0,"latency_ms":10.8311}
{"timestamp":"2026-12-11T03:56:52.936366+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.31147507,"confidence":0.68852493,"latency_ms":9.3811,"flag":false}
{"timestamp":"2026-12-11T03:56:52.948043+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":61.06265,"confidence":1.0,"latency_ms":9.2928}
{"timestamp":"2026-12-11T03:56:52.958460+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.54314011,"confidence":0.54314011,"latency_ms":8.7585,"flag":false}
{"timestamp":"2026-12-11T03:56:52.969052+00:00","model_version":"2026.12.11","endpoint":"/predict/eta","prediction":87.810063,"confidence":1.0,"latency_ms":9.071}
{"timestamp":"2026-12-11T03:56:52.978761+00:00","model_version":"2026.12.11","endpoint":"/predict/cancel-risk","prediction":0.21899141,"confidence":0.78100859,"latency_ms":8.1598,"flag":false}
```

### Container note
`docker --version` returned `docker: command not found`. Therefore no `docker build`, `docker run` or container `/health` response is claimed. On a Docker-enabled machine, use `docker build -t order-intelligence:latest .`, then `docker run --rm -p 8000:8000 order-intelligence:latest`, and verify `GET http://localhost:8000/health` returns `{"status":"ok"}`.

### Version-control note
The execution directory did not contain a Git repository. The required 12 meaningful commits across at least 8 calendar days must be created genuinely and pushed to `main`; no synthetic commit dates or history are claimed.
