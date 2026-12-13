# Observation-Fiber Biological Warrant Baseline & Offline Deterministic Verifier

Constructive observation-fiber confounder gates and zero-peek Harbor evaluation baseline for the open-sourced `ImmuneBench-Autoimmunity` tasks under [`/sample_evals`](../../sample_evals), accompanying the De Morgan cubical type theory formalization and standalone ISO C11 engine in [`avikj/immunebench-hyperactivity`](https://github.com/avikj/immunebench-hyperactivity) ([interactive monograph](https://avikj.github.io/immunebench-hyperactivity/)).

## Confounder Non-Descent (`no-observed-law`) & Biological Warrants

Across autoimmune multi-omics tasks, biological-judgment failures share one structural root: a coarse assay projection $o : S \to Y$ maps an unconfounded patient state and a confounded state into the same observed reading $y$, leaving a non-singleton observation fiber $\mathrm{Fib}_o(y) = \{s \in S : o(s) = y\}$. By `no-observed-law` (`ib-thm-no-confounded-law`), no classifier factoring solely through $y$ can agree with post-confounder biological truth across both branches of the fiber. A biological call $P$ is warranted (`Warrants(o, y, P)`) only when $P(s)$ holds across every unfalsified state $s \in \mathrm{Fib}_o(y)$:

- **Solid-tissue regulatory T-cell estimation (`sjogren_salivary_treg_warranted`):** On solid salivary gland biopsies, blood-derived methylation deconvolution leaves epithelial/stromal background unidentifiable; Treg abundance is warranted only when read from the lineage-specific `FOXP3` TSDR demethylation locus.
- **Synovial lymphoid organization (`ra_synovial_lymphoid_call`):** Ectopic lymphoid foci require a structural `MS4A1+/CXCL13+` B-cell follicular core; dense `T`-cell or plasma-cell patches without a B-cell core classify as `infiltrate`.
- **Repeat serology after exogenous insulin (`cpi_diabetes_autoimmune_confirmed`):** Once exogenous insulin treatment begins, anti-insulin antibody (`IAA`) positivity conflates endogenous islet autoimmunity with therapeutic insulin immunization; autoimmune confirmation requires at least one non-insulin islet autoantibody (`GAD65`, `IA-2`, `ZnT8`) or pre-treatment `IAA` positivity.

## Results on Open-Sourced Harbor Tasks (`sample_evals`)

`solve_sample_evals.py` reads strictly `<task_dir>/instruction.md` (with the line-1 canary GUID stripped on load) and `<task_dir>/environment/task_data/*`, never accessing `tests/` or `solution/`:

| Harbor Task | Modality & Confounder Gate | Offline Deterministic & Schema Verification (`verify_deterministic.py`) |
| :--- | :--- | ---: |
| `eval-246761` | Infinium 450K (`HLA-DRB5` / `HLA-DRB6`): 65-SNP `rs*` donor concordance gate (catching swapped pair `D56`) + haplotype copy-number presence gate (`NONE` on `DR51-` / `DRB6-` null arrays) + locus-present Mann-Whitney / step-up BH FDR | **139 / 139** deterministic `latch_eval_tools` field checks (`4 / 4` specs, score `1.0000`) |
| `eval-257874` | Visium thymoma spatial transcriptomics: hyperplasia-calibrated medullary vs `RAG1/DNTT` DP cortical & `COL1A1+` perivascular stromal gating + patient-pooled exact $2^N$ permutation test (`C(7,4) = 35` splits) | **8 / 8** rubric answer-field schemas (`P04..P13`, `p_log10`; `0` deterministic specs in `task.json`) |
| `eval-257905` | Cross-assay Visium FFPE + 113,948-cell thymus/blood scRNA-seq: exact in-tissue CPM accumulation + empirical 1,407-probe zero-scRNA FFPE probe-ligation background floor & `TEC` vs non-epithelial NNLS attribution | **32 / 32** deterministic `numeric_tolerance` section-gene CPM checks (score `1.0000`) + **8 / 8** section schemas |
| **Total** | **All 3 Open-Sourced Harbor Tasks** | **171 / 171 deterministic `latch_eval_tools` field checks + 16 / 16 rubric field schemas** |

## Usage

```bash
# 1. Fetch task data (if not already present in sample_evals/*/environment/task_data)
./sample_evals/fetch_data.sh

# 2. Run the zero-peek solver and verify deterministic Latch graders offline
for task in eval-246761 eval-257874 eval-257905; do
  python3 baselines/observation_fiber/solve_sample_evals.py \
    --task-dir sample_evals/$task \
    --output /tmp/${task}_analysis_output.json
  python3 sample_evals/verify_deterministic.py \
    --task-dir sample_evals/$task \
    --answer /tmp/${task}_analysis_output.json
done

# 3. Run unit and end-to-end verification tests
pytest baselines/observation_fiber/test_observation_fiber.py -v
```
