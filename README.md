# Temporal and Graph Models for Supply-Chain Anomaly Ranking

Which products should an analyst inspect first? This Python and PyTorch workflow ranks products using a label constructed from historical SupplyGraph records. It compares models using a product’s own history with models that also use links between products or groups of products.

The workflow selects checkpoints on validation data, freezes them and evaluates them on a later period. Earlier project work also used that period, so the results support exploratory comparisons. The labels describe anomalies in the source tables. They do not establish that a real supply disruption occurred.

Dr Zohreh Kaheh designed and supervised the project, taught the methods and contributed to subsequent development. Yuyang Zhang wrote the initial implementation as an undergraduate researcher. [Contributor details](ATTRIBUTION.md)

[Run the workflow](#environment-and-inputs) · [Verification](VERIFICATION.md) · [Software DOI](https://doi.org/10.5281/zenodo.23312621) · [Reuse terms](LICENSE_STATUS.md)

## Review queue example

![Temporal, graph and hypergraph inputs with a shared evaluation sequence](examples/ranking-design.svg)

Imagine that a team can inspect three products. In this **illustrative example**, products B, D and F carry a constructed anomaly label. The two rules below use the same six products. The first ranks the change between two observations for each product. The second adds 30% of the sum of changes among its immediate neighbours. The invented next-period labels are used only to evaluate the queues.

Run [the example](examples/review_queue.py) from the repository root with Python alone. Try a smaller review budget to see whether the difference persists.

```bash
python examples/review_queue.py
python examples/review_queue.py --capacity 2
```

With two inspections both rules find one labelled product. With three inspections, the queues differ.

| Example queue | First three products | Labelled products found | Precision at 3 |
| --- | --- | ---: | ---: |
| History only | A, B, C | 1 | 1/3 |
| With product links | D, A, B | 2 | 2/3 |

Two matches in three checks would give the second queue higher precision in this toy example. A valid comparison of trained methods needs the same review budget, labels and dates. The table contains no measured model performance. To assess generalisation, reserve a new period before selecting checkpoints.

## Environment and inputs

Python 3.12 and the CPU build of PyTorch were used for verification. Install dependencies in an isolated environment. To select the CPU build explicitly:

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Provide the [SupplyGraph](https://github.com/ciol-researchlab/SupplyGraph) source tables separately as `SupplyGraph-main/Raw Dataset/` beside the scripts. The tested input snapshot is identified by upstream commit `0e6d010e256ee08e34ab6bef5a111ef1c758b32d`. Data are not distributed in this code-only release; preserve the upstream data terms when obtaining them.

Run from this directory, in order:

```bash
python 03b_train_genuine_hgnn_baselines.py --self-test
python build_supplygraph_disruption_events.py
python 01_build_raht_training_package.py
python 02_train_self_hazard_baseline.py
python 03b_train_genuine_hgnn_baselines.py
python 03e_train_credible_mlp_gnn_baselines.py
python 03c_freeze_hgnn_extension.py
python 03f_freeze_credible_baselines.py
python 03d_evaluate_hgnn_extension_test.py
python 03g_evaluate_credible_baselines_test.py
```

`03_train_raht_residual_hazard.py` is retained as a required imported dependency. Its legacy standalone training entry point is not part of the documented release path.

Training uses the configured search, seeds, epochs and early stopping. The CPU thread count defaults to one and can be changed with `PORTFOLIO_TORCH_THREADS`. This setting controls compute parallelism, not the number of training runs.

Generated folders, predictions and checkpoints must not be committed. Keep `00_raht_protocol_locked.json` unchanged during a run: downstream stages verify its hash. If configuration changes, rebuild the complete workflow from the first stage.

## Scope of the published version

The [verification record](VERIFICATION.md) describes the full training and evaluation run, including checks on average precision and ROC-AUC. The public repository contains the code and locked protocol. Raw data, fitted checkpoints and prediction tables must be obtained or generated separately. The study does not estimate causal effects or validate operational disruption probabilities.

## Continuous checks

The [GitHub Actions workflow](.github/workflows/checks.yml) compiles the Python sources and runs the synthetic hypergraph self-test on the CPU. The test compares node–hyperedge–node propagation with its matrix form and checks that a product’s own features do not enter its relational context. The training and evaluation stages require the SupplyGraph tables.

## Citation

Kaheh, Z., & Zhang, Y. (2026). *Temporal and Graph Models for Supply-Chain Anomaly Ranking* (Version snapshot-c78a6a5) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.23312621

[GitHub citation](CITATION.cff) · [BibTeX](CITATION.bib) · [Archive details and checksums](ZENODO_DEPOSIT.md)

Include the commit identifier when citing a later revision. See [reuse terms](LICENSE_STATUS.md) and [contribution requirements](CONTRIBUTOR_RIGHTS.md).

## Questions and corrections

[Report an issue](https://github.com/DR-ZohrehKaheh/supply-chain-risk-modelling/issues) with the version, environment, command and a minimal example. Omit private data, credentials and unpublished results.
