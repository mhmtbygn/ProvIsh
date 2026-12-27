# ProvIsh

Counterfactual reasoning over incomplete evidence knowledge graphs. The code completes unreported edges at random, lets every shared input fail and names the input on which a claim rests.

Repository: https://github.com/mhmtbygn/ProvIsh

## Installation

Python 3.10 or later; `pip install -r requirements.txt` installs the tested versions. No GPU is needed.

## Scripts in `code/`

| Script | Content | Result file |
|---|---|---|
| `claims.py` | evidence graphs, combined significance, team distance (exact and greedy), generator of synthetic claims, mechanisms that hide or add edges | |
| `routes.py` | 20 coverage, 12 motif and 8 counterfactual routes; 294 pair routes for the ablation | |
| `xfe.py` | feature selection, shallow classifiers, voting, and the audit of the final classifier | |
| `theory_studies.py` | ceiling, growth, confirmation, random structures, paired loadings, counterexample, scaling, worked example | `theory.json` |
| `train.py` | training, five repetitions, baselines, ablations, named input, end-to-end rate, stability | `train.json`, `predictions.npz` |
| `robustness.py` | hidden-edge rates and mechanisms, false edges, wrong assumptions, stability of the named input | `robustness.json` |
| `networks.py` | GCN, GraphSAGE, GIN, GAT, R-GCN, HGT and a sum-max relational network | `networks.json` |
| `repeats.py` | seven networks and the route models on ten independent data sets and on five other generators | `repeats/`, `repeats.json` |
| `generators.py` | the five other generators | |
| `tuning.py` | larger networks, longer training and training sets of 500 to 6,000 claims per class | `tuning.json` |
| `completions.py`, `test_completions.py` | the counterfactual routes with free priors, about twenty times faster than `routes.py`, and the check that both give the same routes | |
| `priors.py` | ProvIsh-LR with stated, estimated, flat and jointly wrong priors and with a grid-based posterior of the edge density on the ten data sets | `parts/`, `priors.json` |
| `informed.py` | the two strongest networks with the priors or the counterfactual routes as input | `parts/`, `informed.json` |
| `calibration.py` | natural and weighted class distributions, Brier score, calibration error, prior-shift correction with class frequencies from the evaluated labels (oracle), from an independent sample or without labels | `parts/`, `calibration.json` |
| `fidelity.py` | number of completions, edge-density prior, deletion of routes, recall and precision of the named input | `fidelity.json` |
| `extensions.py` | critical shifts, their values for the published claims, estimates of the hidden-edge rate | `extensions.json` |
| `collect_literature.py`, `literature.py` | gene-regulation claims with an experimental label: join of the public files, and the analysis | `literature.json` |
| `literature_coverage.py` | selection flow, reference coverage, subsets, unknown overlaps, exact against greedy team distance, power | `literature_coverage.json` |
| `assess.py` | report for one claim of the user | |
| `real_claims.py` | evidence graphs of five published Higgs boson claims and of the two 2012 discoveries together | `real_claims.json` |

`run_all.sh` runs them in this order and writes the result files to `results/`. Result files are not stored in this repository. `repeats.py` is the longest step, with about two hours on two cores; finished data sets are kept, so that it can be interrupted.

In the result files `ProvIsh` stands for ProvIsh-XFE (selection and voting on 40 routes) and `LR, counterfactual routes` for ProvIsh-LR (logistic regression on the eight counterfactual routes).

## Published claims

The channel significances and the shared inputs in `real_claims.py` were read from arXiv:1207.7214, arXiv:1207.7235, arXiv:1806.00425 and arXiv:1808.08238. An edge is present only where the article states that an uncertainty is correlated between channels. Loadings are not published; they are drawn around assumed medians, which are written at the top of the script. The script keeps the expected significance, the observed significance with weights fixed by the expected values, the model-based evidence score and the published combination apart.

## Gene-regulation claims

`data/literature_claims.npz` holds the claims as numbers: genes as Entrez identifiers, the sign that each article states, how many references two articles share, and the experimental response. It contains no text of any article. `collect_literature.py` made it from the public release of Belikov, Rzhetsky and Evans (Nat. Mach. Intell. 4 (2022) 445) and from public copies of GeneWays and Literome.

## Using ProvIsh on another claim

    python code/assess.py examples/claim.json --hidden 0.25

The file lists the legs with their significances and the reported inputs with their types and users. The report gives the shares of completed graphs in which the claim is sub-threshold, single-point or robust, and for every input the probability that its failure ends the claim and the critical shift, the error in standard deviations at which the claim falls below 5σ (`null`: no shift does). It uses no trained model. The median loading of each type, their spread and the rate of unreported edges are assumptions of the user; `--scale` multiplies the loadings.

Licence: MIT.
