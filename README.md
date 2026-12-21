# Rhetorical subspace kernels

Code and experimental evidence for *Rhetorical subspace kernels for detecting false premises and fake news with large language models*.

The method constructs a rank-six rhetorical subspace for each of 12 frozen LLM layer-pooling views, centres and trace-normalises the corresponding kernels on training observations, and evaluates standalone and integrated representations against generic, PCA, random and lexical controls. The evaluation covers premise discrimination, claim and article veracity, reciprocal transfer, robustness, functional interventions and synthetic-corpus distributional analysis.

## Repository contents

- `run_experiment.py`: experimental computation and numerical verification.
- `data/`: data selection, partitions, source acquisition and model manifests.
- `protocol/`: transfer design and statistical decision specifications.
- `results/`: predictions, numerical results, statistical analyses and sensitivity estimates.
- `tables/` and `figures/`: publication assets.
- `asset_index.csv`: correspondence between displays and numerical sources.
- `checksums.sha256`: file integrity manifest.

The companion archive `rhetorical-subspace-kernels-data-v1.zip` contains probe parameters, resampling distributions, intervention and geometry records, headline predictions and synthetic-corpus direction scores. Extract both archives into the same parent directory.

## Data sources

The study uses FakeNewsNet, FalseQA, CREPE, AVeriTeC, BuzzfeedUSE and the synthetic headline corpora distributed with [Wani et al. (2026)](https://doi.org/10.1038/s41598-026-80297-4). All source URLs, versions and checksums are specified in `data/source_acquisition.json`. Model revisions and file hashes are specified in `data/model_manifest.json`.

The synthetic corpora are available in [Zenodo version 1.0.0](https://doi.org/10.5281/zenodo.23955080) ([download archive](https://zenodo.org/records/23955080/files/fgp-distortion.zip?download=1); [GitHub repository](https://github.com/branchcommit-lab/fgp-distortion)). The distributional analysis uses the published corpus inputs without regenerating them. The corpus manifest specifies the 96 files, and the sampling design identifies the 2,843 sample memberships corresponding to 2,598 distinct inputs.

## Numerical verification and publication assets

Python 3.12.16 and the versions in `requirements.txt` are used for these operations. On Linux or macOS:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py check
python run_experiment.py selftest
python run_experiment.py verify --output reproduction_output/verification
python run_experiment.py synthetic --output reproduction_output/synthetic
python run_experiment.py tables --output reproduction_output/tables
python run_experiment.py figures --output reproduction_output/figures
```

The verification recalculates prediction metrics, contrasts, interaction and pair estimates, domain estimates, bootstrap interval and multiplicity decisions, conditional detectable effects, and synthetic direction and ensemble distances. The synthetic mode downloads the versioned Zenodo archive, verifies its SHA-256 and all 96 corpus file digests, and reconstructs the sample memberships. A local copy may instead be supplied using `--synthetic-corpus fgp-distortion.zip`. The table and figure modes generate the 19 main tables and 15 main figures. These modes operate on the distributed numerical evidence; they do not execute foundation models.

## Representation extraction and classifier fitting

The inference configuration uses Python 3.13.14, PyTorch 2.11.0+cu128, CUDA 12.8, transformers 4.57.6 and the versions in `requirements-gpu.txt`. A BF16-capable CUDA GPU with at least 19 GiB of free VRAM is required, together with storage for both model snapshots, activation arrays and classifier outputs.

```sh
python3.13 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
python -m pip install -r requirements-gpu.txt
python run_experiment.py preflight --output reproduction_output/preflight
python run_experiment.py fresh-core --original-data original_data --output reproduction_output/core
```

The core computation acquires sources at the specified revisions, checks file hashes, reconstructs data selections and tokenised inputs, extracts representations using the two model snapshots, and fits the development, held-out and reciprocal transfer classifiers using the supplied probe parameters. Model snapshots may be supplied through the `RSK_QWEN_SNAPSHOT` and `RSK_LLAMA_SNAPSHOT` environment variables, pointing to directories named by the specified revision hashes.

The core mode has not undergone independent full-run validation and does not re-estimate upstream probe coefficients, execute native-model interventions, or recalculate generic-centroid distances. Results for those analyses and supplementary displays are distributed as numerical and publication assets. The joint primary criterion remains unmet; statistical analyses conditional on fitted predictions do not change that decision.

## Licence

Original software is licensed under MIT. Data and model sources remain subject to their respective terms. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
