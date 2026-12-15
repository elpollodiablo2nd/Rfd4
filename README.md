# RFD4-Proteina peptide binder discovery pipeline

A reusable pipeline for de novo **peptide binder** discovery against a target
structure with [RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina)
(Baker Lab × NVIDIA GenAIR flow-matching model, sequence–structure co-design).

Point it at any target structure via `settings.json`: the pipeline downloads
the PDB by `pdb_id`/`url` on first run, extracts and relabels the requested
chains, and converts the structure to mmCIF.

Stages (orchestrated by `run_pipeline.py`, configured by `settings.json`):

1. **`target`** — ensure the target PDB exists (download from RCSB by `pdb_id` /
   `url` and extract+relabel `chains` if needed), convert PDB → mmCIF
   (Biopython), resolve hotspot residues (`"auto"` = cross-chain interface residues,
   CA–CA ≤ 10 Å across chains; or an explicit list like `["A245"]`).
2. **`generate`** (`part1_rfd4`) — build a YAML condition spec (binder contig +
   fixed target chains; `C_CRDGRP` backbone geometry, `C_SEQ` target sequence,
   `C_HOT` hotspots — the standard RFD4 protein-binder recipe) and run
   `rfd4-generate` from the vendored repo inside its uv venv.
3. **`score`** (optional, `part2_evaluate.enabled`) — offline rescoring of
   the generated CIFs with `rfd4-evaluate`.
4. **`eval`** — parse `per_example_metrics.csv` (pLDDT / ipAE columns), apply
   **pass = pLDDT > 0.7 AND ipAE < 10 Å**, write `metrics.csv`, `summary.json`,
   `ipae_vs_plddt.png` and copy passing CIFs to `passing/`.

All environments are created with [uv](https://docs.astral.sh/uv/); the RFD4
part clones its upstream repo into `vendor/` and builds its own venv in
`envs/`, with **CUDA wheels by default** (`torch==2.11.0+cu126` from the
PyTorch index — works on RTX 4090; use `--cuda-version cu128`/`cu130` for
newer drivers, or `--device cpu` for smoke tests).

## Layout

```
settings.json            # all settings (single source of truth)
run_pipeline.py          # orchestrator CLI
pipeline/                # python package used by the orchestrator
  config.py              #   settings loading, --smoke overrides, --device flag
  util.py                #   logging, subprocess, device env, download, PDB/CIF helpers
  setup.py               #   per-part setup invocation + markers
  stage_target.py        #   stage 0: download/extract target, PDB->CIF, hotspots
  stage_generate.py      #   stage 1: YAML spec + rfd4-generate
  stage_score.py         #   stage 2: rfd4-evaluate (optional)
  metrics.py             #   stage 3: pLDDT/ipAE eval, pass/fail, plot
part1_rfd4/setup.sh      # clone RFD4-Proteina + uv venv (torch +CUDA or CPU)
tests/test_pipeline.py   # CPU smoke tests (mocked heavy stages)
data/example_target.pdb  # small example target (2KL8 chain A) for smoke tests
```

Workdir layout (per run, e.g. `runs/my_target/`):

```
0_target/target.pdb, target.cif, target_info.json
1_generate/design.yaml                  # the RFD4-Proteina YAML condition spec
1_generate/rfd4/inference_samples/*_generated.cif
1_generate/rfd4/inference_metrics/per_example_metrics.csv
2_score/rfd4_eval/evaluation_metrics/per_example_metrics.csv   (if enabled)
3_eval/metrics.csv, summary.json, ipae_vs_plddt.png, passing/
manifest.json, pipeline.log
```

## Quickstart

Requires: `uv`, `git`, and on the GPU machine an NVIDIA driver with
CUDA ≥ 12.6 (RTX 4090 works with the default `cu126` wheels).

```bash
# 1) CPU smoke test (no GPU, heavy stages mocked): validates orchestration + eval
uv run python run_pipeline.py --settings settings.json --device cpu --smoke --mock

# 2) Dry run on any machine: prints every command that would be executed (GPU path)
uv run python run_pipeline.py --settings settings.json --device gpu --dry-run

# 3) Real run on the RTX 4090 (clones RFD4-Proteina, builds the CUDA venv, downloads
#    the nvidia/RFD4-Proteina checkpoint from Hugging Face on first use):
uv run python run_pipeline.py --settings settings.json --device gpu
```

Run individual stages with `--stages setup,target,generate,score,eval` (or `all`).

### Flags

| flag | meaning |
|---|---|
| `--device gpu\|cpu` | `gpu` (default from settings) uses CUDA; `cpu` sets `CUDA_VISIBLE_DEVICES=""` so everything runs on CPU (smoke tests) |
| `--smoke` | applies the `smoke` overrides in `settings.json` (example target, 2 designs, no metrics) |
| `--dry-run` | print all commands without executing |
| `--mock [generate,score]` | replace heavy stages with deterministic synthetic outputs (CPU testing); bare `--mock` mocks all |
| `--workdir DIR` | override `paths.workdir` |
| `--force-setup` | re-run part setups |

## settings.json

- `paths.target_pdb` — where the prepared target PDB lives. If missing, the
  `target` stage creates it from `target.source`:
  - `target.source.pdb_id` / `url` — download (default
    `https://files.rcsb.org/download/<pdb_id>.pdb`), cached at `target.source.cache`.
  - `target.source.chains` + `relabel_chains` — extract and relabel any
    chain selection (e.g. a homo-oligomer's biological assembly).
- `part1_rfd4` —
  - `setup`: `repo_url`, `repo_dir`, `venv`, `python` (`3.12`),
    `cuda_version` (`cu126` default; `cu128`/`cu130` for newer drivers),
    `torch_version` (`2.11.0`).
  - `hf_ckpt_path` — Hugging Face checkpoint, default `nvidia/RFD4-Proteina`
    (public repo, no token needed; downloaded on first use).
  - `binder_length` — diffused peptide binder length range, e.g. `10-20` →
    contig segment `10-20`. Alternatively set `contig` explicitly, e.g.
    `"8-15, /0, A17-131"`.
  - `target_chains` / `target_residues` — target segments in the contig
    (default: all chains and full residue ranges from the target stage).
  - `hotspot_res` — `"auto"` (interface residues, ≤ `max_hotspots`) or an
    explicit list like `["A245","B300","C312"]`; rendered as `C_HOT`
    `sel('A/*/245')` selections.
  - `num_replicates`, `batch_size`, `recycle_strategy` (`medium/front_loaded`),
    `metrics_tags` (default `["ppi_refolding","hotspot_conditioning"]`;
    `null` → `~metrics`, i.e. generation only, no oracle needed),
    `inference_experiment` (e.g. `quickstart`), `extra_args` (extra hydra
    overrides).
- `part2_evaluate` — `enabled` (default false), `metrics_tags`, `input_glob`,
  `extra_args` for `rfd4-evaluate`.
- `eval` — `plddt_min` (0.7), `ipae_max` (10.0 Å), `top_n`.
- `smoke` — overrides applied with `--smoke`.

## Evaluation metrics

The `per_example_metrics.csv` written by `rfd4-generate` (or `rfd4-evaluate`) is
parsed for the **pLDDT** and **ipAE** columns:

- **pLDDT** — mean per-residue confidence of the design (0–1).
- **ipAE** — interface predicted aligned error over target↔binder residue
  pairs (Å).
- **pass** = `pLDDT > 0.7` **and** `ipAE < 10 Å` (if no ipAE column exists,
  pass is based on pLDDT alone).

Outputs in `<workdir>/3_eval/`: `metrics.csv`, `summary.json`,
`ipae_vs_plddt.png`, and `passing/` with the generated CIFs of passing designs.

## Tests

```bash
uv run --group dev pytest tests/ -v
```

## Setting up the OF3 refolding oracle (step by step)

The `ppi_refolding` metric runs designs through an OpenFold3 oracle that executes in an
AF3 Apptainer image. One-time setup on the GPU host:

1. Install Apptainer. With root: `sudo apt install apptainer`. **Without sudo** (rootless
   install, no system changes needed):
   ```bash
   cd ~
   wget https://github.com/apptainer/apptainer/releases/download/v1.4.3/apptainer_1.4.3_amd64.deb
   dpkg -x apptainer_1.4.3_amd64.deb ~/apptainer-root     # extract only, do not install
   # the extracted binary resolves its config relative to itself (usr/etc/...),
   # while dpkg -x put it at etc/... — bridge the two layouts:
   mkdir -p ~/apptainer-root/usr
   ln -sfn ../etc ~/apptainer-root/usr/etc
   [ -d ~/apptainer-root/var ] && ln -sfn ../var ~/apptainer-root/usr/var
   export PATH="$HOME/apptainer-root/usr/bin:$PATH"
   apptainer --version
   apptainer exec docker://hello-world true              # verify rootless run works
   ```
   (Alternative: `conda install -c conda-forge apptainer`.) Rootless mode needs unprivileged
   user namespaces, enabled by default on Ubuntu and Debian; verify with
   `apptainer exec docker://hello-world true`. If your kernel blocks them, fall back to the
   AF2 oracle: `metrics/refolding_oracles=af2` with `AF2_RUNTIME_BACKEND=docker` and a docker
   image as `AF2_IMAGE` (docker is at /usr/bin/docker).
2. Pick a data dir, e.g. `export DATA_PATH=$HOME/rfd4_data`.
3. Download the OF3 runtime image + weights (CUDA 12 for an RTX 4090) with the `hf` CLI
   from the part1 venv on PATH:
   ```bash
   export PATH="$PWD/envs/part1/bin:$PATH"   # provides hf
   bash vendor/RFD4-Proteina/scripts/download_assets.sh "$DATA_PATH" --cuda 12
   ```
   (~5 GB image + ~1.4 GB weights). It ends by printing three `export` lines.
4. Save those lines as `oracle.env` in the repo root:
   ```bash
   cat > oracle.env <<'EOF'
   AF3_IMAGE="$DATA_PATH/<of3 runtime .sif>"
   AF3_MODEL_DIR="$DATA_PATH/openfold3/weights"
   AF3_JAX_CACHE_DIR="$DATA_PATH/openfold3/jax_cache"
   EOF
   ```
5. Point the pipeline at it: set `"env_file": "oracle.env"` under `part1_rfd4` (and
   `part2_evaluate`) in `settings.of3_test.json`. `metrics/refolding_oracles=of3` is
   already set there via `extra_args`.
6. Run: `uv run python run_pipeline.py --settings settings.of3_test.json --device gpu`

## Notes / troubleshooting

- The `ppi_refolding` metric tag needs a structure-prediction **oracle**, which runs in
  a separate Apptainer runtime (AF3/OF3 share the AF3 image). Set up once on a host with
  Apptainer: `bash vendor/RFD4-Proteina/scripts/download_assets.sh <DATA_PATH>` (without
  `--skip-of3` for OpenFold3) — it prints `AF3_IMAGE`, `AF3_MODEL_DIR` and
  `AF3_JAX_CACHE_DIR` values to export. The pipeline forwards them to `rfd4-generate` /
  `rfd4-evaluate` either from your exported environment or from a file: set
  `part1_rfd4.env_file` (e.g. `oracle.env`) with `KEY=VALUE` lines. OF3 is selected with
  `extra_args: {"metrics/refolding_oracles": "of3"}`; see `settings.of3_test.json`.
  Set `part1_rfd4.metrics_tags: null` to generate without any oracle.
- The model checkpoint is fetched from the Hugging Face Hub
  (`nvidia/RFD4-Proteina`) on first `rfd4-generate` run; for gated repos set
  `HF_TOKEN` or run `hf auth login`.
- `--device cpu` enforces CPU for every stage (smoke tests).
- `vendor/`, `envs/`, `runs/`, `.venv/` and the downloaded target PDBs are
  gitignored — only pipeline code and settings are tracked.
