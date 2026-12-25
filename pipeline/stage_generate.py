"""Stage 1: binder generation with RFD4-Proteina (rfd4-generate).

Builds a YAML condition spec (binder contig + fixed target chains, backbone
geometry C_CRDGRP, target sequence C_SEQ, hotspots C_HOT — the standard
protein-binder recipe from the RFD4-Proteina cookbook), runs rfd4-generate
from the vendored repo inside its uv venv, and collects the generated complex
CIFs plus the per-example metrics CSV.

Outputs: <workdir>/1_generate/design.yaml, rfd4/inference_samples/*.cif,
rfd4/inference_metrics/per_example_metrics.csv.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import yaml

from .setup import ensure_setup
from .util import device_env, load_env_file, parse_hotspot, run_cmd, venv_bin


def stage_env(settings, cfg: dict) -> dict:
    """Subprocess env for the generate stage: device env + optional env_file
    (e.g. the AF3_IMAGE/AF3_MODEL_DIR/AF3_JAX_CACHE_DIR file printed by
    RFD4-Proteina's download_assets.sh, needed by the refolding oracle)."""
    env = device_env(settings.device)
    env_file = cfg.get("env_file")
    if env_file:
        extra = load_env_file(settings.path(env_file))
        env.update(extra)
    return env


def build_contig(cfg: dict, ctx: dict) -> str:
    """RFD4 contig string, e.g. '10-20, /0, A248-389, /0, B248-389, /0, C248-389'.

    Each preserved segment from a different original chain needs a '/0' chain
    break between them, otherwise RFD4 rejects the contig ("an output chain
    mixes preserved segments from multiple original chains ... with no /0").
    """
    contig = cfg.get("contig")
    if contig:
        return str(contig)
    binder = str(cfg.get("binder_length", "10-20"))
    chains = cfg.get("target_chains") or ctx.get("target_chains") or []
    ranges = ctx.get("target_residue_ranges") or {}
    segments = []
    for ch in chains:
        res = cfg.get("target_residues")
        if ch in ranges:
            spec = ranges[ch]["spec"]
        elif isinstance(res, dict) and ch in res:
            spec = str(res[ch])
        elif isinstance(res, str):
            spec = res
        else:
            spec = "1-999"  # dry-run placeholder when the target PDB was not fetched
        segments.append(f"{ch}{spec}")
    if not segments:
        raise ValueError("No target chains known; run the target stage first or "
                         "set part1_rfd4.target_chains/target_residues")
    return f"{binder}, /0, " + ", /0, ".join(segments)


def build_spec(cfg: dict, ctx: dict, target_cif: Path) -> dict:
    """YAML condition spec dict following the RFD4-Proteina binder recipe."""
    contig = build_contig(cfg, ctx)
    chains = cfg.get("target_chains") or ctx.get("target_chains") or []
    hotspots = ctx.get("hotspot_res") or []
    conditions: dict = {
        "C_CRDGRP": {"1": [{"select": f"sel('{ch}/*/*/[N,CA,C,O]') and not has_nan_coord()"}
                            for ch in chains]},
        "C_SEQ": {"true": [{"select": f"sel('{ch}')"} for ch in chains]},
    }
    if hotspots:
        selects = []
        for h in hotspots:
            ch, resi = parse_hotspot(h)
            selects.append({"select": f"sel('{ch}/*/{resi}')"})
        conditions["C_HOT"] = {"true": selects}
    name = str(cfg.get("design_name", "binder"))
    return {name: {"input": str(target_cif), "contig": contig, "conditions": conditions}}


def build_command(settings, cfg: dict, ctx: dict, spec_path: Path, out_dir: Path) -> list[str]:
    venv = settings.path(cfg["setup"]["venv"])
    cmd = [
        str(venv_bin(venv, "rfd4-generate")),
        f"inputs={spec_path}",
        f"out_dir={out_dir}",
        f"num_replicates={int(cfg.get('num_replicates', 8))}",
        f"batch_size={int(cfg.get('batch_size', 8))}",
    ]
    hf = cfg.get("hf_ckpt_path")
    if hf:
        cmd.append(f"hf_ckpt_path={hf}")
    exp = cfg.get("inference_experiment")
    if exp:
        cmd.append(f"inference_experiment={exp}")
    recycle = cfg.get("recycle_strategy")
    if recycle:
        cmd.append(f"recycle_strategy={recycle}")
    tags = cfg.get("metrics_tags")
    if tags:
        cmd.append("metrics_tags=[" + ",".join(str(t) for t in tags) + "]")
    else:
        cmd.append("~metrics")
    for key, value in (cfg.get("extra_args") or {}).items():
        cmd.append(f"{key}={value}")
    return cmd


def mock_outputs(settings, cfg: dict, ctx: dict, spec_path: Path, out_dir: Path) -> dict:
    """Synthetic rfd4-generate outputs for CPU smoke tests."""
    n = int(cfg.get("num_replicates", 8))
    rng = random.Random(settings.seed)
    samples = out_dir / "inference_samples"
    metrics_dir = out_dir / "inference_metrics"
    samples.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    target_cif = ctx.get("target_cif")
    cifs = []
    for i in range(n):
        cif = samples / f"design_{i}_generated.cif"
        header = target_cif.read_text().splitlines()[:5] if target_cif and target_cif.exists() else []
        cif.write_text("\n".join(header) + f"\n# mock generated complex design_{i}\n")
        cifs.append(cif)
    metrics_csv = metrics_dir / "per_example_metrics.csv"
    with metrics_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["design", "plddt", "ipae", "ptm", "iptm", "hotspot_obedience"])
        for i in range(n):
            good = (i % 2 == 0)
            plddt = rng.uniform(0.85, 0.97) if good else rng.uniform(0.4, 0.6)
            ipae = rng.uniform(2.0, 8.0) if good else rng.uniform(12.0, 30.0)
            writer.writerow([f"design_{i}", round(plddt, 4), round(ipae, 3),
                             round(rng.uniform(0.5, 0.9), 3), round(rng.uniform(0.3, 0.9), 3),
                             round(rng.uniform(0.5, 1.0), 3)])
    return {"cifs": cifs, "metrics_csv": metrics_csv}


def run(settings, ctx: dict) -> dict:
    logger = ctx["logger"]
    part = "part1_rfd4"
    cfg = settings.require(part)
    stage = settings.stage_dir("1_generate")
    stage.mkdir(parents=True, exist_ok=True)
    spec_path = stage / "design.yaml"
    out_dir = stage / "rfd4"

    target_cif = ctx.get("target_cif")
    if target_cif is None:
        tcfg = settings.get("target", {})
        out_cif = tcfg.get("out_cif")
        target_cif = (settings.path(out_cif) if out_cif
                      else settings.stage_dir("0_target") / "target.cif")
        ctx["target_cif"] = target_cif

    spec = build_spec(cfg, ctx, Path(target_cif))
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    contig = spec[cfg.get("design_name", "binder")]["contig"]
    logger.info("[generate] design spec %s (contig: %s)", spec_path, contig)
    ctx["contig_string"] = contig

    if ctx["mock"] and "generate" in ctx["mock"]:
        result = mock_outputs(settings, cfg, ctx, spec_path, out_dir)
        logger.info("[generate][mock] wrote %d synthetic designs + %s",
                    len(result["cifs"]), result["metrics_csv"])
        ctx["generate_cifs"] = result["cifs"]
        ctx["generate_metrics_csv"] = result["metrics_csv"]
        ctx["manifest"].append({"stage": "generate", "mode": "mock",
                                "spec": str(spec_path), "contig": contig,
                                "spec_content": spec_path.read_text(),
                                "outputs": [str(c) for c in result["cifs"]]})
        return result

    if not ctx["dry_run"]:
        ensure_setup(settings, part, logger, dry_run=ctx["dry_run"])

    repo_dir = settings.path(cfg["setup"]["repo_dir"])
    cmd = build_command(settings, cfg, ctx, spec_path, out_dir)
    run_cmd(cmd, cwd=repo_dir, env=stage_env(settings, cfg), logger=logger,
            dry_run=ctx["dry_run"])
    ctx["manifest"].append({
        "stage": "generate", "mode": "dry-run" if ctx["dry_run"] else "run",
        "command": cmd, "cwd": str(repo_dir), "spec": str(spec_path),
        "contig": contig, "spec_content": spec_path.read_text(),
    })

    if ctx["dry_run"]:
        cifs = [out_dir / "inference_samples" / f"design_{i}_generated.cif"
                for i in range(int(cfg.get("num_replicates", 8)))]
        ctx["generate_cifs"] = cifs
        ctx["generate_metrics_csv"] = None
        return {"cifs": cifs, "metrics_csv": None}

    cifs = sorted((out_dir / "inference_samples").glob("*_generated.cif"))
    metrics_csv = out_dir / "inference_metrics" / "per_example_metrics.csv"
    if not metrics_csv.exists():
        candidates = sorted((out_dir / "inference_metrics").glob("per_example_metrics*.csv"))
        metrics_csv = candidates[0] if candidates else None
    ctx["generate_cifs"] = cifs
    ctx["generate_metrics_csv"] = metrics_csv if metrics_csv and metrics_csv.exists() else None
    logger.info("[generate] collected %d generated CIFs%s", len(cifs),
                f" and metrics {metrics_csv}" if ctx["generate_metrics_csv"] else " (no metrics CSV)")
    return {"cifs": cifs, "metrics_csv": ctx["generate_metrics_csv"]}
