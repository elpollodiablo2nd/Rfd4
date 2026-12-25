"""Stage 2 (optional): offline rescoring of generated structures with
rfd4-evaluate. Useful when generation ran with '~metrics' (no inline metrics)
or when you want to re-score with a different metric set.

Outputs: <workdir>/2_score/rfd4_eval/evaluation_metrics/per_example_metrics.csv.
"""
from __future__ import annotations

import glob
from pathlib import Path

from .setup import ensure_setup
from .util import device_env, load_env_file, run_cmd, venv_bin


def stage_env(settings, cfg: dict) -> dict:
    """Subprocess env for the score stage: device env + optional env_file
    (oracle env such as AF3_IMAGE/AF3_MODEL_DIR when scoring with refolding)."""
    env = device_env(settings.device)
    env_file = cfg.get("env_file") or settings.get("part1_rfd4.env_file")
    if env_file:
        env.update(load_env_file(settings.path(env_file)))
    return env


def gather_inputs(settings, cfg: dict, ctx: dict) -> Path:
    pattern = cfg.get("input_glob")
    if pattern:
        p = Path(pattern)
        if not p.is_absolute():
            p = settings.root / p
        if p.is_dir():
            return p
        matches = sorted(
            Path(match) for match in glob.glob(str(p)) if Path(match).is_file()
        )
        if not matches:
            raise FileNotFoundError(f"No inputs match part2_evaluate.input_glob: {pattern}")
        parents = {match.parent for match in matches}
        if len(parents) != 1:
            raise ValueError("part2_evaluate.input_glob must match inputs in one directory")
        return parents.pop()
    return settings.stage_dir("1_generate") / "rfd4" / "inference_samples"


def build_command(settings, cfg: dict, inputs: Path, out_dir: Path) -> list[str]:
    venv = settings.path(settings.require("part1_rfd4.setup.venv"))
    cmd = [
        str(venv_bin(venv, "rfd4-evaluate")),
        f"inputs={inputs}",
        f"out_dir={out_dir}",
    ]
    tags = cfg.get("metrics_tags")
    if tags:
        cmd.append("metrics_tags=[" + ",".join(str(t) for t in tags) + "]")
    for key, value in (cfg.get("extra_args") or {}).items():
        cmd.append(f"{key}={value}")
    return cmd


def run(settings, ctx: dict) -> Path | None:
    logger = ctx["logger"]
    part = "part2_evaluate"
    cfg = settings.get(part, {})
    if not cfg.get("enabled", True):
        logger.info("[score] disabled (part2_evaluate.enabled=false), skipping")
        return None

    inputs = gather_inputs(settings, cfg, ctx)
    out_dir = settings.stage_dir("2_score") / "rfd4_eval"
    if ctx["mock"] and "score" in ctx["mock"]:
        logger.info("[score][mock] would score %s", inputs)
        ctx["manifest"].append({"stage": "score", "mode": "mock", "inputs": str(inputs)})
        return None

    if not ctx["dry_run"]:
        ensure_setup(settings, "part1_rfd4", logger, dry_run=ctx["dry_run"])
    repo_dir = settings.path(settings.require("part1_rfd4.setup.repo_dir"))
    cmd = build_command(settings, cfg, inputs, out_dir)
    run_cmd(cmd, cwd=repo_dir, env=stage_env(settings, cfg), logger=logger,
            dry_run=ctx["dry_run"])
    ctx["manifest"].append({"stage": "score", "mode": "dry-run" if ctx["dry_run"] else "run",
                            "command": cmd, "cwd": str(repo_dir)})

    metrics_csv = out_dir / "evaluation_metrics" / "per_example_metrics.csv"
    if not metrics_csv.exists() and not ctx["dry_run"]:
        candidates = sorted((out_dir / "evaluation_metrics").glob("per_example_metrics*.csv")) \
            if (out_dir / "evaluation_metrics").exists() else []
        metrics_csv = candidates[0] if candidates else None
    ctx["score_metrics_csv"] = metrics_csv if metrics_csv and metrics_csv.exists() else None
    if ctx["score_metrics_csv"]:
        logger.info("[score] metrics CSV: %s", ctx["score_metrics_csv"])
    return ctx["score_metrics_csv"]
