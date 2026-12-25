"""Stage 3: evaluation of generated binders from RFD4-Proteina metric CSVs.

Reads per_example_metrics.csv (written inline by rfd4-generate into
inference_metrics/, or by the optional rfd4-evaluate score stage into
evaluation_metrics/), locates the pLDDT and ipAE columns, and applies the
pass criteria: pass = pLDDT > plddt_min AND ipAE < ipae_max (defaults 0.7 and
10 A). If no ipAE column exists, pass is based on pLDDT alone and a warning is
logged.

Outputs in <workdir>/3_eval/: metrics.csv, summary.json, ipae_vs_plddt.png and
passing/ with the generated CIFs of passing designs.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_column(fieldnames: list[str], *needles: str) -> str | None:
    """Find a CSV column containing any of the needles (case-insensitive)."""
    lowered = {f.lower(): f for f in fieldnames}
    for needle in needles:
        for low, orig in lowered.items():
            if needle in low:
                return orig
    return None


def load_metrics_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def evaluate(settings, ctx: dict) -> list[dict]:
    logger = ctx["logger"]
    eval_cfg = settings.get("eval", {})
    plddt_min = float(eval_cfg.get("plddt_min", 0.7))
    ipae_max = float(eval_cfg.get("ipae_max", 10.0))
    top_n = int(eval_cfg.get("top_n", 10))

    eval_dir = settings.stage_dir("3_eval")
    eval_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = ctx.get("score_metrics_csv") or ctx.get("generate_metrics_csv")
    if metrics_csv is None:
        for pattern in ("2_score/rfd4_eval/evaluation_metrics/per_example_metrics*.csv",
                        "1_generate/rfd4/inference_metrics/per_example_metrics*.csv"):
            candidates = sorted(settings.workdir.glob(pattern))
            if candidates:
                metrics_csv = candidates[0]
                break
    if metrics_csv is None:
        logger.warning("[eval] no per_example_metrics CSV found; nothing to evaluate")
        ctx["eval_rows"] = []
        return []
    logger.info("[eval] reading metrics from %s", metrics_csv)

    raw_rows = load_metrics_csv(Path(metrics_csv))
    if not raw_rows:
        logger.warning("[eval] metrics CSV %s contains no data rows; nothing to evaluate", metrics_csv)
        ctx["eval_rows"] = []
        return []
    fieldnames = list(raw_rows[0].keys())
    design_col = find_column(fieldnames, "design", "name", "sample", "example") or fieldnames[0]
    plddt_col = find_column(fieldnames, "plddt")
    ipae_col = find_column(fieldnames, "ipae", "i_pae", "interface_pae")
    if ipae_col is None:
        logger.warning("[eval] no ipAE/PAE column found; pass = pLDDT > %s only", plddt_min)

    cifs = {p.stem.replace("_generated", ""): p
            for p in ctx.get("generate_cifs", [])
            or sorted((settings.stage_dir("1_generate") / "rfd4" / "inference_samples")
                      .glob("*_generated.cif"))}

    rows = []
    for raw in raw_rows:
        design = raw.get(design_col, "")
        try:
            plddt = float(raw[plddt_col]) if plddt_col and raw.get(plddt_col) not in (None, "") else None
        except ValueError:
            plddt = None
        try:
            ipae = float(raw[ipae_col]) if ipae_col and raw.get(ipae_col) not in (None, "") else None
        except ValueError:
            ipae = None
        passed = plddt is not None and plddt > plddt_min and (ipae is None or ipae < ipae_max)
        cif = cifs.get(design) or cifs.get(design.replace("_generated", ""))
        rows.append({
            "design": design,
            "plddt": round(plddt, 4) if plddt is not None else None,
            "ipae": round(ipae, 3) if ipae is not None else None,
            "pass": bool(passed),
            "cif": str(cif) if cif else None,
            "raw": raw,
        })

    rows.sort(key=lambda r: (not r["pass"], r["ipae"] if r["ipae"] is not None else 1e9))
    write_metrics_csv(eval_dir / "metrics.csv", rows)
    passing = [r for r in rows if r["pass"]]
    copy_passing_cifs(eval_dir, rows)
    summary = {
        "n_total": len(rows),
        "n_pass": len(passing),
        "pass_rate": round(len(passing) / len(rows), 4) if rows else 0.0,
        "plddt_min": plddt_min,
        "ipae_max": ipae_max,
        "ipae_required": ipae_col is not None,
        "criteria": (f"pass = pLDDT > {plddt_min} AND ipAE < {ipae_max} A"
                     if ipae_col else f"pass = pLDDT > {plddt_min} (no ipAE column)"),
        "metrics_source": str(metrics_csv),
        "passing": [{k: r[k] for k in ("design", "plddt", "ipae", "cif")} for r in passing[:top_n]],
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_metrics(eval_dir / "ipae_vs_plddt.png", rows, plddt_min, ipae_max, top_n,
                 have_ipae=ipae_col is not None)
    ctx["eval_rows"] = rows
    ctx["manifest"].append({"stage": "eval", "n_total": len(rows), "n_pass": len(passing),
                            "summary": str(eval_dir / "summary.json")})
    logger.info("[eval] %d designs, %d pass (pLDDT>%s%s) -> %s", len(rows), len(passing),
                plddt_min, f" and ipAE<{ipae_max} A" if ipae_col else "", eval_dir)
    return rows


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    fields = ["design", "plddt", "ipae", "pass", "cif"]
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def copy_passing_cifs(eval_dir: Path, rows: list[dict]) -> None:
    for row in rows:
        if not row["pass"] or not row.get("cif"):
            continue
        passing_dir = eval_dir / "passing"
        passing_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(row["cif"], passing_dir / Path(row["cif"]).name)


def plot_metrics(path: Path, rows: list[dict], plddt_min: float, ipae_max: float,
                 top_n: int, *, have_ipae: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    if have_ipae:
        ax.axvspan(0, ipae_max, ymin=plddt_min, ymax=1.0, color="green", alpha=0.12,
                   label="pass region")
        ax.axhline(plddt_min, color="gray", ls="--", lw=1)
        ax.axvline(ipae_max, color="gray", ls="--", lw=1)
        for row in rows:
            if row["ipae"] is None or row["plddt"] is None:
                continue
            ax.scatter(row["ipae"], row["plddt"], c="green" if row["pass"] else "red",
                       edgecolor="black", s=45, zorder=3)
        for row in [r for r in rows if r["pass"]][:top_n]:
            ax.annotate(row["design"], (row["ipae"], row["plddt"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("ipAE (A)  - lower is better")
        ax.set_ylabel("pLDDT (0-1)  - higher is better")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.02)
    else:
        designs = [r["design"] for r in rows]
        ys = [r["plddt"] if r["plddt"] is not None else 0.0 for r in rows]
        colors = ["green" if r["pass"] else "red" for r in rows]
        ax.bar(range(len(rows)), ys, color=colors, edgecolor="black")
        ax.axhline(plddt_min, color="gray", ls="--", lw=1)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(designs, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("pLDDT (0-1)  - higher is better")
        ax.set_ylim(0, 1.02)
    n_pass = sum(1 for r in rows if r["pass"])
    ax.set_title(f"RFD4-Proteina binders: {n_pass}/{len(rows)} pass "
                 f"(pLDDT > {plddt_min}" + (f", ipAE < {ipae_max} A" if have_ipae else "") + ")")
    if have_ipae:
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
