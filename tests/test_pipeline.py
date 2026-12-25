"""Tests / CPU smoke tests for the RFD4-Proteina binder pipeline.

Run all tests (mocked heavy stages, no GPU needed):
    uv run --group dev pytest tests/ -v
or directly:
    uv run python tests/test_pipeline.py
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import metrics, stage_target  # noqa: E402
from pipeline.config import load_settings  # noqa: E402
from pipeline.stage_generate import build_contig, build_spec  # noqa: E402
from pipeline.stage_score import gather_inputs  # noqa: E402
from pipeline.stage_target import auto_hotspots  # noqa: E402
from pipeline.util import (parse_hotspot, pdb_chain_ids,  # noqa: E402
                           write_pdb_subset)


def _write_pdb(path, chains_res: dict[str, list[tuple[int, float]]]):
    with path.open("w") as fh:
        serial = 1
        for chain, residues in chains_res.items():
            for resi, x in residues:
                fh.write(f"ATOM  {serial:5d}  CA  ALA {chain}{resi:4d}    "
                         f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 10.00           C\n")
                serial += 1
            fh.write("TER\n")
        fh.write("END\n")


def test_pdb_to_cif_preserves_original_ids():
    # RFD4 resolves contig res_id / sel() chain against mmCIF label_seq_id /
    # label_asym_id; both must carry the original PDB numbering and chain
    # letters (auth_seq_id / auth_asym_id), not Biopython's sequential counters
    from pipeline.util import pdb_to_cif

    with tempfile.TemporaryDirectory() as tmp:
        pdb = Path(tmp) / "t.pdb"
        _write_pdb(pdb, {"A": [(248, 0.0), (249, 5.0)], "C": [(389, 9.0)]})
        cif = pdb_to_cif(pdb, Path(tmp) / "t.cif")
        text = cif.read_text()
        rows = [l.split() for l in text.splitlines()
                if l.split() and l.split()[0] == "ATOM"]
        cols = [l.strip() for l in text.splitlines() if l.startswith("_atom_site.")]
        iseq = cols.index("_atom_site.label_seq_id")
        iauth = cols.index("_atom_site.auth_seq_id")
        ilasym = cols.index("_atom_site.label_asym_id")
        iasym = cols.index("_atom_site.auth_asym_id")
        assert [r[iseq] for r in rows] == [r[iauth] for r in rows] == ["248", "249", "389"]
        assert sorted(r[ilasym] for r in rows) == sorted(r[iasym] for r in rows) == ["A", "A", "C"]


def test_load_env_file():
    from pipeline.util import load_env_file

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "oracle.env"
        f.write_text('# oracle env\nAF3_IMAGE=/path/to/of3.sif\nAF3_MODEL_DIR="/path/with spaces"\n\nAF3_JAX_CACHE_DIR=/cache\n')
        env = load_env_file(f)
        assert env == {"AF3_IMAGE": "/path/to/of3.sif",
                       "AF3_MODEL_DIR": "/path/with spaces",
                       "AF3_JAX_CACHE_DIR": "/cache"}


def test_hotspot_parse():
    assert parse_hotspot("A245") == ("A", 245)
    try:
        parse_hotspot("nonsense")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_subset_relabel_and_auto_hotspots():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.pdb"
        # two chains 5 A apart at residue 2 -> interface; residue 1 far away
        _write_pdb(src, {"A": [(1, 0.0), (2, 50.0)], "B": [(1, 100.0), (2, 55.0)]})
        out = Path(tmp) / "sub.pdb"
        chains = write_pdb_subset(src, out, ["A", "B"], {"B": "C"})
        assert chains == ["A", "C"]
        assert pdb_chain_ids(out) == ["A", "C"]
        hot = auto_hotspots(out, ["A", "C"], max_hotspots=8)
        assert hot == ["A2", "C2"]
        # single chain: falls back to most exposed (fewest neighbours)
        single = Path(tmp) / "single.pdb"
        _write_pdb(single, {"A": [(1, 0.0), (2, 5.0), (3, 30.0)]})
        hot1 = auto_hotspots(single, ["A"], max_hotspots=1)
        assert hot1 == ["A3"]


def test_contig_and_spec():
    cfg = {"binder_length": "10-20", "design_name": "test_binder"}
    ctx = {"target_chains": ["A", "B", "C"],
           "target_residue_ranges": {"A": {"spec": "229-389"},
                                     "B": {"spec": "229-389"},
                                     "C": {"spec": "229-389"}},
           "hotspot_res": ["A245", "B300"]}
    contig = build_contig(cfg, ctx)
    assert contig == "10-20, /0, A229-389, /0, B229-389, /0, C229-389"
    spec = build_spec(cfg, ctx, Path("/tmp/target.cif"))
    body = spec["test_binder"]
    assert body["input"] == "/tmp/target.cif"
    conds = body["conditions"]
    assert any("A/*/*/[N,CA,C,O]" in s["select"] for s in conds["C_CRDGRP"]["1"])
    assert any("C" in s["select"] for s in conds["C_SEQ"]["true"])
    hot_selects = [s["select"] for s in conds["C_HOT"]["true"]]
    assert "sel('A/*/245')" in hot_selects and "sel('B/*/300')" in hot_selects
    # explicit contig wins
    assert build_contig({"contig": "8-12, /0, A1-79"}, ctx) == "8-12, /0, A1-79"


def test_target_disabled_skips_stage():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        settings_path = root / "settings.json"
        settings_path.write_text(json.dumps({
            "paths": {"target_pdb": "missing.pdb", "workdir": str(root / "run")},
            "target": {"enabled": False},
        }))
        settings = load_settings(settings_path)
        ctx = {"logger": logging.getLogger("test"), "dry_run": False,
               "mock": None, "manifest": []}
        assert stage_target.run(settings, ctx) == {}
        assert ctx["manifest"] == []
        assert not (root / "run" / "0_target").exists()


def test_score_gather_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs = root / "inputs"
        inputs.mkdir()
        (inputs / "a.cif").write_text("data_a\n")
        (inputs / "b.cif").write_text("data_b\n")
        settings = SimpleNamespace(root=root, stage_dir=lambda name: root / name)
        assert gather_inputs(settings, {"input_glob": str(inputs)}, {}) == inputs
        assert gather_inputs(settings, {"input_glob": "inputs/*.cif"}, {}) == inputs
        try:
            gather_inputs(settings, {"input_glob": "inputs/*.pdb"}, {})
            raise AssertionError("expected FileNotFoundError")
        except FileNotFoundError:
            pass


def _eval_settings(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        get=lambda dotted, default=None: {} if dotted == "eval" else default,
        stage_dir=lambda name: root / name,
        workdir=root,
    )


def _eval_ctx(csv_path: Path) -> dict:
    return {"logger": logging.getLogger("test"), "score_metrics_csv": csv_path,
            "generate_cifs": [], "manifest": []}


def test_eval_empty_metrics_csv():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root / "per_example_metrics.csv"
        csv_path.write_text("design,plddt,ipae\n")
        ctx = _eval_ctx(csv_path)
        assert metrics.evaluate(_eval_settings(root), ctx) == []
        assert ctx["eval_rows"] == []


def test_eval_does_not_treat_max_pae_as_ipae():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root / "per_example_metrics.csv"
        csv_path.write_text("design,plddt,max_pae\nexample,0.9,5.0\n")
        rows = metrics.evaluate(_eval_settings(root), _eval_ctx(csv_path))
        assert len(rows) == 1
        assert rows[0]["ipae"] is None
        assert rows[0]["pass"] is True


def run_pipeline(args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "run_pipeline.py")] + args
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)


def test_dry_run_command_construction():
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp) / "runs" / "dry"
        proc = run_pipeline([
            "--settings", str(ROOT / "settings.json"),
            "--device", "cpu", "--smoke", "--dry-run",
            "--workdir", str(workdir),
        ])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        manifest = json.loads((workdir / "manifest.json").read_text())
        blob = json.dumps(manifest)
        assert "rfd4-generate" in blob
        assert "num_replicates=2" in blob
        assert "~metrics" in blob  # smoke sets metrics_tags=null
        assert "hf_ckpt_path=nvidia/RFD4-Proteina" in blob
        assert "8-12, /0, A1-79" in blob  # smoke binder + example target range
        assert "sel('A/*/20')" in blob or "A20" in blob
        entries = {e["stage"]: e for e in manifest["entries"]}
        assert entries["generate"]["mode"] == "dry-run"
        assert entries["target"]["chains"] == ["A"]
        # cpu device must hide CUDA devices in the executed environment
        from pipeline.util import device_env
        env = device_env("cpu")
        assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_smoke_mock_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp) / "runs" / "smoke"
        proc = run_pipeline([
            "--settings", str(ROOT / "settings.json"),
            "--device", "cpu", "--smoke", "--mock",
            "--workdir", str(workdir),
        ])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (workdir / "0_target" / "target.cif").exists()
        info = json.loads((workdir / "0_target" / "target_info.json").read_text())
        assert info["chains"] == ["A"] and info["hotspot_res"] == ["A20"]
        spec = json.loads(json.dumps(__import__("yaml").safe_load(
            (workdir / "1_generate" / "design.yaml").read_text())))
        assert "contig" in list(spec.values())[0]
        eval_dir = workdir / "3_eval"
        assert (eval_dir / "metrics.csv").exists()
        assert (eval_dir / "summary.json").exists()
        assert (eval_dir / "ipae_vs_plddt.png").exists()
        summary = json.loads((eval_dir / "summary.json").read_text())
        assert summary["n_total"] == 2
        assert summary["n_pass"] >= 1  # mock alternates good/bad designs
        rows = list(metrics.load_metrics_csv(workdir / "1_generate" / "rfd4"
                                            / "inference_metrics" / "per_example_metrics.csv"))
        assert len(rows) == 2


if __name__ == "__main__":
    sys.exit(subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"]).returncode)
