"""Stage 0: target preparation.

Makes sure the target PDB exists (optionally downloading it from the PDB and
extracting/relabeling the requested chains, e.g. the EDA-A2 trimer chains
A,B,D of 1RJ8), converts it to mmCIF (RFD4-Proteina consumes CIF inputs), and
resolves hotspot residues ("auto" = trimer interface residues, i.e. CA atoms
of one chain within --interface-cutoff A of another chain).

Outputs in <workdir>/0_target/: target.pdb, target.cif, target_info.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .util import (download_file, pdb_chain_ca_coords, pdb_chain_ids,
                   pdb_chain_residue_range, pdb_to_cif, parse_hotspot,
                   write_pdb_subset)

INTERFACE_CUTOFF = 10.0


def ensure_target_pdb(settings, cfg: dict, logger, *, dry_run: bool = False) -> Path:
    """Return the target PDB path, downloading/extracting from source if needed."""
    target_pdb = settings.target_pdb
    if target_pdb.exists():
        logger.info("[target] using existing target PDB %s", target_pdb)
        return target_pdb
    source = cfg.get("source")
    if not source:
        raise FileNotFoundError(
            f"Target PDB not found: {target_pdb} and no target.source configured "
            "(set paths.target_pdb to an existing file or configure target.source "
            "with pdb_id/url to download it)")
    cache = settings.path(source.get("cache", f"data/{str(source.get('pdb_id', 'target')).lower()}.pdb"))
    if dry_run:
        logger.info("[target][dry-run] would download %s -> %s and extract chains %s",
                    source.get("url"), target_pdb, source.get("chains"))
        return target_pdb
    download_file(str(source.get("url")), cache, logger)
    chains = list(source.get("chains") or [])
    if not chains:
        chains = pdb_chain_ids(cache)
    relabel = source.get("relabel_chains") or {}
    out_chains = write_pdb_subset(cache, target_pdb, chains, relabel)
    logger.info("[target] extracted chains %s (-> %s) from %s into %s",
                chains, out_chains, cache, target_pdb)
    return target_pdb


def auto_hotspots(pdb: Path, chains: list[str], max_hotspots: int,
                  cutoff: float = INTERFACE_CUTOFF) -> list[str]:
    """Cross-chain interface residues ('A245'), at most max_hotspots of them.

    Falls back to the most solvent-exposed residues of the first chain
    (fewest CA neighbours within the cutoff) for single-chain targets.
    """
    ca = {ch: pdb_chain_ca_coords(pdb, ch) for ch in chains}
    interface: list[tuple[str, int]] = []
    for i, ch_a in enumerate(chains):
        for ch_b in chains[i + 1:]:
            for resi_a, xyz_a in ca[ch_a].items():
                for resi_b, xyz_b in ca[ch_b].items():
                    if math.dist(xyz_a, xyz_b) <= cutoff:
                        interface.append((ch_a, resi_a))
                        interface.append((ch_b, resi_b))
    if not interface:
        # single-chain target: rank by CA neighbour count (fewer = more exposed)
        ch = chains[0]
        coords = ca[ch]
        ranked = []
        for resi, xyz in coords.items():
            n = sum(1 for resi2, xyz2 in coords.items()
                    if resi2 != resi and math.dist(xyz, xyz2) <= cutoff)
            ranked.append((n, ch, resi))
        ranked.sort()
        interface = [(ch, resi) for _, ch, resi in ranked]
    seen = set()
    hotspots = []
    for ch, resi in interface:
        key = (ch, resi)
        if key in seen:
            continue
        seen.add(key)
        hotspots.append(f"{ch}{resi}")
        if len(hotspots) >= max_hotspots:
            break
    return hotspots


def resolve_hotspots(cfg: dict, pdb: Path, chains: list[str], logger) -> list[str]:
    hot = cfg.get("hotspot_res")
    if hot is None:
        return []
    if isinstance(hot, str) and hot.strip().lower() == "auto":
        max_h = int(cfg.get("max_hotspots", 8))
        hotspots = auto_hotspots(pdb, chains, max_h)
        logger.info("[target] auto hotspots (%d): %s", len(hotspots), hotspots)
        return hotspots
    hotspots = [str(h) for h in hot]
    for h in hotspots:
        parse_hotspot(h)  # validate format
    return hotspots


def run(settings, ctx: dict) -> dict:
    logger = ctx["logger"]
    cfg = settings.get("target", {})
    if not cfg.get("enabled", True):
        logger.info("[target] disabled, expecting an existing target PDB")
    workdir = settings.workdir
    stage = settings.stage_dir("0_target")
    stage.mkdir(parents=True, exist_ok=True)

    target_pdb = ensure_target_pdb(settings, cfg, logger, dry_run=ctx["dry_run"])
    local_pdb = stage / "target.pdb"
    if not ctx["dry_run"] and target_pdb.resolve() != local_pdb.resolve():
        import shutil
        shutil.copy(target_pdb, local_pdb)
    if ctx["dry_run"] and not target_pdb.exists():
        logger.info("[target][dry-run] target PDB not present locally; downstream "
                    "commands use the configured path %s", target_pdb)
        src = cfg.get("source") or {}
        relabel = src.get("relabel_chains") or {}
        chains = [relabel.get(c, c) for c in (src.get("chains") or [])]
        ranges, hotspots = {}, []
        target_cif = settings.path(cfg.get("out_cif")) if cfg.get("out_cif") \
            else stage / "target.cif"
        info = {"source_pdb": str(target_pdb), "pdb": None, "cif": str(target_cif),
                "chains": chains, "residue_ranges": ranges, "hotspot_res": hotspots}
        ctx["target_cif"] = target_cif
        ctx["target_chains"] = chains
        ctx["target_residue_ranges"] = ranges
        ctx["hotspot_res"] = hotspots
        ctx["manifest"].append({"stage": "target", "mode": "dry-run",
                                "chains": chains, "hotspots": hotspots, "cif": str(target_cif)})
        return info

    src_pdb = local_pdb if local_pdb.exists() else target_pdb
    chains = pdb_chain_ids(src_pdb)
    ranges = {}
    for ch in chains:
        rng = pdb_chain_residue_range(src_pdb, ch)
        if rng:
            ranges[ch] = {"lo": rng[0], "hi": rng[1], "spec": f"{rng[0]}-{rng[1]}"}
    logger.info("[target] chains %s, residue ranges %s", chains,
                {ch: r["spec"] for ch, r in ranges.items()})

    # hotspot settings live under part1_rfd4 (they condition generation);
    # target-level keys win if present
    hot_cfg = dict(settings.get("part1_rfd4", {}))
    hot_cfg.update(cfg)
    hotspots = resolve_hotspots(hot_cfg, src_pdb, chains, logger)

    out_cif = cfg.get("out_cif")
    target_cif = settings.path(out_cif) if out_cif else stage / "target.cif"
    if ctx["dry_run"]:
        logger.info("[target][dry-run] would convert %s -> %s", src_pdb, target_cif)
    else:
        pdb_to_cif(src_pdb, target_cif)
        logger.info("[target] wrote mmCIF %s", target_cif)

    info = {
        "source_pdb": str(target_pdb),
        "pdb": str(local_pdb),
        "cif": str(target_cif),
        "chains": chains,
        "residue_ranges": ranges,
        "hotspot_res": hotspots,
    }
    (stage / "target_info.json").write_text(json.dumps(info, indent=2))

    ctx["target_pdb_path"] = local_pdb
    ctx["target_cif"] = target_cif
    ctx["target_chains"] = chains
    ctx["target_residue_ranges"] = ranges
    ctx["hotspot_res"] = hotspots
    ctx["manifest"].append({"stage": "target", "mode": "dry-run" if ctx["dry_run"] else "run",
                            "chains": chains, "hotspots": hotspots, "cif": str(target_cif)})
    logger.info("[target] done: %d chains, %d hotspots, cif=%s",
                len(chains), len(hotspots), target_cif)
    return info
