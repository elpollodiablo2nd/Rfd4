"""Shared helpers: logging, subprocess execution, device handling, downloads,
and PDB/CIF IO."""
from __future__ import annotations

import logging
import os
import shlex
import subprocess
import urllib.request
from pathlib import Path
from typing import Iterable, Optional

AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def setup_logger(name: str, logfile: Optional[Path] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        filehandler = logging.FileHandler(logfile)
        filehandler.setFormatter(fmt)
        logger.addHandler(filehandler)
    return logger


def device_env(device: str, base: Optional[dict] = None) -> dict:
    """Return an environment for the given device.

    cpu mode hides all CUDA devices so torch/JAX fall back to CPU.
    """
    env = dict(base if base is not None else os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def load_env_file(path: Path) -> dict:
    """Load KEY=VALUE lines from an env file (comments with #, quotes stripped)."""
    env: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def run_cmd(
    cmd: Iterable[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    logger: Optional[logging.Logger] = None,
    dry_run: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    log = logger or logging.getLogger("pipeline")
    log.info("$ %s", shlex.join(cmd))
    if cwd is not None:
        log.info("  (cwd: %s)", cwd)
    if dry_run:
        log.info("  [dry-run] command not executed")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env,
                          capture_output=True, text=True)
    if proc.stdout:
        log.info(proc.stdout.rstrip())
    if proc.returncode != 0:
        if proc.stderr:
            log.error(proc.stderr.rstrip()[-4000:])
        if check:
            raise subprocess.CalledProcessError(proc.returncode, cmd, proc.stdout, proc.stderr)
    elif proc.stderr:
        log.info(proc.stderr.rstrip()[-2000:])
    return proc


def venv_bin(venv: Path, name: str) -> Path:
    return Path(venv) / "bin" / name


def venv_python(venv: Path) -> Path:
    return venv_bin(venv, "python")


def download_file(url: str, dst: Path, logger: Optional[logging.Logger] = None,
                  timeout: int = 300) -> Path:
    """Download url to dst (skipped if dst already exists)."""
    if dst.exists():
        if logger:
            logger.info("[download] %s already cached at %s", url, dst)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if logger:
        logger.info("[download] GET %s -> %s", url, dst)
    urllib.request.urlretrieve(url, dst)  # noqa: S310 - user-configured URL
    return dst


def pdb_chain_ids(pdb: Path) -> list[str]:
    chains = []
    for line in Path(pdb).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            ch = line[21]
            if ch not in chains:
                chains.append(ch)
    return chains


def pdb_chain_residues(pdb: Path, chain: str) -> dict[int, str]:
    """Map residue number -> 1-letter AA for a chain (standard residues only)."""
    residues: dict[int, str] = {}
    for line in Path(pdb).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[21] != chain:
            continue
        if line[16] not in (" ", "A"):
            continue
        try:
            resi = int(line[22:26])
        except ValueError:
            continue
        aa3 = line[17:20].strip()
        if aa3 in AA3TO1:
            residues[resi] = AA3TO1[aa3]
    return residues


def pdb_chain_residue_range(pdb: Path, chain: str) -> tuple[int, int] | None:
    residues = pdb_chain_residues(pdb, chain)
    if not residues:
        return None
    keys = sorted(residues)
    return keys[0], keys[-1]


def pdb_chain_ca_coords(pdb: Path, chain: str) -> dict[int, tuple[float, float, float]]:
    """residue number -> CA coordinate for a chain."""
    coords: dict[int, tuple[float, float, float]] = {}
    for line in Path(pdb).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[21] != chain:
            continue
        if line[12:16].strip() != "CA":
            continue
        try:
            resi = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        coords[resi] = (x, y, z)
    return coords


def write_pdb_subset(src: Path, dst: Path, chains: list[str],
                     relabel: Optional[dict[str, str]] = None) -> list[str]:
    """Write a PDB containing only the given chains, optionally relabeled.

    Returns the output chain ids in file order.
    """
    relabel = relabel or {}
    keep = set(chains)
    out_chains: list[str] = []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open() as fin, dst.open("w") as fout:
        for line in fin:
            if line.startswith(("ATOM", "HETATM")):
                ch = line[21]
                if ch not in keep:
                    continue
                new_ch = relabel.get(ch, ch)
                if new_ch not in out_chains:
                    out_chains.append(new_ch)
                fout.write(line[:21] + new_ch + line[22:])
            elif line.startswith(("TER", "END")):
                fout.write(line)
    return out_chains


def pdb_to_cif(pdb: Path, cif: Path) -> Path:
    """Convert a PDB file to mmCIF with Biopython (RFD4-Proteina inputs are CIF).

    Biopython writes label_seq_id as a per-chain sequential counter while keeping
    the original PDB numbering only in auth_seq_id. RFD4-Proteina resolves
    contig/conditions res_id against label_seq_id, so rewrite label_seq_id to
    the auth_seq_id (original PDB numbering) to keep contigs and hotspots in
    the numbering users see in the PDB.
    """
    from Bio.PDB import MMCIFIO, PDBParser

    structure = PDBParser(QUIET=True).get_structure(pdb.stem, str(pdb))
    io = MMCIFIO()
    io.set_structure(structure)
    cif.parent.mkdir(parents=True, exist_ok=True)
    io.save(str(cif))
    _rewrite_cif_labels(cif)
    return cif


def _rewrite_cif_labels(cif: Path) -> None:
    """In the atom_site loop, align label_* ids with the auth_* (PDB) ids.

    Biopython writes label_seq_id as a per-chain sequential counter and
    label_asym_id with its own letter scheme (A, C, E, ...), while RFD4-Proteina
    resolves contig segments and sel() chain/res_id against label_seq_id /
    label_asym_id. Rewrite both from the auth_* columns so the CIF speaks the
    original PDB chain letters and residue numbers.
    """
    lines = cif.read_text().splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip() == "loop_":
            j = i + 1
            header: list[str] = []
            while j < len(lines) and lines[j].startswith("_atom_site."):
                header.append(lines[j].strip())
                j += 1
            mapping = {}
            for label_col, auth_col in (("_atom_site.label_seq_id", "_atom_site.auth_seq_id"),
                                        ("_atom_site.label_asym_id", "_atom_site.auth_asym_id")):
                if label_col in header and auth_col in header:
                    mapping[header.index(label_col)] = header.index(auth_col)
            if mapping:
                out.extend(lines[i:j])
                k = j
                while k < len(lines) and lines[k].split() and lines[k].split()[0] in ("ATOM", "HETATM"):
                    fields = lines[k].split()
                    for dst, src in mapping.items():
                        fields[dst] = fields[src]
                    out.append(" ".join(fields))
                    k += 1
                i = k
                continue
        out.append(line)
        i += 1
    cif.write_text("\n".join(out) + "\n")


def parse_residue_range(spec: str) -> tuple[int, int]:
    spec = str(spec).strip()
    if "-" in spec:
        lo, hi = spec.split("-", 1)
    else:
        lo = hi = spec
    return int(lo), int(hi)


def parse_hotspot(spec: str) -> tuple[str, int]:
    """Parse a hotspot like 'A245' into (chain, residue number)."""
    spec = str(spec).strip()
    chain = spec[0]
    try:
        resi = int(spec[1:])
    except ValueError as exc:
        raise ValueError(f"Invalid hotspot residue {spec!r}, expected e.g. 'A245'") from exc
    return chain, resi
