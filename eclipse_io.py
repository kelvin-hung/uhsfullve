# eclipse_io.py
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# -----------------------------
# Small utilities
# -----------------------------
def _strip_comments(line: str) -> str:
    # Eclipse comments: -- or # (and sometimes ! in some decks; we keep it simple)
    line = line.split("--", 1)[0]
    line = line.split("#", 1)[0]
    return line.rstrip("\n")


def _is_blank(line: str) -> bool:
    return _strip_comments(line).strip() == ""


def _basename_norm(p: str) -> str:
    # normalize path separators and take basename
    p = p.replace("\\", "/")
    return os.path.basename(p).strip().lower()


def _first_quoted_path(s: str) -> Optional[str]:
    m = re.search(r"'([^']+)'", s)
    if m:
        return m.group(1)
    return None


def _parse_repeat_token(tok: str) -> List[float]:
    """
    Eclipse repeat notation: 10*0.25
    """
    tok = tok.strip()
    if tok == "":
        return []
    # common non-numeric tokens that sometimes appear in decks (we ignore here)
    if tok.upper() in {"F", "T"}:
        return []
    m = re.match(r"^(\d+)\*(.+)$", tok)
    if m:
        n = int(m.group(1))
        v = float(m.group(2))
        return [v] * n
    return [float(tok)]


def _parse_numeric_block(lines: List[str], start_idx: int) -> Tuple[np.ndarray, int]:
    """
    Parse numbers from lines starting at start_idx until encountering a '/'.
    Returns (values, end_idx_inclusive)
    """
    vals: List[float] = []
    i = start_idx
    while i < len(lines):
        raw = _strip_comments(lines[i])
        s = raw.strip()
        if s == "":
            i += 1
            continue

        if "/" in s:
            head = s.split("/", 1)[0].strip()
            if head:
                for tok in head.replace(",", " ").split():
                    vals.extend(_parse_repeat_token(tok))
            return np.array(vals, dtype=np.float32), i

        for tok in s.replace(",", " ").split():
            vals.extend(_parse_repeat_token(tok))

        i += 1

    raise RuntimeError("Numeric block did not terminate with '/'.")


def _find_keyword(lines: List[str], keyword: str) -> Optional[int]:
    kw = keyword.strip().upper()
    for i, raw in enumerate(lines):
        if _strip_comments(raw).strip().upper() == kw:
            return i
    return None


def _read_keyword_array(lines: List[str], keyword: str) -> Optional[np.ndarray]:
    idx = _find_keyword(lines, keyword)
    if idx is None:
        return None
    arr, _ = _parse_numeric_block(lines, idx + 1)
    return arr


def _read_specgrid(lines: List[str]) -> Tuple[int, int, int]:
    idx = _find_keyword(lines, "SPECGRID")
    if idx is None:
        idx = _find_keyword(lines, "DIMENS")
    if idx is None:
        raise RuntimeError("Could not find SPECGRID or DIMENS in deck/GRDECL.")

    block, _ = _parse_numeric_block(lines, idx + 1)
    if block.size < 3:
        raise RuntimeError("SPECGRID/DIMENS has < 3 numbers.")
    nx, ny, nz = int(block[0]), int(block[1]), int(block[2])
    return nx, ny, nz


def _to_2d(arr1d: np.ndarray, nx: int, ny: int, nz: int, mode: str = "layer", layer: int = 0) -> np.ndarray:
    """
    Eclipse ordering is often (K, J, I) in GRDECL blocks.
    We reshape -> (nz, ny, nx), then transpose -> (nx, ny, nz) and slice.
    """
    a = arr1d.reshape((nz, ny, nx))         # (K,J,I)
    a = np.transpose(a, (2, 1, 0))          # (I,J,K) == (nx,ny,nz)

    if mode == "mean":
        out = np.nanmean(a, axis=2)
    else:
        k = int(np.clip(layer, 0, nz - 1))
        out = a[:, :, k]
    return out.astype(np.float32)


# -----------------------------
# INCLUDE flattening (robust)
# -----------------------------
def _parse_include_statement(lines: List[str], i: int) -> Tuple[Optional[str], int]:
    """
    Robustly parse INCLUDE statement spanning possibly multiple lines until '/'

    Returns (include_path, end_line_index_consumed)
    """
    buf: List[str] = []
    j = i
    while j < len(lines):
        s = _strip_comments(lines[j]).strip()
        if s:
            buf.append(s)
        if "/" in s:
            break
        j += 1

    joined = " ".join(buf)

    # 1) quoted path
    inc = _first_quoted_path(joined)
    if inc:
        return inc, j

    # 2) unquoted token after INCLUDE
    m = re.match(r"(?i)^\s*INCLUDE\b(.*)$", joined)
    rest = m.group(1).strip() if m else ""
    rest = rest.split("/", 1)[0].strip()
    toks = rest.split()
    if toks:
        return toks[0], j

    return None, j


def flatten_deck_with_includes_from_uploads(
    entry_name: str,
    upload_text_by_name: Dict[str, str],
    max_depth: int = 30,
) -> List[str]:
    """
    Flatten a .DATA deck using INCLUDE, resolving include files from Streamlit uploads.

    entry_name: the uploaded deck file name (e.g., SPE10_MODEL2.DATA)
    upload_text_by_name: {lower_basename: file_text}
    """
    visited = set()

    def _get_text(name: str) -> str:
        key = _basename_norm(name)
        if key not in upload_text_by_name:
            raise RuntimeError(
                f"Missing INCLUDE file '{name}'. Upload it too (match by basename)."
            )
        return upload_text_by_name[key]

    def _flatten(name: str, depth: int) -> List[str]:
        if depth > max_depth:
            raise RuntimeError("Too deep INCLUDE nesting (possible loop).")

        key = _basename_norm(name)
        if key in visited:
            return []
        visited.add(key)

        txt = _get_text(name)
        lines = txt.splitlines()
        out: List[str] = []

        i = 0
        while i < len(lines):
            s = _strip_comments(lines[i]).strip()
            sup = s.upper()

            # detect INCLUDE even if extra spaces exist
            if re.match(r"(?i)^\s*INCLUDE\b", s):
                inc_path, endj = _parse_include_statement(lines, i)
                if not inc_path:
                    raise RuntimeError(f"INCLUDE without path near line {i+1} in {name}")
                out.extend(_flatten(inc_path, depth + 1))
                i = endj + 1
                continue

            out.append(lines[i])
            i += 1

        return out

    return _flatten(entry_name, 0)


# -----------------------------
# Public API used by app.py
# -----------------------------
@dataclass
class EclipsePhiK:
    phi2: np.ndarray
    k2: np.ndarray
    mask: np.ndarray
    meta: dict


def load_eclipse_phi_k_from_uploads(
    deck_file,
    other_files,
    mode: str = "layer",
    layer: int = 0,
    kkey: str = "PERMX",
) -> EclipsePhiK:
    """
    deck_file: Streamlit UploadedFile for .DATA
    other_files: list[UploadedFile] containing .INC/.GRDECL etc
    """

    # Build upload text dict (match by basename)
    upload_text_by_name: Dict[str, str] = {}

    def _read_uploaded_text(up) -> str:
        # Try utf-8, fallback ignore
        data = up.getvalue()
        try:
            return data.decode("utf-8")
        except Exception:
            return data.decode("utf-8", errors="ignore")

    # store all texts
    upload_text_by_name[_basename_norm(deck_file.name)] = _read_uploaded_text(deck_file)
    for f in (other_files or []):
        upload_text_by_name[_basename_norm(f.name)] = _read_uploaded_text(f)

    # flatten
    flat_lines = flatten_deck_with_includes_from_uploads(deck_file.name, upload_text_by_name)

    # grid dims
    nx, ny, nz = _read_specgrid(flat_lines)
    n = nx * ny * nz

    # arrays
    phi = _read_keyword_array(flat_lines, "PORO")
    kx = _read_keyword_array(flat_lines, kkey)
    act = _read_keyword_array(flat_lines, "ACTNUM")

    if phi is None:
        raise RuntimeError("PORO not found in flattened deck.")
    if kx is None:
        raise RuntimeError(f"{kkey} not found in flattened deck.")

    if phi.size != n:
        raise RuntimeError(f"PORO has {phi.size} values, expected {n} = nx*ny*nz.")
    if kx.size != n:
        raise RuntimeError(f"{kkey} has {kx.size} values, expected {n} = nx*ny*nz.")

    # mask
    if act is not None and act.size == n:
        active = (act.reshape((n,)) > 0)
    else:
        active = np.isfinite(phi) & np.isfinite(kx)

    phi = np.where(active, phi, np.nan).astype(np.float32)
    kx = np.where(active, kx, np.nan).astype(np.float32)

    phi2 = _to_2d(phi, nx, ny, nz, mode=mode, layer=layer)
    k2 = _to_2d(kx, nx, ny, nz, mode=mode, layer=layer)
    mask2 = np.isfinite(phi2) & np.isfinite(k2)

    meta = {"nx": nx, "ny": ny, "nz": nz, "mode": mode, "layer": int(layer), "kkey": kkey}
    return EclipsePhiK(phi2=phi2, k2=k2, mask=mask2, meta=meta)
