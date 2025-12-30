from __future__ import annotations
from pathlib import Path
import numpy as np
import re

def _strip_comment(line: str) -> str:
    s = line.split("--", 1)[0].split("#", 1)[0].split("!", 1)[0]
    return s.strip()

def _tokenize_numeric(s: str):
    return [tok for tok in re.split(r"[,\s]+", s.strip()) if tok]

def _parse_repeat(tok: str):
    m = re.match(r"^(\d+)\*(.+)$", tok)
    if not m:
        return None
    return int(m.group(1)), m.group(2)

def _tok_to_float(tok: str):
    tok = tok.strip()
    if tok.upper() in ("T", "F"):
        return None
    tok = tok.replace("D", "E").replace("d", "E")
    try:
        return float(tok)
    except Exception:
        return None

def parse_numeric_block(lines: list[str], start_idx: int):
    vals = []
    i = start_idx
    while i < len(lines):
        s = _strip_comment(lines[i])
        if not s:
            i += 1
            continue
        if "/" in s:
            head = s.split("/", 1)[0].strip()
            if head:
                for tok in _tokenize_numeric(head):
                    rep = _parse_repeat(tok)
                    if rep:
                        n, vtok = rep
                        v = _tok_to_float(vtok)
                        if v is None:
                            continue
                        vals.extend([v] * n)
                    else:
                        v = _tok_to_float(tok)
                        if v is None:
                            continue
                        vals.append(v)
            return np.asarray(vals, dtype=np.float32), i
        for tok in _tokenize_numeric(s):
            rep = _parse_repeat(tok)
            if rep:
                n, vtok = rep
                v = _tok_to_float(vtok)
                if v is None:
                    continue
                vals.extend([v] * n)
            else:
                v = _tok_to_float(tok)
                if v is None:
                    continue
                vals.append(v)
        i += 1
    raise RuntimeError("Numeric block did not terminate with '/'")

def _find_keyword(lines: list[str], keyword: str):
    kw = keyword.upper()
    for i, raw in enumerate(lines):
        if _strip_comment(raw).upper() == kw:
            return i
    return None

def _read_array(lines: list[str], keyword: str):
    idx = _find_keyword(lines, keyword)
    if idx is None:
        return None
    arr, _ = parse_numeric_block(lines, idx + 1)
    return arr

def _read_dims(lines: list[str]):
    idx = _find_keyword(lines, "SPECGRID")
    if idx is None:
        idx = _find_keyword(lines, "DIMENS")
    if idx is None:
        raise RuntimeError("Could not find SPECGRID or DIMENS")
    blk, _ = parse_numeric_block(lines, idx + 1)
    if blk.size < 3:
        raise RuntimeError("SPECGRID/DIMENS has <3 values")
    return int(blk[0]), int(blk[1]), int(blk[2])

def _read_include_path(line: str):
    s = _strip_comment(line)
    m = re.search(r"'([^']+)'", s)
    if m:
        return m.group(1)
    toks = s.split()
    for tok in toks[1:]:
        if tok != "/":
            return tok.strip("'\"")
    return None

def flatten_with_includes(entry: Path, max_depth: int = 60):
    visited = set()
    def _flatten(p: Path, depth: int):
        if depth > max_depth:
            raise RuntimeError("Too deep INCLUDE nesting")
        p = p.resolve()
        if str(p) in visited:
            return []
        visited.add(str(p))

        txt = p.read_text(errors="ignore")
        lines = txt.splitlines()
        out = []
        i = 0
        while i < len(lines):
            raw = lines[i]
            s = _strip_comment(raw)
            su = s.upper()
            if su == "INCLUDE":
                j = i + 1
                while j < len(lines) and not _strip_comment(lines[j]):
                    j += 1
                if j >= len(lines):
                    raise RuntimeError(f"INCLUDE without path near line {i} in {p.name}")
                inc_rel = _read_include_path(lines[j])
                if inc_rel is None:
                    raise RuntimeError(f"INCLUDE without path near line {j} in {p.name}")
                inc_path = (p.parent / inc_rel).resolve()
                out.extend(_flatten(inc_path, depth + 1))
                k = j
                while k < len(lines) and "/" not in lines[k]:
                    k += 1
                i = k + 1
                continue

            if su.startswith("INCLUDE"):
                inc_rel = _read_include_path(s)
                if inc_rel is None:
                    raise RuntimeError(f"INCLUDE without path near line {i} in {p.name}")
                inc_path = (p.parent / inc_rel).resolve()
                out.extend(_flatten(inc_path, depth + 1))
                i += 1
                continue

            out.append(raw)
            i += 1
        return out
    return _flatten(entry, 0)

def load_phi_k_from_grdecl_text(lines: list[str], kkey: str = "PERMX"):
    nx, ny, nz = _read_dims(lines)
    n = nx * ny * nz
    poro = _read_array(lines, "PORO")
    perm = _read_array(lines, kkey.upper())
    act  = _read_array(lines, "ACTNUM")
    if poro is None or perm is None:
        raise RuntimeError(f"Missing PORO or {kkey}")
    if poro.size != n:
        raise RuntimeError(f"PORO has {poro.size}, expected {n}")
    if perm.size != n:
        raise RuntimeError(f"{kkey} has {perm.size}, expected {n}")

    poro3 = poro.reshape((nz, ny, nx)).transpose((2, 1, 0))
    perm3 = perm.reshape((nz, ny, nx)).transpose((2, 1, 0))
    act3 = None
    if act is not None and act.size == n:
        act3 = act.reshape((nz, ny, nx)).transpose((2, 1, 0))
    return poro3, perm3, act3, (nx, ny, nz)

def to_2d(arr3, layer: int = 0, mode: str = "layer"):
    if mode == "mean":
        return np.nanmean(arr3, axis=2).astype(np.float32)
    kk = int(np.clip(layer, 0, arr3.shape[2] - 1))
    return arr3[:, :, kk].astype(np.float32)

def load_eclipse_from_uploads(uploaded_files, kkey="PERMX", mode="layer", layer=0):
    import tempfile
    if not uploaded_files:
        raise ValueError("No files uploaded")

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        names = []
        for uf in uploaded_files:
            name = Path(uf.name).name
            names.append(name)
            (tdir / name).write_bytes(uf.getvalue())

        entry = None
        for n in names:
            if n.lower().endswith(".data"):
                entry = tdir / n
                break
        if entry is None:
            for n in names:
                if n.lower().endswith(".grdecl"):
                    entry = tdir / n
                    break
        if entry is None:
            entry = tdir / names[0]

        if entry.suffix.lower() == ".data":
            lines = flatten_with_includes(entry)
        else:
            lines = entry.read_text(errors="ignore").splitlines()

        poro3, perm3, act3, dims = load_phi_k_from_grdecl_text(lines, kkey=kkey)
        phi2 = to_2d(poro3, layer=int(layer), mode=mode)
        k2   = to_2d(perm3, layer=int(layer), mode=mode)

        mask = None
        if act3 is not None:
            act2 = to_2d(act3, layer=int(layer), mode=mode)
            mask = (act2 > 0) & np.isfinite(phi2) & np.isfinite(k2)
            phi2 = np.where(mask, phi2, np.nan).astype(np.float32)
            k2   = np.where(mask, k2, np.nan).astype(np.float32)

        meta = dict(entry=str(entry.name), dims=dims, mode=mode, layer=int(layer), kkey=kkey)
        return phi2, k2, mask, meta
