#!/usr/bin/env python3
"""
Build a Stage-3 GG training dataset from ALL annotations under data/annotations/.

Sources
-------
1. Batch-1 QuPath polygons: data/annotations/*.txt
   GG from features_all manifest (preferred) or PBX_metadata_cores.csv.
2. Batch-2 Raman QuPath projects: data/annotations/new_Raman_annotation/GG*/
   GG from the parent folder name (GG1/2/4/5).

Each annotation file maps to one slide. Existing UNI features are reused when
present; otherwise targets are written for a follow-up --extract_missing run.

Usage:
  python build_raman_annot_dataset.py
  python build_raman_annot_dataset.py --extract_missing  # requires GPU + backbone
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(os.environ.get("SRH_ROOT") or os.environ.get("REPO_ROOT")
            or Path(__file__).resolve().parents[2])  # <REPO_ROOT>/srh_pipeline/tools/
ANN_ROOT = REPO / "data/annotations"
RAMAN_ROOT = ANN_ROOT / "new_Raman_annotation"
PBX_DIR = REPO / "data/PBX"
META_CORES = REPO / "data/PBX/0_metadata/PBX_metadata_cores.csv"
FEATURES_SRC = REPO / "results/04_mil_pipeline/pipeline_3stage/features_all"
OUT_DIR = REPO / "results/04_mil_pipeline/pipeline_annot_raman_5class"
FEATURES_OUT = OUT_DIR / "features"


def parse_patient(name: str) -> str | None:
    m = re.search(r"PBX\s*(\d+)", name, re.I)
    return f"PBX{m.group(1)}" if m else None


def strip_annotation_suffix(name: str) -> str:
    return re.sub(r"\.(dcm\.txt|qpdata|txt)$", "", name, flags=re.I)


def rest_after_patient(name: str, patient: str) -> str:
    base = strip_annotation_suffix(name)
    base = re.sub(r"\s+", " ", base).strip()
    # PBX100. / PBX100_ / PBX100 / PBX27L1… (missing separator)
    return re.sub(
        rf"^PBX\s*{patient[3:]}\s*[._\-]?\s*", "", base, flags=re.I
    ).strip()


def find_scans_on_disk(patient: str) -> list[dict]:
    """Discover scans under PBX/{patient}/.

    Supports both layouts:
      UID/L1/L1#1/1B/*.dcm   (standard)
      UID/L1#1/1B/*.dcm      (flat: series folder directly under UID)
    """
    import glob

    scans = []
    patient_dir = PBX_DIR / patient
    if not patient_dir.is_dir():
        return scans

    def add_scan(layer_name, series_name, scan_id, scan_dir):
        if not glob.glob(str(Path(scan_dir) / "*.dcm")):
            return
        scans.append({
            "patient_id": patient,
            "scan_id": scan_id,
            "layer": layer_name,
            "series": series_name,
            "scan_dir": str(scan_dir),
            "slide_id": f"{patient}_{layer_name}_{series_name}_{scan_id}",
        })

    for uid in sorted(os.listdir(patient_dir)):
        uid_path = patient_dir / uid
        if not uid_path.is_dir() or uid.endswith(".csv"):
            continue
        for entry in sorted(os.listdir(uid_path)):
            entry_path = uid_path / entry
            if not entry_path.is_dir():
                continue

            # Flat layout: UID/L1#1/1B
            m_flat = re.match(r"^(L\d+)#(\d+)$", entry, re.I)
            if m_flat:
                layer_name = m_flat.group(1).upper()
                series_name = f"{layer_name}#{m_flat.group(2)}"
                for scan_id in sorted(os.listdir(entry_path)):
                    scan_dir = entry_path / scan_id
                    if scan_dir.is_dir():
                        add_scan(layer_name, series_name, scan_id, scan_dir)
                continue

            # Standard layout: UID/L1/L1#1/1B
            if not re.match(r"^L\d+$", entry, re.I):
                continue
            layer_name = entry.upper()
            for series_name in sorted(os.listdir(entry_path)):
                series_path = entry_path / series_name
                if not series_path.is_dir():
                    continue
                for scan_id in sorted(os.listdir(series_path)):
                    scan_dir = series_path / scan_id
                    if scan_dir.is_dir():
                        add_scan(layer_name, series_name, scan_id, scan_dir)
    return scans


def _strip_variants(strip: str) -> list[str]:
    """Return strip ID plus common typo variants (A3 <-> 3A)."""
    strip = strip.upper()
    out = [strip]
    m = re.fullmatch(r"([A-Z])(\d+)", strip)
    if m:
        out.append(f"{m.group(2)}{m.group(1)}")
    m = re.fullmatch(r"(\d+)([A-Z])", strip)
    if m:
        out.append(f"{m.group(2)}{m.group(1)}")
    # preserve order, unique
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def resolve_slide_ids(fname: str, patient: str, disk_scans: list[dict],
                      manifest_ids: set[str]) -> list[str]:
    rest = rest_after_patient(fname, patient)
    cands: list[str] = []

    def expand_strip(loc: str, ser: str, strip: str) -> list[str]:
        return [
            f"{patient}_L{loc}_L{loc}#{ser}_{s}" for s in _strip_variants(strip)
        ]

    # L{n}#{m} STRIP
    mm = re.search(r"L\s*(\d+)\s*#\s*(\d+)\s+(\w+)", rest, re.I)
    if mm:
        loc, ser, strip = mm.groups()
        return expand_strip(loc, ser, strip)

    # L#{m} STRIP (assume L1)
    mm = re.search(r"L\s*#\s*(\d+)\s+(\w+)", rest, re.I)
    if mm:
        ser, strip = mm.groups()
        return expand_strip("1", ser, strip)

    # missing L: "1#1 1B"
    mm = re.search(r"^(\d+)\s*#\s*(\d+)\s+(\w+)$", rest)
    if mm:
        loc, ser, strip = mm.groups()
        return expand_strip(loc, ser, strip)

    # L{n}-{m}-{STRIP}  (e.g. L1-1-1A)
    mm = re.search(r"L\s*(\d+)\s*-\s*(\d+)\s*-\s*(\w+)$", rest, re.I)
    if mm:
        loc, ser, strip = mm.groups()
        return expand_strip(loc, ser, strip)

    # L{n}.{m}  (e.g. L2.1 -> L2#1 series)
    mm = re.search(r"L\s*(\d+)\s*\.\s*(\d+)\s*$", rest, re.I)
    if mm:
        loc, ser = mm.groups()
        prefix = f"{patient}_L{loc}_L{loc}#{ser}_"
        disk = [s["slide_id"] for s in disk_scans if s["slide_id"].startswith(prefix)]
        man = [s for s in manifest_ids if s.startswith(prefix)]
        return disk or man

    # L{n} STRIP (no series)
    mm = re.search(r"L\s*(\d+)\s+(\w+)$", rest, re.I)
    if mm:
        loc, strip = mm.groups()
        out = []
        for ser in ("1", "2"):
            out.extend(expand_strip(loc, ser, strip))
        return out

    # L{n}# STRIP with missing series number (e.g. "L1# 7A")
    mm = re.search(r"L\s*(\d+)\s*#\s*([A-Za-z]\w*)$", rest, re.I)
    if mm:
        loc, strip = mm.groups()
        variants = set(_strip_variants(strip))
        hits = [
            s["slide_id"] for s in disk_scans
            if f"_L{loc}_" in s["slide_id"]
            and s["slide_id"].rsplit("_", 1)[-1] in variants
        ]
        if not hits:
            hits = [
                s for s in manifest_ids
                if s.startswith(f"{patient}_L{loc}_")
                and s.rsplit("_", 1)[-1] in variants
            ]
        return hits

    # series only: L{n}#{m}
    mm = re.search(r"L\s*(\d+)\s*#\s*(\d+)\s*$", rest, re.I)
    if mm:
        loc, ser = mm.groups()
        prefix = f"{patient}_L{loc}_L{loc}#{ser}_"
        disk = [s["slide_id"] for s in disk_scans if s["slide_id"].startswith(prefix)]
        man = [s for s in manifest_ids if s.startswith(prefix)]
        return disk or man

    # L#{m} only
    mm = re.search(r"L\s*#\s*(\d+)\s*$", rest, re.I)
    if mm:
        ser = mm.group(1)
        prefix = f"{patient}_L1_L1#{ser}_"
        disk = [s["slide_id"] for s in disk_scans if s["slide_id"].startswith(prefix)]
        man = [s for s in manifest_ids if s.startswith(prefix)]
        return disk or man

    # strip only: "1B"
    mm = re.search(r"^(\w+)$", rest)
    if mm:
        variants = set(_strip_variants(mm.group(1)))
        disk = [
            s["slide_id"] for s in disk_scans
            if s["slide_id"].rsplit("_", 1)[-1] in variants
        ]
        man = [
            s for s in manifest_ids
            if s.startswith(patient + "_") and s.rsplit("_", 1)[-1] in variants
        ]
        return disk or man

    return cands


def pick_slide(cands: list[str], by_id: dict, disk_by_id: dict) -> str | None:
    if not cands:
        return None
    found = [c for c in cands if c in by_id or c in disk_by_id]
    if not found:
        return None
    if len(found) == 1:
        return found[0]
    # Prefer cancer / known GG in manifest
    cancer = [c for c in found if by_id.get(c, {}).get("label_binary") == 1]
    return (cancer or found)[0]


def load_core_gg_index() -> dict[tuple[str, str], int]:
    """(patient_id, core_id) -> grade_group_num (1-5)."""
    idx: dict[tuple[str, str], int] = {}
    if not META_CORES.exists():
        return idx
    with open(META_CORES, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            g = (row.get("grade_group_num") or "").strip()
            core = (row.get("core_id") or "").strip().upper()
            pid = (row.get("patient_id") or "").strip()
            if pid and core and g.isdigit() and 1 <= int(g) <= 5:
                idx[(pid, core)] = int(g)
    return idx


def resolve_gg(sid: str, patient: str, by_id: dict,
               core_gg: dict[tuple[str, str], int],
               folder_gg: int | None = None) -> tuple[int, str, str] | None:
    """Return (gg_idx 0-4, gg_str, source) or None if not cancer-graded."""
    if folder_gg is not None and 1 <= folder_gg <= 5:
        return folder_gg - 1, f"GG{folder_gg}", "raman_folder"

    src = by_id.get(sid)
    if src is not None:
        gg = src.get("grade_group")
        if gg is not None and int(gg) >= 0:
            gg = int(gg)
            return gg, f"GG{gg + 1}", "features_manifest"

    core_id = sid.rsplit("_", 1)[-1].upper()
    g = core_gg.get((patient, core_id))
    if g is not None:
        return g - 1, f"GG{g}", "metadata_cores"
    return None


def match_annotation_to_slide(fpath: Path, patient: str, disk_scans: list[dict],
                              by_id: dict, manifest_ids: set[str]) -> tuple[str | None, list[str]]:
    disk_by_id = {s["slide_id"]: s for s in disk_scans}
    cands = resolve_slide_ids(fpath.name, patient, disk_scans, manifest_ids)
    sid = pick_slide(cands, by_id, disk_by_id)

    # Fallback: match by strip ID only within patient
    if not sid:
        rest = rest_after_patient(fpath.name, patient)
        mm = re.search(r"(\w+)$", rest)
        if mm:
            variants = set(_strip_variants(mm.group(1)))
            if not all(v.isdigit() for v in variants):
                strip_hits = [
                    s["slide_id"] for s in disk_scans
                    if s["slide_id"].rsplit("_", 1)[-1] in variants
                ]
                if not strip_hits:
                    strip_hits = [
                        s for s in manifest_ids
                        if s.startswith(patient + "_")
                        and s.rsplit("_", 1)[-1] in variants
                    ]
                sid = pick_slide(strip_hits, by_id, disk_by_id)
    return sid, cands


def make_entry(sid: str, patient: str, fpath: Path, gg_idx: int, gg_str: str,
               gg_source: str, by_id: dict, disk_by_id: dict,
               annot_batch: str) -> dict:
    src = by_id.get(sid)
    disk = disk_by_id.get(sid)
    return {
        "slide_id": sid,
        "patient": patient,
        "annotation_file": fpath.name,
        "annotation_path": str(fpath),
        "annotation_batch": annot_batch,
        "label_binary": 1,
        "grade_group": gg_idx,
        "gg_str": gg_str,
        "gg_source": gg_source,
        "feature_path": None,
        "n_patches": src["n_patches"] if src else None,
        "scan_dir": disk["scan_dir"] if disk else None,
        "has_cached_features": src is not None and os.path.exists(src["feature_path"]),
        "src_feature_path": src["feature_path"] if src else None,
        "csv_grade_group": src["grade_group"] if src else None,
    }


def build_entries(src_manifest: dict) -> tuple[list[dict], list[dict]]:
    by_id = {e["slide_id"]: e for e in src_manifest["slides"]}
    manifest_ids = set(by_id)
    core_gg = load_core_gg_index()
    disk_cache: dict[str, list[dict]] = {}

    entries: list[dict] = []
    unresolved: list[dict] = []
    # Prefer Raman folder labels over CSV when the same slide appears twice
    seen: dict[str, dict] = {}

    def get_disk(patient: str) -> list[dict]:
        if patient not in disk_cache:
            disk_cache[patient] = find_scans_on_disk(patient)
        return disk_cache[patient]

    # --- Batch 1: top-level .txt ---
    for fpath in sorted(ANN_ROOT.glob("*.txt")):
        patient = parse_patient(fpath.name)
        if not patient:
            unresolved.append({
                "file": fpath.name, "batch": "txt", "reason": "no patient",
            })
            continue
        disk_scans = get_disk(patient)
        disk_by_id = {s["slide_id"]: s for s in disk_scans}
        sid, cands = match_annotation_to_slide(
            fpath, patient, disk_scans, by_id, manifest_ids
        )
        if not sid:
            unresolved.append({
                "file": fpath.name, "batch": "txt", "patient": patient,
                "candidates": cands, "reason": "no matching slide",
                "disk_slides": [s["slide_id"] for s in disk_scans],
            })
            continue

        gg = resolve_gg(sid, patient, by_id, core_gg, folder_gg=None)
        if gg is None:
            unresolved.append({
                "file": fpath.name, "batch": "txt", "patient": patient,
                "slide_id": sid, "reason": "no cancer GG in metadata/manifest",
            })
            continue
        gg_idx, gg_str, gg_source = gg
        entry = make_entry(
            sid, patient, fpath, gg_idx, gg_str, gg_source,
            by_id, disk_by_id, annot_batch="txt",
        )
        # later Raman entry may overwrite
        seen[sid] = entry

    # --- Batch 2: Raman .qpdata in GG* folders ---
    if RAMAN_ROOT.is_dir():
        for folder in sorted(RAMAN_ROOT.iterdir()):
            if not folder.is_dir():
                continue
            mgg = re.search(r"GG(\d)", folder.name)
            if not mgg:
                continue
            folder_gg = int(mgg.group(1))

            for fpath in sorted(folder.glob("*.qpdata")):
                patient = parse_patient(fpath.name)
                if not patient:
                    unresolved.append({
                        "file": fpath.name, "batch": "raman", "gg": folder_gg,
                        "reason": "no patient",
                    })
                    continue
                disk_scans = get_disk(patient)
                disk_by_id = {s["slide_id"]: s for s in disk_scans}
                sid, cands = match_annotation_to_slide(
                    fpath, patient, disk_scans, by_id, manifest_ids
                )
                if not sid:
                    unresolved.append({
                        "file": fpath.name, "batch": "raman", "gg": folder_gg,
                        "patient": patient, "candidates": cands,
                        "reason": "no matching slide",
                        "disk_slides": [s["slide_id"] for s in disk_scans],
                    })
                    continue

                gg = resolve_gg(sid, patient, by_id, core_gg, folder_gg=folder_gg)
                assert gg is not None
                gg_idx, gg_str, gg_source = gg
                entry = make_entry(
                    sid, patient, fpath, gg_idx, gg_str, gg_source,
                    by_id, disk_by_id, annot_batch="raman",
                )
                if sid in seen and seen[sid]["annotation_batch"] == "txt":
                    entry["replaced_txt"] = seen[sid]["annotation_file"]
                seen[sid] = entry

    entries = list(seen.values())
    entries.sort(key=lambda e: (e["patient"], e["slide_id"]))
    return entries, unresolved


def link_cached_features(entries: list[dict]) -> None:
    FEATURES_OUT.mkdir(parents=True, exist_ok=True)
    for e in entries:
        # Preserve pipeline naming: PBX91_L1_L1_2_3A.pt
        safe = e["slide_id"].replace("/", "_").replace(" ", "_").replace("#", "_")
        dst = FEATURES_OUT / f"{safe}.pt"

        if e["has_cached_features"]:
            src = Path(e["src_feature_path"])
            if not dst.exists():
                try:
                    os.symlink(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            e["feature_path"] = str(dst)
        elif dst.exists():
            # Extracted by an earlier --extract_missing run; adopt it so a plain
            # rebuild stays idempotent instead of dropping the slide.
            e["feature_path"] = str(dst)


def extract_missing(entries: list[dict], backbone_ckpt: str, device) -> None:
    """Extract UNI features for annotated slides missing from features_all."""
    sys.path.insert(0, str(REPO / "srh_pipeline/code/foundation"))
    import torch
    from PIL import Image
    from torch.amp import autocast
    from train_pipeline import (
        extract_patch_coords,
        load_backbone,
        load_srh_image,
    )

    missing = [e for e in entries if not e["has_cached_features"]]
    print(f"Extracting features for {len(missing)} slides...")
    if not missing:
        return

    backbone, classifier_head, embed_dim, transform = load_backbone(backbone_ckpt, device)
    backbone.eval()
    classifier_head.eval()
    FEATURES_OUT.mkdir(parents=True, exist_ok=True)

    for i, e in enumerate(missing):
        scan_dir = e.get("scan_dir")
        if not scan_dir or not os.path.isdir(scan_dir):
            print(f"  SKIP {e['slide_id']}: no scan_dir")
            continue
        safe = e["slide_id"].replace("/", "_").replace(" ", "_").replace("#", "_")
        feat_path = FEATURES_OUT / f"{safe}.pt"
        if feat_path.exists():
            e["feature_path"] = str(feat_path)
            e["has_cached_features"] = True
            cached = torch.load(feat_path, map_location="cpu", weights_only=False)
            e["n_patches"] = cached.get("n_patches")
            print(f"  [{i+1}/{len(missing)}] cached {e['slide_id']}")
            continue

        image = load_srh_image(scan_dir)
        if image is None:
            print(f"  SKIP {e['slide_id']}: cannot load image")
            continue
        coords = extract_patch_coords(image, patch_size=300, stride=150, tissue_threshold=0.3)
        if not coords:
            print(f"  SKIP {e['slide_id']}: no tissue patches")
            continue

        all_feats, all_probs = [], []
        bs = 64
        with torch.no_grad():
            for j in range(0, len(coords), bs):
                batch_coords = coords[j:j + bs]
                tensors = []
                for (y, x) in batch_coords:
                    patch = image[y:y + 300, x:x + 300]
                    tensors.append(transform(Image.fromarray(patch)))
                batch = torch.stack(tensors).to(device)
                with autocast("cuda", enabled=device.type == "cuda"):
                    feats = backbone(batch)
                    if feats.dim() == 3:
                        feats = feats[:, 0]
                    logits = classifier_head(feats)
                    import torch.nn.functional as F
                    probs = F.softmax(logits, dim=1)[:, 1]
                all_feats.append(feats.cpu())
                all_probs.append(probs.cpu())

        features = torch.cat(all_feats, dim=0)
        cancer_probs = torch.cat(all_probs, dim=0)
        payload = {
            "features": features,
            "cancer_probs": cancer_probs,
            "label_binary": 1,
            "grade_group": e["grade_group"],
            "patient": e["patient"],
            "scan_id": e["slide_id"].split("_")[-1],
            "slide_id": e["slide_id"],
            "n_patches": features.shape[0],
        }
        torch.save(payload, feat_path)
        e["feature_path"] = str(feat_path)
        e["n_patches"] = features.shape[0]
        e["has_cached_features"] = True
        print(f"  [{i+1}/{len(missing)}] {e['slide_id']} n={features.shape[0]} GG{e['grade_group']+1}")


def write_manifest(entries: list[dict], unresolved: list[dict]) -> Path:
    ready = [e for e in entries if e.get("feature_path") and os.path.exists(e["feature_path"])]
    slides = []
    for e in ready:
        slides.append({
            "slide_id": e["slide_id"],
            "patient": e["patient"],
            "feature_path": e["feature_path"],
            "n_patches": e["n_patches"],
            "label_binary": 1,
            "grade_group": e["grade_group"],
            "annotation_file": e["annotation_file"],
            "annotation_batch": e["annotation_batch"],
            "gg_str": e["gg_str"],
            "gg_source": e["gg_source"],
        })

    by_batch = Counter(e["annotation_batch"] for e in slides)
    manifest = {
        "features_dir": str(FEATURES_OUT),
        "embed_dim": 1024,
        "backbone_checkpoint": str(REPO / "results/03_foundation_bench/foundation_uni_full/best_model.pth"),
        "patch_size": 300,
        "stride": 150,
        "tissue_threshold": 0.3,
        "source": "all annotations under data/annotations/ (.txt + new_Raman_annotation .qpdata)",
        "note": (
            "Batch-1 .txt GG from features_all / PBX_metadata_cores; "
            "batch-2 Raman GG from folder name. Duplicate slides prefer Raman label."
        ),
        "slides": slides,
        "stats": {
            "n_annotation_files_resolved": len(entries),
            "n_with_features": len(slides),
            "n_unresolved": len(unresolved),
            "gg_distribution": dict(Counter(f"GG{e['grade_group']+1}" for e in slides)),
            "batch_distribution": dict(by_batch),
            "gg_source_distribution": dict(Counter(e["gg_source"] for e in slides)),
            "n_patients": len({e["patient"] for e in slides}),
        },
        "unresolved": unresolved,
        "all_resolved_entries": entries,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "manifest.json"
    train_manifest = {
        k: manifest[k] for k in [
            "features_dir", "embed_dim", "backbone_checkpoint",
            "patch_size", "stride", "tissue_threshold", "slides", "stats",
        ]
    }
    train_manifest["source"] = manifest["source"]
    train_manifest["note"] = manifest["note"]
    with open(path, "w") as f:
        json.dump(train_manifest, f, indent=2)
    with open(OUT_DIR / "build_report.json", "w") as f:
        json.dump({
            "stats": manifest["stats"],
            "unresolved": unresolved,
            "entries": entries,
        }, f, indent=2)
    FEATURES_OUT.mkdir(parents=True, exist_ok=True)
    with open(FEATURES_OUT / "manifest.json", "w") as f:
        json.dump(train_manifest, f, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract_missing", action="store_true",
                    help="Extract UNI features for slides not in features_all")
    ap.add_argument("--backbone_checkpoint", type=str,
                    default=str(REPO / "results/03_foundation_bench/foundation_uni_full/best_model.pth"))
    args = ap.parse_args()

    src = json.load(open(FEATURES_SRC / "manifest.json"))
    entries, unresolved = build_entries(src)
    print(f"Resolved {len(entries)} annotated slides; unresolved {len(unresolved)}")
    print("GG resolved:", dict(Counter(e["gg_str"] for e in entries)))
    print("By batch:", dict(Counter(e["annotation_batch"] for e in entries)))
    print("GG source:", dict(Counter(e["gg_source"] for e in entries)))
    print("Cached features:", sum(1 for e in entries if e["has_cached_features"]))

    link_cached_features(entries)

    if args.extract_missing:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        extract_missing(entries, args.backbone_checkpoint, device)

    path = write_manifest(entries, unresolved)
    ready = sum(1 for e in entries if e.get("feature_path") and os.path.exists(e["feature_path"]))
    print(f"\nManifest: {path}")
    print(f"Ready for training: {ready} slides")
    print(f"Still missing features: {len(entries) - ready}")
    if unresolved:
        print(f"Unresolved ({len(unresolved)}):")
        for u in unresolved[:20]:
            print(" ", u)


if __name__ == "__main__":
    main()
