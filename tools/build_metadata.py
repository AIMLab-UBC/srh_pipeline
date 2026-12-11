#!/usr/bin/env python3
"""
Consolidate every PBX metadata sheet into one comprehensive, tidy table.

Inputs (data/PBX/0_metadata/):
    PBX database.csv                    superset: 715 patients, clinical + biopsy + prostatectomy
    SRH data Prostate.csv               dev cohort PBX1-451 (adds 'GU BIO ID')
    SRH VGH_200case.csv                 1st-core cohort PBX194-416
    SRH VGH_200 consecutive case.csv    test cohort PBX452-669

Outputs (same folder):
    PBX_metadata_cores.csv        PRIMARY — one row per patient x location x core
    PBX_metadata_patients.csv     derived per-patient rollup
    PBX_metadata_dictionary.md    column documentation + QC summary
    PBX_metadata_build_report.json machine-readable QC report

The source sheets are wide (255 columns of 'L1 #1 GG'-style names) with several
typos that are load-bearing if you index by column name; see NAME_FIXES and
resolve(). Nothing is written back to the source sheets.

Usage:
    python build_metadata.py
    python build_metadata.py --metadata_dir /path/to/0_metadata --no_scan
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_META = REPO / "data/PBX/0_metadata"
PBX_ROOT = REPO / "data/PBX"

MASTER = "PBX database.csv"
DEV = "SRH data Prostate.csv"
FIRST_CORE = "SRH VGH_200case.csv"
CONSECUTIVE = "SRH VGH_200 consecutive case.csv"

# Cores present per location in the master sheet
CORES_PER_LOCATION = {"L1": 12, "L2": 6, "L3": 6}
LOCATIONS = ["L1", "L2", "L3"]

# Grading exists for core #1 (prefix 'L{n} #1') and core #2 (prefix 'L{n} #2-')
GRADED_CORES = {1: "#1", 2: "#2-"}

GG_CANON = {
    "gg1": "GG1", "gg2": "GG2", "gg3": "GG3", "gg4": "GG4", "gg5": "GG5",
    "1": "GG1", "2": "GG2", "3": "GG3", "4": "GG4", "5": "GG5",
    "benign": "Benign",
    "benign inflam": "Benign inflammation",
    "benign inflamm": "Benign inflammation",
    "benign inflammation": "Benign inflammation",
    "benign prostatitis": "Chronic prostatitis",
    "chronic inflam": "Chronic prostatitis",
    "chronic prostatitis": "Chronic prostatitis",
    "hg pin": "HG PIN",
    "hgpin": "HG PIN",
    "pin-asap": "HG PIN / ASAP",
    "asap": "ASAP",
    "suspicious": "Suspicious",
    "suspicous": "Suspicious",              # sheet typo
    "possible": "Suspicious",
    "suspicious adenocarcinoma": "Suspicious adenocarcinoma",
    "suspicious adenocarinoma": "Suspicious adenocarcinoma",   # sheet typo
    "focal crushed prostate adenocarcinoma": "Suspicious adenocarcinoma",
    "unable to grade": "Unable to grade",
}
NULLS = {"", "-", "na", "n/a", "nan", "none", "null"}

# Gleason score -> ISUP grade group, used to recover unusable GG labels
# (e.g. PBX452 L1#2 is recorded as 'GG$' but scored 4+4 = GG4).
GLEASON_TO_GG = {
    (3, 3): 1,
    (3, 4): 2,
    (4, 3): 3,
    (4, 4): 4, (3, 5): 4, (5, 3): 4,
    (4, 5): 5, (5, 4): 5, (5, 5): 5,
}


def gg_from_gleason(gs):
    """'4+4' -> 4. Returns '' when the score is absent or not a x+y pattern."""
    m = re.search(r"([1-5])\s*\+\s*([1-5])", clean(gs))
    if not m:
        return ""
    g = GLEASON_TO_GG.get((int(m.group(1)), int(m.group(2))))
    return str(g) if g else ""


def values_agree(a, b):
    """True when two sheet values mean the same thing.

    The sheets disagree constantly on formatting but rarely on substance:
    '6' vs '6mm', '16' vs '16.00', 0.244444444 vs 0.244444444444444,
    'P VGH' vs 'PVGH'. Only substantive differences should be flagged.
    """
    ca, cb = clean(a), clean(b)
    if ca == cb:
        return True
    ga, gb = canon_gg_label(ca), canon_gg_label(cb)
    if ga and gb and ga == gb:
        return True
    na, nb = to_num(ca), to_num(cb)
    if na and nb:
        try:
            fa, fb = float(na), float(nb)
            # tolerate float-precision and rounding differences
            if abs(fa - fb) <= max(1e-4, 1e-4 * max(abs(fa), abs(fb))):
                return True
        except ValueError:
            pass
        # a bare number vs the same number with units ('6' vs '6mm')
        if na == nb and not re.search(r"[A-Za-z]{3,}", ca + cb):
            return True
    return re.sub(r"\W+", "", ca).lower() == re.sub(r"\W+", "", cb).lower()


def norm_key(s):
    """Collapse whitespace + lowercase so typo'd column names still resolve."""
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def blank(v):
    return (v or "").strip().lower() in NULLS


def clean(v):
    v = (v or "").strip()
    return "" if v.lower() in NULLS else v


def to_num(v):
    """Pull the first number out of values like '8mm', '<1mm', '10%', '16.00'."""
    v = clean(v)
    if not v:
        return ""
    m = re.search(r"-?\d+(?:\.\d+)?", v.replace(",", ""))
    return m.group(0) if m else ""


def canon_gg_label(v):
    """Normalise a grade-group cell to a canonical label, or '' if empty."""
    v = clean(v)
    if not v:
        return ""
    key = norm_key(v)
    lab = GG_CANON.get(key)
    if lab is None:
        m = re.search(r"gg\s*([1-5])", key)
        lab = f"GG{m.group(1)}" if m else v
    return lab


def canon_gg(v, gleason=""):
    """-> (label, numeric 1-5 or '', is_cancer, source).

    `source` is 'sheet' when the GG cell itself is usable, 'gleason' when the
    label was unrecognised and the grade was recovered from the Gleason score,
    and 'unrecognised' when neither yields a grade group.
    """
    lab = canon_gg_label(v)
    if not lab:
        return "", "", "", ""
    if re.fullmatch(r"GG[1-5]", lab):
        return lab, lab[2], "1", "sheet"
    if lab not in set(GG_CANON.values()):
        n = gg_from_gleason(gleason)
        if n:
            return f"GG{n}", n, "1", "gleason"
        return lab, "", "0", "unrecognised"
    return lab, "", "0", "sheet"


class Sheet:
    """A source CSV indexed by patient id, with typo-tolerant column lookup."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        with open(self.path, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
        self.header = rows[0]
        # map normalised name -> column index (first wins)
        self.idx = {}
        for i, c in enumerate(self.header):
            k = norm_key(c)
            if k and k not in self.idx:
                self.idx[k] = i
        self.rows = {}
        for r in rows[1:]:
            if not r or not r[0].strip():
                continue
            pid = r[0].strip()
            self.rows[pid] = r
        self.patients = list(self.rows)

    def get(self, pid, *candidates):
        r = self.rows.get(pid)
        if r is None:
            return ""
        for cand in candidates:
            i = self.idx.get(norm_key(cand))
            if i is not None and i < len(r):
                v = clean(r[i])
                if v:
                    return v
        return ""

    def has(self, *candidates):
        return any(norm_key(c) in self.idx for c in candidates)


def core_id_columns(loc, k):
    """Column candidates for the core-ID field of location `loc`, core `k`.

    The master sheet labels L1's third core 'L1#2 ID' (no space, wrong number).
    Position in the header proves it is core #3, so it is offered as a fallback.
    """
    cands = [f"{loc} #{k} ID"]
    if loc == "L1" and k == 3:
        cands.append("L1#2 ID")
    return cands


def scan_index(pbx_root):
    """Map patient -> {core_id: [(series, path)]} from the DICOM tree.

    Layout: PBX<id>/<studyUID>/L<n>[/L<n>#<s>]/<coreID>/*.dcm
    """
    index = defaultdict(lambda: defaultdict(list))
    if not pbx_root.exists():
        return index
    for pdir in sorted(pbx_root.iterdir()):
        if not pdir.is_dir() or not re.fullmatch(r"PBX\d+", pdir.name):
            continue
        for uid in pdir.iterdir():
            if not uid.is_dir():
                continue
            for lvl1 in uid.iterdir():
                if not lvl1.is_dir():
                    continue
                # either UID/L1/L1#1/<core> or UID/L1#1/<core>
                series_dirs = []
                if re.fullmatch(r"L\d+", lvl1.name):
                    series_dirs = [d for d in lvl1.iterdir() if d.is_dir()]
                elif re.fullmatch(r"L\d+#\d+", lvl1.name):
                    series_dirs = [lvl1]
                for sdir in series_dirs:
                    if not re.fullmatch(r"L\d+#\d+", sdir.name):
                        continue
                    for core in sdir.iterdir():
                        if core.is_dir():
                            index[pdir.name][core.name.strip().upper()].append(
                                (sdir.name, str(core))
                            )
    return index


# --------------------------------------------------------------------------
# Output schema
# --------------------------------------------------------------------------

PATIENT_FIELDS = [
    ("date_of_procedure", ["Date of procedure"]),
    ("age", ["Age"]),
    ("procedure", ["Procedure"]),
    ("surgeon", ["Surgeon"]),
    ("psa", ["PSA"]),
    ("prostate_volume", ["Vol"]),
    ("psa_density", ["PSA Density"]),
    ("clinical_stage", ["cStage"]),
    ("prior_pca_dx", ["PCa Dx"]),
    ("family_history", ["FHx"]),
    ("genetic_mutation", ["Genetic mutation"]),
]

# Radical-prostatectomy / outcome block (master sheet only). The bare 'GS'/'GG'
# columns near the end are prostatectomy grades, not biopsy grades.
RP_FIELDS = [
    ("rp_final_gleason", ["Final GS"]),
    ("rp_treatment", ["Treatment"]),
    ("rp_treatment_date", ["Tx Date"]),
    ("rp_pt_stage", ["pT Stage"]),
    ("rp_pn_stage", ["pN stage"]),
    ("rp_gleason_score", ["GS"]),
    ("rp_grade_group_raw", ["GG"]),
    ("rp_pattern4_pct", ["%pattern 4"]),
    ("rp_pattern5_pct", ["% pattern 5"]),
    ("rp_tumor_volume", ["Tumorvol or length"]),
    ("rp_cribriform", ["CRI"]),
    ("rp_idc", ["IDC"]),
    ("rp_epe", ["EPE"]),
    ("rp_pni", ["PNI"]),
    ("rp_margin", ["Margin"]),
    ("rp_variant", ["Variant"]),
    ("rp_bcr", ["BCR"]),
    ("rp_bcr_date", ["BCR date"]),
    ("rp_salvage_tx", ["Salvage Tx"]),
    ("rp_salvage_date", ["Salvage Date"]),
    ("rp_metastasis", ["Metastasis"]),
    ("rp_metastasis_date", ["Met Date"]),
]

LOCATION_FIELDS = [
    ("loc_side", ["{loc} side", "{loc} Side"]),
    ("loc_region", ["{loc} apex/mid/base"]),
    ("loc_lateral_medial", ["{loc} Lat/Medi"]),
    ("loc_anterior_posterior", ["{loc} Ant/Post"]),
    ("loc_zone", ["{loc} PZ/TZ"]),
    ("loc_pirads", ["{loc} PIRADS"]),
    ("loc_lesion_size", ["{loc} Size"]),
    ("loc_core_count", ["{loc} core number"]),
]

OUT_COLUMNS = (
    ["patient_id", "pbx_number", "location", "core_number", "core_key"]
    + ["gu_bio_id"]
    + [n for n, _ in PATIENT_FIELDS]
    + ["cohort_dev_srh_prostate", "cohort_1st_core_vgh200", "cohort_consecutive_vgh200",
       "source_sheets"]
    + [n for n, _ in LOCATION_FIELDS]
    + ["core_id", "core_lc_pct", "core_hc_pct", "core_c_pct", "core_destination",
       "fs_core_id", "fs_lc_pct", "fs_hc_pct", "fs_c_pct",
       "gleason_score", "grade_group_raw", "grade_group", "grade_group_num",
       "grade_group_source", "is_graded", "is_cancer",
       "pattern4_pct", "cancer_pct", "cancer_length_mm",
       "cribriform", "idc", "pni", "epe",
       "has_row_data", "conflict_fields",
       "scan_available", "scan_series", "scan_path", "n_scan_dirs_patient"]
    + [n for n, _ in RP_FIELDS]
    + ["patient_max_grade_group_num", "patient_any_cancer"]
)


def build(metadata_dir, do_scan=True):
    metadata_dir = Path(metadata_dir)
    master = Sheet(metadata_dir / MASTER)
    dev = Sheet(metadata_dir / DEV)
    first = Sheet(metadata_dir / FIRST_CORE)
    consec = Sheet(metadata_dir / CONSECUTIVE)
    overlays = [(dev, DEV), (first, FIRST_CORE), (consec, CONSECUTIVE)]

    all_pids = sorted(
        set(master.patients) | set(dev.patients) | set(first.patients) | set(consec.patients),
        key=lambda p: int(re.sub(r"\D", "", p) or 0),
    )

    scans = scan_index(PBX_ROOT) if do_scan else defaultdict(lambda: defaultdict(list))

    rows = []
    conflicts = Counter()
    conflict_examples = defaultdict(list)

    for pid in all_pids:
        sheets_with_patient = [MASTER] if pid in master.rows else []
        sheets_with_patient += [nm for sh, nm in overlays if pid in sh.rows]

        def pick(*cands, prefer_master=True):
            """Value for `pid`, master first, then cohort sheets. Records conflicts."""
            vals = []
            order = [(master, MASTER)] + overlays if prefer_master else overlays + [(master, MASTER)]
            for sh, nm in order:
                v = sh.get(pid, *cands)
                if v:
                    vals.append((v, nm))
            if not vals:
                return "", None
            chosen, _ = vals[0]
            disagree = {v for v, _ in vals if not values_agree(v, chosen)}
            field = cands[0]
            if disagree:
                conflicts[field] += 1
                if len(conflict_examples[field]) < 5:
                    conflict_examples[field].append(
                        {"patient": pid, "values": [{"value": v, "sheet": n} for v, n in vals]}
                    )
                return chosen, field
            return chosen, None

        patient_vals, patient_conf = {}, set()
        for name, cands in PATIENT_FIELDS:
            v, cf = pick(*cands)
            patient_vals[name] = v
            if cf:
                patient_conf.add(name)
        rp_vals = {name: master.get(pid, *cands) for name, cands in RP_FIELDS}
        gu_bio_id = dev.get(pid, "GU BIO ID")

        n_scan_dirs = sum(len(v) for v in scans.get(pid, {}).values())

        patient_rows = []
        for loc in LOCATIONS:
            loc_vals, loc_conf = {}, set()
            for name, cands in LOCATION_FIELDS:
                v, cf = pick(*[c.format(loc=loc) for c in cands])
                loc_vals[name] = v
                if cf:
                    loc_conf.add(name)

            for k in range(1, CORES_PER_LOCATION[loc] + 1):
                cf_fields = set()

                def P(*cands):
                    v, cf = pick(*cands)
                    if cf:
                        cf_fields.add(cf)
                    return v

                core_id = P(*core_id_columns(loc, k))
                lc = P(f"{loc} #{k} LC%")
                hc = P(f"{loc} #{k} HC%")
                cpct = P(f"{loc} #{k} C%")
                dest = P(f"{loc} #{k} Des", f"{loc} #{k} Dec")

                gp = GRADED_CORES.get(k)
                if gp:
                    gs = P(f"{loc} {gp} GS")
                    gg_raw = P(f"{loc} {gp} GG")
                    pat4 = P(f"{loc} {gp} Pat4 %")
                    ca_pct = P(f"{loc} {gp} Ca %")
                    ca_len = P(
                        f"{loc} {gp} Ca Lgth", f"{loc} {gp} Ca length",
                        f"{loc} {gp} Ca Length",
                        # L3 core #1 is labelled 'L3 #1- Ca Length' in the master
                        f"{loc} #{k}- Ca Length",
                    )
                    cri = P(f"{loc} {gp} Cri")
                    idc = P(f"{loc} {gp} IDC")
                    pni = P(f"{loc} {gp} PNI")
                    epe = P(f"{loc} {gp} EPE")
                else:
                    gs = gg_raw = pat4 = ca_pct = ca_len = cri = idc = pni = epe = ""

                if k == 1:
                    fs_id = P(f"{loc} #1 FS ID")
                    fs_lc = P(f"{loc} #1 FS LC%")
                    fs_hc = P(f"{loc} #1 FS HC%")
                    fs_c = P(f"{loc} #1 FS C%")
                else:
                    fs_id = fs_lc = fs_hc = fs_c = ""

                gg, gg_num, is_cancer, gg_src = canon_gg(gg_raw, gs)
                has_data = any([core_id, lc, hc, cpct, dest, gs, gg_raw, fs_id])
                if not has_data:
                    continue

                hits = scans.get(pid, {}).get(core_id.strip().upper(), []) if core_id else []
                # prefer the series matching this location (L1 core -> L1#*)
                same_loc = [h for h in hits if h[0].startswith(loc + "#")]
                use = same_loc or hits

                patient_rows.append({
                    "patient_id": pid,
                    "pbx_number": re.sub(r"\D", "", pid),
                    "location": loc,
                    "core_number": k,
                    "core_key": f"{loc}#{k}",
                    "gu_bio_id": gu_bio_id,
                    **patient_vals,
                    "cohort_dev_srh_prostate": int(pid in dev.rows),
                    "cohort_1st_core_vgh200": int(pid in first.rows),
                    "cohort_consecutive_vgh200": int(pid in consec.rows),
                    "source_sheets": ";".join(sheets_with_patient),
                    **loc_vals,
                    "core_id": core_id,
                    "core_lc_pct": to_num(lc),
                    "core_hc_pct": to_num(hc),
                    "core_c_pct": to_num(cpct),
                    "core_destination": dest,
                    "fs_core_id": fs_id,
                    "fs_lc_pct": to_num(fs_lc),
                    "fs_hc_pct": to_num(fs_hc),
                    "fs_c_pct": to_num(fs_c),
                    "gleason_score": gs,
                    "grade_group_raw": gg_raw,
                    "grade_group": gg,
                    "grade_group_num": gg_num,
                    "grade_group_source": gg_src,
                    "is_graded": int(bool(gg)),
                    "is_cancer": is_cancer,
                    "pattern4_pct": to_num(pat4),
                    "cancer_pct": to_num(ca_pct),
                    "cancer_length_mm": to_num(ca_len),
                    "cribriform": cri,
                    "idc": idc,
                    "pni": pni,
                    "epe": epe,
                    "has_row_data": 1,
                    "conflict_fields": ";".join(sorted(cf_fields | loc_conf | patient_conf)),
                    "scan_available": int(bool(use)),
                    "scan_series": use[0][0] if use else "",
                    "scan_path": use[0][1] if use else "",
                    "n_scan_dirs_patient": n_scan_dirs,
                    **rp_vals,
                })

        nums = [int(r["grade_group_num"]) for r in patient_rows if r["grade_group_num"]]
        pmax = max(nums) if nums else ""
        for r in patient_rows:
            r["patient_max_grade_group_num"] = pmax
            r["patient_any_cancer"] = int(bool(nums))
        rows.extend(patient_rows)

    return rows, all_pids, {
        "conflicts": dict(conflicts),
        "conflict_examples": {k: v for k, v in conflict_examples.items()},
    }, {"master": master, "dev": dev, "first": first, "consec": consec}


def patient_rollup(rows):
    by_pid = defaultdict(list)
    for r in rows:
        by_pid[r["patient_id"]].append(r)
    out = []
    keep = (["patient_id", "pbx_number", "gu_bio_id"]
            + [n for n, _ in PATIENT_FIELDS]
            + ["cohort_dev_srh_prostate", "cohort_1st_core_vgh200",
               "cohort_consecutive_vgh200", "source_sheets"]
            + [n for n, _ in RP_FIELDS])
    for pid, rs in by_pid.items():
        first = rs[0]
        rec = {k: first.get(k, "") for k in keep}
        nums = [int(r["grade_group_num"]) for r in rs if r["grade_group_num"]]
        rec["n_cores"] = len(rs)
        rec["n_cores_graded"] = sum(int(r["is_graded"]) for r in rs)
        rec["n_cores_cancer"] = sum(1 for r in rs if r["is_cancer"] == "1")
        rec["n_cores_with_scan"] = sum(int(r["scan_available"]) for r in rs)
        rec["n_scan_dirs"] = first["n_scan_dirs_patient"]
        rec["locations_sampled"] = ";".join(sorted({r["location"] for r in rs}))
        rec["max_grade_group_num"] = max(nums) if nums else ""
        rec["max_grade_group"] = f"GG{max(nums)}" if nums else ""
        rec["any_cancer"] = int(bool(nums))
        rec["grade_groups_present"] = ";".join(
            sorted({r["grade_group"] for r in rs if r["grade_group"]})
        )
        out.append(rec)
    cols = keep + ["n_cores", "n_cores_graded", "n_cores_cancer", "n_cores_with_scan",
                   "n_scan_dirs", "locations_sampled", "max_grade_group_num",
                   "max_grade_group", "any_cancer", "grade_groups_present"]
    out.sort(key=lambda r: int(r["pbx_number"] or 0))
    return out, cols


COLUMN_DOCS = {
    "patient_id": "Patient identifier, e.g. PBX2.",
    "pbx_number": "Numeric part of patient_id, for sorting/range filters.",
    "location": "Biopsy location block: L1, L2 or L3.",
    "core_number": "Core index within the location (1-12 for L1, 1-6 for L2/L3).",
    "core_key": "location + core_number, e.g. 'L1#3'. Unique with patient_id.",
    "gu_bio_id": "GU biobank accession. Only in 'SRH data Prostate.csv'.",
    "date_of_procedure": "Biopsy date.",
    "age": "Patient age at biopsy.",
    "procedure": "Procedure type (e.g. Bx).",
    "surgeon": "Operating surgeon.",
    "psa": "Serum PSA (ng/mL).",
    "prostate_volume": "Prostate volume (cc).",
    "psa_density": "PSA / volume.",
    "clinical_stage": "Clinical T stage.",
    "prior_pca_dx": "Known prostate-cancer diagnosis before this biopsy.",
    "family_history": "Family history of prostate cancer.",
    "genetic_mutation": "Known germline mutation.",
    "cohort_dev_srh_prostate": "1 if in 'SRH data Prostate.csv' (dev cohort, PBX1-451).",
    "cohort_1st_core_vgh200": "1 if in 'SRH VGH_200case.csv' (1st-core set, PBX194-416).",
    "cohort_consecutive_vgh200": "1 if in 'SRH VGH_200 consecutive case.csv' (test set, PBX452-669).",
    "source_sheets": "Which source sheets contained this patient.",
    "loc_side": "Side of the sampled lesion (L/R).",
    "loc_region": "apex / mid / base.",
    "loc_lateral_medial": "Lateral or medial.",
    "loc_anterior_posterior": "Anterior or posterior.",
    "loc_zone": "Peripheral (PZ) or transition (TZ) zone.",
    "loc_pirads": "PI-RADS score of the targeted lesion.",
    "loc_lesion_size": "Lesion size on imaging.",
    "loc_core_count": "Number of cores taken at this location.",
    "core_id": "Core label, e.g. '1A'. Matches the DICOM leaf directory name.",
    "core_lc_pct": "Low-grade cancer involvement (%), numeric.",
    "core_hc_pct": "High-grade cancer involvement (%), numeric.",
    "core_c_pct": "Total cancer involvement (%), numeric.",
    "core_destination": "Where the core was sent (P VGH, Bio bank, Cut Rescan, ...).",
    "fs_core_id": "Frozen-section core label (core #1 only).",
    "fs_lc_pct": "Frozen-section low-grade involvement (%).",
    "fs_hc_pct": "Frozen-section high-grade involvement (%).",
    "fs_c_pct": "Frozen-section total involvement (%).",
    "gleason_score": "Gleason score as recorded, e.g. '3+4'.",
    "grade_group_raw": "Grade-group cell exactly as it appears in the sheet.",
    "grade_group": "Normalised label: GG1-GG5, or Benign / HG PIN / ASAP / etc.",
    "grade_group_num": "1-5 for cancer, empty otherwise. USE THIS AS THE ML TARGET.",
    "grade_group_source": "'sheet' = taken from the GG cell; 'gleason' = GG cell was "
                          "unusable and the grade was recovered from gleason_score; "
                          "'unrecognised' = neither yielded a grade.",
    "is_graded": "1 if any pathology label exists for this core.",
    "is_cancer": "1 if grade_group is GG1-GG5.",
    "pattern4_pct": "Percent Gleason pattern 4, numeric.",
    "cancer_pct": "'Ca %' field, numeric.",
    "cancer_length_mm": "Cancer length in mm, numeric ('8mm' and '8' both -> 8).",
    "cribriform": "Cribriform morphology present.",
    "idc": "Intraductal carcinoma present.",
    "pni": "Perineural invasion present.",
    "epe": "Extraprostatic extension present.",
    "has_row_data": "Always 1; rows with no data at all are not emitted.",
    "conflict_fields": "Source columns where sheets substantively disagreed for this "
                       "patient. 'PBX database.csv' wins. Inspect before trusting.",
    "scan_available": "1 if a DICOM directory matching core_id was found on disk.",
    "scan_series": "Series folder holding the scan, e.g. 'L1#2'.",
    "scan_path": "Absolute path to the scan directory.",
    "n_scan_dirs_patient": "Total scan directories found for this patient.",
    "patient_max_grade_group_num": "Highest grade_group_num across the patient's cores.",
    "patient_any_cancer": "1 if the patient has any GG1-GG5 core.",
}
RP_DOC = ("Radical-prostatectomy / outcome block, present only in 'PBX database.csv'. "
          "These are patient-level surgical-pathology results, NOT biopsy findings: "
          "rp_gleason_score / rp_grade_group_raw come from the sheet's trailing bare "
          "'GS' / 'GG' columns.")


def write_dictionary(path, report, core_columns):
    lines = [
        "# PBX comprehensive metadata — data dictionary",
        "",
        f"Generated by `srh_pipeline/tools/build_metadata.py`. Do not edit by hand.",
        "",
        "## Files",
        "",
        "| File | Grain | Rows |",
        "|---|---|---|",
        f"| `PBX_metadata_cores.csv` | one row per patient x location x core | {report['n_core_rows']} |",
        f"| `PBX_metadata_patients.csv` | one row per patient (derived rollup) | {report['n_patients']} |",
        "| `PBX_metadata_build_report.json` | QC report incl. every conflict | — |",
        "",
        "`PBX_metadata_cores.csv` is the comprehensive table: it is the lossless join of",
        "all four source sheets. The patient file is a convenience rollup derived from it.",
        "",
        "## Sources",
        "",
        "| Sheet | Patients | Role |",
        "|---|---|---|",
    ]
    for sheet, n in report["cohort_sizes"].items():
        role = {
            MASTER: "superset; clinical + anatomy + frozen section + prostatectomy outcomes",
            DEV: "development cohort PBX1-451; adds `GU BIO ID`",
            FIRST_CORE: "1st-core evaluation set PBX194-416",
            CONSECUTIVE: "consecutive test set PBX452-669",
        }.get(sheet, "")
        lines.append(f"| `{sheet}` | {n} | {role} |")
    lines += [
        "",
        f"`{MASTER}` is a strict column superset of the others (only `GU BIO ID` is unique",
        f"to `{DEV}`), so it is treated as authoritative on disagreement.",
        "",
        "## Sheet quirks handled",
        "",
        "- `L1#2 ID` (no space) is really L1 core **#3** — proven by its header position and",
        "  by the on-disk scan folders. It is read as core 3.",
        "- Grading for core #2 lives under the `L{n} #2- ...` prefix, not `L{n} #2 ...`.",
        "- Cores 8-12 use `Dec` instead of `Des` for destination.",
        "- Inconsistent spacing: `L2 #1 Ca  Lgth`, `L3 #1  FS C%`, `L2 #1 FS ID `.",
        "- `%pattern 4` values such as `10-May` are Excel date corruption of `5-10`.",
        "",
        "## Summary",
        "",
        f"- {report['n_patients']} patients, {report['n_core_rows']} cores",
        f"- {report['n_cores_graded']} cores carry a pathology label; {report['n_cores_cancer']} are cancer (GG1-GG5)",
        f"- {report['n_cores_with_scan']} cores have a matching DICOM scan directory",
        f"- core grade groups: {report['core_grade_group_distribution']}",
        f"- patient max grade group: {report['patient_max_grade_group_distribution']}",
        f"- {sum(report['cross_sheet_conflicts'].values())} cells disagree across sheets "
        f"(see `conflict_fields` and the build report)",
        "",
        "## Columns (`PBX_metadata_cores.csv`)",
        "",
        "| Column | Description |",
        "|---|---|",
    ]
    for c in core_columns:
        doc = COLUMN_DOCS.get(c)
        if doc is None and c.startswith("rp_"):
            doc = RP_DOC if c == "rp_final_gleason" else "See `rp_final_gleason`."
        lines.append(f"| `{c}` | {doc or ''} |")
    lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_csv(path, rows, columns):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_dir", default=str(DEFAULT_META))
    ap.add_argument("--no_scan", action="store_true",
                    help="Skip the DICOM tree walk (leaves scan_* columns empty)")
    args = ap.parse_args()
    md = Path(args.metadata_dir)

    rows, pids, qc, sheets = build(md, do_scan=not args.no_scan)
    prows, pcols = patient_rollup(rows)

    cores_path = md / "PBX_metadata_cores.csv"
    pat_path = md / "PBX_metadata_patients.csv"
    write_csv(cores_path, rows, OUT_COLUMNS)
    write_csv(pat_path, prows, pcols)

    gg = Counter(r["grade_group"] for r in rows if r["grade_group"])
    pmax = Counter(r["max_grade_group"] or "benign/ungraded" for r in prows)
    report = {
        "generated_from": [MASTER, DEV, FIRST_CORE, CONSECUTIVE],
        "n_patients": len(prows),
        "n_core_rows": len(rows),
        "n_cores_graded": sum(int(r["is_graded"]) for r in rows),
        "n_cores_cancer": sum(1 for r in rows if r["is_cancer"] == "1"),
        "n_cores_with_scan": sum(int(r["scan_available"]) for r in rows),
        "core_grade_group_distribution": dict(gg.most_common()),
        "patient_max_grade_group_distribution": dict(pmax.most_common()),
        "cohort_sizes": {
            DEV: len(sheets["dev"].patients),
            FIRST_CORE: len(sheets["first"].patients),
            CONSECUTIVE: len(sheets["consec"].patients),
            MASTER: len(sheets["master"].patients),
        },
        "cross_sheet_conflicts": qc["conflicts"],
        "conflict_examples": qc["conflict_examples"],
    }
    with open(md / "PBX_metadata_build_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    write_dictionary(md / "PBX_metadata_dictionary.md", report, OUT_COLUMNS)

    print(f"patients:        {report['n_patients']}")
    print(f"core rows:       {report['n_core_rows']}")
    print(f"graded cores:    {report['n_cores_graded']}")
    print(f"cancer cores:    {report['n_cores_cancer']}")
    print(f"cores w/ scan:   {report['n_cores_with_scan']}")
    print(f"\ncore GG distribution:      {report['core_grade_group_distribution']}")
    print(f"patient max-GG distribution: {report['patient_max_grade_group_distribution']}")
    if qc["conflicts"]:
        print(f"\ncross-sheet conflicts ({sum(qc['conflicts'].values())} cells):")
        for k, v in sorted(qc["conflicts"].items(), key=lambda x: -x[1])[:15]:
            print(f"   {v:>5}  {k}")
    print(f"\nwrote {cores_path}")
    print(f"wrote {pat_path}")
    print(f"wrote {md / 'PBX_metadata_dictionary.md'}")
    print(f"wrote {md / 'PBX_metadata_build_report.json'}")


if __name__ == "__main__":
    main()
