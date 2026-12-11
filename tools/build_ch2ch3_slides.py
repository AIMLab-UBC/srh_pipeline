"""
Build stitched CH2+CH3 slides from raw DICOM strips in PBX directories.

For each annotated scan, this script:
1. Locates the corresponding PBX scan directory
2. Parses the DICOM series to identify raw HF0 strips at W0 (CH2) and W1 (CH3)
3. Stitches the strips to match the spatial layout of the SRH RGB image
4. Saves a 2-channel numpy array (H, W, 2) where channel 0 = CH2, channel 1 = CH3

The output directory mirrors data/slides/ structure so the same annotation
files can be used for patch extraction.

Usage:
    python build_ch2ch3_slides.py \
        --pbx_dir ../../data/PBX \
        --annotation_dir ../../data/annotations \
        --output_dir ../../data/slides_ch
"""

import argparse
import os
import re
import sys
import glob
import numpy as np
import pydicom


def parse_annotation_to_pbx_path(ann_filename, pbx_root):
    """
    Map an annotation filename to a PBX scan directory.

    Annotation names like:
        PBX100.L1#2 2A.dcm.txt  →  PBX/PBX100/<uid>/L1/L1#2/2A/
        PBX107. L1#2 4A.dcm.txt →  PBX/PBX107/<uid>/L1/L1#2/4A/
        PBX141.L2#1.dcm.txt     →  PBX/PBX141/<uid>/L2/L2#1/  (single scan)

    Returns the path to the scan directory, or None.
    """
    stem = ann_filename
    if stem.endswith(".txt"):
        stem = stem[:-4]
    if stem.endswith(".dcm"):
        stem = stem[:-4]

    # Extract patient ID
    m = re.match(r"(PBX\d+)", stem, re.IGNORECASE)
    if not m:
        return None
    patient = m.group(1).upper()

    # Extract layer and scan info
    # Handle patterns like:
    #   PBX100.L1#2 2A    →  layer=L1, series=#2, scan=2A
    #   PBX107. L1#2 4A   →  layer=L1, series=#2, scan=4A (note extra space)
    #   PBX141.L2#1       →  layer=L2, series=#1, scan=None
    #   PBX107.L1#2 107 3A →  layer=L1, series=#2, scan=3A (extra number)
    rest = stem[len(patient):]
    rest = rest.lstrip(". ")

    # Match layer pattern: L<n>#<n>
    layer_match = re.match(r"(L\d+)#(\d+)\s*(.*)", rest)
    if not layer_match:
        return None

    layer = layer_match.group(1)        # e.g., L1
    series_num = layer_match.group(2)   # e.g., 2
    scan_part = layer_match.group(3).strip()  # e.g., "2A" or "107 3A" or ""

    # For scan_part like "107 3A", the actual scan is the last token
    if scan_part:
        tokens = scan_part.split()
        scan_id = tokens[-1]  # Take last token (e.g., "3A" from "107 3A")
    else:
        scan_id = None

    # Find the PBX patient directory
    patient_dir = os.path.join(pbx_root, patient)
    if not os.path.isdir(patient_dir):
        return None

    # There should be one UID subdirectory
    uid_dirs = [d for d in os.listdir(patient_dir)
                if os.path.isdir(os.path.join(patient_dir, d))]
    if not uid_dirs:
        return None
    uid_dir = uid_dirs[0]

    # Build the path
    series_dir = os.path.join(
        patient_dir, uid_dir, layer, f"{layer}#{series_num}"
    )
    if not os.path.isdir(series_dir):
        return None

    if scan_id:
        scan_dir = os.path.join(series_dir, scan_id)
        if os.path.isdir(scan_dir):
            return scan_dir
        # Try finding with case-insensitive match
        for d in os.listdir(series_dir):
            if d.upper() == scan_id.upper() and os.path.isdir(
                os.path.join(series_dir, d)
            ):
                return os.path.join(series_dir, d)
        return None
    else:
        # Single scan — the series_dir itself contains the DICOM files
        # or there might be subdirectories
        dcm_files = glob.glob(os.path.join(series_dir, "*.dcm"))
        if dcm_files:
            return series_dir
        # Check subdirectories
        subdirs = [d for d in os.listdir(series_dir)
                   if os.path.isdir(os.path.join(series_dir, d))]
        if len(subdirs) == 1:
            return os.path.join(series_dir, subdirs[0])
        return None


def parse_dicom_series(scan_dir):
    """
    Parse a DICOM series directory to categorize images.

    Returns dict with keys:
        main_files: list of main stitched image files (sorted by index)
        af_files: autofocus image files
        raw_files: raw strip image files (sorted by index)
        macro_files: macroscopic image files
        protocol: protocol string
        image_type: 'SRH' or 'CARS'
        n_strips: number of strips
        main_shape: (rows, cols) of main image
        raw_shape: (rows, cols) of raw strips
    """
    dcm_files = glob.glob(os.path.join(scan_dir, "*.dcm"))
    if len(dcm_files) < 4:
        return None

    # Read metadata for all files
    file_info = []
    for fp in dcm_files:
        ds = pydicom.dcmread(fp, stop_before_pixels=True)
        basename = os.path.basename(fp)
        idx_match = re.search(r"img\d+_(\d+)_", basename)
        idx = int(idx_match.group(1)) if idx_match else 0
        file_info.append({
            "path": fp,
            "index": idx,
            "rows": ds.Rows,
            "cols": ds.Columns,
            "spp": ds.SamplesPerPixel,
            "protocol": getattr(ds, "ProtocolName", ""),
        })

    file_info.sort(key=lambda x: x["index"])

    # Categorize by the C++ logic
    main_height = file_info[0]["rows"]
    main_width = file_info[0]["cols"]

    n_main = 0
    for fi in file_info:
        if fi["rows"] == main_height and fi["cols"] == main_width:
            n_main += 1
        else:
            break

    af_height = file_info[n_main]["rows"] if n_main < len(file_info) else 0
    af_width = file_info[n_main]["cols"] if n_main < len(file_info) else 0
    n_af = 0
    for fi in file_info[n_main:]:
        if fi["rows"] == af_height and fi["cols"] == af_width:
            n_af += 1
        else:
            break

    n_macro = 0
    if file_info[-1]["cols"] < 700:
        n_macro += 1
    if len(file_info) > 1 and file_info[-2]["cols"] < 700:
        n_macro += 1

    n_raw = len(file_info) - n_main - n_af - n_macro

    # Determine protocol type
    protocol = file_info[0]["protocol"]
    if "CARS" in protocol:
        image_type = "CARS"
        raw_per_strip = 6
    elif "CS #" in protocol or "CS#" in protocol:
        image_type = "SRH"
        raw_per_strip = 2
    else:
        # Fallback: if n_main == 1, assume SRH
        image_type = "SRH"
        raw_per_strip = 2

    if n_raw == 0 or n_raw % raw_per_strip != 0:
        return None

    n_strips = n_raw // raw_per_strip

    raw_start = n_main + n_af
    raw_end = raw_start + n_raw

    return {
        "main_files": [fi["path"] for fi in file_info[:n_main]],
        "af_files": [fi["path"] for fi in file_info[n_main:n_main + n_af]],
        "raw_files": [fi["path"] for fi in file_info[raw_start:raw_end]],
        "macro_files": [fi["path"] for fi in file_info[raw_end:]],
        "protocol": protocol,
        "image_type": image_type,
        "raw_per_strip": raw_per_strip,
        "n_strips": n_strips,
        "main_shape": (main_height, main_width),
        "raw_shape": (
            file_info[raw_start]["rows"],
            file_info[raw_start]["cols"],
        ) if raw_start < len(file_info) else (0, 0),
    }


def extract_ch2_ch3_strips(series_info):
    """
    Extract CH2 (W0/HF0) and CH3 (W1/HF0) raw strip files from a parsed series.

    For SRH: each strip has [HF0@W0, HF0@W1] → ch2, ch3
    For CARS: each strip has [HF0@W0, LF1@W0, LF3@W0, HF0@W1, LF1@W1, LF3@W1]
              → ch2 at offset 0, ch3 at offset 3

    Returns:
        ch2_files: list of file paths for CH2 strips (one per strip)
        ch3_files: list of file paths for CH3 strips (one per strip)
    """
    raw_files = series_info["raw_files"]
    rps = series_info["raw_per_strip"]
    n_strips = series_info["n_strips"]
    image_type = series_info["image_type"]

    ch2_files = []
    ch3_files = []

    for strip_idx in range(n_strips):
        base_idx = strip_idx * rps
        if image_type == "SRH":
            # SRH: [HF0@W0, HF0@W1]
            ch2_files.append(raw_files[base_idx + 0])
            ch3_files.append(raw_files[base_idx + 1])
        elif image_type == "CARS":
            # CARS: [HF0@W0, LF1@W0, LF3@W0, HF0@W1, LF1@W1, LF3@W1]
            ch2_files.append(raw_files[base_idx + 0])
            ch3_files.append(raw_files[base_idx + 3])

    return ch2_files, ch3_files


def stitch_strips(strip_files, target_height, target_width):
    """
    Stitch raw strip images to match the stitched SRH image dimensions.

    The NIO instrument uses 10% overlap between strips.
    Strips are 13000 tall while the final image is 12900 tall.

    Args:
        strip_files: list of DICOM file paths (one per strip, sorted)
        target_height: height of the stitched SRH image
        target_width: width of the stitched SRH image

    Returns:
        Stitched image as numpy array (target_height, target_width), uint16
    """
    n_strips = len(strip_files)

    # Load strips
    strips = []
    for fp in strip_files:
        ds = pydicom.dcmread(fp)
        strips.append(ds.pixel_array)

    strip_h, strip_w = strips[0].shape
    # Calculate the effective width per strip from the target
    effective_w = target_width // n_strips  # e.g., 2700/3 = 900
    overlap = strip_w - effective_w  # e.g., 1000 - 900 = 100

    # Height trim
    h_trim = strip_h - target_height  # e.g., 13000 - 12900 = 100
    top_trim = h_trim // 2
    bottom_trim = h_trim - top_trim

    # Stitch: for each strip, take the non-overlapping portion
    parts = []
    for i, strip in enumerate(strips):
        # Trim height
        if bottom_trim > 0:
            trimmed = strip[top_trim:-bottom_trim, :]
        else:
            trimmed = strip[top_trim:, :]

        # Trim width (overlap)
        if i == 0:
            parts.append(trimmed[:, :effective_w])
        else:
            parts.append(trimmed[:, overlap:])

    stitched = np.concatenate(parts, axis=1)

    # Ensure exact target dimensions
    if stitched.shape[0] > target_height:
        stitched = stitched[:target_height, :]
    if stitched.shape[1] > target_width:
        stitched = stitched[:, :target_width]

    return stitched


def process_scan(ann_filename, pbx_root, output_dir):
    """
    Process a single annotated scan: extract CH2+CH3, stitch, and save.

    Returns True on success, False on failure.
    """
    scan_dir = parse_annotation_to_pbx_path(ann_filename, pbx_root)
    if scan_dir is None:
        print(f"  SKIP: Could not find PBX directory for {ann_filename}")
        return False

    series_info = parse_dicom_series(scan_dir)
    if series_info is None:
        print(f"  SKIP: Could not parse DICOM series in {scan_dir}")
        return False

    # Extract ch2/ch3 strip files
    ch2_files, ch3_files = extract_ch2_ch3_strips(series_info)
    if not ch2_files or not ch3_files:
        print(f"  SKIP: No CH2/CH3 strips found for {ann_filename}")
        return False

    target_h, target_w = series_info["main_shape"]

    # Stitch CH2 and CH3
    ch2_stitched = stitch_strips(ch2_files, target_h, target_w)
    ch3_stitched = stitch_strips(ch3_files, target_h, target_w)

    # Stack into 2-channel array (H, W, 2): channel 0=CH2, channel 1=CH3
    ch2ch3 = np.stack([ch2_stitched, ch3_stitched], axis=-1)

    # Save as numpy file in a directory matching the slides structure
    slide_stem = ann_filename
    if slide_stem.endswith(".txt"):
        slide_stem = slide_stem[:-4]  # Remove .txt → "PBX100.L1#2 2A.dcm"

    out_slide_dir = os.path.join(output_dir, slide_stem)
    os.makedirs(out_slide_dir, exist_ok=True)
    out_path = os.path.join(out_slide_dir, "ch2ch3.npy")
    np.save(out_path, ch2ch3)

    print(
        f"  OK: {ann_filename} → {ch2ch3.shape} "
        f"({series_info['image_type']}, {series_info['n_strips']} strips)"
    )
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Build stitched CH2+CH3 slides from PBX DICOM data"
    )
    parser.add_argument(
        "--pbx_dir", type=str,
        default="../../data/PBX",
        help="Path to PBX root directory",
    )
    parser.add_argument(
        "--annotation_dir", type=str,
        default="../../data/annotations",
        help="Path to annotation files directory",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="../../data/slides_ch",
        help="Output directory for stitched CH2+CH3 slides",
    )
    args = parser.parse_args()

    pbx_dir = os.path.abspath(args.pbx_dir)
    ann_dir = os.path.abspath(args.annotation_dir)
    out_dir = os.path.abspath(args.output_dir)

    # Find all annotation files
    ann_files = sorted([
        f for f in os.listdir(ann_dir)
        if f.endswith(".dcm.txt")
    ])
    print(f"Found {len(ann_files)} annotation files in {ann_dir}")
    print(f"PBX root: {pbx_dir}")
    print(f"Output: {out_dir}\n")

    os.makedirs(out_dir, exist_ok=True)

    success = 0
    failed = 0
    for ann_file in ann_files:
        print(f"Processing: {ann_file}")
        if process_scan(ann_file, pbx_dir, out_dir):
            success += 1
        else:
            failed += 1

    print(f"\nDone! Success: {success}, Failed: {failed}")


if __name__ == "__main__":
    main()
