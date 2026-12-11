# SRH Prostate Biopsy AI

Cancer detection and Grade Group (GG) classification on **Stimulated Raman Histology (SRH)**
images of fresh, unprocessed MRI-targeted prostate biopsies (NIO microscope, Invenio Imaging).

This work builds on Mannas et al., *J Urol* 2024: *"Stimulated Raman Histology Interpretation by
Artificial Intelligence Provides Near Real-time Pathologic Feedback for Unprocessed Prostate
Biopsies"* ([doi:10.1097/JU.0000000000003811](https://doi.org/10.1097/JU.0000000000003811)).

This repository holds **code only**. It contains no images, annotations, patient metadata,
model weights or results.

---

## Pipeline

```
 SRH strip (DICOM, ~12,900 × 2,700 px)
        │  tile 300 px, stride 150, tissue filter
        ▼
 Stage 1  UNI ViT-L/16 (MahmoodLab/UNI), fine-tuned on annotated SRH patches, then frozen
          → 1024-d embedding + P(cancer) per patch
        ▼
 Stage 2  ABMIL (gated attention) over all patches       → biopsy: cancer vs benign
        ▼
 Stage 3  ABMIL over patches with P(cancer) ≥ 0.5        → Grade Group
                                                           (binary low/high, or 5-class)
```

- Stage-1 features are extracted once and cached. All MIL training reads from that cache.
- Both MIL stages use 5-fold, patient-level, stratified cross-validation. At inference the
  5 fold models are averaged (the "ensemble").

## Results summary

The held-out test set is a consecutive cohort of 272 cores from 199 patients (136 cancer,
136 benign). We used the first core from each MRI region of interest. None of these cores
were used in training.

| Model | Cancer AUC | Acc | Sens | Spec | Grade Group |
|---|---|---|---|---|---|
| 3-stage, final model (WCE 2026) | 0.926 | 89.7% | 84.6% | 94.9% | 5-class: weighted κ 0.639, exact 56.6%, ±1 GG 87.5% |
| 3-stage v2, 5-fold ensemble | **0.938** | **91.9%** | **89.7%** | 94.1% | binary low/high: acc 86.0%, high-grade sens 76.3% |

Cross-validation on pathologist-annotated slides (209 slides, 138 patients), mean ± SD over 5 folds:

| Task | Metric |
|---|---|
| Stage 2 cancer/benign | AUC 0.908 ± 0.036 |
| Stage 3 binary low/high GG | AUC 0.934 ± 0.075, acc 0.845 ± 0.103 |
| Stage 3 5-class GG | exact 0.662 ± 0.081, ±1 GG 0.803 ± 0.106, macro-F1 0.498 ± 0.116 |
| Patch tumour/normal (Stage 1) | AUC 0.913 ± 0.026 |

5-class GG performance is limited by the number of annotated GG3 and GG4 slides. More
annotations are the most direct way to improve it.

---

## Repository layout

```
.
├── scripts/pipeline/
│   ├── run_pipeline.sh            3-stage pipeline: feature extraction, CV, final model, test eval
│   ├── run_annot_pipeline_cv.sh   CV on annotated slides (Stage 2 + Stage 3 + patch-level)
│   └── run_annot_gg_cv.sh         Stage-3-only 5-class GG CV on annotated slides
├── code/
│   ├── foundation/
│   │   ├── foundation_models.py   backbone wrappers (UNI and others)
│   │   ├── mil_model.py           ABMIL and other MIL heads, CORAL ordinal loss
│   │   ├── train.py               Stage 1: fine-tune the backbone on annotated patches
│   │   ├── train_pipeline.py      Stages 2–3: feature extraction, CV, final training
│   │   ├── train_annot_*.py       annotation-based CV trainers
│   │   └── config.py, dataset.py
│   └── cnn/                       shared helpers: config, patch dataset/extraction, utils
├── tools/
│   ├── build_metadata.py          builds per-core clinical/pathology metadata CSV
│   ├── build_raman_annot_dataset.py  matches QuPath annotations to slides, builds feature bags
│   ├── build_ch2ch3_slides.py     DICOM series parsing / slide assembly
│   ├── evaluate_pipeline_test.py  held-out test evaluation (single model or CV ensemble)
│   └── generate_attention_viz.py  attention heatmaps for Stage 2 / Stage 3
├── environment.yml                conda environment (loose pins)
└── environment.lock.yml           exact versions used for the reported results
```

## Setup

The scripts expect this repo to be cloned as `srh_pipeline/` inside a project directory
(`REPO_ROOT`) that holds the data. You can set `PIPE_ROOT` to use a different clone location.

```
$REPO_ROOT/
├── srh_pipeline/          ← this repo
├── data/
│   ├── PBX/               raw SRH DICOM: PBX<n>/<studyUID>/L<k>/L<k>#<s>/<core>/*.dcm
│   │   └── 0_metadata/    clinical/pathology CSVs (per-core metadata, test-cohort list)
│   ├── slides/            annotated slides (DICOM)
│   └── annotations/       QuPath polygon exports (.txt) and new_Raman_annotation/ (.qpdata)
├── patches/               extracted training patches (created by step 1 below)
├── results/               created by the scripts
└── logs/                  SLURM logs
```

```bash
# Environment
conda env create -f environment.yml      # or environment.lock.yml for exact versions
conda activate srh
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"   # avoids CXXABI errors on some GPU nodes

# Hugging Face token with access to the gated UNI model (request access at huggingface.co/MahmoodLab/UNI)
export HF_TOKEN=hf_...                   # never commit it

export REPO_ROOT=/path/to/project        # required by all scripts
export CONDA_ENV=srh                     # env name or path (default: srh)
```

The scripts are SLURM batch files, but you can also run them with `bash`. `#SBATCH` partition
and resource lines are cluster-specific, so adjust them for your cluster. Logs go to `logs/`
relative to the directory you submit from. Run `cd $REPO_ROOT && mkdir -p logs` first, or
override with `sbatch -o … -e …`.

## Running

**1. Extract annotated training patches**

```bash
cd $REPO_ROOT/srh_pipeline/code/cnn
python dataset.py --data_root $REPO_ROOT/data --slide_root $REPO_ROOT/data/slides \
  --annotation_dir $REPO_ROOT/data/annotations --output_dir $REPO_ROOT/patches
```

**2. Stage 1: fine-tune UNI on patches**

```bash
cd $REPO_ROOT/srh_pipeline/code/foundation
python train.py --prepared_dir $REPO_ROOT/patches \
  --output_dir $REPO_ROOT/results/03_foundation_bench/foundation_uni_full \
  --model uni --mode full_fine_tune --epochs 30 --batch_size 16 --lr 1e-5
```

The pipeline scripts read the backbone from
`results/03_foundation_bench/foundation_uni_full/best_model.pth`.

**3. Stages 2–3: 3-stage pipeline** (select phases with `PHASE`)

```bash
cd $REPO_ROOT
PHASE=extract sbatch srh_pipeline/scripts/pipeline/run_pipeline.sh            # cache Stage-1 features
PHASE=cv_v2 sbatch srh_pipeline/scripts/pipeline/run_pipeline.sh              # 5-fold CV, binary GG
PHASE=test_v2_ensemble sbatch srh_pipeline/scripts/pipeline/run_pipeline.sh   # held-out test, CV ensemble
```

Phases include `extract | cv | final | test` (baseline), `cv_v2 | final_v2 | test_v2 |
test_v2_ensemble` (binary GG), `cv_v2_5class | test_v2_5class`, `cv_ordinal |
test_ordinal_ensemble` and `attention_viz`. `run_pipeline.sh` has the full list in its header.

**4. Annotation-based CV** (after adding new annotations)

1. Put QuPath `.qpdata` files in `data/annotations/new_Raman_annotation/<folder whose name contains "GG<n>">/`.
   The builder reads the GG label from the folder name.
2. Dry-run the builder and check its slide-matching report:
   `cd srh_pipeline/tools && python build_raman_annot_dataset.py`
3. Run the full annotation CV. Write to a new `OUT_DIR` to keep earlier results:

```bash
PHASE=all OUT_DIR=$REPO_ROOT/results/04_mil_pipeline/pipeline_annot_full_cv_v2 \
  sbatch srh_pipeline/scripts/pipeline/run_annot_pipeline_cv.sh
```

## Notes

- Use `grade_group_num` (1–5, empty = benign) from the per-core metadata as the GG target, and
  `core_id` (the DICOM leaf folder, e.g. `1A`) to join metadata to a scan.
- The `--tumor_classifier` options in `train_pipeline.py` / `evaluate_pipeline_test.py` belong to
  an experimental soft-label module that is not part of this release. Leave them unset.

## Citation

```bibtex
@article{mannas2024srh,
  title   = {Stimulated Raman Histology Interpretation by Artificial Intelligence Provides
             Near Real-time Pathologic Feedback for Unprocessed Prostate Biopsies},
  author  = {Mannas, Miles P and others},
  journal = {The Journal of Urology},
  year    = {2024},
  doi     = {10.1097/JU.0000000000003811}
}
```
