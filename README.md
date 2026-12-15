# YOLO-CCM

Official implementation of **YOLO-CCM: A Road Crack Detection Method Based on Multi-scale Features and Context Information**.

YOLO-CCM is a lightweight detector built on YOLOv8n for pavement crack detection. It introduces three components:

| Component | Role | Where it is used |
|---|---|---|
| **C2f_EMSC** | channel split + four parallel branches (1×1, 3×3, 5×5, 7×7) on `C/8` channel groups | replaces part of the C2f blocks in the backbone and the neck |
| **CGBlock** | local + dilated + global context, gated and added residually | replaces the last C2f block of the P4 and P5 stages |
| **MSFD** | cross-scale alignment by upsampling, fused by depthwise separable conv, then decoupled cls/reg branches | replaces the three detection heads |

The code is research-grade: it trains the models, evaluates them, and regenerates every table and figure in the paper.

---

## Reported results

Evaluated on the Japan subset of GRDDC2020 and the China subset of RDD2022, four damage categories (D00, D10, D20, D40), 100 epochs, three seeds.

| Model | GRDDC2020 mAP@0.5 | RDD2022 mAP@0.5 | Params (M) | GFLOPs |
|---|---|---|---|---|
| YOLOv8n (baseline) | 50.7 | 87.4 | 2.69 | 6.95 |
| **YOLO-CCM** | **58.7** | **89.1** | **1.63** | **5.05** |

On GRDDC2020 YOLO-CCM is the most accurate of the seven detectors compared; on RDD2022 it matches the strongest baselines within seed variation at 37% fewer parameters.

---

## Repository layout

```
cfg/                model definitions (one YAML per ablation variant)
src/
  ccm_modules.py        EMSC, C2f_EMSC, CGBlock, MSFDHead
  patch_ultralytics.py  registers the custom modules into Ultralytics' parse_model
  train.py              train one variant with a fixed protocol (supports --resume)
  run_matrix.py         run a list of jobs described by a JSON plan
  prepare_datasets.py   build clip-based (sequence) splits from the raw archives
  prepare_rdd2022_yolo.py
  eval_report.py        per-run metrics -> results/tables
  collect_results.py    aggregate runs into tables
  final_tables.py       paper tables
  eval_cross.py         cross-dataset evaluation with class mapping
  benchmark.py          parameters, GFLOPs, latency, FPS
  make_figures.py       qualitative figures (--which 7/8/9/10)
  dataset_figures.py    dataset statistics figure
  gradcam.py            Grad-CAM++ heat maps
  export_config.py      layer-by-layer configuration and parameter export
  make_cfgs.py          generate the variant YAMLs
plans/              JSON job lists consumed by run_matrix.py
results/            per-seed training and evaluation logs (CSV, 60 runs)
splits/             sequence-level split lists (train/val/test) and manifests
scripts/            data sanity checks, monitoring helpers
requirements.txt
```

---

## Requirements

- Python 3.11
- Ultralytics **8.1.34** — the version used for all experiments in the paper. `MSFDHead.forward` fuses the scales and then delegates to the parent `Detect` class, so the decoding path always comes from the installed release; 8.3.x has also been exercised during development.

```bash
pip install -r requirements.txt
```

---

## Data

Place the raw archives under `data/_raw/`:

| Dataset | Archive | Used subset |
|---|---|---|
| GRDDC2020 / RDD2020 | `GRDDC2020_train.tar.gz` | Japan |
| RDD2022 | `RDD2022.zip` | China (Drone + MotorBike) |
| SVRDD | `SVRDD_YOLO.zip` | all (unseen target domain) |

Download links are given in the Data availability statement of the paper.

### Build the splits

Splits are made at the level of **capture sequences** (clips), not individual frames, because consecutive dashcam frames are near-duplicates.

```bash
# GRDDC2020 (Japan), 7:2:1, four damage categories
python src/prepare_datasets.py rdd2020 --country japan --ratio 7:2:1 --clip 10 --seed 42

# RDD2022 (China), 8:1:1
python src/prepare_datasets.py rdd2022 --ratio 8:1:1 --clip 10 --seed 42

# SVRDD (already YOLO format)
python src/prepare_datasets.py svrdd

# optional sanity check
python scripts/check_data.py --dataset grddc
```

Each dataset directory receives `images/`, `labels/`, a `<name>.yaml` and a `manifest.json` recording the clip count, the seed and the per-split image and instance counts.

> **Classes.** The evaluation covers the four damage categories `D00`, `D10`, `D20`, `D40`. The non-distress annotations of the Japan subset (`D43` white-line blur, `D44` crosswalk blur, `D50` manhole cover) are excluded from training and evaluation; images that contain only those categories are kept as negative samples.

---

## Training

A single run:

```bash
python src/train.py \
  --cfg cfg/yolov8n-ccm.yaml \
  --data data/grddc2020/grddc2020.yaml \
  --seed 0 --name ccm_grddc_s0
```

`train.py` accepts `--epochs` (default 100), `--batch` (16), `--imgsz` (640), `--device`, `--workers`, `--cache`. Training can be resumed with `--name <run> --resume`.

A whole ablation in one go:

```bash
python src/run_matrix.py --plan plans/phase1_ablation_grddc.json
python src/run_matrix.py --plan plans/phase1_ablation_grddc.json --dry-run   # inspect first
```

The plans under `plans/` reproduce the ablation, the modern baselines and the seed runs. Runs are written to `runs/<name>/` in the usual Ultralytics layout.

Available configurations in `cfg/`:

```
yolov8n-base.yaml   baseline (no modification)
yolov8n-c.yaml      + C2f_EMSC
yolov8n-cg.yaml     + CGBlock
yolov8n-m.yaml      + MSFD
yolov8n-cc.yaml     + C2f_EMSC + CGBlock
yolov8n-cm.yaml     + C2f_EMSC + MSFD
yolov8n-cgm.yaml    + CGBlock + MSFD
yolov8n-ccm.yaml    + all three  (YOLO-CCM)
yolov8n-w19/w20/w28/w32.yaml   width variants used for tuning
```

---

## Evaluation

```bash
# accuracy of every finished run -> results/tables
python src/eval_report.py

# paper tables
python src/final_tables.py

# parameters, GFLOPs, latency and FPS
python src/benchmark.py --weights runs/ccm_grddc_s0/weights/best.pt --iters 500

# cross-dataset transfer (RDD2022 -> SVRDD)
python src/eval_cross.py \
  --weights runs/ccm_rdd2022_s0/weights/best.pt \
  --src data/svrdd --map mapping.json --name ccm_to_svrdd
```

---

## Figures

```bash
python src/dataset_figures.py                 # class frequency + box-size histogram
python src/make_figures.py --which 7           # qualitative comparison on GRDDC2020
python src/make_figures.py --which 8           # qualitative comparison on RDD2022
python src/make_figures.py --which 9           # training curves
python src/make_figures.py --which 10          # Grad-CAM++
```

`export_config.py` writes the layer-by-layer configuration and the parameter breakdown used in the tables.

---

## Released logs and splits

`results/` holds the per-epoch training log of every run in the paper (60 CSV files:
8 ablation variants and 6 baselines, on both datasets, seeds 0/1/2). Each file is the
Ultralytics `results.csv`, one row per epoch, with the loss terms and the validation
metrics.

`splits/` holds the sequence-level split lists (`<dataset>_train.txt`,
`<dataset>_val.txt`, `<dataset>_test.txt`, one image file name per line).

## Reproducing the reported numbers

```bash
python src/prepare_datasets.py rdd2020 --country japan --ratio 7:2:1 --clip 10 --seed 42
python src/prepare_datasets.py rdd2022 --ratio 8:1:1 --clip 10 --seed 42

python src/run_matrix.py --plan plans/phase1_ablation_grddc.json   # ablation, GRDDC, seed 0
python src/run_matrix.py --plan plans/run_seeds.json               # seeds 1 and 2
python src/run_matrix.py --plan plans/phase2_baselines_grddc.json  # modern baselines, GRDDC

python src/collect_results.py
python src/final_tables.py
```

All accuracy figures in the paper are means over three seeds (0, 1, 2) and are reported with the standard deviation over those runs.

---

## Notes

- **Weights are not distributed with this repository.** Everything reported in the paper is regenerated from the `runs/` directories that the training commands above produce. `.gitignore` excludes `runs/`, `data/`, `*.pt` and `results/` to keep the repository small.
- `patch_ultralytics.py` rewrites `ultralytics.nn.tasks.parse_model` from its own source so that the custom blocks receive the same channel/width handling as the built-in ones. **If `parse_model` changes upstream, this script fails loudly instead of producing a wrong model**, which is why the Ultralytics version is pinned in `requirements.txt`.
- A few Windows-specific workarounds live in `train.py` (data-loader worker count, `torch.multiprocessing` sharing strategy, disabling W&B). They are harmless on Linux and can be removed.
- Results are reported for a 640×640 input and a single NVIDIA RTX 3090.

---

## Citation

```bibtex
@article{zeng2026yoloccm,
  title   = {YOLO-CCM: A Road Crack Detection Method Based on Multi-scale Features and Context Information},
  author  = {Zeng, Xue and Sun, Qi and Fang, Shenghong and Lin, Fubin},
  journal = {Scientific Reports},
  year    = {2026}
}
```

---

## Contact

Xue Zeng — corresponding.zengxue_km@126.com
School of Software, Yunnan University, Kunming, China

## License

Released for academic and research use. Please cite the paper if you use this code.
