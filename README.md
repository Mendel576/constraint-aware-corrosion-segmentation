# Constraint-Aware Selection of Deep Learning Architectures for Maritime Corrosion Inspection

Code, configuration, data splits and per-run results supporting the article

> Espinoza, J., Orrego, R., Medel, A., Verdugo, I. and Garcés, H. O. *Constraint-Aware Selection of Deep Learning Architectures for Maritime Corrosion Inspection: A Multi-Criteria Decision Framework.* Manuscript submitted for publication.

The study formulates architecture selection as a constraint-aware multi-criteria decision. Six segmentation architectures (U-Net, U-Net-R34, DeepLabV3, FPN, Mask R-CNN, YOLOv8n-seg) are trained on three maritime corrosion datasets (66 training runs), measured under one protocol (pooled IoU, end-to-end 95th-percentile latency, NVML training energy and CO2e), screened against engineering requirement profiles, and ranked with weighted sum, lexicographic order and TOPSIS. The robustness of each decision is evaluated through the probability of feasibility across seeds, random preference weights, threshold sweeps and cross-domain transfer.

## Repository structure

```
code/                         experiment and decision-analysis code (Python)
  config.yaml                 all settings: datasets, models, training, latency protocol, requirement profiles
  pipeline.py                 main pipeline: grouping, training, measurement, cross-domain, robustness, analysis
  decision_analysis.py        feasibility, aggregation rules, probability of feasibility, weight sensitivity, transfer
  make_liaci_groups.py        near-duplicate grouping of LIACi video frames (leak-free splits)
  make_qualitative_figure.py  prediction examples (Figure 2); requires datasets and trained weights
  run_full_pipeline.py        complete run from scratch including Grad-CAM panels
  requirements.txt
results/                      results reported in the article
  model_summary.csv           replicate-mean indicators per dataset and architecture
  efficiency.csv              per-run latency, energy, emissions and training time
  metrics_all.csv             per-image metrics of every run
  training_history.csv        per-epoch training and validation loss
  dataset_statistics.csv      images, corrosion-free share, corroded area and regions per dataset
  split_integrity_check.csv   LIACi groups shared between splits (0 in every run)
  liaci_groups.csv            LIACi near-duplicate groups (threshold 0.8125, 1,562 groups)
  environment.json            software and hardware used
  runs/<dataset>_<model>_<replicate>/
                              splits.csv, latency_raw.csv, metrics.csv, history.csv, summary.json
  analysis/                   Friedman, Wilcoxon-Holm, bootstrap confidence intervals
  reports/                    Pareto sets, profile selections, threshold sweeps
  reports/decision/           rule agreement, probability of feasibility, weight sensitivity, stability, transfer
  cross_domain/               models applied to other datasets without retraining
  robustness/                 image-corruption results
figures/                      figures of the article and make_figures.py to regenerate them
```

## Datasets (not included)

Download each dataset from its provider and place it under `datasets/` in the repository root, with the folder names used in `code/config.yaml`:

| Dataset | Source | Folder |
|---|---|---|
| Instance-Corrosion v2 | Roboflow Universe, https://universe.roboflow.com/cawilcorrosionsegmentation/instance-corrosion/dataset/2 (YOLO format) | `datasets/instance_corrosion_v2` |
| LIACi | Waszak et al. (2023), IEEE Journal of Oceanic Engineering, doi:10.1109/JOE.2022.3219129 | `datasets/LIACi` |
| MaVeCoDD | Chliveros et al. (2021), Mendeley Data, doi:10.17632/ry392rp8cj.1 | `datasets/MaVeCoDD_clean` |

The exact images of every training, validation and test split are listed in `results/runs/*/splits.csv`.

## Reproducing the results

Environment used: one NVIDIA A100-SXM4-40GB (Google Colab Pro), Python 3.13, PyTorch 2.14.1, torchvision 0.29.1, Ultralytics 8.4.239, CUDA 13.0.

All commands are run from the repository root:

```bash
pip install -r code/requirements.txt

# statistics and decision analysis from the published per-run files (CPU, no datasets needed)
python code/pipeline.py --config code/config.yaml --stages analysis

# regenerate the figures of the article (CPU)
python figures/make_figures.py results

# full experiment: grouping, training, measurement, cross-domain, robustness, analysis (GPU, about 10 GPU-hours)
python code/pipeline.py --config code/config.yaml
```

Running the analysis stage on the published files reproduces the statistical, Pareto, profile and decision outputs in `results/` exactly. Steps after measurement run on the stored files, so thresholds, weights and decision rules can be changed in the `scenarios` section of `code/config.yaml` without retraining.

Trained weights are not included because of their size.

## Notes

- Emissions use 320 g CO2e/kWh and PUE 1.0; both scale all architectures equally and do not change the decisions.
- Latency was measured on a data-centre GPU; absolute values on embedded hardware will differ.
- The Roboflow page of Instance-Corrosion v2 lists 202 validation images; the export used in the study contained 203.

## Citation

If you use this code or these results, please cite the article above (full reference to be added upon publication) or use the metadata in `CITATION.cff`.

## License

Code is released under the MIT License (see `LICENSE`). The datasets keep the licenses of their providers.
