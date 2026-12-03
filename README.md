# Marangoni cross-film transport

Research code and data for *Thinning-induced recovery of cross-film transport in inertial Marangoni-driven liquid sheets* by Liangcai Zeng, Guozhu Jia, Fenghai Liu, Cong Xu and Zhaorong Zhou.

This repository reproduces the eleven main figures, six supplementary figures and graphical abstract of the Word submission. It also contains the simulation fields, numerical checks and experimental analysis used to interpret those figures. The [figure guide](docs/figures.md) traces individual panels to scripts and data. The [verification record](docs/verification.md) reports which calculations were rerun.

The [submission record](docs/submission_record.md) identifies the current Word files by SHA-256 and points to the numerical evidence used in the revised text.

## Install

Use Python 3.11. The release was checked with Python 3.11.9 on 64-bit Windows. Run commands from the repository root. On Windows PowerShell, create and activate an environment with:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

```sh
python -m pip install -r requirements.txt
python tests/verify_evidence.py
```

The integrity check uses only the Python standard library and can also run before installation. Installing packages requires network access unless the dependencies are available locally.

## Reproduce the paper

The following commands work offline after installation. They write new files under `_reproduced_outputs/`. The last command compares the results to the archived data.

```sh
python tests/verify_symbolic.py
python tests/run_spectral_checks.py
python scripts/replay_profiles.py
python scripts/run_paired_baseline.py --recompute-l6 --out-csv _reproduced_outputs/paired.csv --out-json _reproduced_outputs/paired.json
python scripts/rebuild_figures.py
python tests/compare_outputs.py
```

To reproduce the figures alone, run `python scripts/rebuild_figures.py`, then `python tests/compare_outputs.py --figures-only`. Figure 1 traces the sheet simulation and model tests. The single-scene graphical abstract presents core and front concentrations on a cutaway of the simulated sheet. Open the resulting PDFs in `_reproduced_outputs/figures/PDF/`. Each figure also has an editable diagram in `_reproduced_outputs/figures/drawio/`. The submission copies are in [figures/reference](figures/reference) and [figures/editable](figures/editable). In diagrams.net, choose **File → Open From → Device** to open a `.drawio` file. Change the Python plotting script to update a scientific series and rebuild it. Displayed lettering can vary across platforms with font availability. The figure scripts use Times New Roman and Arial where available, with STIX and DejaVu fallbacks.

## Reanalyse the experimental trajectories

All figure builds use the bundled derived results. To repeat the fits, obtain `PRL_2026_dataset_final.zip` from the Princeton Data Commons record accompanying Eshima et al. Place the original ZIP at `data/raw/PRL_2026_dataset_final.zip`, or set `JFM_EXPERIMENT_ZIP` to its full path. The archive contains trajectory annotations for 630 videos across 21 conditions. Consult the original repository for its file-specific terms. [Dataset](https://doi.org/10.34770/pk7y-9v87) · [Experimental paper](https://doi.org/10.1103/rbyz-h78n)

Expected ZIP size is 82,371,587 bytes. Its SHA-256 digest is `89cb47317eb655a4bdc997acd326f4ff7b30a019f538889f0c620b9163fab261`.

```sh
python scripts/experimental/reanalyse_630.py
python scripts/experimental/paired_cv.py
python tests/compare_outputs.py --experiment
```

The first script estimates spreading exponents, bootstrap intervals and model errors. The second compares models on the same grouped folds and repeats the chain-length and concentration holdouts. The comparison with `--experiment` also checks experimental results and should follow the offline commands above.

## Data and citation

| Location | Contents |
| --- | --- |
| `src/solver/`, `configs/` | Transport and hydrodynamic solvers and 27 frozen simulation configurations |
| [Campaign index](data/campaign_index.csv) | Original paths, current paths, byte lengths and SHA-256 values for all 188 historical HDF5 entries. Two entries share the same content, so 187 distinct files represent the inventory. |
| [Profile pairs](data/profile_replay/pairs.csv) | 11 shear/plug-flow comparisons linked to the original histories and 19 full-profile replay files |
| `data/upstream_derived/`, `data/derived/`, `data/verification/`, `data/reduced_order_L6/` | Derived results used in the manuscript, including [Table 4](data/derived/manuscript_table4.csv) and [Table S7(a)](data/derived/manuscript_table_s7a.csv) |
| `reproduction_reports/`, `docs/environment_freeze.txt` | Historical comparison outputs and original numerical environment |
| [SHA256SUMS.csv](SHA256SUMS.csv) | Checksums for release files, excluding the manifest itself |

Please use [CITATION.cff](CITATION.cff) to cite this work and cite the original dataset when using the experimental annotations. The authors have yet to specify a public licence for their own code.

## 中文快速入口

只看投稿版图片，可打开 [17 幅参考图及图文摘要](figures/reference)。如需重绘，在本目录按上文建立 Python 3.11 环境并安装依赖，再运行 `python scripts/rebuild_figures.py`。所有图都由代码绘制，PDF 和可在 draw.io 中编辑的源文件分别输出到 `_reproduced_outputs/figures/PDF/` 和 `_reproduced_outputs/figures/drawio/`。

若需核对论文数值，按 **Reproduce the paper** 的顺序运行。重绘所有插图只需包内数据；从 630 份视频轨迹标注重新拟合实验结果时，再下载上文的普林斯顿原始数据。各图采用的模拟场、数据表和脚本见[逐图索引](docs/figures.md)。
