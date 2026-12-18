# blacklight-fireants

Scripts that reproduce the runtime comparison (Fig. 4a) and the FireANTs Dice scores of
*Adaptive Riemannian optimization for multi-scale diffeomorphic matching* (Nature Communications, 2026,
doi:10.1038/s41467-026-72508-3), for the addendum.

| File | What it does |
|---|---|
| `bench.py` | FireANTs greedy and SyN, CPU or GPU: timing, and Dice with `--dice` |
| `ants_bench.py` | ANTs (ANTsPy) SyN, CPU timing |
| `utils.py` | Shared code: arguments, image pairs, per-pair log with resume, provenance, timing loop |

## Protocol

- **Pairs:** every ordered pair of subjects (MGH10 90, CUMC12 132, IBSR18 306, LPBA40 1560).
- **Timed:** only the deformable registration call (`time.perf_counter`, CUDA synchronised on GPU). Image loading,
  initialisation, the affine step and Dice are untimed.
- **Initialisation:** centre-of-mass translation for every method (untimed, `--init com`).
- **FireANTs settings:** each dataset's own script at FireANTs `3a0a6a9`
  ([MGH10](https://github.com/rohitrango/FireANTs/blob/3a0a6a90b59794db17823a3255987b532b44a525/fireants/scripts/pairwise/test_mgh10.py), [CUMC12](https://github.com/rohitrango/FireANTs/blob/3a0a6a90b59794db17823a3255987b532b44a525/fireants/scripts/pairwise/test_cumc12.py), [IBSR18](https://github.com/rohitrango/FireANTs/blob/3a0a6a90b59794db17823a3255987b532b44a525/fireants/scripts/pairwise/test_ibsr.py),
  [LPBA40](https://github.com/rohitrango/FireANTs/blob/3a0a6a90b59794db17823a3255987b532b44a525/fireants/scripts/pairwise/test_lpba40.py)), copied into `bench.py`, including iterations, CC window and smoothing. The affine step runs on GPU only, as in the
  scripts. Loss: `fusedcc` on GPU, `cc` on CPU. Other deviations from the scripts are listed at the top of `bench.py`.
- **ANTs settings:** `SyNOnly`, CC radius 3, iterations 200/100/50.
- **Threads:** 32 for every CPU method.
- **Dice:** the scripts' `evaluate` (≥ 0.5) plus `compute_metrics`, with the scripts' label lists. Reported for
  FireANTs greedy on GPU, run with settings and pairs identical to the timing run.

## Environment (October 2025 stack)

| Package | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.8.0+cu128 |
| ANTsPy (`antspyx`) | 0.6.1 |
| FireANTs | commit `3a0a6a9` (10 Oct 2025) |
| `fireants-fused-ops` | built from `fused_ops/` at the same commit, CUDA 12.8 |
| SimpleITK / NumPy | 2.2.1 / 2.3.3 |
| Every other PyPI package | latest release on or before 2025-10-10 |

Setup with [uv](https://docs.astral.sh/uv/) (Linux, CUDA 12.8 toolkit on `PATH` for the fused ops):

```bash
uv venv --python 3.11 .venv && . .venv/bin/activate
CUT=2025-10-10T00:00:00Z
printf "torch==2.8.0\nantspyx==0.6.1\n" > constraints.txt
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --exclude-newer $CUT -c constraints.txt antspyx==0.6.1 SimpleITK nibabel numpy pandas tqdm setuptools wheel ninja
uv pip install --exclude-newer $CUT -c constraints.txt "git+https://github.com/rohitrango/FireANTs@3a0a6a9"
git clone https://github.com/rohitrango/FireANTs && git -C FireANTs checkout 3a0a6a9
# set TORCH_CUDA_ARCH_LIST to your GPU, e.g. "8.9" for RTX 6000 Ada
(cd FireANTs/fused_ops && TORCH_CUDA_ARCH_LIST="8.9" uv pip install --no-build-isolation .)
python -c "import torch, ants, fireants, fireants_fused_ops; print(torch.__version__, ants.__version__)"
```

The CPU and GPU runs used identical environments. A few dependencies of PyTorch (for example `fsspec`, `networkx`,
`typing-extensions`) were installed from the PyTorch index, which has no date cut-off, so they are newer than
2025-10-10. Full lock:

<details><summary>pip freeze</summary>

```
antlr4-python3-runtime==4.9.3
antspyx==0.6.1
certifi==2025.10.5
charset-normalizer==3.4.3
contourpy==1.3.3
cycler==0.12.1
filelock==4.6.1
fonttools==4.60.1
fsspec==2026.9.0
hydra-core==1.3.2
idna==3.10
imageio==2.37.0
importlib-resources==6.5.2
jinja2==3.1.6
joblib==1.5.2
kiwisolver==1.4.9
lazy-loader==0.4
markupsafe==3.0.3
matplotlib==3.10.7
mpmath==1.3.0
networkx==3.6.1
nibabel==5.3.2
ninja==1.13.0
numpy==2.3.3
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.10.2.21
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.27.3
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvtx-cu12==12.8.90
omegaconf==2.3.0
packaging==25.0
pandas==2.3.3
patsy==1.0.1
pillow==11.3.0
pyparsing==3.2.5
python-dateutil==2.9.0.post0
pytz==2025.2
pyyaml==6.0.3
requests==2.32.5
scikit-image==0.25.2
scikit-learn==1.7.2
scipy==1.15.3
setuptools==78.1.0
simpleitk==2.2.1
six==1.17.0
statsmodels==0.14.5
sympy==1.14.0
threadpoolctl==3.6.0
tifffile==2025.10.4
torch==2.8.0+cu128
tqdm==4.67.1
triton==3.4.0
typing==3.10.0.0
typing-extensions==4.16.0
tzdata==2025.2
urllib3==2.5.0
webcolors==24.11.1
wheel==0.45.1
fireants @ git+https://github.com/rohitrango/FireANTs@3a0a6a90b59794db17823a3255987b532b44a525
fireants-fused-ops (built from FireANTs 3a0a6a9, fused_ops/)
```

</details>

**Hardware used for the reported numbers:**
- CPU: Intel Xeon (Ice Lake) virtual machines, 124 vCPUs, 32 threads per run, one run per machine at a time.
- GPU: NVIDIA RTX 6000 Ada.

## Data

Download the following to one data root `$DATA`:

| Dataset | Source | SHA-256 |
|---|---|---|
| MGH10, CUMC12 | Klein et al. 2009 archives `MGH10.tar.gz`, `CUMC12.tar.gz`, from the Wayback Machine copy of `http://www.mindboggle.info/papers/evaluation_NeuroImage2009/data/` | MGH10 `ea2852929252a817ad26bcc8f73f980f4390a3ce855200fa121bef6fcf5cbd58`, CUMC12 `df40c33c7c2d67025613f996921f6e8b79eef7103b127d2b639556335b4d3072` |
| LPBA40 | Same place: `LPBA40_rigidly_registered_pairs.tar.gz` and `LPBA40_rigidly_registered_label_pairs.tar.gz` | pairs `b3ddd5e6b77b181c9304401355cd7c68d9bb4fee4a6d04e5de3d81c4eb4d67c6`, labels `896e36634bfc3ce498414b92f2c4cba0af4ae66857f1ec10a67b2ebee1081dd9` |
| IBSR18 | NITRC `IBSR_V2.0_nifti_stripped.tgz`: https://www.nitrc.org/frs/?group_id=48 | |

Wayback URLs: `https://web.archive.org/web/<timestamp>id_/http://www.mindboggle.info/papers/evaluation_NeuroImage2009/data/<file>`
with timestamps MGH10 `20130630154035`, CUMC12 `20130630152406`, LPBA40 pairs `20130630163851`,
LPBA40 label pairs `20130630153846`.

```bash
cd $DATA
tar -xzf MGH10.tar.gz && tar -xzf CUMC12.tar.gz
mkdir -p LPBA40 IBSR18_nitrc
tar -xzf LPBA40_rigidly_registered_pairs.tar.gz -C LPBA40
tar -xzf LPBA40_rigidly_registered_label_pairs.tar.gz -C LPBA40
tar -xzf IBSR_V2.0_nifti_stripped.tgz -C IBSR18_nitrc
```

MGH10 and CUMC12 ship heads; skull-strip them into `Brains/` (head × brain mask, on the label grid):

```bash
python - "$DATA" <<'PY'
import SimpleITK as sitk, glob, os, sys
root = sys.argv[1]
for d in ["MGH10", "CUMC12"]:
    os.makedirs(f"{root}/{d}/Brains", exist_ok=True)
    for head_path in sorted(glob.glob(f"{root}/{d}/Heads/*.img")):
        sid = os.path.basename(head_path)[:-4]
        head = sitk.GetArrayFromImage(sitk.ReadImage(head_path)).astype("float32")
        mask = sitk.GetArrayFromImage(sitk.ReadImage(f"{root}/{d}/BrainMasks/{sid}.img")) > 0
        atlas = sitk.ReadImage(f"{root}/{d}/Atlases/{sid}.img")
        brain = sitk.GetImageFromArray(head * mask); brain.CopyInformation(atlas)
        sitk.WriteImage(brain, f"{root}/{d}/Brains/{sid}.nii.gz")
PY
```

Expected layout:

```
$DATA/MGH10/{Brains,Atlases}/   $DATA/CUMC12/{Brains,Atlases}/
$DATA/LPBA40/LPBA40_rigidly_registered_pairs/   $DATA/LPBA40/LPBA40_rigidly_registered_label_pairs/
$DATA/IBSR18_nitrc/IBSR_nifti_stripped/IBSR_*/   (*_ana_strip.nii.gz, *_seg_ana.nii.gz)
```

## Running on one workstation

Everything below runs on a single machine: a Linux box with at least 32 CPU cores and one CUDA GPU. Start in the
repository folder with the environment active and `DATA` set to the data root.

```bash
git rev-parse --short HEAD > HARNESS_COMMIT      # recorded in every result line
export CUDA_VISIBLE_DEVICES=0                    # the GPU to use
```

**1. GPU timing and Dice, all datasets (a few hours):**

```bash
for ds in mgh10 cumc12 ibsr18 lpba40; do
  for m in fireants_greedy fireants_syn; do
    python bench.py --dataset $ds --method $m --device cuda --data-root $DATA --out results/gpu
  done
  # Dice: FireANTs greedy, same settings and pairs as the timing run (kept separate so Dice does not slow the timing)
  python bench.py --dataset $ds --method fireants_greedy --device cuda --dice --data-root $DATA --out results/gpu_dice
done
```

**2. CPU timing, all datasets, 32 threads:**

```bash
for ds in mgh10 cumc12 ibsr18 lpba40; do
  python ants_bench.py --dataset $ds --method ants --device cpu --threads 32 --data-root $DATA --out results/cpu
  for m in fireants_greedy fireants_syn; do
    python bench.py --dataset $ds --method $m --device cpu --threads 32 --data-root $DATA --out results/cpu
  done
done
```

On one machine, the full CPU benchmark takes about 19 days: roughly 0.5 day for MGH10, 1 day for CUMC12, 3.5 days for
IBSR18 and 14 days for LPBA40, almost all of it in ANTs and FireANTs SyN.

- **Resume:** re-running a command continues where it stopped. Pairs already logged with the same inputs,
  initialisation and settings are skipped.
- **Distributed runs:** `--pair-start`, `--pair-end` and `--tag` select a block of the sorted pair list and write it to
  its own log file, so the benchmark can be submitted as blocks of jobs via Slurm or other distributed compute. The
  reported CPU numbers were produced this way.
- **Optional:** `FIG4A_STAGE_DIR` copies the inputs to local disk before timing; `FIG4A_TMP` sets the temporary folder.

**Output:** one JSON line per pair in `<out>/<dataset>__<method>__<device>[__<tag>].jsonl`. Each line holds `seconds`,
the pair, the settings (`config`), the initialisation, package versions, CPU/GPU model, thread count and the harness
commit; with `--dice`, it also holds `dice` (`mean_overlap` is the Dice score). GPU files start with one untimed
warm-up line (`"warmup": true`), which is excluded from the results.

## Results

| File | Contents |
|---|---|
| `results/time_ants_cpu.json` | ANTs, CPU (32 threads) |
| `results/time_fireants_greedy_cpu.json`, `results/time_fireants_syn_cpu.json` | FireANTs greedy / SyN, CPU (32 threads) |
| `results/time_fireants_greedy_gpu.json`, `results/time_fireants_syn_gpu.json` | FireANTs greedy / SyN, GPU |
| `results/dice_fireants_greedy_gpu.json` | FireANTs greedy Dice, GPU (same settings and pairs as the GPU timing) |

Each file holds, per dataset: the settings and initialisation, summary statistics (mean, SD, median, quartiles,
range) and every pair's value, plus the package versions and hardware. Every ordered pair of every dataset is
included. Quartiles use Python's `statistics.quantiles` (default "exclusive" method).

Notes on provenance:
- Some records were written by an earlier version of this harness (`bench.py` as one file, `utils.py` named
  `fig4a_common.py`); the settings, registration, timing and Dice code are identical. Each file's `harness_note` says so.
