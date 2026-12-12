# Unified Residual Unlearning for Bundle Recommendation

URU implements residual unlearning for bundle recommendation with the BGCN and MultiCBR backbones. The training, checkpoint saving, and evaluation workflow was tested on MealRec+H, Youshu, and NetEase. The repository contains the code, configuration, and instructions to run these workflows.

## Environment

The tested environment is Linux, Python 3.11, PyTorch 2.0.1 with CUDA 11.8, and NumPy 1.26.4. Use a dedicated Python environment.

```sh
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Data and dependencies

From the repository root, prepare MealRec+H and the BGCN metric dependency.

```sh
python scripts/prepare_mealrec.py
python scripts/setup_bgcn_metric.py
```

For offline setup, save the [MealRec+H source files](https://github.com/WUT-IDEA/MealRecPlus/tree/8bd7d7d7effb505be4a7d2074b28abad802fe0f7/MealRec%2B/MealRec%2BH) and the [BGCN metric module](https://github.com/cjx0525/BGCN/blob/a81cbd803ac64e8afb071150308cb7250219f3a0/metric.py) on a connected machine. Pass `--source-dir /path/to/MealRec+H` to the first script and `--source /path/to/metric.py` to the second.

For Youshu and NetEase, use the corresponding folders from the [MultiCBR dataset release](https://github.com/HappyPointer/MultiCBR/tree/744cec8e22f193631d8bdd84050f00edf6f11184/datasets). Place each folder under `datasets/` with its original name. The loaders use the following files.

```text
datasets/<dataset>/
  <dataset>_data_size.txt
  user_bundle_train.txt
  user_bundle_tune.txt
  user_bundle_test.txt
  user_item.txt
  bundle_item.txt
```

## Run a one-epoch check

Set `dataset` to `MealRec+H`, `Youshu`, or `NetEase`. Generate the forget and retain arrays for both backbones from the repository root. The generator uses seed 2026 and the example selects 50 bundles.

```sh
dataset='MealRec+H'
python scripts/generate_normal_unlearn.py --dataset "$dataset" --num_bundles 50 --output-dir BGCN/unlearn_data
python scripts/generate_normal_unlearn.py --dataset "$dataset" --num_bundles 50 --output-dir MultiCBR/unlearn_data
```

Each backbone is run from its own directory. The examples use a fresh working copy with no existing checkpoints. The checkpoint paths shown below correspond to the MealRec+H example.

```sh
(
  cd BGCN || exit
  python main.py --dataset "$dataset" --mode clean --epochs 1 &&
  python main.py --dataset "$dataset" --mode oracle --epochs 1 &&
  python run_bgcn.py --dataset "$dataset" --epochs 1 &&
  python eval_bgcn.py --dataset "$dataset" --filter_ckpt "final_weights/MealRec+H/BGCN_URU_FULL_seed2026_ep1.pth"
)
```

```sh
(
  cd MultiCBR || exit
  python train.py --dataset "$dataset" --mode clean --epochs 1 &&
  python train.py --dataset "$dataset" --mode oracle --epochs 1 &&
  python run_multicbr.py --dataset "$dataset" --epochs 1 &&
  python eval_multicbr.py --dataset "$dataset" --filter_ckpt "final_weights/MealRec+H_rank0.7_rep0.1/MultiCBR_URU_FULL_seed2026_ep1.pth"
)
```

For Youshu or NetEase, replace the sample filter path with the path printed by the run. The evaluator writes a CSV with Recall@20, Target Rank, and MIA metrics.

## Training and comparison scripts

Remove `--epochs 1` from the training commands to run the configured schedules. Both backbone directories contain `run_grapheraser.py`, `run_gnndelete.py`, `run_ifru.py`, and `run_etr.py`. Run each from its backbone directory and pass `--dataset` with the same dataset name. The default evaluator reads each method's configured checkpoint under `final_weights/`. Use `--filter_ckpt` to evaluate one selected URU checkpoint and `pareto_eval.py` to compare candidate URU checkpoints.

The MultiCBR runner exposes architecture ablations through `--ablation wo_forget`, `--ablation wo_graph`, and `--ablation wo_gate`.

## Upstream sources

The backbone implementations are based on [BGCN](https://github.com/cjx0525/BGCN) and [MultiCBR](https://github.com/HappyPointer/MultiCBR). The MealRec+H source is [MealRecPlus](https://github.com/WUT-IDEA/MealRecPlus). Git excludes downloaded datasets, checkpoints, generated metrics, logs, and the BGCN metric dependency.
