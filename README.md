# PEAR - Pixel-Equivariant Adaptive Reasoning for ARC-AGI

**PEAR** (*Pixel-Equivariant Adaptive Reasoning*) is an independent, from-scratch PyTorch research project targeting **[ARC-AGI](https://arcprize.org/)**, François Chollet's abstract visual reasoning benchmark.

- **0 pretrained LLM**, **0 text pretraining**, **strict zero data leakage**
- **6.40M active parameters** single-model record: **25.00% Pass@1 / 26.92% Pass@2** (`84.2%` pixel accuracy, `90.4%` exact shape) on the official 50-task (52-pair) ARC-AGI-1 eval slice
- **Tri-engine neural Pixel-PoE** (`PEAR-Core + PEAR-UNet`, `21.74M` active): **28.0% tasks solved (14/50)**, solving **2 unseen puzzles at Pass@1 (`009d5c81`, `0692e18c`)** that **none of the 3 models solved individually**
- **0-GPU Symbolic Engine (`PEAR-Symbolic v2`)**: **32/400 Pass@1 (8.00%) / 33/400 Pass@2 (8.25%)** across all 400 official ARC-AGI-1 eval tasks in **113s on CPU** (`84.2%` precision)
- **Total training budget**: **~10 hours on 1 cloud GPU (< $20)**, seeing **~200x fewer examples** and **~30x less GPU compute** than TRM
- **Reproducible**: **31/31 CUDA BF16 unit tests passing** in `~11s` on a single RTX 4080

> For the full scientific write-up (with all ablations, formulas, failure analysis, and roadmap), see [PEAR_TECHNICAL_REPORT.md](PEAR_TECHNICAL_REPORT.md).

---

## Efficiency & Progression

![PEAR progression and compute-efficiency Pareto curve](docs/figures/pear_efficiency_pareto_en.png)

*How to read the `ARC-AGI-1 Eval` column*: percentage of unseen visual logic puzzles solved down to the exact pixel (human average: ~85%).

| System | Active Params | Pretrained LLM? | Approx. Training Compute | Training Pairs Seen | ARC-AGI-1 Eval |
|---|---:|:---:|---|---:|---:|
| GPT-4o (zero-shot) | ~1,000,000M+ | Yes | Multi-million $ | Trillions of tokens | ~5-9% |
| HRM (Sapient, 2025) | 27M | No | ~50-100h H100 | ~100M+ | ~32% (verified) |
| MIT VARC (2025) | 18M-66M | No | ~77h H100 (8x H100) | ~300M+ | ~54.5% (60.4% ens.) |
| TRM (Jolicoeur-Martineau) | 7M | No | ~288h H100 (4x H100 x 3d) | ~1,000M+ | ~44.6% |
| **PEAR-Core (Single)** | **6.40M** | **No** | **~6.5-10h 1x G4/L4 (< $20)** | **~3.2M-5.1M** | **26.92% (50t)** |
| **PEAR 3-Engine + Symb.** | **21.74M** | **No** | **~10-12h 1x G4 (< $25)** | **~5.9M** | **28.0% meas. / 32-38%* exp.** |

*\*`32-38%` is the expected target range pending evaluation of the already-trained `step 6000` checkpoint (`fwd_loss=0.2015`, `proc_exact=65.6%`) with weighted Pixel-PoE (`1.0, 0.9, 0.35`).*

---

## Multi-Architecture Emergence (1 + 1 = 3)

Fusing `PEAR-Core` (2D Transformer) and `PEAR-UNet` (multi-scale ConvNeXt-FiLM 2D) at the pixel log-probability level (**Pixel-PoE**) solves two unseen official ARC-AGI-1 puzzles at **Pass@1** (`009d5c81` and `0692e18c`) that **none of the three models solved alone**:

![Unseen ARC-AGI-1 puzzles 009d5c81 and 0692e18c solved emergently at Pass@1 by PEAR Pixel-PoE](docs/figures/pear_emergence_puzzles_en.png)

---

## Architecture Overview

PEAR combines three distinct engines behind a shared 2D canvas codec (`32x32` padded grids with explicit `EOS` borders and exact bounding-box decoding via `decode_grid_with_box`):

1. **Engine 1 - `PEAR-Core`** ([`pear/model.py`](pear/model.py), `5.41M-6.40M` active params):
   - Dynamic `2D-RoPE` + VARC translation-equivariant 4-edge coordinates + color-invariant `TopologyEngram2D`
   - 4-stream Manifold-Constrained Hyper-Connections (`mHC` with Sinkhorn-Knopp doubly stochastic mixing)
   - `DeltaTitansMemory` + direct `SpatialDemoExtractor` (`6x6 x K`) + `DemoCrossAttention`
   - Closed-loop bidirectional refinement (`X -> Y_1 -> X_hat_1 -> Delta_X -> Y_2`)
   - Hybrid `MuonAdamW` optimization (Newton-Schulz orthogonalized updates on 2D hidden weights)
2. **Engine 2 - `PEAR-UNet`** ([`pear/unet_2d.py`](pear/unet_2d.py), `9.93M` active params):
   - 3-scale `ConvNeXtFiLM2D` encoder-decoder + bottleneck 2D self-attention & `DemoCrossAttention`
   - **3.35x faster** than `PEAR-Core` (`28.4 s/s` vs `8.5 s/s` on RTX 4080; `315 s/s` on Colab G4)
   - Exposes the exact same API for seamless Pixel-PoE ensembling
3. **Engine 3 - `PEAR-Symbolic v2`** ([`pear/symbolic.py`](pear/symbolic.py), `0` params, pure CPU):
   - Core-Knowledge analytical DSL + depth-2 MDL beam search (rigid-object gravity, sprite stamping, symmetry/periodic completion, divider panel algebra, induced property recoloring)
   - Strict 100% demonstration verification gate (`84.2%` precision on emitted predictions, `33/400` Pass@2 in `113s` CPU)
4. **Inference Engine - `PEAR TTT v3`** ([`examples/train_local.py`](examples/train_local.py)):
   - Clean Leave-One-Out Test-Time Training (`cw=1.0`, `mdl=0.0`)
   - `DEMO_EVIDENCE_AIRV`: fast 2-step Bayesian demo-consistency view weighting (`+1.3%` pixel acc in controlled ablation)
   - `AUG_VERIFY_TTT`: canonical + D4/color augmented LOO verification (`+0.6%` alone, `+1.9%` combined)
   - Weighted multi-model Pixel-PoE (`--checkpoints`, `--model-weights`) + atomic `--resume-eval` persistence

---

## Repository Structure

```text
.
├── pear/
│   ├── __init__.py
│   ├── model.py           # Engine 1: PEAR-Core (Recursive 2D Transformer)
│   ├── unet_2d.py         # Engine 2: PEAR-UNet (3-scale ConvNeXt-FiLM 2D)
│   ├── symbolic.py        # Engine 3: PEAR-Symbolic v2 (0-param CPU solver)
│   ├── mhc_core.py        # Manifold-Constrained Hyper-Connections + DemoCrossAttention
│   ├── delta_memory.py    # DeltaTitansMemory + SpatialDemoExtractor
│   ├── engram_2d.py       # 2D-RoPE + color-invariant TopologyEngram2D
│   ├── grid_codec.py      # 2D canvas codec + decode_grid_with_box
│   ├── muon.py            # MuonAdamW optimizer
│   ├── re_arc.py          # Procedural & RE-ARC/ConceptARC/BARC data loaders
│   └── evaluator.py       # AIRV voting & zero-leakage exact-match evaluation
├── examples/
│   ├── train_local.py         # Training, PEAR TTT v3, Pixel-PoE & --resume-eval
│   └── run_ablations.py       # Controlled local ablation runner
├── tests/
│   └── test_pear.py             # 31 CUDA BF16 unit tests
├── docs/figures/              # English & French PNG figures
├── PEAR_TECHNICAL_REPORT.md   # Full technical report (French)
├── pyproject.toml
└── LICENSE
```

---

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
```

*(Install PyTorch with CUDA support matching your GPU from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 2. Run the 31 Unit Tests

```bash
python -m pytest tests/test_pear.py -v
```

### 3. Run `PEAR-Symbolic v2` on CPU (0 GPU required)

Once official ARC-AGI-1 JSON files are placed in `arc_data/data/evaluation` (from [fchollet/ARC-AGI](https://github.com/fchollet/ARC-AGI)):

```bash
python examples/train_local.py --mode eval --symbolic-only --max-tasks 400
```

### 4. Smoke Test, Train & Evaluate Neural Engines (`PEAR-Core` / `PEAR-UNet`)

```bash
# Quick CUDA smoke test
python examples/train_local.py --mode smoke

# Train PEAR-Core (Transformer 2D)
python examples/train_local.py --mode pretrain --arch transformer --v25 --steps 6000 --save-best

# Train PEAR-UNet (ConvNeXt-FiLM 2D)
python examples/train_local.py --mode pretrain --arch unet2d --v25 --steps 15000 --save-best

# Evaluate weighted Multi-Architecture Pixel-PoE + PEAR TTT v3 + Symbolic v2
python examples/train_local.py \
  --mode eval \
  --checkpoints path/to/pear_core_v25.pt,path/to/pear_core_v20.pt,path/to/pear_unet.pt \
  --model-weights 1.0,0.9,0.35 \
  --ttt-steps 120 --n-augments 32 \
  --ttt-demo-evidence 1.0 --ttt-aug-verify --use-symbolic \
  --max-tasks 50 --resume-eval
```

---

## License

MIT License - Copyright (c) 2026 Julien Picoron. See [LICENSE](LICENSE).
