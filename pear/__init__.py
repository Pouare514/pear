"""
NEXUS v2 — Recursive 2D-RoPE + mHC + 2D Topology-Engram + Muon + RE-ARC.
"""

from pear.delta_memory import DeltaTitansMemory, HippocampalTaskBank, PairEncoder2D, SpatialDemoExtractor
from pear.engram_2d import RotaryEmbedding2D, TopologyEngram2D
from pear.evaluator import airv_vote, evaluate_tasks, grids_equal
from pear.grid_codec import (
    MAX_GRID_SIZE,
    NUM_COLORS,
    PAD_TOKEN,
    VOCAB_SIZE,
    GridTransform,
    all_d4_transforms,
    decode_grid,
    decode_grid_with_box,
    encode_grid,
    make_loss_weights,
    sample_random_transform,
)
from pear.mhc_core import (
    AlphaFoldAxialNCA,
    DemoCrossAttention,
    MHCResidualBlock,
    RMSNorm,
    RecursiveBlock2D,
    SpectralFNO2D,
    sinkhorn_knopp,
)
from pear.model import NEXUSv2, NEXUSv2Config
from pear.unet_2d import NEXUSUNet2D


def build_nexus_model(config: NEXUSv2Config) -> NEXUSv2:
    """Instantiate NEXUSv2 (Transformer) or NEXUSUNet2D (Moteur 2) from a unified config."""
    if getattr(config, "arch", "transformer") == "unet2d":
        return NEXUSUNet2D(config)
    return NEXUSv2(config)
from pear.muon import (
    ModelEMA,
    MuonAdamW,
    build_muon_optimizer,
    build_ttt_optimizer,
    zeropower_via_newtonschulz5,
)
from pear.re_arc import (
    ProceduralARCGenerator,
    load_arc_tasks,
    load_barc_datasets,
    load_extra_arc_datasets,
)
from pear.symbolic import GridObject, extract_objects, symbolic_solve

__all__ = [
    "MAX_GRID_SIZE",
    "NUM_COLORS",
    "PAD_TOKEN",
    "VOCAB_SIZE",
    "GridTransform",
    "encode_grid",
    "decode_grid",
    "decode_grid_with_box",
    "make_loss_weights",
    "sample_random_transform",
    "all_d4_transforms",
    "ProceduralARCGenerator",
    "load_arc_tasks",
    "load_extra_arc_datasets",
    "load_barc_datasets",
    "GridObject",
    "extract_objects",
    "symbolic_solve",
    "evaluate_tasks",
    "airv_vote",
    "grids_equal",
    "RotaryEmbedding2D",
    "TopologyEngram2D",
    "PairEncoder2D",
    "SpatialDemoExtractor",
    "DeltaTitansMemory",
    "HippocampalTaskBank",
    "RMSNorm",
    "sinkhorn_knopp",
    "MHCResidualBlock",
    "DemoCrossAttention",
    "SpectralFNO2D",
    "AlphaFoldAxialNCA",
    "RecursiveBlock2D",
    "NEXUSv2Config",
    "NEXUSv2",
    "NEXUSUNet2D",
    "build_nexus_model",
    "MuonAdamW",
    "ModelEMA",
    "build_muon_optimizer",
    "build_ttt_optimizer",
    "zeropower_via_newtonschulz5",
]

# Public PEAR aliases (state_dict-compatible with existing checkpoints)
PEARCore = NEXUSv2
PEARConfig = NEXUSv2Config
PEARUNet = NEXUSUNet2D
build_pear_model = build_nexus_model
