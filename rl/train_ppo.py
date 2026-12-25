"""
Standalone PyTorch PPO trainer for Acquire (runs on RTX 4060 Laptop / CUDA via WSL2).

Supports two architectures:
  1. `cnn_v2` (default, format `acquire_ppo_cnn_v2`):
     Compact 2D CNN/ResNet trunk over the 16x9x12 board tensor + equivariant 1x1
     spatial policy skip head + 234 tactical tabular features + residual LayerNorm MLP.
  2. `mlp_v1` (legacy, format `acquire_ppo_mlp_v1`):
     Two-layer LayerNorm + SiLU MLP over the 1248-dim flat observation vector.

Supports comparing/evaluating a v2 learner directly against the existing v1 Tycoon JSON
(`--champion-json ../public/models/acquire-rl.json`) on the exact same GPU game slots
via `acq_cuda_encode_obs_v1`, plus a wider PFSP rolling league pool and zero-shaping
annealing (`--shaping-end 0.0`).

Example (train Tycoon v2 on RTX 4060 Laptop while benchmarking vs current Tycoon v1):
  cd rl && make cuda CUDA_ARCH=sm_89
  python3 train_ppo.py \\
    --arch cnn_v2 \\
    --backend cuda \\
    --envs 2048 \\
    --minibatch 4096 \\
    --updates 4000 \\
    --shaping 0.20 --shaping-end 0.0 \\
    --opp-frac 0.25 --opp-refresh 60 --pool-size 10 \\
    --champion-json ../public/models/acquire-rl.json \\
    --export ../public/models/acquire-rl-v2.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PLAYERS = 6
BOARD_ROWS = 9
BOARD_COLS = 12
NUM_TILES = BOARD_ROWS * BOARD_COLS  # 108
OBS_V2_SPATIAL_CH = 16
OBS_V2_SPATIAL_DIM = OBS_V2_SPATIAL_CH * NUM_TILES  # 1728
OBS_V2_TAB_DIM = 234
OBS_V2_DIM = OBS_V2_SPATIAL_DIM + OBS_V2_TAB_DIM  # 1962
DIFF_NAMES = {0: "casual", 1: "balanced", 2: "sharp"}


class AcquireLib:
    """Thin ctypes wrapper around rl/libacquire_env.so (CPU simulator + BC generator)."""

    def __init__(self, lib_path: str | Path) -> None:
        resolved = Path(lib_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(
                f"Could not find {resolved}. Build it first with: make cpu (inside rl/)"
            )
        self.lib = ctypes.CDLL(str(resolved))

        self.lib.acq_obs_dim.restype = ctypes.c_int
        self.lib.acq_action_dim.restype = ctypes.c_int

        self.lib.acq_env_create.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int]
        self.lib.acq_env_create.restype = ctypes.c_void_p

        self.lib.acq_env_destroy.argtypes = [ctypes.c_void_p]
        self.lib.acq_env_destroy.restype = None

        self.lib.acq_env_reset_all.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.acq_env_reset_all.restype = None

        self.lib.acq_env_get_obs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.acq_env_get_masks.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.acq_env_get_actors.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
        ]

        self.lib.acq_env_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]

        self.has_v2 = hasattr(self.lib, "acq_obs_v2_dim") and hasattr(self.lib, "acq_env_get_obs_v2")
        if self.has_v2:
            self.lib.acq_obs_v2_dim.restype = ctypes.c_int
            self.lib.acq_env_get_obs_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
            ]
            self.obs_v2_dim = int(self.lib.acq_obs_v2_dim())
        else:
            self.obs_v2_dim = 0

        self.has_bc = hasattr(self.lib, "acq_collect_bc_batch")
        if self.has_bc:
            self.lib.acq_collect_bc_batch.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_int32),
            ]

        self.has_bc_v2 = hasattr(self.lib, "acq_collect_bc_batch_v2")
        if self.has_bc_v2:
            self.lib.acq_collect_bc_batch_v2.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.POINTER(ctypes.c_int32),
            ]

        self.obs_dim = int(self.lib.acq_obs_dim())
        self.action_dim = int(self.lib.acq_action_dim())


class AcquireCudaLib:
    """Thin ctypes wrapper around rl/libacquire_cuda.so (zero-copy PyTorch CUDA tensors)."""

    def __init__(self, lib_path: str | Path) -> None:
        resolved = Path(lib_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(
                f"Could not find {resolved}. Build it first with: make cuda CUDA_ARCH=sm_89 (inside rl/)"
            )
        self.lib = ctypes.CDLL(str(resolved))

        if not hasattr(self.lib, "acq_cuda_step_ptrs") or not hasattr(self.lib, "acq_cuda_create_vec"):
            raise RuntimeError(
                f"{resolved} is missing zero-copy exports. Rebuild it with: make cuda CUDA_ARCH=sm_89 (inside rl/)"
            )

        self.lib.acq_cuda_obs_dim.restype = ctypes.c_int
        self.lib.acq_cuda_action_dim.restype = ctypes.c_int

        self.lib.acq_cuda_create_vec.argtypes = [ctypes.c_int]
        self.lib.acq_cuda_create_vec.restype = ctypes.c_void_p

        self.lib.acq_cuda_destroy_vec.argtypes = [ctypes.c_void_p]
        self.lib.acq_cuda_destroy_vec.restype = None

        self.lib.acq_cuda_reset_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.lib.acq_cuda_reset_ptrs.restype = ctypes.c_int

        self.lib.acq_cuda_step_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self.lib.acq_cuda_step_ptrs.restype = ctypes.c_int

        self.has_v2 = (
            hasattr(self.lib, "acq_cuda_obs_v2_dim")
            and hasattr(self.lib, "acq_cuda_reset_ptrs_v2")
            and hasattr(self.lib, "acq_cuda_step_ptrs_v2")
            and hasattr(self.lib, "acq_cuda_encode_obs_v1")
        )
        if self.has_v2:
            self.lib.acq_cuda_obs_v2_dim.restype = ctypes.c_int
            self.lib.acq_cuda_reset_ptrs_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self.lib.acq_cuda_reset_ptrs_v2.restype = ctypes.c_int
            self.lib.acq_cuda_step_ptrs_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self.lib.acq_cuda_step_ptrs_v2.restype = ctypes.c_int
            self.lib.acq_cuda_encode_obs_v1.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            self.lib.acq_cuda_encode_obs_v1.restype = ctypes.c_int
            self.obs_v2_dim = int(self.lib.acq_cuda_obs_v2_dim())
        else:
            self.obs_v2_dim = 0

        self.obs_dim = int(self.lib.acq_cuda_obs_dim())
        self.action_dim = int(self.lib.acq_cuda_action_dim())


class CudaAcquireVecEnv:
    """Zero-copy GPU vectorized environment writing directly into PyTorch CUDA tensors."""

    def __init__(
        self,
        cuda_lib: AcquireCudaLib,
        num_envs: int,
        device: torch.device,
        use_v2: bool = False,
    ) -> None:
        if use_v2 and not cuda_lib.has_v2:
            raise RuntimeError(
                "libacquire_cuda.so is missing v2 exports. Rebuild it with: make cuda CUDA_ARCH=sm_89 (inside rl/)"
            )
        self.cuda_lib = cuda_lib
        self.num_envs = num_envs
        self.use_v2 = use_v2
        self.obs_dim = cuda_lib.obs_v2_dim if use_v2 else cuda_lib.obs_dim
        self.obs_v1_dim = cuda_lib.obs_dim
        self.action_dim = cuda_lib.action_dim
        self.device = device
        self._handle = cuda_lib.lib.acq_cuda_create_vec(num_envs)
        if not self._handle:
            raise RuntimeError(f"acq_cuda_create_vec({num_envs}) failed (out of GPU memory?).")

        self.obs = torch.zeros((num_envs, self.obs_dim), dtype=torch.float32, device=device)
        self.masks = torch.zeros((num_envs, self.action_dim), dtype=torch.uint8, device=device)
        self.actors = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self.rewards = torch.zeros((num_envs,), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_envs,), dtype=torch.uint8, device=device)
        self.term_rewards = torch.zeros((num_envs, MAX_PLAYERS), dtype=torch.float32, device=device)
        self.num_players = torch.zeros((num_envs,), dtype=torch.int32, device=device)
        self.winners_mask = torch.zeros((num_envs,), dtype=torch.int32, device=device)

    def close(self) -> None:
        if self._handle:
            self.cuda_lib.lib.acq_cuda_destroy_vec(self._handle)
            self._handle = None

    def _stream_ptr(self) -> int:
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def reset_all(
        self,
        fixed_players: int = 0,
        opp_diff: int = 2,
        single_rl_seat: bool = False,
        seed: int = 42,
    ) -> None:
        fn = self.cuda_lib.lib.acq_cuda_reset_ptrs_v2 if self.use_v2 else self.cuda_lib.lib.acq_cuda_reset_ptrs
        err = fn(
            self._handle,
            int(fixed_players),
            int(opp_diff),
            1 if single_rl_seat else 0,
            int(seed) & 0xFFFFFFFF,
            self.obs.data_ptr(),
            self.masks.data_ptr(),
            self.actors.data_ptr(),
            self._stream_ptr(),
        )
        if err != 0:
            raise RuntimeError(f"acq_cuda_reset_ptrs failed with CUDA error code {err}")

    def step(self, actions_i32: torch.Tensor, shaping_scale: float, bot_prob_pct: int) -> None:
        if actions_i32.dtype != torch.int32 or not actions_i32.is_contiguous():
            actions_i32 = actions_i32.to(dtype=torch.int32).contiguous()
        fn = self.cuda_lib.lib.acq_cuda_step_ptrs_v2 if self.use_v2 else self.cuda_lib.lib.acq_cuda_step_ptrs
        err = fn(
            self._handle,
            actions_i32.data_ptr(),
            float(shaping_scale),
            int(bot_prob_pct),
            self.obs.data_ptr(),
            self.masks.data_ptr(),
            self.actors.data_ptr(),
            self.rewards.data_ptr(),
            self.dones.data_ptr(),
            self.term_rewards.data_ptr(),
            self.num_players.data_ptr(),
            self.winners_mask.data_ptr(),
            self._stream_ptr(),
        )
        if err != 0:
            raise RuntimeError(f"acq_cuda_step_ptrs failed with CUDA error code {err}")

    def encode_obs_v1_into(self, out_obs_v1: torch.Tensor) -> None:
        """Encodes the exact current GPU game slots as v1 observations (for v2-vs-v1 play/eval)."""
        if not self.cuda_lib.has_v2:
            raise RuntimeError("libacquire_cuda.so does not export acq_cuda_encode_obs_v1.")
        err = self.cuda_lib.lib.acq_cuda_encode_obs_v1(
            self._handle,
            out_obs_v1.data_ptr(),
            self._stream_ptr(),
        )
        if err != 0:
            raise RuntimeError(f"acq_cuda_encode_obs_v1 failed with CUDA error code {err}")


class VecAcquireEnv:
    """Multi-threaded CPU vectorized environment fallback."""

    def __init__(
        self,
        acq: AcquireLib,
        num_envs: int,
        seed: int,
        threads: int,
        use_v2: bool = False,
    ) -> None:
        if use_v2 and not acq.has_v2:
            raise RuntimeError("libacquire_env.so is missing v2 exports. Rebuild with: make cpu (inside rl/)")
        self.acq = acq
        self.num_envs = num_envs
        self.use_v2 = use_v2
        self.obs_dim = acq.obs_v2_dim if use_v2 else acq.obs_dim
        self.action_dim = acq.action_dim
        self._handle = acq.lib.acq_env_create(num_envs, seed, threads)

        self.obs = np.zeros((num_envs, self.obs_dim), dtype=np.float32)
        self.masks = np.zeros((num_envs, self.action_dim), dtype=np.uint8)
        self.actors = np.zeros((num_envs,), dtype=np.int32)
        self.rewards = np.zeros((num_envs,), dtype=np.float32)
        self.dones = np.zeros((num_envs,), dtype=np.uint8)
        self.term_rewards = np.zeros((num_envs, MAX_PLAYERS), dtype=np.float32)
        self.num_players = np.zeros((num_envs,), dtype=np.int32)
        self.winners_mask = np.zeros((num_envs,), dtype=np.int32)
        self.turns = np.zeros((num_envs,), dtype=np.int32)

    def close(self) -> None:
        if self._handle:
            self.acq.lib.acq_env_destroy(self._handle)
            self._handle = None

    def reset_all(self, fixed_players: int = 0, opp_diff: int = 2, single_rl_seat: bool = False) -> None:
        self.acq.lib.acq_env_reset_all(
            self._handle, fixed_players, opp_diff, 1 if single_rl_seat else 0
        )
        self._refresh()

    def _refresh(self) -> None:
        obs_fn = self.acq.lib.acq_env_get_obs_v2 if self.use_v2 else self.acq.lib.acq_env_get_obs
        obs_fn(self._handle, self.obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        self.acq.lib.acq_env_get_masks(
            self._handle, self.masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        self.acq.lib.acq_env_get_actors(
            self._handle, self.actors.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )

    def step(self, actions: np.ndarray, shaping_scale: float, bot_prob_pct: int) -> None:
        act_c = np.ascontiguousarray(actions, dtype=np.int32)
        self.acq.lib.acq_env_step(
            self._handle,
            act_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            float(shaping_scale),
            int(bot_prob_pct),
            self.rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.dones.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.term_rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.num_players.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.winners_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.turns.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._refresh()


class AcquireActorCritic(nn.Module):
    """Legacy v1 LayerNorm + SiLU MLP (format: acquire_ppo_mlp_v1)."""

    arch = "mlp_v1"
    is_v2 = False

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden

        self.fc1 = nn.Linear(obs_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.policy_head = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)

        for m in [self.fc1, self.fc2]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.silu(self.ln1(self.fc1(obs)))
        x = F.silu(self.ln2(self.fc2(x)))
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value


class AcquireCnnV2(nn.Module):
    """
    Tycoon v2 architecture (format: acquire_ppo_cnn_v2):
      - 2D CNN + residual block over the 16x9x12 board spatial planes (no BatchNorm)
      - 1x1 spatial policy skip head added directly to placement logits [0..107]
      - 1x1 spatial projection concatenated with 234 explicit tactical features
      - Residual LayerNorm + SiLU MLP trunk with policy & value heads
    Must match src/game/neuralPolicy.ts exactly.
    """

    arch = "cnn_v2"
    is_v2 = True

    def __init__(
        self,
        obs_dim: int = OBS_V2_DIM,
        action_dim: int = 132,
        hidden: int = 384,
        cnn_channels: int = 32,
        proj_channels: int = 8,
    ) -> None:
        super().__init__()
        if obs_dim != OBS_V2_DIM:
            raise ValueError(f"AcquireCnnV2 expects obs_dim={OBS_V2_DIM}, got {obs_dim}")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden = hidden
        self.cnn_channels = cnn_channels
        self.proj_channels = proj_channels
        self.fc1_in = proj_channels * NUM_TILES + OBS_V2_TAB_DIM

        self.conv0 = nn.Conv2d(OBS_V2_SPATIAL_CH, cnn_channels, kernel_size=3, padding=1)
        self.res1 = nn.Conv2d(cnn_channels, cnn_channels, kernel_size=3, padding=1)
        self.res2 = nn.Conv2d(cnn_channels, cnn_channels, kernel_size=3, padding=1)
        self.proj = nn.Conv2d(cnn_channels, proj_channels, kernel_size=1)
        self.spi = nn.Conv2d(cnn_channels, 1, kernel_size=1)

        self.fc1 = nn.Linear(self.fc1_in, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.policy_head = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)

        for m in [self.conv0, self.res1, self.res2, self.proj, self.fc1, self.fc2]:
            nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.spi.weight, gain=0.01)
        nn.init.zeros_(self.spi.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = obs.shape[0]
        sp = obs[:, :OBS_V2_SPATIAL_DIM].view(bsz, OBS_V2_SPATIAL_CH, BOARD_ROWS, BOARD_COLS)
        tab = obs[:, OBS_V2_SPATIAL_DIM:]

        x = F.silu(self.conv0(sp))
        r = F.silu(self.res1(x))
        x = F.silu(self.res2(r) + x)

        proj = self.proj(x).reshape(bsz, self.proj_channels * NUM_TILES)
        spi_logits = self.spi(x).reshape(bsz, NUM_TILES)

        h1 = F.silu(self.ln1(self.fc1(torch.cat([proj, tab], dim=-1))))
        h2 = h1 + F.silu(self.ln2(self.fc2(h1)))

        logits = self.policy_head(h2)
        logits = torch.cat([logits[:, :NUM_TILES] + spi_logits, logits[:, NUM_TILES:]], dim=-1)
        value = self.value_head(h2).squeeze(-1)
        return logits, value


AnyAcquireModel = Union[AcquireActorCritic, AcquireCnnV2]


def _round5_list(tensor: torch.Tensor):
    return np.round(tensor.detach().cpu().numpy().astype(np.float64), 5).tolist()


def export_model_json(model: AnyAcquireModel, out_path: Path, meta: dict) -> None:
    """Exports v1 or v2 weights in compact JSON consumed directly by src/game/neuralPolicy.ts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    meta_out = dict(meta)
    meta_out["arch"] = model.arch

    if isinstance(model, AcquireCnnV2):
        payload = {
            "format": "acquire_ppo_cnn_v2",
            "obsDim": model.obs_dim,
            "actionDim": model.action_dim,
            "hidden": model.hidden,
            "cnnChannels": model.cnn_channels,
            "projChannels": model.proj_channels,
            "activation": "silu",
            "meta": meta_out,
            "weights": {
                "conv0_w": _round5_list(sd["conv0.weight"]),
                "conv0_b": _round5_list(sd["conv0.bias"]),
                "res1_w": _round5_list(sd["res1.weight"]),
                "res1_b": _round5_list(sd["res1.bias"]),
                "res2_w": _round5_list(sd["res2.weight"]),
                "res2_b": _round5_list(sd["res2.bias"]),
                "proj_w": _round5_list(sd["proj.weight"]),
                "proj_b": _round5_list(sd["proj.bias"]),
                "spi_w": _round5_list(sd["spi.weight"]),
                "spi_b": _round5_list(sd["spi.bias"]),
                "fc1_w": _round5_list(sd["fc1.weight"]),
                "fc1_b": _round5_list(sd["fc1.bias"]),
                "ln1_w": _round5_list(sd["ln1.weight"]),
                "ln1_b": _round5_list(sd["ln1.bias"]),
                "fc2_w": _round5_list(sd["fc2.weight"]),
                "fc2_b": _round5_list(sd["fc2.bias"]),
                "ln2_w": _round5_list(sd["ln2.weight"]),
                "ln2_b": _round5_list(sd["ln2.bias"]),
                "pi_w": _round5_list(sd["policy_head.weight"]),
                "pi_b": _round5_list(sd["policy_head.bias"]),
                "v_w": _round5_list(sd["value_head.weight"]),
                "v_b": _round5_list(sd["value_head.bias"]),
            },
        }
    else:
        payload = {
            "format": "acquire_ppo_mlp_v1",
            "obsDim": model.obs_dim,
            "actionDim": model.action_dim,
            "hidden": model.hidden,
            "activation": "silu",
            "meta": meta_out,
            "weights": {
                "fc1_w": _round5_list(sd["fc1.weight"]),
                "fc1_b": _round5_list(sd["fc1.bias"]),
                "ln1_w": _round5_list(sd["ln1.weight"]),
                "ln1_b": _round5_list(sd["ln1.bias"]),
                "fc2_w": _round5_list(sd["fc2.weight"]),
                "fc2_b": _round5_list(sd["fc2.bias"]),
                "ln2_w": _round5_list(sd["ln2.weight"]),
                "ln2_b": _round5_list(sd["ln2.bias"]),
                "pi_w": _round5_list(sd["policy_head.weight"]),
                "pi_b": _round5_list(sd["policy_head.bias"]),
                "v_w": _round5_list(sd["value_head.weight"]),
                "v_b": _round5_list(sd["value_head.bias"]),
            },
        }

    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    tmp.replace(out_path)


def read_existing_export_best(export_path: Path) -> float:
    if not export_path.exists():
        return -1.0
    try:
        with open(export_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        val = data.get("meta", {}).get("vsSharpAvg")
        if isinstance(val, (int, float)):
            return float(val)
    except Exception:
        pass
    return -1.0


def load_model_from_json(path: str | Path, device: torch.device) -> Tuple[AnyAcquireModel, dict]:
    """Loads either an exported acquire_ppo_mlp_v1 or acquire_ppo_cnn_v2 JSON directly into PyTorch."""
    p = Path(path).expanduser().resolve()
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    fmt = data.get("format")
    w = data["weights"]
    obs_dim = int(data["obsDim"])
    action_dim = int(data["actionDim"])
    hidden = int(data["hidden"])

    def t(key: str) -> torch.Tensor:
        return torch.tensor(w[key], dtype=torch.float32, device=device)

    if fmt == "acquire_ppo_cnn_v2":
        cnn_channels = int(data["cnnChannels"])
        proj_channels = int(data["projChannels"])
        m: AnyAcquireModel = AcquireCnnV2(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden=hidden,
            cnn_channels=cnn_channels,
            proj_channels=proj_channels,
        ).to(device)
        sd = {
            "conv0.weight": t("conv0_w"),
            "conv0.bias": t("conv0_b"),
            "res1.weight": t("res1_w"),
            "res1.bias": t("res1_b"),
            "res2.weight": t("res2_w"),
            "res2.bias": t("res2_b"),
            "proj.weight": t("proj_w"),
            "proj.bias": t("proj_b"),
            "spi.weight": t("spi_w"),
            "spi.bias": t("spi_b"),
            "fc1.weight": t("fc1_w"),
            "fc1.bias": t("fc1_b"),
            "ln1.weight": t("ln1_w"),
            "ln1.bias": t("ln1_b"),
            "fc2.weight": t("fc2_w"),
            "fc2.bias": t("fc2_b"),
            "ln2.weight": t("ln2_w"),
            "ln2.bias": t("ln2_b"),
            "policy_head.weight": t("pi_w"),
            "policy_head.bias": t("pi_b"),
            "value_head.weight": t("v_w") if "v_w" in w else torch.zeros((1, hidden), device=device),
            "value_head.bias": t("v_b") if "v_b" in w else torch.zeros((1,), device=device),
        }
        m.load_state_dict(sd)
        return m, data
    if fmt == "acquire_ppo_mlp_v1":
        m = AcquireActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden=hidden).to(device)
        sd = {
            "fc1.weight": t("fc1_w"),
            "fc1.bias": t("fc1_b"),
            "ln1.weight": t("ln1_w"),
            "ln1.bias": t("ln1_b"),
            "fc2.weight": t("fc2_w"),
            "fc2.bias": t("fc2_b"),
            "ln2.weight": t("ln2_w"),
            "ln2.bias": t("ln2_b"),
            "policy_head.weight": t("pi_w"),
            "policy_head.bias": t("pi_b"),
            "value_head.weight": t("v_w") if "v_w" in w else torch.zeros((1, hidden), device=device),
            "value_head.bias": t("v_b") if "v_b" in w else torch.zeros((1,), device=device),
        }
        m.load_state_dict(sd)
        return m, data
    raise ValueError(f"Unsupported model JSON format: {fmt}")


def masked_categorical_sample(
    logits: torch.Tensor, masks: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    masked = logits.masked_fill(masks == 0, -1e9)
    log_probs = F.log_softmax(masked, dim=-1)
    probs = log_probs.exp().clamp(min=0.0)
    actions = torch.multinomial(probs, num_samples=1).squeeze(-1)
    act_log_prob = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)
    return actions, act_log_prob, entropy


def compute_gpu_gae(
    roll_actors: torch.Tensor,    # [T, N] int32/int64
    roll_rewards: torch.Tensor,   # [T, N] float32 (shaping only, no terminal baked in)
    roll_values: torch.Tensor,    # [T, N] float32
    roll_dones: torch.Tensor,     # [T, N] uint8
    roll_term: torch.Tensor,      # [T, N, MAX_PLAYERS] float32
    gamma: float,
    lam: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sync-free vectorized per-seat GAE scan across rollout buffer [T, N]."""
    T, N = roll_rewards.shape
    device = roll_rewards.device

    seat_next_val = torch.zeros((N, MAX_PLAYERS), dtype=torch.float32, device=device)
    seat_next_gae = torch.zeros((N, MAX_PLAYERS), dtype=torch.float32, device=device)
    seat_has_next = torch.zeros((N, MAX_PLAYERS), dtype=torch.bool, device=device)
    term_bonus = torch.zeros((N, MAX_PLAYERS), dtype=torch.float32, device=device)

    advs = torch.zeros((T, N), dtype=torch.float32, device=device)
    rets = torch.zeros((T, N), dtype=torch.float32, device=device)
    valid = torch.zeros((T, N), dtype=torch.bool, device=device)

    env_idx = torch.arange(N, device=device)
    zeros_n = torch.zeros((N,), dtype=torch.float32, device=device)

    for t in range(T - 1, -1, -1):
        done_m = (roll_dones[t] == 1).unsqueeze(-1)  # [N, 1]
        seat_next_val = torch.where(done_m, 0.0, seat_next_val)
        seat_next_gae = torch.where(done_m, 0.0, seat_next_gae)
        seat_has_next = torch.where(done_m, True, seat_has_next)
        term_bonus = torch.where(done_m, roll_term[t], term_bonus)

        actors_t = roll_actors[t].long()
        active = (actors_t >= 0) & (actors_t < MAX_PLAYERS)
        a_safe = actors_t.clamp(0, MAX_PLAYERS - 1)

        prev_nv = seat_next_val[env_idx, a_safe]
        prev_ng = seat_next_gae[env_idx, a_safe]
        prev_hn = seat_has_next[env_idx, a_safe]
        prev_tb = term_bonus[env_idx, a_safe]

        r_t = roll_rewards[t] + torch.where(active, prev_tb, zeros_n)
        term_bonus[env_idx, a_safe] = torch.where(active, zeros_n, prev_tb)

        has_next = active & prev_hn
        v_t = roll_values[t]
        delta = r_t + gamma * prev_nv - v_t
        gae = torch.where(has_next, delta + gamma * lam * prev_ng, zeros_n)
        ret = torch.where(has_next, gae + v_t, v_t)

        advs[t] = gae
        rets[t] = ret
        valid[t] = has_next

        seat_next_val[env_idx, a_safe] = torch.where(active, v_t, prev_nv)
        seat_next_gae[env_idx, a_safe] = torch.where(active, gae, prev_ng)
        seat_has_next[env_idx, a_safe] = active | prev_hn

    return advs, rets, valid


def _model_obs_for_env(
    env: CudaAcquireVecEnv,
    model: AnyAcquireModel,
    v1_buf: Optional[torch.Tensor],
) -> torch.Tensor:
    if env.use_v2 and not model.is_v2:
        assert v1_buf is not None
        env.encode_obs_v1_into(v1_buf)
        return v1_buf
    return env.obs


@torch.no_grad()
def evaluate_vs_bots_cuda(
    eval_env: CudaAcquireVecEnv,
    model: AnyAcquireModel,
    opp_diff: int,
    seed: int = 999,
) -> Dict[int, float]:
    """Evaluates greedy RL policy (1 seat) vs scripted bots fully on GPU across 3..6 players."""
    model.eval()
    device = eval_env.device
    n = eval_env.num_envs
    results: Dict[int, float] = {}
    for np_count in (3, 4, 5, 6):
        eval_env.reset_all(
            fixed_players=np_count,
            opp_diff=opp_diff,
            single_rl_seat=True,
            seed=seed + np_count * 97,
        )
        finished = torch.zeros((n,), dtype=torch.bool, device=device)
        wins = torch.zeros((), dtype=torch.int64, device=device)
        guard = 0
        while guard < 1800:
            guard += 1
            prev_actors = eval_env.actors.clone()
            logits, _ = model(eval_env.obs)
            masked = logits.masked_fill(eval_env.masks == 0, -1e9)
            actions = masked.argmax(dim=-1).to(torch.int32)
            eval_env.step(actions, shaping_scale=0.0, bot_prob_pct=100)

            newly_done = (~finished) & (eval_env.dones == 1)
            safe_actors = prev_actors.clamp(0, MAX_PLAYERS - 1)
            won = (((eval_env.winners_mask >> safe_actors) & 1) == 1) & (prev_actors >= 0)
            wins += (newly_done & won).sum()
            finished |= newly_done

            if guard >= 40 and guard % 16 == 0 and bool(finished.all().item()):
                break
        results[np_count] = float(wins.item()) / float(n)
    model.train()
    return results


def safe_torch_load(path: str | Path, device: torch.device) -> dict:
    """Loads local PyTorch checkpoints with weights_only=True (PyTorch 2.6+ compatible)."""
    safe_globals = []
    for mod_obj, attr in [
        (getattr(np, "_core", None), "multiarray"),
        (getattr(np, "core", None), "multiarray"),
    ]:
        ma = getattr(mod_obj, attr, None) if mod_obj is not None else None
        scalar_fn = getattr(ma, "scalar", None) if ma is not None else None
        if scalar_fn is not None:
            safe_globals.append(scalar_fn)
    safe_globals.append(np.dtype)
    np_dtypes = getattr(np, "dtypes", None)
    if np_dtypes is not None:
        for dname in ("Float64DType", "Float32DType", "Int64DType"):
            dcls = getattr(np_dtypes, dname, None)
            if dcls is not None:
                safe_globals.append(dcls)

    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe_globals):
            return torch.load(path, map_location=device, weights_only=True)
    return torch.load(path, map_location=device)


def load_model_from_checkpoint(
    path: str | Path,
    v1_obs_dim: int,
    action_dim: int,
    device: torch.device,
) -> Tuple[AnyAcquireModel, dict]:
    """Loads an AcquireActorCritic (v1) or AcquireCnnV2 (v2) checkpoint, auto-detecting architecture."""
    ckpt = safe_torch_load(path, device)
    sd = ckpt["model"]
    arch = ckpt.get("arch")
    if arch is None:
        arch = "cnn_v2" if "conv0.weight" in sd else "mlp_v1"

    if arch == "cnn_v2":
        hidden = int(ckpt.get("hidden", sd["fc1.weight"].shape[0]))
        cnn_ch = int(ckpt.get("cnn_channels", sd["conv0.weight"].shape[0]))
        proj_ch = int(ckpt.get("proj_channels", sd["proj.weight"].shape[0]))
        m: AnyAcquireModel = AcquireCnnV2(
            obs_dim=OBS_V2_DIM,
            action_dim=action_dim,
            hidden=hidden,
            cnn_channels=cnn_ch,
            proj_channels=proj_ch,
        ).to(device)
    else:
        hidden = int(ckpt.get("hidden", sd["fc1.weight"].shape[0]))
        m = AcquireActorCritic(v1_obs_dim, action_dim, hidden=hidden).to(device)

    m.load_state_dict(sd)
    return m, ckpt


@torch.no_grad()
def evaluate_head_to_head_cuda(
    eval_env: CudaAcquireVecEnv,
    student: AnyAcquireModel,
    opponent: AnyAcquireModel,
    seed: int = 50000,
) -> Dict[int, float]:
    """
    Evaluates greedy student (seat 0) vs greedy frozen opponent (seats 1..N-1) across 3..6 players.
    Supports cross-version matches (e.g., cnn_v2 student vs mlp_v1 Tycoon JSON) on the exact same GPU slots.
    """
    student.eval()
    opponent.eval()
    device = eval_env.device
    n = eval_env.num_envs
    opp_v1_buf = (
        torch.zeros((n, eval_env.obs_v1_dim), dtype=torch.float32, device=device)
        if (eval_env.use_v2 and not opponent.is_v2)
        else None
    )
    results: Dict[int, float] = {}
    for np_count in (3, 4, 5, 6):
        eval_env.reset_all(
            fixed_players=np_count,
            opp_diff=2,
            single_rl_seat=False,
            seed=seed + np_count * 97,
        )
        finished = torch.zeros((n,), dtype=torch.bool, device=device)
        wins = torch.zeros((), dtype=torch.int64, device=device)
        guard = 0
        while guard < 1800:
            guard += 1
            s_logits, _ = student(eval_env.obs)
            opp_obs = _model_obs_for_env(eval_env, opponent, opp_v1_buf)
            o_logits, _ = opponent(opp_obs)
            s_acts = s_logits.masked_fill(eval_env.masks == 0, -1e9).argmax(dim=-1)
            o_acts = o_logits.masked_fill(eval_env.masks == 0, -1e9).argmax(dim=-1)
            actions = torch.where(eval_env.actors == 0, s_acts, o_acts).to(torch.int32)
            eval_env.step(actions, shaping_scale=0.0, bot_prob_pct=0)

            newly_done = (~finished) & (eval_env.dones == 1)
            student_won = (eval_env.winners_mask & 1) == 1
            wins += (newly_done & student_won).sum()
            finished |= newly_done

            if guard >= 40 and guard % 16 == 0 and bool(finished.all().item()):
                break
        results[np_count] = float(wins.item()) / float(n)
    student.train()
    return results


def _make_adamw(params, lr: float, device: torch.device) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, eps=1e-5, fused=True)
        except TypeError:
            pass
    return torch.optim.AdamW(params, lr=lr, eps=1e-5)


def _autocast_bf16(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        return torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=True)
    return torch.amp.autocast("cpu", enabled=False) if (hasattr(torch, "amp") and hasattr(torch.amp, "autocast")) else _NullCtx()


class _NullCtx:
    def __enter__(self):
        return None
    def __exit__(self, *_args):
        return False


def run_distillation_cuda(
    cuda_acq: AcquireCudaLib,
    teacher: AnyAcquireModel,
    student: AnyAcquireModel,
    device: torch.device,
    distill_steps: int,
    epochs: int,
    fixed_players: int,
    seed: int,
    batch_size: int = 4096,
    use_amp: bool = False,
    distill_lr: float = 2e-3,
) -> None:
    """Fast GPU KL + value distillation supporting same-version AND v1->v2 cross-arch distillation."""
    t0 = time.time()
    n_envs = 2048
    t_steps = max(1, distill_steps // n_envs)
    total = t_steps * n_envs

    env_d = CudaAcquireVecEnv(cuda_acq, num_envs=n_envs, device=device, use_v2=student.is_v2)
    t_v1_buf = (
        torch.zeros((n_envs, cuda_acq.obs_dim), dtype=torch.float32, device=device)
        if (student.is_v2 and not teacher.is_v2)
        else None
    )
    teacher.eval()
    try:
        env_d.reset_all(fixed_players=fixed_players, opp_diff=2, single_rl_seat=False, seed=seed)
        obs_dtype = torch.bfloat16 if (use_amp and device.type == "cuda") else torch.float32
        d_obs = torch.empty((t_steps, n_envs, env_d.obs_dim), dtype=obs_dtype, device=device)
        d_masks = torch.empty((t_steps, n_envs, cuda_acq.action_dim), dtype=torch.uint8, device=device)
        d_tlogits = torch.empty((t_steps, n_envs, cuda_acq.action_dim), dtype=torch.float32, device=device)
        d_tvals = torch.empty((t_steps, n_envs), dtype=torch.float32, device=device)

        with torch.no_grad():
            for t in range(t_steps):
                d_obs[t].copy_(env_d.obs.to(obs_dtype) if obs_dtype != torch.float32 else env_d.obs)
                d_masks[t].copy_(env_d.masks)
                t_obs = _model_obs_for_env(env_d, teacher, t_v1_buf)
                with _autocast_bf16(device, use_amp):
                    t_logits, t_vals = teacher(t_obs)
                t_logits = t_logits.float()
                t_vals = t_vals.float()
                d_tlogits[t].copy_(t_logits)
                d_tvals[t].copy_(t_vals)
                acts, _, _ = masked_categorical_sample(t_logits, env_d.masks)
                env_d.step(acts.to(torch.int32), shaping_scale=0.0, bot_prob_pct=15)
    finally:
        env_d.close()

    b_obs = d_obs.view(total, student.obs_dim)
    b_masks = d_masks.view(total, cuda_acq.action_dim)
    b_tlogits = d_tlogits.view(total, cuda_acq.action_dim)
    b_tvals = d_tvals.view(total)

    opt = _make_adamw(student.parameters(), lr=distill_lr, device=device)
    student.train()
    for ep in range(1, epochs + 1):
        frac = (ep - 1) / max(1, epochs)
        lr_now = float(distill_lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * frac))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        perm = torch.randperm(total, device=device)
        kl_sum = 0.0
        vf_sum = 0.0
        agree = 0
        batches = 0
        for start in range(0, total, batch_size):
            mb = perm[start : start + batch_size]
            obs_mb = b_obs[mb]
            if not use_amp and obs_mb.dtype != torch.float32:
                obs_mb = obs_mb.float()
            with _autocast_bf16(device, use_amp):
                s_logits, s_vals = student(obs_mb)
            s_logits = s_logits.float()
            s_vals = s_vals.float()
            mask_mb = b_masks[mb]
            t_masked = b_tlogits[mb].masked_fill(mask_mb == 0, -1e9)
            s_masked = s_logits.masked_fill(mask_mb == 0, -1e9)
            t_logp = F.log_softmax(t_masked, dim=-1)
            t_probs = t_logp.exp()
            s_logp = F.log_softmax(s_masked, dim=-1)
            kl_terms = torch.where(mask_mb != 0, t_probs * (t_logp - s_logp), torch.zeros_like(t_probs))
            kl_loss = kl_terms.sum(dim=-1).mean()
            vf_loss = F.mse_loss(s_vals, b_tvals[mb])
            loss = kl_loss + 0.5 * vf_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

            kl_sum += float(kl_loss.detach().item())
            vf_sum += float(vf_loss.detach().item())
            agree += int((s_masked.argmax(dim=-1) == t_masked.argmax(dim=-1)).sum().item())
            batches += 1

        print(
            f"[Distill {teacher.arch}(h={teacher.hidden})->{student.arch}(h={student.hidden})] "
            f"ep {ep}/{epochs} | kl {kl_sum/max(1,batches):.4f} | vf {vf_sum/max(1,batches):.4f} | "
            f"match {100.0*agree/total:.1f}%"
        )

    del d_obs, d_masks, d_tlogits, d_tvals, b_obs, b_masks, b_tlogits, b_tvals, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Distill] finished {total} teacher states in {time.time() - t0:.1f}s")


@torch.no_grad()
def evaluate_vs_bots(
    acq: AcquireLib,
    model: AnyAcquireModel,
    device: torch.device,
    opp_diff: int,
    games_per_count: int = 40,
    seed: int = 999,
) -> Dict[int, float]:
    """Evaluates greedy RL policy (1 seat) vs scripted bots across 3, 4, 5, 6 players (CPU env)."""
    model.eval()
    results: Dict[int, float] = {}
    for np_count in (3, 4, 5, 6):
        env = VecAcquireEnv(acq, num_envs=games_per_count, seed=seed + np_count * 97, threads=4, use_v2=model.is_v2)
        env.reset_all(fixed_players=np_count, opp_diff=opp_diff, single_rl_seat=True)
        finished = np.zeros(games_per_count, dtype=bool)
        wins = 0
        guard = 0
        while not finished.all() and guard < 2000:
            guard += 1
            prev_actors = env.actors.copy()
            obs_t = torch.from_numpy(env.obs).to(device)
            mask_t = torch.from_numpy(env.masks).to(device)
            logits, _ = model(obs_t)
            masked = logits.masked_fill(mask_t == 0, -1e9)
            actions = masked.argmax(dim=-1).cpu().numpy().astype(np.int32)
            env.step(actions, shaping_scale=0.0, bot_prob_pct=100)
            for i in range(games_per_count):
                if not finished[i] and env.dones[i]:
                    finished[i] = True
                    if env.winners_mask[i] & (1 << int(prev_actors[i])):
                        wins += 1
        env.close()
        results[np_count] = wins / float(games_per_count)
    model.train()
    return results


def compute_gae(
    rewards: List[float], values: List[float], gamma: float, lam: float
) -> Tuple[List[float], List[float]]:
    n = len(rewards)
    advs = [0.0] * n
    rets = [0.0] * n
    last_gae = 0.0
    for t in reversed(range(n)):
        next_val = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * lam * last_gae
        advs[t] = last_gae
        rets[t] = last_gae + values[t]
    return advs, rets


def run_bc_warmstart(
    acq: AcquireLib,
    model: AnyAcquireModel,
    device: torch.device,
    bc_steps: int,
    fixed_players: int,
    seed: int,
    epochs: int = 4,
    batch_size: int = 1024,
) -> None:
    """Fast Behavioral Cloning warm-start from the scripted Sharp heuristic (v1 or v2)."""
    if bc_steps <= 0:
        return
    if model.is_v2 and not acq.has_bc_v2:
        print("[BC Warm-start] skipped: rebuild libacquire_env.so with `make cpu` for v2 BC support.")
        return
    if not model.is_v2 and not acq.has_bc:
        return

    t0 = time.time()
    obs_dim = acq.obs_v2_dim if model.is_v2 else acq.obs_dim
    bc_fn = acq.lib.acq_collect_bc_batch_v2 if model.is_v2 else acq.lib.acq_collect_bc_batch
    obs_np = np.zeros((bc_steps, obs_dim), dtype=np.float32)
    mask_np = np.zeros((bc_steps, acq.action_dim), dtype=np.uint8)
    act_np = np.zeros((bc_steps,), dtype=np.int32)
    bc_fn(
        bc_steps,
        fixed_players,
        seed,
        2,  # DIFF_SHARP
        obs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mask_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        act_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    b_obs = torch.from_numpy(obs_np).to(device)
    b_masks = torch.from_numpy(mask_np).to(device)
    b_acts = torch.from_numpy(act_np).long().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(bc_steps, device=device)
        losses = []
        correct = 0
        for start in range(0, bc_steps, batch_size):
            mb = perm[start : start + batch_size]
            logits, _ = model(b_obs[mb])
            masked = logits.masked_fill(b_masks[mb] == 0, -1e9)
            loss = F.cross_entropy(masked, b_acts[mb])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            correct += int((masked.argmax(dim=-1) == b_acts[mb]).sum().item())
        print(
            f"[BC Warm-start {model.arch}] epoch {ep}/{epochs} | loss {np.mean(losses):.4f} | "
            f"match Sharp {100.0 * correct / bc_steps:.1f}%"
        )
    print(f"[BC Warm-start] finished {bc_steps} Sharp samples in {time.time() - t0:.1f}s")


def ppo_update_from_buffers(
    model: AnyAcquireModel,
    optimizer: torch.optim.Optimizer,
    flat_obs: torch.Tensor,
    flat_masks: torch.Tensor,
    flat_acts: torch.Tensor,
    flat_old_logp: torch.Tensor,
    flat_advs: torch.Tensor,
    flat_rets: torch.Tensor,
    valid_idx: torch.Tensor,
    epochs: int,
    minibatch: int,
    clip: float,
    vf_coef: float,
    ent_coef_now: float,
    use_amp: bool = False,
) -> Tuple[float, float, float]:
    device = flat_obs.device
    adv_valid = flat_advs[valid_idx]
    adv_mean = adv_valid.mean()
    adv_std = adv_valid.std().clamp(min=1e-8)

    pi_sum = 0.0
    vf_sum = 0.0
    ent_sum = 0.0
    mb_count = 0
    n_valid = int(valid_idx.numel())

    for _ in range(epochs):
        perm = torch.randperm(n_valid, device=device)
        for start in range(0, n_valid, minibatch):
            mb = valid_idx[perm[start : start + minibatch]]
            with _autocast_bf16(device, use_amp):
                logits, values = model(flat_obs[mb])
            logits = logits.float()
            values = values.float()
            masked = logits.masked_fill(flat_masks[mb] == 0, -1e9)
            log_probs = F.log_softmax(masked, dim=-1)
            probs = log_probs.exp()
            new_logp = log_probs.gather(-1, flat_acts[mb].unsqueeze(-1)).squeeze(-1)
            entropy = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1).mean()

            mb_adv = (flat_advs[mb] - adv_mean) / adv_std
            ratio = (new_logp - flat_old_logp[mb]).exp()
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * mb_adv
            pi_loss = -torch.min(surr1, surr2).mean()
            vf_loss = F.mse_loss(values, flat_rets[mb])

            loss = pi_loss + vf_coef * vf_loss - ent_coef_now * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            pi_sum += float(pi_loss.detach().item())
            vf_sum += float(vf_loss.detach().item())
            ent_sum += float(entropy.detach().item())
            mb_count += 1

    denom = max(1, mb_count)
    return pi_sum / denom, vf_sum / denom, ent_sum / denom


def save_checkpoint(
    path: Path,
    model: AnyAcquireModel,
    optimizer: torch.optim.Optimizer,
    upd: int,
    total_games: int,
    best_sharp_wr: float,
    best_champ_wr: float = -1.0,
) -> None:
    payload = {
        "arch": model.arch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": upd,
        "total_games": total_games,
        "best_sharp_wr": best_sharp_wr,
        "best_champ_wr": best_champ_wr,
        "hidden": model.hidden,
    }
    if isinstance(model, AcquireCnnV2):
        payload["cnn_channels"] = model.cnn_channels
        payload["proj_channels"] = model.proj_channels
    torch.save(payload, path)


def maybe_eval_and_export(
    eval_fn,
    model: AnyAcquireModel,
    optimizer: torch.optim.Optimizer,
    out_dir: Path,
    export_path: Path,
    upd: int,
    total_games: int,
    best_sharp_wr: float,
    best_champ_wr: float,
    t_start: float,
    eval_seed: int,
    champ_eval_fn=None,
    champ_is_v1: bool = False,
) -> Tuple[float, float]:
    wr_casual = eval_fn(0, eval_seed)
    wr_bal = eval_fn(1, eval_seed + 13)
    wr_sharp = eval_fn(2, eval_seed + 29)
    avg_sharp = float(np.mean(list(wr_sharp.values())))
    avg_bal = float(np.mean(list(wr_bal.values())))
    avg_cas = float(np.mean(list(wr_casual.values())))

    msg = (
        f"  [EVAL] vs casual { {k: round(v*100,1) for k,v in wr_casual.items()} } ({avg_cas*100:.1f}%) | "
        f"balanced { {k: round(v*100,1) for k,v in wr_bal.items()} } ({avg_bal*100:.1f}%) | "
        f"sharp { {k: round(v*100,1) for k,v in wr_sharp.items()} } (avg {avg_sharp*100:.1f}%)"
    )

    wr_champ = None
    avg_champ = -1.0
    if champ_eval_fn is not None:
        wr_champ = champ_eval_fn(eval_seed + 71)
        avg_champ = float(np.mean(list(wr_champ.values())))
        label = "TYCOON-V1" if champ_is_v1 else "CHAMP"
        msg += f" | {label} { {k: round(v*100,1) for k,v in wr_champ.items()} } (avg {avg_champ*100:.1f}%)"
    print(msg)

    meta = {
        "update": upd,
        "games": total_games,
        "arch": model.arch,
        "vsSharpAvg": round(avg_sharp, 4),
        "vsBalancedAvg": round(avg_bal, 4),
        "vsCasualAvg": round(avg_cas, 4),
        "vsSharpByPlayers": {str(k): round(v, 4) for k, v in wr_sharp.items()},
        "elapsedSec": round(time.time() - t_start, 1),
    }
    if wr_champ is not None:
        meta["vsChampAvg"] = round(avg_champ, 4)
        meta["vsChampByPlayers"] = {str(k): round(v, 4) for k, v in wr_champ.items()}
        if champ_is_v1:
            meta["vsTycoonV1Avg"] = round(avg_champ, 4)
            meta["vsTycoonV1ByPlayers"] = {str(k): round(v, 4) for k, v in wr_champ.items()}

    if avg_sharp > best_sharp_wr:
        best_sharp_wr = avg_sharp
        save_checkpoint(
            out_dir / ("best_vs_sharp.pt" if champ_eval_fn is not None else "best.pt"),
            model, optimizer, upd, total_games, best_sharp_wr, best_champ_wr,
        )
        if champ_eval_fn is None:
            export_model_json(model, export_path, meta)
            print(f"  [EXPORT] saved new best {model.arch} model -> {export_path} (vs sharp {avg_sharp*100:.1f}%)")

    if champ_eval_fn is not None and avg_champ > best_champ_wr:
        best_champ_wr = avg_champ
        save_checkpoint(out_dir / "best.pt", model, optimizer, upd, total_games, best_sharp_wr, best_champ_wr)
        export_model_json(model, export_path, meta)
        label = "tycoon-v1" if champ_is_v1 else "champ"
        print(
            f"  [EXPORT] saved new best {model.arch} model -> {export_path} "
            f"(vs {label} {avg_champ*100:.1f}%, vs sharp {avg_sharp*100:.1f}%)"
        )

    save_checkpoint(out_dir / "latest.pt", model, optimizer, upd, total_games, best_sharp_wr, best_champ_wr)
    return best_sharp_wr, best_champ_wr


def _sample_pfsp_index(win_rates: List[float], rng: np.random.Generator) -> int:
    """Prioritized Fictitious Self-Play: favor past snapshots the learner currently beats least often."""
    if len(win_rates) <= 1:
        return 0
    weights = np.array([(1.0 - max(0.0, min(1.0, wr))) ** 2 + 0.05 for wr in win_rates], dtype=np.float64)
    probs = weights / weights.sum()
    return int(rng.choice(len(win_rates), p=probs))


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train Acquire RL agent (Tycoon v2 CNN/ResNet or v1 MLP).")
    parser.add_argument("--arch", choices=["cnn_v2", "mlp_v1"], default="cnn_v2")
    parser.add_argument("--backend", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--lib", type=str, default=str(script_dir / "libacquire_env.so"))
    parser.add_argument("--cuda-lib", type=str, default=str(script_dir / "libacquire_cuda.so"))
    parser.add_argument("--envs", type=int, default=0, help="0=auto (2048 cuda, 256 cpu)")
    parser.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 4) // 2))
    parser.add_argument("--players", type=int, default=0, help="0=mixed 3-6, or pin 3..6")
    parser.add_argument("--hidden", type=int, default=0, help="0=auto (384 cnn_v2, 256 mlp_v1)")
    parser.add_argument("--cnn-channels", type=int, default=32)
    parser.add_argument("--proj-channels", type=int, default=8)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--target-games", type=int, default=0, help="Optional stop after reaching N total games")
    parser.add_argument("--steps-per-update", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=0, help="0=auto (4096 cuda, 1024 cpu)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.006, help="Initial entropy bonus")
    parser.add_argument("--ent-coef-end", type=float, default=0.0005, help="Final annealed entropy bonus")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--shaping", type=float, default=0.25, help="Initial relative net-worth shaping")
    parser.add_argument("--shaping-end", type=float, default=0.0, help="Final annealed shaping (0.0 = pure win/rank)")
    parser.add_argument("--bc-steps", type=int, default=0, help="Optional Sharp BC warm-start samples")
    parser.add_argument("--distill-from", type=str, default="", help="Optional teacher .pt for KL+value distillation")
    parser.add_argument("--distill-from-json", type=str, default="", help="Optional teacher JSON (v1 or v2) for distillation")
    parser.add_argument("--distill-steps", type=int, default=524288, help="GPU teacher states for distillation (bf16 buffered)")
    parser.add_argument("--distill-epochs", type=int, default=12, help="Distillation epochs")
    parser.add_argument("--distill-lr", type=float, default=2e-3, help="Initial distillation learning rate")
    parser.add_argument("--no-amp", action="store_true", help="Disable bfloat16 autocast on CUDA")
    parser.add_argument("--champion", type=str, default="", help="Optional frozen .pt champion for head-to-head eval")
    parser.add_argument("--champion-json", type=str, default="", help="Optional frozen JSON champion (e.g. ../public/models/acquire-rl.json)")
    parser.add_argument("--opp-frac", type=float, default=0.0, help="Fraction of envs vs PFSP league pool / champion")
    parser.add_argument("--opp-refresh", type=int, default=80, help="Updates between league pool snapshot refreshes")
    parser.add_argument("--pool-size", type=int, default=10, help="Max PFSP rolling past-self snapshots")
    parser.add_argument("--champ-prob", type=float, default=0.30, help="Probability league slice plays pinned champion")
    parser.add_argument("--bot-prob", type=int, default=35, help="% of main episodes played vs scripted bots")
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-games", type=int, default=200, help="Eval games per player count (3/4/5/6)")
    parser.add_argument("--eval-seed", type=int, default=50000, help="Fixed paired eval seed suite")
    parser.add_argument("--save-every", type=int, default=0, help="Optional periodic snapshot interval (updates)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--export", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    use_amp = False
    if device.type == "cuda":
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        bf16_ok = (not hasattr(torch.cuda, "is_bf16_supported")) or bool(torch.cuda.is_bf16_supported())
        use_amp = (not args.no_amp) and bf16_ok

    use_v2 = args.arch == "cnn_v2"
    hidden = args.hidden if args.hidden > 0 else (384 if use_v2 else 256)
    default_export = "../public/models/acquire-rl-v2.json" if use_v2 else "../public/models/acquire-rl.json"
    default_out = "checkpoints_v2" if use_v2 else "checkpoints"
    export_path = Path(args.export if args.export else default_export)
    out_dir = Path(args.out_dir if args.out_dir else default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cuda_lib_path = Path(args.cuda_lib).expanduser().resolve()
    use_cuda_env = False
    if args.backend == "cuda":
        use_cuda_env = True
    elif args.backend == "auto":
        use_cuda_env = device.type == "cuda" and cuda_lib_path.exists()

    if use_cuda_env and device.type != "cuda":
        raise RuntimeError("--backend cuda requires --device cuda (NVIDIA GPU / PyTorch CUDA).")

    num_envs = args.envs if args.envs > 0 else (2048 if use_cuda_env else 256)
    minibatch = args.minibatch if args.minibatch > 0 else (4096 if use_cuda_env else 1024)

    cpu_acq: Optional[AcquireLib] = None
    cuda_acq: Optional[AcquireCudaLib] = None
    if use_cuda_env:
        cuda_acq = AcquireCudaLib(cuda_lib_path)
        if use_v2 and not cuda_acq.has_v2:
            raise RuntimeError("libacquire_cuda.so lacks v2 exports. Rebuild with: cd rl && make cuda CUDA_ARCH=sm_89")
        v1_obs_dim = cuda_acq.obs_dim
        obs_dim = cuda_acq.obs_v2_dim if use_v2 else cuda_acq.obs_dim
        action_dim = cuda_acq.action_dim
        roll_vram_mb = (num_envs * args.steps_per_update * (obs_dim * 4 + action_dim + 48)) / (1024 * 1024)
        print(
            f"[Acquire RL] arch={args.arch} backend=ZERO-COPY-CUDA device={device} envs={num_envs} "
            f"T={args.steps_per_update} mb={minibatch} hidden={hidden} "
            f"obs={obs_dim} players={args.players or 'mixed(3-6)'} rollout_vram~{roll_vram_mb:.0f}MB"
        )
    else:
        cpu_acq = AcquireLib(args.lib)
        if use_v2 and not cpu_acq.has_v2:
            raise RuntimeError("libacquire_env.so lacks v2 exports. Rebuild with: cd rl && make cpu")
        v1_obs_dim = cpu_acq.obs_dim
        obs_dim = cpu_acq.obs_v2_dim if use_v2 else cpu_acq.obs_dim
        action_dim = cpu_acq.action_dim
        print(
            f"[Acquire RL] arch={args.arch} backend=CPU threads={args.threads} device={device} envs={num_envs} "
            f"T={args.steps_per_update} mb={minibatch} hidden={hidden} "
            f"obs={obs_dim} players={args.players or 'mixed(3-6)'}"
        )

    if use_v2:
        model: AnyAcquireModel = AcquireCnnV2(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden=hidden,
            cnn_channels=args.cnn_channels,
            proj_channels=args.proj_channels,
        ).to(device)
    else:
        model = AcquireActorCritic(obs_dim, action_dim, hidden=hidden).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Acquire RL] model params={n_params:,} amp={'bf16' if use_amp else 'fp32'} "
        f"export={export_path} out_dir={out_dir}"
    )
    optimizer = _make_adamw(model.parameters(), lr=args.lr, device=device)

    start_update = 1
    total_games_done = 0
    best_sharp_wr = -1.0
    best_champ_wr = -1.0

    champion_model: Optional[AnyAcquireModel] = None
    champ_is_v1 = False
    if args.champion_json:
        champion_model, champ_data = load_model_from_json(args.champion_json, device)
        champion_model.eval()
        champ_is_v1 = not champion_model.is_v2
        prev_sharp = champ_data.get("meta", {}).get("vsSharpAvg")
        sharp_str = f", vsSharp={prev_sharp*100:.1f}%" if isinstance(prev_sharp, (int, float)) else ""
        print(
            f"[Acquire RL] loaded JSON champion ({args.champion_json}, arch={champion_model.arch}, "
            f"hidden={champion_model.hidden}{sharp_str})"
        )
    elif args.champion:
        champion_model, _ = load_model_from_checkpoint(args.champion, v1_obs_dim, action_dim, device)
        champion_model.eval()
        champ_is_v1 = not champion_model.is_v2
        print(
            f"[Acquire RL] loaded checkpoint champion ({args.champion}, arch={champion_model.arch}, "
            f"hidden={champion_model.hidden})"
        )

    if args.resume and Path(args.resume).exists():
        ckpt = safe_torch_load(args.resume, device)
        ckpt_arch = ckpt.get("arch", "cnn_v2" if "conv0.weight" in ckpt["model"] else "mlp_v1")
        if ckpt_arch != model.arch:
            raise ValueError(f"Checkpoint arch ({ckpt_arch}) != --arch ({model.arch}).")
        ckpt_hidden = int(ckpt.get("hidden", ckpt["model"]["fc1.weight"].shape[0]))
        if ckpt_hidden != model.hidden:
            raise ValueError(f"Checkpoint hidden ({ckpt_hidden}) != --hidden ({model.hidden}). Pass --hidden {ckpt_hidden}.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt.get("update", 0)) + 1
        total_games_done = int(ckpt.get("total_games", 0))
        best_sharp_wr = float(ckpt.get("best_sharp_wr", -1.0))
        best_champ_wr = float(ckpt.get("best_champ_wr", -1.0))
        if best_sharp_wr < 0.0 and champion_model is None:
            existing_best = read_existing_export_best(export_path)
            if existing_best >= 0.0:
                best_sharp_wr = existing_best
                print(f"[Acquire RL] initialized best_sharp_wr={best_sharp_wr*100:.1f}% from {export_path}")
        print(
            f"[Acquire RL] resumed from {args.resume} at update {start_update} "
            f"(games={total_games_done}, best_vs_sharp={max(0.0, best_sharp_wr)*100:.1f}%, "
            f"best_vs_champ={max(0.0, best_champ_wr)*100:.1f}%)"
        )
    elif (args.distill_from or args.distill_from_json) and use_cuda_env and cuda_acq is not None:
        if args.distill_from_json:
            teacher_model, _ = load_model_from_json(args.distill_from_json, device)
        else:
            teacher_model, _ = load_model_from_checkpoint(args.distill_from, v1_obs_dim, action_dim, device)
        run_distillation_cuda(
            cuda_acq,
            teacher_model,
            model,
            device,
            args.distill_steps,
            args.distill_epochs,
            args.players,
            args.seed + 777,
            use_amp=use_amp,
            distill_lr=args.distill_lr,
        )
        del teacher_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        optimizer = _make_adamw(model.parameters(), lr=args.lr, device=device)
    elif args.bc_steps > 0:
        if cpu_acq is None and Path(args.lib).expanduser().resolve().exists():
            cpu_acq = AcquireLib(args.lib)
        if cpu_acq is not None:
            run_bc_warmstart(cpu_acq, model, device, args.bc_steps, args.players, args.seed + 777)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5)
        else:
            print("[BC Warm-start] skipped: build libacquire_env.so with `make cpu` to enable BC.")

    t_start = time.time()

    if use_cuda_env and cuda_acq is not None:
        opp_envs = int(num_envs * max(0.0, min(0.5, args.opp_frac)))
        main_envs = num_envs - opp_envs

        env = CudaAcquireVecEnv(cuda_acq, num_envs=main_envs, device=device, use_v2=use_v2)
        opp_env: Optional[CudaAcquireVecEnv] = (
            CudaAcquireVecEnv(cuda_acq, num_envs=opp_envs, device=device, use_v2=use_v2) if opp_envs > 0 else None
        )
        eval_env = CudaAcquireVecEnv(cuda_acq, num_envs=args.eval_games, device=device, use_v2=use_v2)

        env.reset_all(fixed_players=args.players, opp_diff=2, single_rl_seat=False, seed=args.seed)
        if opp_env is not None:
            opp_env.reset_all(fixed_players=args.players, opp_diff=2, single_rl_seat=False, seed=args.seed + 555)

        # Wider PFSP rolling past-self pool + optional pinned champion (v1 or v2!)
        max_pool = max(1, args.pool_size)
        opp_pool_snaps: List[dict] = []
        opp_pool_wrs: List[float] = []
        active_pool_idx: int = 0
        champ_league_wr: float = 0.5
        opp_playing_champ: bool = False
        opp_snap_model: Optional[AnyAcquireModel] = None
        active_opp_model: Optional[AnyAcquireModel] = None
        opp_v1_buf: Optional[torch.Tensor] = None

        if opp_env is not None:
            if use_v2:
                opp_snap_model = AcquireCnnV2(
                    obs_dim=obs_dim,
                    action_dim=action_dim,
                    hidden=model.hidden,
                    cnn_channels=args.cnn_channels,
                    proj_channels=args.proj_channels,
                ).to(device)
            else:
                opp_snap_model = AcquireActorCritic(obs_dim, action_dim, hidden=model.hidden).to(device)
            opp_snap_model.load_state_dict(model.state_dict())
            opp_snap_model.eval()
            opp_pool_snaps.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            opp_pool_wrs.append(0.5)
            if champion_model is not None:
                active_opp_model = champion_model
                opp_playing_champ = True
                if use_v2 and not champion_model.is_v2:
                    opp_v1_buf = torch.zeros((opp_envs, v1_obs_dim), dtype=torch.float32, device=device)
            else:
                active_opp_model = opp_snap_model
            print(
                f"[Acquire RL] PFSP league enabled: main_envs={main_envs} opp_envs={opp_envs} "
                f"pool_size={max_pool} refresh={args.opp_refresh} champ_prob={args.champ_prob:.2f}"
            )

        T = args.steps_per_update
        N = num_envs
        roll_obs = torch.empty((T, N, obs_dim), dtype=torch.float32, device=device)
        roll_masks = torch.empty((T, N, action_dim), dtype=torch.uint8, device=device)
        roll_actors = torch.empty((T, N), dtype=torch.int32, device=device)
        roll_acts = torch.empty((T, N), dtype=torch.int64, device=device)
        roll_logp = torch.empty((T, N), dtype=torch.float32, device=device)
        roll_vals = torch.empty((T, N), dtype=torch.float32, device=device)
        roll_rews = torch.empty((T, N), dtype=torch.float32, device=device)
        roll_dones = torch.empty((T, N), dtype=torch.uint8, device=device)
        roll_term = torch.empty((T, N, MAX_PLAYERS), dtype=torch.float32, device=device)

        flat_obs = roll_obs.view(T * N, obs_dim)
        flat_masks = roll_masks.view(T * N, action_dim)
        flat_acts = roll_acts.view(T * N)
        flat_logp = roll_logp.view(T * N)

        eval_fn = lambda opp_diff, s: evaluate_vs_bots_cuda(eval_env, model, opp_diff, seed=s)
        champ_eval_fn = (
            (lambda s: evaluate_head_to_head_cuda(eval_env, model, champion_model, seed=s))
            if champion_model is not None
            else None
        )

        if (args.distill_from or args.distill_from_json or champion_model is not None) and args.eval_every > 0:
            best_sharp_wr, best_champ_wr = maybe_eval_and_export(
                eval_fn,
                model,
                optimizer,
                out_dir,
                export_path,
                start_update - 1,
                total_games_done,
                best_sharp_wr,
                best_champ_wr,
                t_start,
                args.eval_seed,
                champ_eval_fn=champ_eval_fn,
                champ_is_v1=champ_is_v1,
            )

        rng_pool = np.random.default_rng(args.seed + 9999)

        try:
            for upd in range(start_update, start_update + args.updates):
                local_upd = upd - start_update
                frac = min(1.0, local_upd / max(1, args.updates))
                shaping_now = args.shaping + (args.shaping_end - args.shaping) * frac
                ent_coef_now = args.ent_coef + (args.ent_coef_end - args.ent_coef) * frac
                lr_now = float(args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                if opp_env is not None and opp_snap_model is not None and args.opp_refresh > 0:
                    if local_upd > 0 and local_upd % args.opp_refresh == 0:
                        opp_pool_snaps.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                        opp_pool_wrs.append(0.5)
                        if len(opp_pool_snaps) > max_pool:
                            # Keep oldest anchor? No, evict the snapshot the learner dominates most easily
                            # after preserving newest entries so pool stays diverse and challenging.
                            evict_idx = int(np.argmax(opp_pool_wrs[:-2])) if len(opp_pool_wrs) > 3 else 0
                            opp_pool_snaps.pop(evict_idx)
                            opp_pool_wrs.pop(evict_idx)
                        if champion_model is not None and rng_pool.random() < max(0.0, min(1.0, args.champ_prob)):
                            active_opp_model = champion_model
                            opp_playing_champ = True
                        else:
                            active_pool_idx = _sample_pfsp_index(opp_pool_wrs, rng_pool)
                            opp_snap_model.load_state_dict(opp_pool_snaps[active_pool_idx])
                            opp_snap_model.eval()
                            active_opp_model = opp_snap_model
                            opp_playing_champ = False

                torch.cuda.synchronize(device)
                t_roll = time.time()
                model.eval()
                league_done = torch.zeros((), dtype=torch.int64, device=device)
                league_wins = torch.zeros((), dtype=torch.int64, device=device)

                with torch.no_grad():
                    for t in range(T):
                        # Main self-play + scripted bot slice
                        roll_obs[t, :main_envs].copy_(env.obs)
                        roll_masks[t, :main_envs].copy_(env.masks)
                        roll_actors[t, :main_envs].copy_(env.actors)

                        with _autocast_bf16(device, use_amp):
                            logits, values = model(env.obs)
                        logits = logits.float()
                        values = values.float()
                        actions_t, logp_t, _ = masked_categorical_sample(logits, env.masks)
                        roll_acts[t, :main_envs].copy_(actions_t)
                        roll_logp[t, :main_envs].copy_(logp_t)
                        roll_vals[t, :main_envs].copy_(values)

                        env.step(actions_t.to(torch.int32), shaping_scale=shaping_now, bot_prob_pct=args.bot_prob)
                        roll_rews[t, :main_envs].copy_(env.rewards)
                        roll_dones[t, :main_envs].copy_(env.dones)
                        roll_term[t, :main_envs].copy_(env.term_rewards)

                        # PFSP league slice: seat 0 = learner, seats 1..N-1 = PFSP snapshot / champion (v1 or v2)
                        if opp_env is not None and active_opp_model is not None:
                            roll_obs[t, main_envs:].copy_(opp_env.obs)
                            roll_masks[t, main_envs:].copy_(opp_env.masks)
                            roll_actors[t, main_envs:].copy_(opp_env.actors)

                            with _autocast_bf16(device, use_amp):
                                l_logits, l_vals = model(opp_env.obs)
                            l_logits = l_logits.float()
                            l_vals = l_vals.float()
                            l_acts, l_logp, _ = masked_categorical_sample(l_logits, opp_env.masks)
                            opp_obs_in = _model_obs_for_env(opp_env, active_opp_model, opp_v1_buf)
                            with _autocast_bf16(device, use_amp):
                                o_logits, _ = active_opp_model(opp_obs_in)
                            o_logits = o_logits.float()
                            o_acts, _, _ = masked_categorical_sample(o_logits, opp_env.masks)
                            exec_acts = torch.where(opp_env.actors == 0, l_acts, o_acts)

                            roll_acts[t, main_envs:].copy_(l_acts)
                            roll_logp[t, main_envs:].copy_(l_logp)
                            roll_vals[t, main_envs:].copy_(l_vals)

                            opp_env.step(exec_acts.to(torch.int32), shaping_scale=shaping_now, bot_prob_pct=0)
                            roll_rews[t, main_envs:].copy_(opp_env.rewards)
                            roll_dones[t, main_envs:].copy_(opp_env.dones)
                            roll_term[t, main_envs:].copy_(opp_env.term_rewards)

                            d_m = opp_env.dones == 1
                            league_done += d_m.sum()
                            league_wins += (d_m & ((opp_env.winners_mask & 1) == 1)).sum()

                advs, rets, valid = compute_gpu_gae(
                    roll_actors, roll_rews, roll_vals, roll_dones, roll_term, args.gamma, args.gae_lambda
                )
                if opp_env is not None:
                    valid[:, main_envs:] &= roll_actors[:, main_envs:] == 0
                torch.cuda.synchronize(device)
                roll_dt = time.time() - t_roll

                if opp_env is not None:
                    ld = int(league_done.item())
                    if ld > 0:
                        emp_wr = float(league_wins.item()) / float(ld)
                        if opp_playing_champ:
                            champ_league_wr = 0.85 * champ_league_wr + 0.15 * emp_wr
                        else:
                            opp_pool_wrs[active_pool_idx] = 0.8 * opp_pool_wrs[active_pool_idx] + 0.2 * emp_wr

                games_done_upd = int(roll_dones.sum().item())
                total_games_done += games_done_upd
                valid_idx = valid.view(T * N).nonzero(as_tuple=True)[0]
                if valid_idx.numel() < max(minibatch, 2048):
                    continue

                t_opt = time.time()
                model.train()
                pi_l, vf_l, ent_l = ppo_update_from_buffers(
                    model,
                    optimizer,
                    flat_obs,
                    flat_masks,
                    flat_acts,
                    flat_logp,
                    advs.view(T * N),
                    rets.view(T * N),
                    valid_idx,
                    args.epochs,
                    minibatch,
                    args.clip,
                    args.vf_coef,
                    ent_coef_now,
                    use_amp=use_amp,
                )
                torch.cuda.synchronize(device)
                opt_dt = time.time() - t_opt

                steps_collected = T * N
                elapsed = max(1e-3, time.time() - t_start)
                gps = games_done_upd / max(1e-3, roll_dt + opt_dt)
                league_tag = ""
                if opp_env is not None:
                    src = "champ" if opp_playing_champ else f"p{active_pool_idx}/{len(opp_pool_snaps)}"
                    wr_now = champ_league_wr if opp_playing_champ else opp_pool_wrs[active_pool_idx]
                    league_tag = f" | lg {src}({wr_now*100:.0f}%)"
                print(
                    f"upd {upd:4d} | games {total_games_done:7d} | valid {int(valid_idx.numel()):6d} | "
                    f"pi {pi_l:+.4f} vf {vf_l:.4f} ent {ent_l:.3f} | shape {shaping_now:.3f}{league_tag} | "
                    f"{steps_collected/max(1e-3, roll_dt):.0f} sps | {gps:.0f} g/s | opt {opt_dt:.2f}s | {elapsed/60:.1f}m"
                )

                if args.save_every > 0 and upd % args.save_every == 0:
                    save_checkpoint(
                        out_dir / f"snap_upd{upd:05d}.pt",
                        model, optimizer, upd, total_games_done, best_sharp_wr, best_champ_wr,
                    )

                should_stop = args.target_games > 0 and total_games_done >= args.target_games
                if upd % args.eval_every == 0 or upd == start_update + args.updates - 1 or should_stop:
                    best_sharp_wr, best_champ_wr = maybe_eval_and_export(
                        eval_fn,
                        model,
                        optimizer,
                        out_dir,
                        export_path,
                        upd,
                        total_games_done,
                        best_sharp_wr,
                        best_champ_wr,
                        t_start,
                        args.eval_seed,
                        champ_eval_fn=champ_eval_fn,
                        champ_is_v1=champ_is_v1,
                    )
                if should_stop:
                    print(f"[Acquire RL] reached target_games={args.target_games} (total={total_games_done}). Done.")
                    break
        finally:
            env.close()
            if opp_env is not None:
                opp_env.close()
            eval_env.close()
        return

    # ------------------------------------------------------------------
    # CPU vectorized environment fallback
    # ------------------------------------------------------------------
    assert cpu_acq is not None
    env_cpu = VecAcquireEnv(cpu_acq, num_envs=num_envs, seed=args.seed, threads=args.threads, use_v2=use_v2)
    env_cpu.reset_all(fixed_players=args.players, opp_diff=2, single_rl_seat=False)

    if args.bc_steps > 0 and not args.resume:
        wr_sharp = evaluate_vs_bots(cpu_acq, model, device, 2, min(args.eval_games, 80), seed=args.seed)
        print(
            f"[BC EVAL] vs sharp { {k: round(v*100,1) for k,v in wr_sharp.items()} } "
            f"(avg {float(np.mean(list(wr_sharp.values())))*100:.1f}%)"
        )

    open_trajs: Dict[Tuple[int, int], List[tuple]] = defaultdict(list)
    completed_obs: List[np.ndarray] = []
    completed_masks: List[np.ndarray] = []
    completed_acts: List[int] = []
    completed_logp: List[float] = []
    completed_advs: List[float] = []
    completed_rets: List[float] = []

    eval_fn_cpu = lambda opp_diff, s: evaluate_vs_bots(cpu_acq, model, device, opp_diff, args.eval_games, seed=s)

    try:
        for upd in range(start_update, start_update + args.updates):
            local_upd = upd - start_update
            frac = min(1.0, local_upd / max(1, args.updates))
            shaping_now = args.shaping + (args.shaping_end - args.shaping) * frac
            ent_coef_now = args.ent_coef + (args.ent_coef_end - args.ent_coef) * frac
            lr_now = float(args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            t_roll = time.time()
            steps_collected = 0
            for _ in range(args.steps_per_update):
                obs_np = env_cpu.obs.copy()
                mask_np = env_cpu.masks.copy()
                actors_np = env_cpu.actors.copy()

                obs_t = torch.from_numpy(obs_np).to(device)
                mask_t = torch.from_numpy(mask_np).to(device)
                with torch.no_grad():
                    logits, values = model(obs_t)
                    actions_t, logp_t, _ = masked_categorical_sample(logits, mask_t)

                actions_np = actions_t.cpu().numpy().astype(np.int32)
                logp_np = logp_t.cpu().numpy().astype(np.float32)
                values_np = values.cpu().numpy().astype(np.float32)

                env_cpu.step(actions_np, shaping_scale=shaping_now, bot_prob_pct=args.bot_prob)
                steps_collected += num_envs

                for i in range(num_envs):
                    p = int(actors_np[i])
                    if p >= 0:
                        open_trajs[(i, p)].append(
                            (obs_np[i], mask_np[i], int(actions_np[i]), float(logp_np[i]), float(values_np[i]), float(env_cpu.rewards[i]))
                        )
                    if env_cpu.dones[i]:
                        total_games_done += 1
                        np_count = int(env_cpu.num_players[i])
                        for seat in range(np_count):
                            traj = open_trajs.pop((i, seat), None)
                            if not traj:
                                continue
                            if seat != p:
                                last = traj[-1]
                                traj[-1] = (
                                    last[0], last[1], last[2], last[3], last[4],
                                    last[5] + float(env_cpu.term_rewards[i, seat]),
                                )
                            rews = [x[5] for x in traj]
                            vals = [x[4] for x in traj]
                            advs, rets = compute_gae(rews, vals, args.gamma, args.gae_lambda)
                            for x, a, r in zip(traj, advs, rets):
                                completed_obs.append(x[0])
                                completed_masks.append(x[1])
                                completed_acts.append(x[2])
                                completed_logp.append(x[3])
                                completed_advs.append(a)
                                completed_rets.append(r)

            roll_dt = time.time() - t_roll
            if len(completed_obs) < max(minibatch, 2048):
                continue

            t_opt = time.time()
            b_obs = torch.from_numpy(np.asarray(completed_obs, dtype=np.float32)).to(device)
            b_masks = torch.from_numpy(np.asarray(completed_masks, dtype=np.uint8)).to(device)
            b_acts = torch.tensor(completed_acts, dtype=torch.long, device=device)
            b_old_logp = torch.tensor(completed_logp, dtype=torch.float32, device=device)
            b_advs = torch.tensor(completed_advs, dtype=torch.float32, device=device)
            b_rets = torch.tensor(completed_rets, dtype=torch.float32, device=device)
            valid_idx = torch.arange(b_obs.shape[0], device=device)

            pi_l, vf_l, ent_l = ppo_update_from_buffers(
                model,
                optimizer,
                b_obs,
                b_masks,
                b_acts,
                b_old_logp,
                b_advs,
                b_rets,
                valid_idx,
                args.epochs,
                minibatch,
                args.clip,
                args.vf_coef,
                ent_coef_now,
            )

            n_samples = len(completed_obs)
            completed_obs.clear()
            completed_masks.clear()
            completed_acts.clear()
            completed_logp.clear()
            completed_advs.clear()
            completed_rets.clear()

            opt_dt = time.time() - t_opt
            print(
                f"upd {upd:4d} | games {total_games_done:7d} | batch {n_samples:6d} | "
                f"pi {pi_l:+.4f} vf {vf_l:.4f} ent {ent_l:.3f} | "
                f"shape {shaping_now:.3f} | {steps_collected/max(1e-3, roll_dt):.0f} sps | opt {opt_dt:.2f}s"
            )

            should_stop = args.target_games > 0 and total_games_done >= args.target_games
            if upd % args.eval_every == 0 or upd == start_update + args.updates - 1 or should_stop:
                best_sharp_wr, best_champ_wr = maybe_eval_and_export(
                    eval_fn_cpu,
                    model,
                    optimizer,
                    out_dir,
                    export_path,
                    upd,
                    total_games_done,
                    best_sharp_wr,
                    best_champ_wr,
                    t_start,
                    args.eval_seed,
                )
            if should_stop:
                print(f"[Acquire RL] reached target_games={args.target_games} (total={total_games_done}). Done.")
                break
    finally:
        env_cpu.close()


if __name__ == "__main__":
    main()
