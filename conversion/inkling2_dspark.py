"""Inkling-2-Mini DSpark drafter (mtp.safetensors) as a DFLASH GGUF.

The drafter ships a single shard, mtp.safetensors, with unprefixed tensor names
(layers.{0,1,2}.*, markov_head.*, fuse_weight, mask_embed, norm.weight). It has
no embed/lm_head: the target's lm_head is shared at runtime. Its hparams live in
config.json["mtp_config"] (nested), not in the flat dspark_* keys the mixin wants,
so they are rebuilt here before dspark_init().

Target tap ids are written RAW (target_layer_ids_raw). The dspark.py "+1" shift
and target_layers are deliberately not written until the looped-target tap
semantics are confirmed (see DRAFTER_SPEC.txt section 2.2).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, TextModel, ModelBase, gguf, logger
from .dspark import DSparkDraftMixin
from .inkling2 import Inkling2Model

_MTP_FILE = "mtp.safetensors"

# FOLD (DRAFTER_SPEC 4.4): the markov bias is lm_head(hidden_out(latent) + b). Folding the two linear
# maps offline removes the per-step V x H lm_head matvec from the draft:
#     markov_fold.weight [V, R] = lm_head.W @ hidden_out.W      (V x H  @  H x R)
#     markov_fold.bias   [V]    = lm_head.W @ hidden_out.b
# lm_head.W is the TARGET's output.weight; it is read from the target GGUF (unquantized BF16 there).
# Regenerate this drafter whenever the target lm_head changes. Computed in float64, stored BF16.
_FOLD_SRC = ("markov_head.hidden_out.weight", "markov_head.hidden_out.bias")
_FOLD_TARGET_GGUF = os.environ.get(
    "INKLING_FOLD_TARGET_GGUF", "/home/kmbandy/models/inkling2-mini/Inkling-2-Mini-native.gguf")
_DFLASH = gguf.MODEL_ARCH.DFLASH
_MT = gguf.MODEL_TENSOR

# root (unprefixed) tensors -> (GGUF id, suffix)
_ROOT_MAP: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
    "fuse_weight":                    (_MT.DFLASH_FUSE_WEIGHT, ".weight"),
    "mask_embed":                     (_MT.DSPARK_MASK_EMBD, ".weight"),
    "norm.weight":                    (_MT.OUTPUT_NORM, ".weight"),
    "markov_head.markov_w1.weight":   (_MT.DSPARK_MARKOV_W1, ".weight"),
    "markov_head.rnn_proj.weight":    (_MT.DSPARK_JOINT_PROJ, ".weight"),
    "markov_head.rnn_proj.bias":      (_MT.DSPARK_JOINT_PROJ, ".bias"),
    "markov_head.hidden_out.weight":  (_MT.DFLASH_HIDDEN_OUT, ".weight"),
    "markov_head.hidden_out.bias":    (_MT.DFLASH_HIDDEN_OUT, ".bias"),
    "markov_head.dflare_norm.weight": (_MT.DFLASH_MARKOV_DFLARE_NORM, ".weight"),
}

# per-stage tensors (layers.{i}.<rest>) -> (GGUF id, suffix)
_LAYER_MAP: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
    "input_layernorm.weight":           (_MT.ATTN_NORM, ".weight"),
    "dflare_norm.weight":               (_MT.DFLASH_DFLARE_NORM, ".weight"),
    "self_attn.q_proj.weight":          (_MT.ATTN_Q, ".weight"),
    "self_attn.k_proj.weight":          (_MT.ATTN_K, ".weight"),
    "self_attn.v_proj.weight":          (_MT.ATTN_V, ".weight"),
    "self_attn.o_proj.weight":          (_MT.ATTN_OUT, ".weight"),
    "self_attn.q_norm.weight":          (_MT.ATTN_Q_NORM, ".weight"),
    "self_attn.k_norm.weight":          (_MT.ATTN_K_NORM, ".weight"),
    "self_attn.k_proj_ctx.weight":      (_MT.DFLASH_K_PROJ_CTX, ".weight"),
    "self_attn.v_proj_ctx.weight":      (_MT.DFLASH_V_PROJ_CTX, ".weight"),
    "self_attn.k_norm_ctx.weight":      (_MT.DFLASH_K_NORM_CTX, ".weight"),
    "post_attention_layernorm.weight":  (_MT.FFN_NORM, ".weight"),
    "mlp.gate_proj.weight":             (_MT.FFN_GATE, ".weight"),
    "mlp.up_proj.weight":               (_MT.FFN_UP, ".weight"),
    "mlp.down_proj.weight":             (_MT.FFN_DOWN, ".weight"),
}


@ModelBase.register("Inkling2DSparkDraftModel")
class Inkling2DSparkModel(DSparkDraftMixin, TextModel):
    """Inkling-2-Mini DSpark drafter. Not auto-routed: driven explicitly (see WP-D1 report)."""
    model_arch = gguf.MODEL_ARCH.DFLASH

    def __init__(self, dir_model: Path, *args, **kwargs):
        super().__init__(dir_model, *args, **kwargs)
        with open(dir_model / "config.json", encoding="utf-8") as f:
            top = json.load(f)
        mc = top["mtp_config"]
        text = top["text_config"]
        if mc.get("markov_head_type") != "rnn_hidden":
            raise ValueError(f"Inkling2 DSpark: unsupported markov_head_type {mc.get('markov_head_type')!r}")
        self.hparams = {
            **mc,
            "vocab_size": text["vocab_size"],
            "unpadded_vocab_size": text["unpadded_vocab_size"],
            "final_logit_softcapping": text["final_logit_softcapping"],
            "eos_token_id": top["eos_token_id"],
            # the drafter has no mask token of its own: mask rows use mask_embed, never token 0's embedding
            "dspark_block_size": mc["block_size"],
            "dspark_noise_token_id": 0,
            "dspark_target_layer_ids": mc["target_layer_ids"],
        }
        self.dspark_init()
        local = set(mc["local_layer_ids"])
        self.is_swa = [i in local for i in range(self.dspark_block_count)]
        if self.dspark_block_count != mc["num_hidden_layers"]:
            raise ValueError(f"Inkling2 DSpark: found {self.dspark_block_count} stages, mtp_config says {mc['num_hidden_layers']}")

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        # The drafter is the only shard in this directory that matters; the target shard
        # is ignored. Names are already draft-local, so nothing is rekeyed.
        if remote_hf_model_id is not None:
            raise ValueError("Inkling2 DSpark: remote HF model ids are not supported; point at the local model dir")
        import torch

        path = self.dir_model / _MTP_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Inkling2 DSpark: {path} not found")
        tensors: dict[str, Callable[[], Tensor]] = {}
        with gguf.utility.SafetensorsLocal(path) as part:
            for name in part.keys():
                data: gguf.utility.LocalTensor = part[name]
                if self.lazy:
                    gen = lambda data=data: LazyTorchTensor.from_local_tensor(data)  # noqa: E731
                else:
                    dtype = LazyTorchTensor._dtype_str_map[data.dtype]
                    gen = lambda data=data, dtype=dtype: torch.from_numpy(  # noqa: E731
                        data.mmap_bytes()
                    ).view(dtype).reshape(data.shape)
                tensors[name] = gen
        if not tensors:
            raise ValueError(f"Inkling2 DSpark: no tensors in {path}")
        return tensors

    def dequant_model(self):
        # hf_quant_config.json in this directory describes the TARGET (NVFP4); the drafter
        # shard is plain BF16 with no scale companions, so there is nothing to dequantize.
        bad = [n for n in self.model_tensors if n.endswith(("_scale", "_scale_inv", "_amax", "_outer_scale_denominator"))]
        if bad:
            raise ValueError(f"Inkling2 DSpark: unexpected quantization companions {bad[:3]}")

    def get_vocab_base(self):
        # the drafter uses the target's vocabulary; trim padding like the target converter
        tokens, types, pre = super().get_vocab_base()
        n = self.hparams["unpadded_vocab_size"]
        return tokens[:n], types[:n], pre

    def set_vocab(self):
        # target tokenizer (same directory); mask token id comes from dspark_noise_token_id
        self.dspark_set_vocab(lambda: Inkling2Model.set_vocab(self))

    def set_gguf_parameters(self):
        hp = self.hparams
        w = self.gguf_writer
        arch = gguf.MODEL_ARCH_NAMES[_DFLASH]
        w.add_block_count(self.dspark_block_count)
        w.add_context_length(hp["max_position_embeddings"])
        w.add_embedding_length(hp["hidden_size"])
        w.add_feed_forward_length(hp["intermediate_size"])
        w.add_head_count(hp["num_attention_heads"])
        w.add_head_count_kv(hp["num_key_value_heads"])
        w.add_key_length(hp["head_dim"])
        w.add_value_length(hp["head_dim"])
        w.add_rope_dimension_count(hp["head_dim"])
        w.add_rope_freq_base(float(hp["rope_theta"]))
        w.add_layer_norm_rms_eps(hp["rms_norm_eps"])
        w.add_vocab_size(hp["vocab_size"])
        w.add_vocab_size_unpadded(hp["unpadded_vocab_size"])
        w.add_final_logit_softcapping(hp["final_logit_softcapping"])
        w.add_sliding_window(hp["sliding_window_size"])
        w.add_sliding_window_pattern(self.is_swa)
        w.add_block_size(hp["dspark_block_size"])
        w.add_dflash_hc_mult(1)
        w.add_sample_from_anchor(False)
        w.add_has_confidence_head(False)
        w.add_uint32(gguf.Keys.LLM.MARKOV_RANK.format(arch=arch), hp["markov_rank"])
        w.add_string(gguf.Keys.LLM.MARKOV_HEAD_TYPE.format(arch=arch), hp["markov_head_type"])
        w.add_array(gguf.Keys.LLM.TARGET_LAYER_IDS_RAW.format(arch=arch), [int(i) for i in hp["target_layer_ids"]])
        w.add_file_type(self.ftype)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # small learned mixing logits stay full precision
        if new_name == "fuse_weight.weight":
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def _target_lm_head_f32(self):
        import numpy as np
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize

        reader = gguf.GGUFReader(_FOLD_TARGET_GGUF)
        t = next((x for x in reader.tensors if x.name == "output.weight"), None)
        if t is None:
            raise ValueError(f"Inkling2 DSpark fold: no output.weight in {_FOLD_TARGET_GGUF}")
        if t.tensor_type == GGMLQuantizationType.BF16:
            w = dequantize(t.data, GGMLQuantizationType.BF16)
        elif t.tensor_type == GGMLQuantizationType.F32:
            w = np.asarray(t.data).view(np.float32).reshape(t.data.shape)
        else:
            raise ValueError(f"Inkling2 DSpark fold: unsupported lm_head type {t.tensor_type.name}")
        return np.asarray(w, dtype=np.float32)  # [V, H]

    def _fold_hidden_out(self, ho_w, ho_b):
        import numpy as np

        W = self._target_lm_head_f32()              # [V, H]
        Ho = ho_w.float().numpy().astype(np.float64)  # [H, R]  (nn.Linear(R, H).weight)
        hb = ho_b.float().numpy().astype(np.float64)  # [H]
        if W.shape[1] != Ho.shape[0] or hb.shape[0] != Ho.shape[0]:
            raise ValueError(f"Inkling2 DSpark fold: shape mismatch lm_head {W.shape} vs hidden_out {Ho.shape}")
        V, R = W.shape[0], Ho.shape[1]
        fw = np.empty((V, R), dtype=np.float32)
        fb = np.empty((V,), dtype=np.float32)
        step = 8192
        for s in range(0, V, step):
            Wc = W[s:s + step].astype(np.float64)
            fw[s:s + step] = (Wc @ Ho).astype(np.float32)
            fb[s:s + step] = (Wc @ hb).astype(np.float32)
        logger.info("Inkling2 DSpark: folded markov head into lm_head (V=%d, R=%d)", V, R)
        return fw, fb

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name in _ROOT_MAP:
            tensor, suffix = _ROOT_MAP[name]
            yield (self.format_tensor_name(tensor, None, suffix), data_torch)
            if name in _FOLD_SRC:
                stash = self.__dict__.setdefault("_fold_stash", {})
                stash[name] = LazyTorchTensor.to_eager(data_torch)
                if len(stash) == len(_FOLD_SRC) and not self.__dict__.get("_fold_done", False):
                    self._fold_done = True
                    import torch
                    fw, fb = self._fold_hidden_out(stash[_FOLD_SRC[0]], stash[_FOLD_SRC[1]])
                    yield ("markov_fold.weight", torch.from_numpy(fw))
                    yield ("markov_fold.bias", torch.from_numpy(fb))
            return
        m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
        if m is None or m.group(2) not in _LAYER_MAP:
            raise ValueError(f"Inkling2 DSpark: unmapped tensor {name!r}")
        layer, rest = int(m.group(1)), m.group(2)
        tensor, suffix = _LAYER_MAP[rest]
        yield (self.format_tensor_name(tensor, layer, suffix), data_torch)
