# LoRA network module for Solstice
#
# The modules are the ones of `networks.lora_generic`. The file format is the one of the other Solstice tools:
# `<module>.A` (down) and `<module>.B` (up), with one rank and one alpha for all modules in the metadata.
#
# network_args:
#   rank_dropout / module_dropout: float

from typing import Dict, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import library.model_io as model_io
from .lora_generic import LoRAInfModule, LoRAModule, LoRANetwork
from .network_base import ArchConfig

ARCH_CONFIG = ArchConfig(
    unet_target_modules=["SolsticeSelfAttention", "SolsticeCrossAttention", "SolsticeSwiGLU"],
    te_target_modules=[],
    unet_prefix="lora_unet",
    te_prefixes=[],
)


def load_lora_file(file: str) -> Dict[str, torch.Tensor]:
    """Load a Solstice LoRA file with the key names of sd-scripts."""
    weights_sd = {}
    with safe_open(file, framework="pt") as f:
        alpha = float(f.metadata()["alpha"])
        for key in f.keys():
            module_name, _, kind = key.rpartition(".")
            lora_name = f"{ARCH_CONFIG.unet_prefix}.{module_name}".replace(".", "_")
            weights_sd[f"{lora_name}.{'lora_down' if kind == 'A' else 'lora_up'}.weight"] = f.get_tensor(key)
            weights_sd[f"{lora_name}.alpha"] = torch.tensor(alpha)
    return weights_sd


class SolsticeLoRANetwork(LoRANetwork):
    def load_weights(self, file):
        weights_sd = load_lora_file(file)
        for lora in self.unet_loras:
            alpha = weights_sd.get(f"{lora.lora_name}.alpha")
            if alpha is not None and not torch.isclose(alpha, lora.alpha.cpu().float()):
                raise ValueError(
                    f"{file} has alpha {alpha.item():g}, but --network_alpha is {lora.alpha.item():g}. Use the same alpha or --dim_from_weights."
                )
        return self.load_state_dict(weights_sd, False)

    def save_weights(self, file, dtype, metadata):
        state_dict = {}
        for lora in self.unet_loras:
            for suffix, layer in (("A", lora.lora_down), ("B", lora.lora_up)):
                state_dict[f"{lora.original_name}.{suffix}"] = layer.weight.detach().clone().to("cpu", dtype).contiguous()

        metadata = dict(metadata or {})
        metadata["format"] = "<module>.A [rank, in], <module>.B [out, rank]; W += strength * alpha / rank * B @ A"
        metadata["rank"] = str(self.unet_loras[0].lora_dim)
        metadata["alpha"] = f"{self.unet_loras[0].alpha.item():g}"
        metadata["blocks"] = "all+pix"
        metadata["layers"] = "attn+mlp"
        metadata["sshs_model_hash"], metadata["sshs_legacy_hash"] = model_io.precalculate_safetensors_hashes(state_dict, metadata)
        save_file(state_dict, file, metadata)


def create_network(
    multiplier: float,
    network_dim: Optional[int],
    network_alpha: Optional[float],
    vae,
    text_encoder,
    unet,
    neuron_dropout: Optional[float] = None,
    **kwargs,
):
    rank_dropout = kwargs.get("rank_dropout", None)
    module_dropout = kwargs.get("module_dropout", None)
    return SolsticeLoRANetwork(
        None,
        unet,
        arch_config=ARCH_CONFIG,
        multiplier=multiplier,
        lora_dim=16 if network_dim is None else network_dim,
        alpha=1.0 if network_alpha is None else network_alpha,
        dropout=neuron_dropout,
        rank_dropout=None if rank_dropout is None else float(rank_dropout),
        module_dropout=None if module_dropout is None else float(module_dropout),
        module_class=LoRAModule,
    )


def create_network_from_weights(multiplier, file, vae, text_encoder, unet, weights_sd=None, for_inference=False, **kwargs):
    if weights_sd is None:
        weights_sd = load_lora_file(file)
    network = SolsticeLoRANetwork(
        None,
        unet,
        arch_config=ARCH_CONFIG,
        multiplier=multiplier,
        modules_dim={key.split(".")[0]: value.shape[0] for key, value in weights_sd.items() if "lora_down" in key},
        modules_alpha={key.split(".")[0]: value for key, value in weights_sd.items() if key.endswith(".alpha")},
        module_class=LoRAInfModule if for_inference else LoRAModule,
    )
    return network, weights_sd
