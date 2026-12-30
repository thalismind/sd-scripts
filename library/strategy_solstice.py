# Solstice strategy classes: tokenization, text encoding and text encoder output caching

import os
from typing import Any, List, Tuple, Union

import numpy as np
import torch
from transformers import AutoTokenizer

from library.strategy_base import TextEncoderOutputsCachingStrategy, TextEncodingStrategy, TokenizeStrategy

MAX_TOKEN_LENGTH = 64
PROMPT_TEMPLATE = "pixel art, 32px, {}"


class SolsticeTokenizeStrategy(TokenizeStrategy):
    def __init__(self, tokenizer_name_or_path: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)

    def tokenize(self, text: Union[str, List[str]]) -> List[torch.Tensor]:
        """Returns [input_ids [B, 64], attention_mask [B, 64]]."""
        text = [text] if isinstance(text, str) else text
        # The empty prompt is the unconditional prompt, and is used without the template.
        text = [PROMPT_TEMPLATE.format(t) if t else "" for t in text]
        tokens = self.tokenizer(text, padding="max_length", max_length=MAX_TOKEN_LENGTH, truncation=True, return_tensors="pt")
        return [tokens.input_ids, tokens.attention_mask]


class SolsticeTextEncodingStrategy(TextEncodingStrategy):
    def encode_tokens(
        self, tokenize_strategy: TokenizeStrategy, models: List[Any], tokens: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Returns [prompt_embeds [B, 64, C] (zero at the padding), attn_mask [B, 64], pooled_embeds [B, C]] in float32."""
        text_encoder = models[0]
        input_ids, attn_mask = [t.to(text_encoder.device) for t in tokens]
        with torch.no_grad(), torch.autocast(text_encoder.device.type, enabled=False):
            prompt_embeds = text_encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state.float()
        prompt_embeds = torch.where(attn_mask[..., None].bool(), prompt_embeds, 0.0)
        pooled_embeds = prompt_embeds.sum(1) / attn_mask.sum(1, keepdim=True).clamp(min=1)
        return [prompt_embeds, attn_mask, pooled_embeds]


class SolsticeTextEncoderOutputsCachingStrategy(TextEncoderOutputsCachingStrategy):
    """Caches prompt_embeds, attn_mask, pooled_embeds and the caption dropout rate."""

    SOLSTICE_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX = "_solstice_te.npz"
    KEYS = ("prompt_embeds", "attn_mask", "pooled_embeds", "caption_dropout_rate")

    def get_outputs_npz_path(self, image_abs_path: str) -> str:
        return os.path.splitext(image_abs_path)[0] + self.SOLSTICE_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX

    def is_disk_cached_outputs_expected(self, npz_path: str) -> bool:
        if not self.cache_to_disk or not os.path.exists(npz_path):
            return False
        if self.skip_disk_cache_validity_check:
            return True
        with np.load(npz_path) as npz:
            return all(key in npz for key in self.KEYS)

    def load_outputs_npz(self, npz_path: str) -> Tuple[np.ndarray, ...]:
        with np.load(npz_path) as npz:
            return tuple(npz[key] for key in self.KEYS)

    def cache_batch_outputs(
        self,
        tokenize_strategy: TokenizeStrategy,
        models: List[Any],
        text_encoding_strategy: TextEncodingStrategy,
        infos: List,
        captions: List[str],
    ):
        outputs = text_encoding_strategy.encode_tokens(tokenize_strategy, models, tokenize_strategy.tokenize(captions))
        outputs = [output.cpu().numpy() for output in outputs]
        for i, info in enumerate(infos):
            values = tuple(output[i] for output in outputs) + (np.array(info.caption_dropout_rate, dtype=np.float32),)
            if self.cache_to_disk:
                np.savez(info.text_encoder_outputs_npz, **dict(zip(self.KEYS, values)))
            else:
                info.text_encoder_outputs = values
