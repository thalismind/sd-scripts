# Solstice LoRA training script

import argparse
import random
from typing import Any, List, Optional, Union

import torch
import torch.nn as nn
from accelerate import Accelerator
from library.device_utils import init_ipex, clean_memory_on_device

init_ipex()

from library import (
    anima_train_utils,
    flux_train_utils,
    sampling,
    sd3_train_utils,
    solstice_models,
    solstice_train_utils,
    strategy_base,
    strategy_solstice,
)
import library.args as args_util
import library.model_io as model_io
from library.dataset import DatasetGroup, MinimalDataset
import train_network
from library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


class SolsticeNetworkTrainer(train_network.NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.sample_prompts_te_outputs = None
        self.uncond_te_outputs: Optional[List[torch.Tensor]] = None  # outputs for "", used by caption dropout with caching

    def assert_extra_args(
        self,
        args,
        train_dataset_group: Union[DatasetGroup, MinimalDataset],
        val_dataset_group: Optional[DatasetGroup],
    ):
        flux_train_utils.log_timestep_sampling_info(args)

        assert (
            args.network_module == "networks.lora_solstice"
        ), "--network_module must be networks.lora_solstice / --network_module には networks.lora_solstice を指定してください"
        assert (
            args.network_train_unet_only
        ), "--network_train_unet_only is required: the Text Encoder is not trained / Text Encoder は学習できないため --network_train_unet_only を指定してください"
        assert (
            not args.cache_latents and not args.cache_latents_to_disk
        ), "Solstice is trained on pixels: --cache_latents cannot be used / Solstice はピクセル空間で学習するため --cache_latents は使用できません"
        assert not args.weighted_captions, "--weighted_captions is not supported / --weighted_captions はサポートされていません"

        if args.gradient_checkpointing:
            logger.warning(
                "gradient_checkpointing is not supported and not needed for Solstice. It is disabled."
                " / gradient_checkpointing は Solstice ではサポートされておらず、不要です。無効化します。"
            )
            args.gradient_checkpointing = False

        if args.cache_text_encoder_outputs_to_disk and not args.cache_text_encoder_outputs:
            logger.warning("cache_text_encoder_outputs_to_disk is enabled, so cache_text_encoder_outputs is also enabled")
            args.cache_text_encoder_outputs = True

        size = solstice_models.IMAGE_SIZE
        for dataset_group in (train_dataset_group, val_dataset_group):
            if not isinstance(dataset_group, DatasetGroup):
                continue
            if args.cache_text_encoder_outputs:
                assert dataset_group.is_text_encoder_output_cacheable(
                    cache_supports_dropout=True
                ), "when caching Text Encoder output, shuffle_caption, token_warmup_step or caption_tag_dropout_rate cannot be used"
            for dataset in dataset_group.datasets:
                assert (dataset.width, dataset.height) == (
                    size,
                    size,
                ), f"resolution must be {size} / resolution は {size} にしてください"
                assert (
                    not dataset.enable_bucket
                ), "enable_bucket cannot be used: pixel art must not be resized / ドット絵はリサイズできないため enable_bucket は使用できません"
                assert all(
                    subset.alpha_mask for subset in dataset.subsets
                ), "alpha_mask = true is required for all subsets: the model is trained on RGBA images / RGBA 画像で学習するため、全ての subset に alpha_mask = true を指定してください"

    def load_target_model(self, args, weight_dtype, accelerator):
        logger.info(f"Loading T5Gemma text encoder from {args.text_encoder}...")
        text_encoder = solstice_models.load_text_encoder(args.text_encoder, weight_dtype)
        # There is no VAE: an empty module takes its place in the base trainer
        return f"solstice-{solstice_models.RELEASE}", [text_encoder], nn.Identity(), None  # the model is loaded lazily

    def load_unet_lazily(self, args, weight_dtype, accelerator, text_encoders) -> tuple[nn.Module, list[nn.Module]]:
        logger.info(f"Loading Solstice model from {args.pretrained_model_name_or_path}...")
        return solstice_models.load_solstice_model(args.pretrained_model_name_or_path, accelerator.device), text_encoders

    def cast_unet(self, args):
        return False  # the model is small: the weights stay in float32, and the forward pass uses autocast

    # region strategies

    def get_tokenize_strategy(self, args):
        return strategy_solstice.SolsticeTokenizeStrategy(args.text_encoder)

    def get_tokenizers(self, tokenize_strategy: strategy_solstice.SolsticeTokenizeStrategy):
        return [tokenize_strategy.tokenizer]

    def get_latents_caching_strategy(self, args):
        return None

    def get_text_encoding_strategy(self, args):
        return strategy_solstice.SolsticeTextEncodingStrategy()

    def get_text_encoder_outputs_caching_strategy(self, args):
        if args.cache_text_encoder_outputs:
            return strategy_solstice.SolsticeTextEncoderOutputsCachingStrategy(
                args.cache_text_encoder_outputs_to_disk, args.text_encoder_batch_size, args.skip_cache_check
            )
        return None

    # endregion

    def post_process_network(self, args, accelerator, network, text_encoders, unet):
        pass

    def get_models_for_text_encoding(self, args, accelerator, text_encoders):
        if args.cache_text_encoder_outputs:
            return None  # no text encoders needed for encoding
        return text_encoders

    def is_text_encoder_not_needed_for_training(self, args):
        return args.cache_text_encoder_outputs

    def cache_text_encoder_outputs_if_needed(
        self, args, accelerator: Accelerator, unet, vae, text_encoders, dataset: DatasetGroup, weight_dtype
    ):
        text_encoders[0].to(accelerator.device)
        if not args.cache_text_encoder_outputs:
            return

        dataset.new_cache_text_encoder_outputs(text_encoders, accelerator)

        tokenize_strategy = strategy_base.TokenizeStrategy.get_strategy()
        text_encoding_strategy = strategy_base.TextEncodingStrategy.get_strategy()

        def encode(prompt):
            return text_encoding_strategy.encode_tokens(tokenize_strategy, text_encoders, tokenize_strategy.tokenize(prompt))

        self.uncond_te_outputs = encode("")
        if args.sample_prompts is not None:
            logger.info(f"cache Text Encoder outputs for sample prompts: {args.sample_prompts}")
            self.sample_prompts_te_outputs = {
                prompt: encode(prompt)
                for prompt_dict in sampling.load_prompts(args.sample_prompts)
                for prompt in (prompt_dict.get("prompt", ""), prompt_dict.get("negative_prompt", ""))
            }

        accelerator.wait_for_everyone()
        text_encoders[0].to("cpu")
        clean_memory_on_device(accelerator.device)

    def sample_images(self, accelerator, args, epoch, global_step, device, vae, tokenizer, text_encoder, unet):
        solstice_train_utils.sample_images(
            accelerator,
            args,
            epoch,
            global_step,
            unet,
            text_encoder[0] if isinstance(text_encoder, list) else text_encoder,
            strategy_base.TokenizeStrategy.get_strategy(),
            strategy_base.TextEncodingStrategy.get_strategy(),
            self.sample_prompts_te_outputs,
        )

    def get_noise_scheduler(self, args: argparse.Namespace, device: torch.device) -> Any:
        return sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=args.discrete_flow_shift)

    def shift_scale_latents(self, args, latents):
        return latents

    def process_batch(self, batch, *args, **kwargs) -> torch.Tensor:
        # The alpha channel is a part of the image here, not a loss mask
        batch = {**batch, "latents": solstice_models.encode_sprites(batch["images"], batch["alpha_masks"]), "alpha_masks": None}

        text_encoder_outputs_list = batch["text_encoder_outputs_list"]
        if text_encoder_outputs_list is not None:
            # caption dropout with cached outputs
            *outputs, caption_dropout_rates = text_encoder_outputs_list
            dropped = [random.random() < rate for rate in caption_dropout_rates.tolist()]
            dropped = torch.tensor(dropped, device=caption_dropout_rates.device)
            batch["text_encoder_outputs_list"] = [
                torch.where(dropped.view(-1, *[1] * (output.ndim - 1)), uncond.to(output), output)
                for output, uncond in zip(outputs, self.uncond_te_outputs)
            ]
        return super().process_batch(batch, *args, **kwargs)

    def get_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        unet,
        network,
        weight_dtype,
        train_unet,
        is_train=True,
    ):
        noise = torch.randn_like(latents)
        noisy_model_input, timesteps, sigmas = flux_train_utils.get_noisy_model_input_and_timesteps(
            args, noise_scheduler, latents, noise, accelerator.device, torch.float32
        )
        conds = [cond.to(accelerator.device) for cond in text_encoder_conds]

        def predict(self_condition):
            with accelerator.autocast():
                return unet(noisy_model_input, sigmas.view(-1), *conds, self_condition=self_condition).float()

        self_condition = None
        if is_train:
            # Half of the samples also see the model's own estimate of the clean image
            with torch.no_grad():
                estimate = (noisy_model_input - sigmas * predict(None)).clamp(-1, 1)
            self_condition = estimate * (torch.rand_like(sigmas) < 0.5)
        with torch.set_grad_enabled(is_train):
            model_pred = predict(self_condition)

        return model_pred, noise - latents, timesteps, solstice_models.compute_pixel_loss_weight(latents)

    def post_process_loss(self, loss, args, timesteps, noise_scheduler):
        return loss

    def get_sai_model_spec(self, args):
        return model_io.get_sai_model_spec_dataclass(
            None, args, False, True, False, solstice=solstice_models.RELEASE
        ).to_metadata_dict()

    def update_metadata(self, metadata, args):
        metadata["ss_timestep_sampling"] = args.timestep_sampling
        metadata["ss_sigmoid_scale"] = args.sigmoid_scale
        metadata["ss_discrete_flow_shift"] = args.discrete_flow_shift
        metadata["base"] = f"{solstice_models.RELEASE} teacher"
        metadata["caption"] = strategy_solstice.PROMPT_TEMPLATE.format("<caption>")


def setup_parser() -> argparse.ArgumentParser:
    parser = train_network.setup_parser()
    args_util.add_dit_training_arguments(parser)
    solstice_train_utils.add_solstice_training_arguments(parser)
    return parser


if __name__ == "__main__":
    parser = setup_parser()

    args = parser.parse_args()
    args_util.verify_command_line_training_args(args)
    args = args_util.read_config_from_file(args, parser)

    if args.show_timesteps:
        anima_train_utils.show_timesteps(args)  # the timestep sampling is shared with Anima
    else:
        trainer = SolsticeNetworkTrainer()
        trainer.train(args)
