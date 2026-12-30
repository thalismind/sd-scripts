# Solstice training utilities: arguments and sample images

import argparse
import os
import time
from typing import List, Optional

import torch
from accelerate import Accelerator
from PIL import Image

from library import sampling, solstice_models
from library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_STEPS = 30
DEFAULT_SAMPLE_GUIDANCE_SCALE = 4.0
GUIDANCE_MAX_SIGMA = 0.75  # the model is sampled without guidance above this noise level


def add_solstice_training_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--text_encoder",
        type=str,
        default="google/t5gemma-2b-2b-ul2",
        help="T5Gemma 2B text encoder: Hugging Face model id or directory (default: google/t5gemma-2b-2b-ul2)"
        + " / T5Gemma 2B テキストエンコーダー。Hugging Face のモデル ID またはディレクトリ（デフォルト: google/t5gemma-2b-2b-ul2）",
    )
    parser.add_argument(
        "--timestep_sampling",
        type=str,
        default="sigmoid",
        choices=["sigma", "uniform", "sigmoid", "shift"],
        help="Timestep sampling method (default: sigmoid (logit normal), as in the training of the base model)"
        + " / タイムステップのサンプリング方法（デフォルト: sigmoid（logit normal）、ベースモデルの学習と同じ）",
    )
    parser.add_argument(
        "--sigmoid_scale",
        type=float,
        default=1.0,
        help="Scale factor for sigmoid and shift timestep sampling (default: 1.0)"
        + " / sigmoid および shift タイムステップサンプリングのスケール（デフォルト: 1.0）",
    )
    parser.add_argument(
        "--discrete_flow_shift",
        type=float,
        default=1.0,
        help="Timestep distribution shift, used by --timestep_sampling sigma / shift (default: 1.0)"
        + " / タイムステップ分布のシフト。--timestep_sampling sigma / shift で使われる（デフォルト: 1.0）",
    )


@torch.no_grad()
def generate_image(
    model: solstice_models.Solstice,
    conds: List[torch.Tensor],
    unconds: Optional[List[torch.Tensor]],
    steps: int,
    guidance_scale: float,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Heun's method on a uniform grid, where the last step is an Euler step. ``unconds`` None disables CFG."""
    self_condition = None

    def predict_flow(image, sigma):
        nonlocal self_condition
        timesteps = torch.full((image.shape[0],), sigma, device=image.device)
        flow = model(image, timesteps, *conds, self_condition=self_condition).float()
        if unconds is not None and sigma <= GUIDANCE_MAX_SIGMA + 1e-5:
            uncond_flow = model(image, timesteps, *unconds, self_condition=self_condition).float()
            flow = torch.lerp(uncond_flow, flow, guidance_scale)
        self_condition = (image - sigma * flow).clamp(-1, 1)
        return flow

    image = noise
    sigmas = torch.linspace(1, 0, steps + 1).tolist()
    for i in range(steps):
        dt = sigmas[i + 1] - sigmas[i]
        flow = predict_flow(image, sigmas[i])
        if i < steps - 1:
            flow = 0.5 * (flow + predict_flow(image + dt * flow, sigmas[i + 1]))
        image = image + dt * flow
    return image


def sample_images(
    accelerator: Accelerator,
    args: argparse.Namespace,
    epoch,
    steps,
    model: solstice_models.Solstice,
    text_encoder,
    tokenize_strategy,
    text_encoding_strategy,
    sample_prompts_te_outputs=None,
):
    """Generate sample images during training. Per prompt options: `--s`, `--l`, `--n`, `--d`."""
    if not sampling.should_sample_images(args, epoch, steps):
        return

    logger.info(f"Generating sample images at step {steps}")
    if not sampling.has_sample_prompts(args) and sample_prompts_te_outputs is None:
        logger.error(f"No prompt file: {args.sample_prompts}")
        return

    model = accelerator.unwrap_model(model)
    save_dir = os.path.join(args.output_dir, "sample")
    os.makedirs(save_dir, exist_ok=True)

    def encode_prompt(prompt):
        if sample_prompts_te_outputs is not None:
            outputs = sample_prompts_te_outputs[prompt]
        else:
            outputs = text_encoding_strategy.encode_tokens(
                tokenize_strategy, [accelerator.unwrap_model(text_encoder)], tokenize_strategy.tokenize(prompt)
            )
        return [output.to(accelerator.device) for output in outputs]

    prompts = sampling.get_sample_prompts(args)
    for prompt_dict in prompts[accelerator.process_index :: accelerator.num_processes]:
        prompt = prompt_dict.get("prompt", "")
        scale = prompt_dict.get("scale", DEFAULT_SAMPLE_GUIDANCE_SCALE)
        seed = prompt_dict.get("seed")
        logger.info(f"  prompt: {prompt}, scale: {scale}, seed: {seed}")

        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        shape = (1, 4, solstice_models.IMAGE_SIZE, solstice_models.IMAGE_SIZE)
        noise = torch.randn(shape, generator=generator).to(accelerator.device)

        conds = encode_prompt(prompt)
        unconds = encode_prompt(prompt_dict.get("negative_prompt", "")) if scale != 1.0 else None
        with accelerator.autocast():
            image = generate_image(model, conds, unconds, prompt_dict.get("sample_steps", DEFAULT_SAMPLE_STEPS), scale, noise)
        image = Image.fromarray(solstice_models.decode_sprites(image)[0].cpu().numpy())

        ts_str = time.strftime("%Y%m%d%H%M%S", time.localtime())
        num_suffix = f"e{epoch:06d}" if epoch is not None else f"{steps:06d}"
        seed_suffix = "" if seed is None else f"_{seed}"
        i = prompt_dict.get("enum", 0)
        name_prefix = "" if args.output_name is None else args.output_name + "_"
        img_path = os.path.join(save_dir, f"{name_prefix}{num_suffix}_{i:02d}_{ts_str}{seed_suffix}.png")
        image.save(img_path)
        sampling.notify_sample_saved(img_path)

        if "wandb" in [tracker.name for tracker in accelerator.trackers]:
            import wandb

            wandb_tracker = accelerator.get_tracker("wandb")
            wandb_tracker.log({f"sample_{i}": wandb.Image(image, caption=prompt)}, commit=False)
