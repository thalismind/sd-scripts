"""Tests for solstice_train_network.py, its strategies and networks/lora_solstice.py (CPU, small random model)."""

import argparse
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

import solstice_train_network
from library import sd3_train_utils, solstice_models, solstice_train_utils, strategy_solstice
from networks import lora_solstice

TEXT_DIM = 16


class FakeAccelerator:
    device = torch.device("cpu")

    def autocast(self):
        return torch.autocast("cpu", torch.bfloat16)


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = dict(text_dim=TEXT_DIM, cond_dim=16, outer_blocks=1, core_blocks=1, pix_blocks=1, outer_dim=16, core_dim=16)
    heads = dict(outer_heads=2, core_heads=2, pix_heads=2, outer_hidden=16, core_hidden=16, pix_hidden=16, stem=16)
    model = solstice_models.Solstice(**config, **heads)
    for name, param in model.named_parameters():
        if "gate" in name:
            torch.nn.init.ones_(param)
    return model.requires_grad_(False)


def make_conds(batch_size):
    mask = torch.ones(batch_size, 64, dtype=torch.int64)
    return [torch.randn(batch_size, 64, TEXT_DIM), mask, torch.randn(batch_size, TEXT_DIM)]


def make_network(model, **kwargs):
    network = lora_solstice.create_network(1.0, 4, 2.0, None, None, model, **kwargs)
    network.apply_to(None, model, False, True)
    return network


def test_encode_sprites():
    images = torch.full((1, 3, 32, 32), 0.5)
    alpha_masks = torch.zeros(1, 32, 32)
    alpha_masks[:, :16] = 128 / 255
    encoded = solstice_models.encode_sprites(images, alpha_masks)
    assert encoded[0, :, 0, 0].tolist() == [0.5, 0.5, 0.5, 1.0]
    assert encoded[0, :, 31, 31].tolist() == [0.0, 0.0, 0.0, -1.0]
    decoded = solstice_models.decode_sprites(encoded)
    assert decoded[0, 0, 0].tolist() == [191, 191, 191, 255]
    assert decoded[0, 31, 31].tolist() == [0, 0, 0, 0]


def test_pixel_loss_weight():
    images = torch.full((1, 4, 32, 32), -1.0)
    images[:, :, 8:24, 8:24] = 1.0
    weight = solstice_models.compute_pixel_loss_weight(images)
    background, outside, inside, center = weight[0, :, 0, 0], weight[0, :, 7, 7], weight[0, :, 8, 8], weight[0, :, 16, 16]
    torch.testing.assert_close(background, torch.tensor([0.15, 0.15, 0.15, 1.0]))
    torch.testing.assert_close(outside, torch.tensor([0.65, 0.65, 0.65, 2.0]))
    torch.testing.assert_close(inside, torch.tensor([1.5, 1.5, 1.5, 2.0]))
    torch.testing.assert_close(center, torch.ones(4))


@pytest.mark.parametrize("is_train", [True, False])
def test_noise_pred_and_target(model, is_train):
    network = make_network(model)
    args = argparse.Namespace(timestep_sampling="sigmoid", sigmoid_scale=1.0, ip_noise_gamma=None)
    scheduler = sd3_train_utils.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    trainer = solstice_train_network.SolsticeNetworkTrainer()
    latents = torch.randn(4, 4, 32, 32)
    pred, target, timesteps, weighting = trainer.get_noise_pred_and_target(
        args, FakeAccelerator(), scheduler, latents, {}, make_conds(4), model, network, torch.bfloat16, True, is_train
    )
    assert pred.shape == target.shape == weighting.shape == latents.shape
    assert timesteps.shape == (4,)
    assert pred.requires_grad == is_train
    if is_train:
        # the weights cast by autocast in the pass without gradients must not be reused
        pred.square().mean().backward()
        assert all(lora.lora_up.weight.grad.abs().max() > 0 for lora in network.unet_loras)


def test_cached_caption_dropout(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        solstice_train_network.train_network.NetworkTrainer, "process_batch", lambda self, batch: seen.update(batch)
    )
    trainer = solstice_train_network.SolsticeNetworkTrainer()
    trainer.uncond_te_outputs = [torch.zeros(1, 64, TEXT_DIM), torch.zeros(1, 64), torch.zeros(1, TEXT_DIM)]
    outputs = [torch.ones(2, 64, TEXT_DIM), torch.ones(2, 64), torch.ones(2, TEXT_DIM), torch.tensor([0.0, 1.0])]
    batch = {"images": torch.zeros(2, 3, 32, 32), "alpha_masks": torch.ones(2, 32, 32), "text_encoder_outputs_list": outputs}
    trainer.process_batch(batch)
    assert seen["latents"].shape == (2, 4, 32, 32) and seen["alpha_masks"] is None
    assert len(seen["text_encoder_outputs_list"]) == 3
    for output in seen["text_encoder_outputs_list"]:
        assert output[0].min() == 1 and output[1].max() == 0
    assert batch["text_encoder_outputs_list"] is outputs  # validation uses the batch again


def test_text_encoding():
    class FakeTextEncoder:
        device = torch.device("cpu")

        def __call__(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=input_ids[..., None].float())

    strategy = strategy_solstice.SolsticeTextEncodingStrategy()
    tokens = [torch.tensor([[2, 4, 9]]), torch.tensor([[1, 1, 0]])]
    embeds, mask, pooled = strategy.encode_tokens(None, [FakeTextEncoder()], tokens)
    assert embeds.flatten().tolist() == [2, 4, 0]
    assert mask.tolist() == [[1, 1, 0]]
    assert pooled.tolist() == [[3]]


def test_text_encoder_outputs_disk_cache(tmp_path):
    outputs = make_conds(1)
    tokenize_strategy = SimpleNamespace(tokenize=lambda captions: None)
    encoding_strategy = SimpleNamespace(encode_tokens=lambda *args: outputs)
    strategy = strategy_solstice.SolsticeTextEncoderOutputsCachingStrategy(True, 1, False)
    path = strategy.get_outputs_npz_path(str(tmp_path / "image.png"))
    assert not strategy.is_disk_cached_outputs_expected(path)
    info = SimpleNamespace(text_encoder_outputs_npz=path, caption_dropout_rate=0.1)
    strategy.cache_batch_outputs(tokenize_strategy, [None], encoding_strategy, [info], ["a"])
    assert strategy.is_disk_cached_outputs_expected(path)
    loaded = strategy.load_outputs_npz(path)
    for value, output in zip(loaded, outputs):
        assert torch.equal(torch.from_numpy(value), output[0])
    assert loaded[3] == pytest.approx(0.1)


def test_lora_file_round_trip(model, tmp_path):
    network = make_network(model)
    # 4 transformer blocks with 8 layers each
    assert len(network.unet_loras) == 4 * 8
    for lora in network.unet_loras:
        torch.nn.init.normal_(lora.lora_up.weight)
    path = str(tmp_path / "lora.safetensors")
    network.save_weights(path, torch.float32, {"ss_steps": "1"})

    with safe_open(path, framework="pt") as f:
        metadata = f.metadata()
        assert f.get_tensor("bottleneck.0.self_attn.qkv.A").shape == (4, 16)
        assert f.get_tensor("bottleneck.0.self_attn.qkv.B").shape == (48, 4)
        assert len(f.keys()) == 2 * len(network.unet_loras)
    assert (metadata["rank"], metadata["alpha"], metadata["ss_steps"]) == ("4", "2", "1")

    loaded, _ = lora_solstice.create_network_from_weights(1.0, path, None, None, model)
    loaded.apply_to(None, model, False, True)
    loaded.load_weights(path)
    for a, b in zip(network.unet_loras, loaded.unet_loras):
        assert torch.equal(a.lora_down.weight, b.lora_down.weight) and torch.equal(a.lora_up.weight, b.lora_up.weight)
        assert (b.lora_dim, b.scale) == (4, 0.5)

    other_alpha = lora_solstice.create_network(1.0, 4, 4.0, None, None, model)
    with pytest.raises(ValueError, match="alpha"):
        other_alpha.load_weights(path)


def test_generate_image(model):
    noise = torch.randn(1, 4, 32, 32)
    images = [solstice_train_utils.generate_image(model, make_conds(1), make_conds(1), 3, 4.0, noise) for _ in range(2)]
    assert images[0].shape == noise.shape and images[0].isfinite().all()
    assert solstice_models.decode_sprites(images[0]).shape == (1, 32, 32, 4)


def test_sai_model_spec():
    parser = solstice_train_network.setup_parser()
    args = parser.parse_args(["--output_name", "my_lora"])
    metadata = solstice_train_network.SolsticeNetworkTrainer().get_sai_model_spec(args)
    assert metadata["modelspec.architecture"] == "solstice-d62-1224/lora"
    assert metadata["modelspec.resolution"] == "32x32"
    assert "modelspec.prediction_type" not in metadata
