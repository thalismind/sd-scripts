# LoRA Training Guide for Solstice using `solstice_train_network.py` / `solstice_train_network.py` を用いた Solstice の LoRA 学習ガイド

This document explains how to train LoRA models for [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) with `solstice_train_network.py`.

<details>
<summary>日本語</summary>

このドキュメントでは、`solstice_train_network.py` を使用して [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) の LoRA を学習する手順を説明します。

</details>

## 1. Introduction / はじめに

Solstice 62M is a flow matching model that draws 32x32 RGBA pixel art. It works directly on pixels, so there is no VAE. The text encoder is the encoder half of T5Gemma 2B. The model has 62M parameters and is trained in float32 with autocast.

This guide assumes you understand the basics of LoRA training. For common options, see the [train_network.py guide](train_network.md).

What the script does differently from the other `*_train_network.py` scripts:

* **Alpha:** the alpha channel is a part of the image, not a loss mask. It is made binary at 50%, and the color of transparent pixels is ignored.
* **Prompts:** captions are used as `pixel art, 32px, <caption>`. Do not write this prefix in the captions or in the sample prompts. The empty caption (caption dropout, default negative prompt) is used without it. Up to 64 tokens are used.
* **Self-conditioning:** half of the samples are trained with the model's own estimate of the clean image as an additional input. This needs one more forward pass without gradients per step.
* **Loss:** the color of the background has a lower weight, and the pixels on both sides of the outline have a higher weight.

<details>
<summary>日本語</summary>

Solstice 62M は、32x32 の RGBA ドット絵を生成する flow matching モデルです。ピクセルを直接扱うため VAE はありません。テキストエンコーダーは T5Gemma 2B のエンコーダー部分です。モデルのパラメータ数は 62M で、float32 の重みと autocast で学習します。

このガイドは LoRA 学習の基本を理解しているユーザーを対象としています。共通のオプションは [`train_network.py` のガイド](train_network.md)を参照してください。

他の `*_train_network.py` との違いは以下の通りです。

* **アルファ:** アルファチャンネルは損失のマスクではなく、画像の一部として学習します。50% で二値化され、透明なピクセルの色は無視されます。
* **プロンプト:** キャプションは `pixel art, 32px, <caption>` の形で使用されます。キャプションやサンプルプロンプトにこの接頭辞を書かないでください。空のキャプション（caption dropout、デフォルトのネガティブプロンプト）には付きません。最大 64 トークンです。
* **Self-conditioning:** サンプルの半分は、モデル自身が推定したノイズのない画像を追加の入力として学習します。そのためステップごとに勾配なしの forward が 1 回増えます。
* **損失:** 背景の色の重みは低く、輪郭の両側のピクセルの重みは高くなります。

</details>

## 2. Preparation / 準備

1. **Solstice model:** `pytorch/d62-1224/teacher.safetensors` from the [Hugging Face repository](https://huggingface.co/ThalisAI/solstice-62m-pixel-art), or a local copy of the repository.
2. **Text encoder:** [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2). It is downloaded automatically, after you accept its license on Hugging Face and log in with `hf auth login`. A local directory can be given with `--text_encoder`.
3. **Dataset:** 32x32 images with an alpha channel. Images of other sizes are an error, because pixel art must not be resized.

Example of the dataset config (see the [Dataset Configuration Guide](./config_README-en.md)):

```toml
[general]
resolution = 32
batch_size = 16
caption_extension = ".txt"
caption_dropout_rate = 0.1

[[datasets]]
  [[datasets.subsets]]
  image_dir = "path/to/images"
  alpha_mask = true
```

`alpha_mask = true` is required, and `enable_bucket` cannot be used. `flip_aug` does not swap "left" and "right" in the captions, so do not use it if they matter.

If the LoRA should have a trigger word, write it at the start of each caption, e.g. `solid gold, a treasure chest`.

<details>
<summary>日本語</summary>

1. **Solstice モデル:** [Hugging Face のリポジトリ](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)の `pytorch/d62-1224/teacher.safetensors`、またはリポジトリのローカルコピー。
2. **テキストエンコーダー:** [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2)。Hugging Face でライセンスに同意し、`hf auth login` でログインすると、自動的にダウンロードされます。`--text_encoder` でローカルのディレクトリも指定できます。
3. **データセット:** アルファチャンネルを持つ 32x32 の画像。ドット絵はリサイズできないため、他のサイズの画像はエラーになります。

データセット設定の例は英語のドキュメントを参照してください。`alpha_mask = true` は必須で、`enable_bucket` は使用できません。`flip_aug` はキャプションの "left" と "right" を入れ替えないため、左右が重要な場合は使用しないでください。

トリガーワードを使う場合は、`solid gold, a treasure chest` のように各キャプションの先頭に書いてください。

</details>

## 3. Running the Training / 学習の実行

```bash
accelerate launch --num_cpu_threads_per_process 1 solstice_train_network.py \
  --pretrained_model_name_or_path="<path to teacher.safetensors>" \
  --dataset_config="my_solstice_dataset_config.toml" \
  --output_dir="<output directory>" \
  --output_name="my_solstice_lora" \
  --save_model_as=safetensors \
  --network_module=networks.lora_solstice \
  --network_dim=16 \
  --network_alpha=16 \
  --network_train_unet_only \
  --learning_rate=1e-4 \
  --optimizer_type="AdamW" \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --max_train_steps=2500 \
  --mixed_precision="bf16" \
  --cache_text_encoder_outputs \
  --sample_prompts="prompts.txt" \
  --sample_every_n_steps=500
```

*(Write the command on one line or use `\` or `^` for line breaks.)*

* `--network_train_unet_only` is required. Text encoder LoRA is not supported.
* `--cache_text_encoder_outputs` (or `--cache_text_encoder_outputs_to_disk`) is recommended. Caption dropout works with it.
* `--timestep_sampling` is `sigmoid` by default, which is the distribution used for the base model.
* `--cache_latents`, `--gradient_checkpointing` and `--weighted_captions` are not supported.
* Sample images are drawn with 30 Heun steps and guidance scale 4. `--s`, `--l`, `--n` and `--d` can be set per prompt. The size is always 32x32.

<details>
<summary>日本語</summary>

コマンドラインの例は英語のドキュメントを参照してください。

* `--network_train_unet_only` は必須です。テキストエンコーダーの LoRA には対応していません。
* `--cache_text_encoder_outputs`（または `--cache_text_encoder_outputs_to_disk`）を推奨します。caption dropout も使用できます。
* `--timestep_sampling` のデフォルトは `sigmoid` で、ベースモデルの学習と同じ分布です。
* `--cache_latents`、`--gradient_checkpointing`、`--weighted_captions` には対応していません。
* サンプル画像は Heun 法 30 ステップ、guidance scale 4 で生成されます。プロンプトごとに `--s`、`--l`、`--n`、`--d` を指定できます。サイズは常に 32x32 です。

</details>

## 4. Using the Trained Model / 学習済みモデルの利用

The LoRA is saved in the format of the other Solstice tools: `<module>.A` and `<module>.B` tensors, with the rank and the alpha in the metadata. It can be used without conversion with `generate.py` of the [Solstice repository](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). The other LoRA tools in `networks/` (merge, resize etc.) do not read this format. `--network_weights` and `--base_weights` accept these files.

**Limitation:** training uses the T5Gemma text encoder only. LoRAs of named characters and of some styles can come out weak, or have no effect, with the smaller [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) text encoders. The trainer in the Solstice repository mixes the encoders to avoid this.

<details>
<summary>日本語</summary>

LoRA は他の Solstice ツールと同じ形式（`<module>.A` と `<module>.B` のテンソル、rank と alpha はメタデータ）で保存されます。[Solstice のリポジトリ](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)の `generate.py` で変換せずに使用できます。`networks/` の他の LoRA ツール（マージ、リサイズなど）はこの形式に対応していません。`--network_weights` と `--base_weights` にはこの形式のファイルを指定できます。

**制限:** 学習には T5Gemma テキストエンコーダーのみを使います。より小さい [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) テキストエンコーダーでは、固有名を持つキャラクターや一部のスタイルの LoRA の効果が弱くなったり、失われたりすることがあります。Solstice リポジトリの学習スクリプトは、これを避けるために複数のエンコーダーを混ぜて学習します。

</details>
