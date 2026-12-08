"""Export Cohere Transcribe 2.0 (Nano or 2B) into a single flat weights file, index, and vocabulary.

Usage:
    python tools/export.py [--model nano|2b|<hf-repo-id>] [--out DIR] [--languages en,fr,...|all]

Writes into DIR (default ~/.cache/cohere-gpu/<model>):
  weights.bin   16 KiB-aligned tensors (fp16 for weights, fp32 for norms, biases, and mel tables)
  index.json    model config + tensor offsets, shapes, and dtypes
  vocab.json    token pieces and special token ids

Exact mathematical folds applied at export:
  - Eval BatchNorm folded into the preceding depthwise conv in each encoder layer
  - Q/K/V and gate/up projections concatenated into single matrices
  - Linear encoder-to-decoder bridge absorbed into cross-attention K/V projections
  - Timestamp heads omitted (transcription only)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

MODELS = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "2b": "CohereLabs/cohere-transcribe-2.0",
}

ALL_LANGUAGES = [
    "en", "fr", "de", "it", "es", "pt", "el",
    "nl", "pl", "zh", "ja", "ko", "vi", "ar",
]

ALIGN = 16384


def default_out_dir(model_arg: str) -> Path:
    short = model_arg if model_arg in MODELS else model_arg.rsplit("/", 1)[-1]
    return Path.home() / ".cache" / "cohere-gpu" / short


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Cohere Transcribe 2.0 weights for cohere-gpu")
    parser.add_argument("--model", default="nano", help="Model preset ('nano', '2b') or Hugging Face repo id")
    parser.add_argument("--out", type=Path, default=None, help="Output directory")
    parser.add_argument("--languages", default="all", help="Comma-separated language codes or 'all'")
    args = parser.parse_args()

    model_id = MODELS.get(args.model, args.model)
    out_dir = args.out or default_out_dir(args.model)
    langs = ALL_LANGUAGES if args.languages == "all" else [s.strip() for s in args.languages.split(",") if s.strip()]

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    print(f"loading {model_id} ...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    sd = {k: v.detach().float() for k, v in model.state_dict().items()}
    enc_cfg, dec_cfg = model.config.encoder_config, model.config.decoder_config

    tensors: dict[str, tuple[np.ndarray, str]] = {}

    def put(name: str, value: torch.Tensor | np.ndarray, dtype: str = "f16") -> None:
        arr = value.numpy() if isinstance(value, torch.Tensor) else value
        arr = np.ascontiguousarray(arr.astype(np.float16 if dtype == "f16" else np.float32))
        if dtype == "f16" and not np.isfinite(arr).all():
            raise ValueError(f"{name} overflows fp16")
        tensors[name] = (arr, dtype)

    # Mel front end (fp32 tables)
    fe = processor.feature_extractor
    put("mel.filters", fe.mel_filters.contiguous(), "f32")
    put("mel.window", torch.hann_window(fe.win_length, periodic=False), "f32")

    # Subsampler (parameterized channel count and output dimension)
    p = "model.encoder.subsampler."
    sub_ch = int(sd[p + "layers.0.weight"].shape[0])
    enc_dim = int(enc_cfg.hidden_size)
    sub_linear_in = int(sd[p + "linear.weight"].shape[1])
    if sub_linear_in % sub_ch != 0:
        raise ValueError(f"subsampler linear input {sub_linear_in} not divisible by channels {sub_ch}")
    sub_freq_out = sub_linear_in // sub_ch

    put("sub.conv0.w", sd[p + "layers.0.weight"].reshape(sub_ch, 9), "f32")
    put("sub.conv0.b", sd[p + "layers.0.bias"], "f32")
    put("sub.dw1.w", sd[p + "layers.2.weight"].reshape(sub_ch, 9), "f32")
    put("sub.dw1.b", sd[p + "layers.2.bias"], "f32")
    put("sub.pw1.w", sd[p + "layers.3.weight"].reshape(sub_ch, sub_ch))
    put("sub.pw1.b", sd[p + "layers.3.bias"], "f32")
    put("sub.dw2.w", sd[p + "layers.5.weight"].reshape(sub_ch, 9), "f32")
    put("sub.dw2.b", sd[p + "layers.5.bias"], "f32")
    put("sub.pw2.w", sd[p + "layers.6.weight"].reshape(sub_ch, sub_ch))
    put("sub.pw2.b", sd[p + "layers.6.bias"], "f32")
    # Reorder linear columns from PyTorch (channel, freq) to engine's channel-last (freq, channel).
    put(
        "sub.out.w",
        sd[p + "linear.weight"].reshape(enc_dim, sub_ch, sub_freq_out).permute(0, 2, 1).reshape(enc_dim, sub_linear_in),
    )
    put("sub.out.b", sd[p + "linear.bias"], "f32")

    # Encoder blocks
    for i in range(enc_cfg.num_hidden_layers):
        p = f"model.encoder.layers.{i}."
        o = f"enc.{i}."
        for ff, short in (("feed_forward1", "ff1"), ("feed_forward2", "ff2")):
            put(o + short + ".gu.w", torch.cat([sd[p + ff + ".gate_proj.weight"], sd[p + ff + ".up_proj.weight"]]))
            put(o + short + ".gu.b", torch.cat([sd[p + ff + ".gate_proj.bias"], sd[p + ff + ".up_proj.bias"]]), "f32")
            put(o + short + ".down.w", sd[p + ff + ".down_proj.weight"])
            put(o + short + ".down.b", sd[p + ff + ".down_proj.bias"], "f32")

        a = p + "self_attn."
        put(o + "attn.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "attn.o.w", sd[a + "o_proj.weight"])
        put(o + "attn.o.b", sd[a + "o_proj.bias"], "f32")
        put(o + "attn.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "attn.kn", sd[a + "k_norm.weight"], "f32")

        c = p + "conv."
        put(o + "conv.pw1.w", sd[c + "pointwise_conv1.weight"][:, :, 0])
        put(o + "conv.pw1.b", sd[c + "pointwise_conv1.bias"], "f32")
        bn = model.model.encoder.layers[i].conv.norm
        scale = sd[c + "norm.weight"] / torch.sqrt(sd[c + "norm.running_var"] + bn.eps)
        put(o + "conv.dw.w", sd[c + "depthwise_conv.weight"][:, 0, :] * scale[:, None], "f32")
        put(o + "conv.dw.b", (sd[c + "depthwise_conv.bias"] - sd[c + "norm.running_mean"]) * scale + sd[c + "norm.bias"], "f32")
        put(o + "conv.pw2.w", sd[c + "pointwise_conv2.weight"][:, :, 0])
        put(o + "conv.pw2.b", sd[c + "pointwise_conv2.bias"], "f32")

        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("enc.out_norm", sd["model.encoder.out_norm.weight"], "f32")

    # Decoder
    bridge = sd["model.multi_modal_projector.linear.weight"]
    if "model.multi_modal_projector.linear.bias" in sd:
        raise ValueError("unexpected bias on multi_modal_projector.linear")
    put("dec.embed", sd["model.decoder.embed_tokens.weight"])
    if not torch.equal(sd["proj_out.weight"], sd["model.decoder.embed_tokens.weight"]):
        raise ValueError("output head is not tied to the embedding")

    cross_kv_heads = int(sd["model.decoder.layers.0.encoder_attn.k_proj.weight"].shape[0]) // int(dec_cfg.head_dim)
    for i in range(dec_cfg.num_hidden_layers):
        p = f"model.decoder.layers.{i}."
        o = f"dec.{i}."
        a = p + "self_attn."
        put(o + "self.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "self.o.w", sd[a + "o_proj.weight"])
        put(o + "self.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "self.kn", sd[a + "k_norm.weight"], "f32")

        x = p + "encoder_attn."
        put(o + "cross.q.w", sd[x + "q_proj.weight"])
        put(o + "cross.kv.w", torch.cat([sd[x + "k_proj.weight"] @ bridge, sd[x + "v_proj.weight"] @ bridge]))
        put(o + "cross.o.w", sd[x + "o_proj.weight"])
        put(o + "cross.qn", sd[x + "q_norm.weight"], "f32")
        put(o + "cross.kn", sd[x + "k_norm.weight"], "f32")

        put(o + "mlp.gu.w", torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]]))
        put(o + "mlp.down.w", sd[p + "mlp.down_proj.weight"])
        for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("dec.norm", sd["model.decoder.norm.weight"], "f32")

    # Write weights.bin
    out_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, dict] = {}
    offset = 0
    with (out_dir / "weights.bin").open("wb") as fh:
        for name, (arr, dtype) in tensors.items():
            pad = (-offset) % ALIGN
            if pad:
                fh.write(b"\0" * pad)
                offset += pad
            index[name] = {"offset": offset, "shape": list(arr.shape), "dtype": dtype}
            fh.write(arr.tobytes())
            offset += arr.nbytes
        end_pad = (-offset) % ALIGN
        if end_pad:
            fh.write(b"\0" * end_pad)
            offset += end_pad

    # Build prompts for requested languages plus auto-detection
    tok = processor.tokenizer
    dummy = np.zeros(16000, np.float32)
    prompts: dict[str, list[int]] = {}
    for mode in ("verbatim", "clean"):
        ids = processor.apply_transcription_request(dummy, language=None, transcript_mode=mode)
        prompts[f"auto:{mode}"] = ids["decoder_input_ids"][0].tolist()
    for lang in langs:
        if lang == "auto":
            continue
        for mode in ("verbatim", "clean"):
            ids = processor.apply_transcription_request(dummy, language=lang, transcript_mode=mode)
            seq = ids["decoder_input_ids"][0].tolist()
            prompts[f"{lang}:{mode}"] = seq
            if lang == "en":
                prompts[mode] = seq

    config = {
        "model": model_id,
        "mel": {
            "n_fft": int(fe.n_fft),
            "hop": int(fe.hop_length),
            "win": int(fe.win_length),
            "bins": int(fe.feature_size),
            "preemphasis": float(fe.preemphasis),
            "log_guard": float(2.0**-24),
            "norm_eps": 1e-5,
            "max_clip_s": float(fe.max_audio_clip_s),
            "overlap_s": float(fe.overlap_chunk_second),
            "min_energy_window": int(fe.min_energy_window_samples),
        },
        "encoder": {
            "layers": int(enc_cfg.num_hidden_layers),
            "dim": enc_dim,
            "heads": int(enc_cfg.num_attention_heads),
            "ffn": int(enc_cfg.intermediate_size),
            "conv_kernel": int(enc_cfg.conv_kernel_size),
            "sub_channels": sub_ch,
            "sub_freq_out": sub_freq_out,
            "eps": float(enc_cfg.rms_norm_eps),
            "rope_theta": float(enc_cfg.rope_parameters["rope_theta"]),
        },
        "decoder": {
            "layers": int(dec_cfg.num_hidden_layers),
            "dim": int(dec_cfg.hidden_size),
            "heads": int(dec_cfg.num_attention_heads),
            "kv_heads": int(dec_cfg.num_key_value_heads),
            "cross_kv_heads": cross_kv_heads,
            "head_dim": int(dec_cfg.head_dim),
            "ffn": int(dec_cfg.intermediate_size),
            "vocab": int(dec_cfg.vocab_size),
            "eps": float(dec_cfg.rms_norm_eps),
            "rope_theta": float(dec_cfg.rope_parameters["rope_theta"]),
            "max_positions": int(dec_cfg.max_position_embeddings),
        },
        "eos": int(model.config.eos_token_id),
        "max_length": int(model.generation_config.max_length),
        "prompts": prompts,
    }
    (out_dir / "index.json").write_text(json.dumps({"config": config, "tensors": index}, indent=1))

    vocab = tok.convert_ids_to_tokens(list(range(dec_cfg.vocab_size)))
    special = sorted(set(tok.all_special_ids) | set(tok.added_tokens_decoder.keys()))
    (out_dir / "vocab.json").write_text(json.dumps({"pieces": vocab, "special": special}, ensure_ascii=False))
    print(f"wrote {len(tensors)} tensors, {offset / 2**20:.1f} MiB, to {out_dir}")


if __name__ == "__main__":
    main()
