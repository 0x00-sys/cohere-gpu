"""Plain fp32 PyTorch forward pass over exported weights (supports both Nano and 2B).

Usage:
    python tools/reference.py [--dir DIR] [--mode clean|verbatim] check <audio>...
    python tools/reference.py [--dir DIR] [--mode clean|verbatim] dump <audio> <out.npz>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


class Weights:
    def __init__(self, folder: Path) -> None:
        meta = json.loads((folder / "index.json").read_text())
        self.config = meta["config"]
        raw = np.memmap(folder / "weights.bin", dtype=np.uint8, mode="r")
        self.t: dict[str, torch.Tensor] = {}
        for name, e in meta["tensors"].items():
            dt = np.float16 if e["dtype"] == "f16" else np.float32
            n = int(np.prod(e["shape"]))
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=e["offset"]).reshape(e["shape"])
            self.t[name] = torch.from_numpy(arr.astype(np.float32))

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.t[k]


def read_audio(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        raise ValueError(f"expected 16 kHz audio, got {rate} Hz")
    return audio


def mel(W: Weights, audio: np.ndarray) -> torch.Tensor:
    c = W.config["mel"]
    x = torch.from_numpy(audio.astype(np.float32))
    x = torch.cat([x[:1], x[1:] - c["preemphasis"] * x[:-1]])
    stft = torch.stft(
        x, c["n_fft"], hop_length=c["hop"], win_length=c["win"],
        window=W["mel.window"], return_complex=True, pad_mode="constant",
    )
    power = stft.real**2 + stft.imag**2
    m = torch.log(W["mel.filters"] @ power + c["log_guard"])
    n = (len(audio) + c["n_fft"] // 2 * 2 - c["n_fft"]) // c["hop"]
    m = m[:, :n].T
    mean = m.mean(0, keepdim=True)
    std = torch.sqrt(((m - mean) ** 2).sum(0, keepdim=True) / (n - 1))
    return (m - mean) / (std + c["norm_eps"])


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    f = pos[:, None].float() * inv[None]
    cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def encoder(W: Weights, feats: torch.Tensor, record: dict | None = None) -> torch.Tensor:
    c = W.config["encoder"]
    D, H, eps = c["dim"], c["heads"], c["eps"]
    sub_ch = c.get("sub_channels", 256)
    ks = c["conv_kernel"]
    hd = D // H
    x = feats[None, None]
    x = F.silu(F.conv2d(x, W["sub.conv0.w"].reshape(sub_ch, 1, 3, 3), W["sub.conv0.b"], stride=2, padding=1))
    for k in ("1", "2"):
        x = F.conv2d(x, W[f"sub.dw{k}.w"].reshape(sub_ch, 1, 3, 3), W[f"sub.dw{k}.b"], stride=2, padding=1, groups=sub_ch)
        x = F.silu(F.conv2d(x, W[f"sub.pw{k}.w"].reshape(sub_ch, sub_ch, 1, 1), W[f"sub.pw{k}.b"]))
    T = x.shape[2]
    x = x[0].permute(1, 2, 0).reshape(T, -1)
    x = x @ W["sub.out.w"].T + W["sub.out.b"]
    if record is not None:
        record["sub"] = x.clone()
    pos = torch.arange(T)
    for i in range(c["layers"]):
        o = f"enc.{i}."
        h = rms(x, W[o + "norm_feed_forward1"], eps) @ W[o + "ff1.gu.w"].T + W[o + "ff1.gu.b"]
        g, u = h.chunk(2, -1)
        x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff1.down.w"].T + W[o + "ff1.down.b"])

        h = rms(x, W[o + "norm_self_att"], eps) @ W[o + "attn.qkv.w"].T
        q, k, v = (t.reshape(T, H, hd).transpose(0, 1) for t in h.chunk(3, -1))
        q = rope(rms(q, W[o + "attn.qn"], eps), pos, c["rope_theta"])
        k = rope(rms(k, W[o + "attn.kn"], eps), pos, c["rope_theta"])
        a = torch.softmax(q @ k.transpose(1, 2) / hd**0.5, -1) @ v
        x = x + a.transpose(0, 1).reshape(T, D) @ W[o + "attn.o.w"].T + W[o + "attn.o.b"]

        h = rms(x, W[o + "norm_conv"], eps) @ W[o + "conv.pw1.w"].T + W[o + "conv.pw1.b"]
        g = h[:, :D] * torch.sigmoid(h[:, D:])
        g = F.conv1d(g.T[None], W[o + "conv.dw.w"][:, None, :], W[o + "conv.dw.b"], padding=ks // 2, groups=D)[0].T
        x = x + F.silu(g) @ W[o + "conv.pw2.w"].T + W[o + "conv.pw2.b"]

        h = rms(x, W[o + "norm_feed_forward2"], eps) @ W[o + "ff2.gu.w"].T + W[o + "ff2.gu.b"]
        g, u = h.chunk(2, -1)
        x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff2.down.w"].T + W[o + "ff2.down.b"])
        if record is not None:
            record[f"enc{i}"] = x.clone()
    return rms(x, W["enc.out_norm"], eps)


def decode(W: Weights, enc: torch.Tensor, prompt: list[int], record: dict | None = None) -> list[int]:
    c = W.config["decoder"]
    D, H, KV, hd, eps = c["dim"], c["heads"], c["kv_heads"], c["head_dim"], c["eps"]
    CKV = c.get("cross_kv_heads", H)
    L, S = c["layers"], enc.shape[0]
    cross = []
    for i in range(L):
        kv = enc @ W[f"dec.{i}.cross.kv.w"].T
        k, v = (t.reshape(S, CKV, hd).transpose(0, 1) for t in kv.chunk(2, -1))
        cross.append((rms(k, W[f"dec.{i}.cross.kn"], eps), v))
    cache_k = [torch.zeros(KV, 0, hd) for _ in range(L)]
    cache_v = [torch.zeros(KV, 0, hd) for _ in range(L)]
    tokens = list(prompt)
    step_in = torch.tensor(prompt)
    pos0 = 0
    while True:
        n = len(step_in)
        x = W["dec.embed"][step_in]
        pos = torch.arange(pos0, pos0 + n)
        for i in range(L):
            o = f"dec.{i}."
            h = rms(x, W[o + "input_layernorm"], eps) @ W[o + "self.qkv.w"].T
            q, k, v = h.split([H * hd, KV * hd, KV * hd], -1)
            q = rope(rms(q.reshape(n, H, hd).transpose(0, 1), W[o + "self.qn"], eps), pos, c["rope_theta"])
            k = rope(rms(k.reshape(n, KV, hd).transpose(0, 1), W[o + "self.kn"], eps), pos, c["rope_theta"])
            v = v.reshape(n, KV, hd).transpose(0, 1)
            cache_k[i] = torch.cat([cache_k[i], k], 1)
            cache_v[i] = torch.cat([cache_v[i], v], 1)
            kk = cache_k[i].repeat_interleave(H // KV, 0)
            vv = cache_v[i].repeat_interleave(H // KV, 0)
            s = q @ kk.transpose(1, 2) / hd**0.5
            total = kk.shape[1]
            mask = torch.arange(total)[None, :] > (torch.arange(n)[:, None] + pos0)
            s = s.masked_fill(mask[None], float("-inf"))
            a = torch.softmax(s, -1) @ vv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "self.o.w"].T

            q = rms(
                (rms(x, W[o + "post_attention_layernorm"], eps) @ W[o + "cross.q.w"].T).reshape(n, H, hd).transpose(0, 1),
                W[o + "cross.qn"], eps,
            )
            ck, cv = cross[i]
            if CKV != H:
                ck = ck.repeat_interleave(H // CKV, 0)
                cv = cv.repeat_interleave(H // CKV, 0)
            a = torch.softmax(q @ ck.transpose(1, 2) / hd**0.5, -1) @ cv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "cross.o.w"].T

            h = rms(x, W[o + "final_layernorm"], eps) @ W[o + "mlp.gu.w"].T
            g, u = h.chunk(2, -1)
            x = x + (F.silu(g) * u) @ W[o + "mlp.down.w"].T
        logits = rms(x[-1:], W["dec.norm"], eps) @ W["dec.embed"].T
        if record is not None and "logits0" not in record:
            record["logits0"] = logits[0].clone()
        nxt = int(logits[0].argmax())
        tokens.append(nxt)
        if nxt == W.config["eos"] or len(tokens) >= W.config["max_length"]:
            return tokens
        pos0 += n
        step_in = torch.tensor([nxt])


def transcribe_ids(W: Weights, audio: np.ndarray, mode: str = "clean", record: dict | None = None) -> list[int]:
    feats = mel(W, audio)
    if record is not None:
        record["mel"] = feats.clone()
    enc = encoder(W, feats, record)
    if record is not None:
        record["enc"] = enc.clone()
    return decode(W, enc, W.config["prompts"][mode], record)


def hf_ids(model_id: str, audio: np.ndarray, mode: str) -> list[int]:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    global _hf
    if "_hf" not in globals():
        _hf = (AutoProcessor.from_pretrained(model_id), AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch.float32).eval())
        _hf[0].feature_extractor.dither = 0.0
    proc, model = _hf
    inputs = proc.apply_transcription_request(audio, language="en", transcript_mode=mode)
    with torch.inference_mode():
        out = model.generate(**inputs)
    return out[0].tolist()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path(os.environ.get("COHERE_GPU_DIR", Path.home() / ".cache/cohere-gpu/nano")))
    p.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    p.add_argument("cmd", choices=["check", "dump"])
    p.add_argument("rest", nargs="+")
    args = p.parse_args()

    W = Weights(args.dir)
    torch.set_grad_enabled(False)
    if args.cmd == "check":
        same = 0
        for path in args.rest:
            audio = read_audio(path)
            ours = transcribe_ids(W, audio, args.mode)
            theirs = hf_ids(W.config["model"], audio, args.mode)
            match = ours == theirs
            same += int(match)
            print(f"{Path(path).name}: {'same' if match else 'DIFFERENT'} ({len(ours)} vs {len(theirs)} tokens)")
        print(f"{same}/{len(args.rest)} identical")
        return 0 if same == len(args.rest) else 1
    else:
        rec: dict = {}
        ids = transcribe_ids(W, read_audio(args.rest[0]), args.mode, rec)
        np.savez(args.rest[1], ids=np.array(ids), **{k: v.numpy() for k, v in rec.items()})
        print(f"dumped {len(rec)} tensors, {len(ids)} tokens")
        return 0


if __name__ == "__main__":
    sys.exit(main())
