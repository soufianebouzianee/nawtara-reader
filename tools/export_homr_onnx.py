#!/usr/bin/env python3
"""Convert homr's published transformer checkpoint to the two ONNX files this reader runs (`--pair-models`):
encoder.onnx (opset 17) and decoder_fused.onnx (opset 18, with its key/value cache, fused by homr's own
training/onnx/fuse.py), each simplified with onnxsim. homr's own vocabulary is kept (no quarter tones).

This is the script the pair model of reader 0.6.0 was made with. Its inputs:
  --homr        a checkout of https://github.com/liebharc/homr at tag v0.7.0 (its homr/ and training/ folders)
  --checkpoint  pytorch_model_396-f6feedb42ff90087d898b0941a55d040fa6b2903.pth, from homr's release `checkpoints`
                (pytorch_model_396-f6feedb42ff90087d898b0941a55d040fa6b2903.zip)
  --out         the folder to write encoder.onnx, decoder.onnx and decoder_fused.onnx into
Needs torch, onnx and onnxsim. The files we run were made with these steps and have these SHA-256:
  encoder.onnx        b0882dc08cef76ee3c51db4168b7f0494e822086249f00be7ed014180042508a
  decoder_fused.onnx  df4c023e545c7860ecf49743284e8a38a5cec52d9f44149031e66fdedaeadbef
A conversion with other versions of torch, onnx or onnxsim may differ in its bytes.

    python tools/export_homr_onnx.py --homr ../homr --checkpoint pytorch_model_396-....pth --out models-homr"""
import argparse
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--homr", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.homr).resolve()))
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import onnx
    import torch
    from onnxsim import simplify
    from homr.transformer.configs import Config
    from training.architecture.transformer.decoder import get_score_wrapper, init_cache
    from training.architecture.transformer.encoder import get_encoder
    from training.onnx.fuse import fuse_decoder

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    class DecoderWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, rhythms, pitchs, lifts, articulations, slurs, context, cache_len, *cache):
            (o_r, o_p, o_l, o_pos, o_a, o_s, _x, attention, *cache) = self.model(
                rhythms=rhythms, pitchs=pitchs, lifts=lifts, articulations=articulations, slurs=slurs,
                context=context, cache_len=cache_len, mask=None, cache=cache, return_center_of_attention=True)
            return (o_r, o_p, o_l, o_pos, o_a, o_s, attention, *cache)

    cfg = Config()
    sd = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    dec_sd = {k[len("decoder.net."):]: v for k, v in sd.items() if k.startswith("decoder.net.")}

    def simp(path):
        onnx.save(simplify(onnx.load(path))[0], path)

    enc = get_encoder(cfg)
    enc.load_state_dict(enc_sd, strict=True)
    enc.eval()
    p = str(out / "encoder.onnx")
    torch.onnx.export(enc, torch.randn(1, 1, cfg.max_height, cfg.max_width), p, export_params=True, opset_version=17,
                      do_constant_folding=True, input_names=["input"], output_names=["output"])
    simp(p)

    dec = get_score_wrapper(cfg, attn_flash=False)
    dec.load_state_dict(dec_sd, strict=True)
    dec.eval()
    wrapped = DecoderWrapper(dec).eval()
    cache, kin, kout, dyn, clen = init_cache(0, torch.device("cpu"))
    args = (torch.randint(0, cfg.num_rhythm_tokens, (1, 1)), torch.randint(0, cfg.num_pitch_tokens, (1, 1)),
            torch.randint(0, cfg.num_lift_tokens, (1, 1)), torch.randint(0, cfg.num_articulation_tokens, (1, 1)),
            torch.randint(0, cfg.num_slur_tokens, (1, 1)), torch.randn((1, 1280, cfg.encoder_dim)),
            torch.tensor([clen]).long(), *cache)
    dyn["context"] = {1: "cache_exists"}
    p = str(out / "decoder.onnx")
    torch.onnx.export(wrapped, args, p,
                      input_names=["rhythms", "pitchs", "lifts", "articulations", "slurs", "context", "cache_len", *kin],
                      output_names=["out_rhythms", "out_pitchs", "out_lifts", "out_positions", "out_articulations",
                                    "out_slurs", "attention", *kout],
                      dynamic_axes=dyn, opset_version=18, do_constant_folding=True, export_params=True, dynamo=False)
    simp(p)
    fuse_decoder(str(out / "decoder.onnx"), str(out / "decoder_fused.onnx"))
    for f in sorted(out.glob("*.onnx")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
