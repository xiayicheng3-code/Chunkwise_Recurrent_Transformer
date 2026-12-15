"""Free-CPU preparation for Loom-YAM v3 K=2 MQA A/B ablation ($0 GPU):
  Phase 1: Stream Qwen/Qwen4-35B-A3B-FP8 one shard at a time (using /home/user/.tmp_qwen4
           on local disk, never /tmp RAM!) -> grouped NF4_g32 + UE5M3 Layer-2 Engram (~10.13 GiB),
           FP16 embed_tokens (~0.95 GiB), frequency-guided lossless 16,384 BPE subset
           (qwen4_subset_16k.json), and RMS-0.02 SVD-512 lm_head_init_16k.npy.
  Phase 2: Pre-tokenize fixed Section-6 long raw-text held-out val (4M tok) and train
           (configurable --train-tokens, default 300M tok) binary splits with exact EOS
           boundaries (for YAM v3's 4-point doc_ids isolation) + repetition/boilerplate filtering.
  Phase 3: Write & self-verify yam_v3_ab/qwen4_donor_16k/qwen4_donor_manifest.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from yam_v3_cuda.over_tokenizer import (  # noqa: E402
    ByteLevelBPE,
    OverTokenizer,
    QWEN_PRETOKEN_PATTERN_UNICODE,
    gather_dequant_4bit_rows,
    pack_rows_4bit,
    prune_bpe_vocab,
    qwen4_build_head_vocabs_and_offsets,
    qwen4_build_multipliers,
)

DONOR_REPO = "Qwen/Qwen4-35B-A3B-FP8"
PLE_LAYER_HINT = "layers.1.ple"
ENGRAM_QUANT_FORMAT = "nf4_g32"
ENGRAM_GROUP_SIZE = 32
TARGET_VOCAB_SIZE = 16_384
SVD_LM_HEAD_DIM = 512
MAX_DOC_CHARS = 65_536  # ~16k tokens cap to avoid giant minified/boilerplate files

# Exact YAM v3 Section-6 High-Quality Long Raw-Text Mix (fixed weights, no Stage-2 shift for clean A/B!)
SECTION6_MIX = [
    {"name": "finepdfs_edu", "weight": 0.30, "repo": "HuggingFaceFW/finepdfs_edu_100BT-shuffled", "config": None,             "split": "train", "text_field": "text"},
    {"name": "climbmix",     "weight": 0.25, "repo": "karpathy/climbmix-400b-shuffle",            "config": None,             "split": "train", "text_field": "text"},
    {"name": "stackv2_edu",  "weight": 0.25, "repo": "common-pile/stackv2_edu_filtered",          "config": None,             "split": "train", "text_field": "text"},
    {"name": "finemath",     "weight": 0.15, "repo": "HuggingFaceTB/finemath",                    "config": "finemath-4plus", "split": "train", "text_field": "text"},
    {"name": "gutenberg",    "weight": 0.05, "repo": "common-pile/project_gutenberg_filtered",    "config": None,             "split": "train", "text_field": "text"},
]


def _is_clean_text(text: str) -> bool:
  """Reject tiny fragments and degenerate repetitive boilerplate (prevents loss=0.0000 spikes)."""
  if not isinstance(text, str) or len(text) < 256:
    return False
  sample = text[:2048]
  if len(set(sample)) < 16:
    return False
  # Reject extreme n-gram repetition (e.g. repeated padding/tables)
  words = sample.split()
  if len(words) >= 40 and (len(set(words)) / len(words)) < 0.18:
    return False
  return True


def _open_hf_source(s: dict[str, Any], token: str | None, force_direct_parquet: bool = False):
  repo, cfg_name, tf = s["repo"], s.get("config"), s.get("text_field", "text")
  if force_direct_parquet:
    pat = f"hf://datasets/{repo}/{cfg_name}/**/*.parquet" if cfg_name else f"hf://datasets/{repo}/**/*.parquet"
    return iter(load_dataset("parquet", data_files=pat, split="train", streaming=True, columns=[tf], token=token))
  try:
    return iter(load_dataset(repo, cfg_name, split=s.get("split", "train"), streaming=True, columns=[tf], token=token))
  except Exception:
    return iter(load_dataset(repo, cfg_name, split=s.get("split", "train"), streaming=True, token=token))


def _iter_section6_texts(seed: int, skip_docs: int = 0) -> Iterator[str]:
  rng = np.random.default_rng(seed)
  weights = np.array([s["weight"] for s in SECTION6_MIX], dtype=np.float64)
  weights /= weights.sum()
  token = os.environ.get("HF_TOKEN") or None

  iters: list[Any] = []
  active_specs: list[dict[str, Any]] = []
  active_w: list[float] = []
  direct_pq: list[bool] = []
  for s, w in zip(SECTION6_MIX, weights):
    try:
      it = _open_hf_source(s, token, force_direct_parquet=False)
      # Probe 1 row immediately so CastError triggers direct parquet fallback upfront
      try:
        first_row = next(it)
        dpq = False
      except Exception as exc:
        if "CastError" in type(exc).__name__ or "cast" in str(exc).lower():
          print(f"  [corpus] CastError on {s['name']}; switching to direct parquet streaming.", flush=True)
          it = _open_hf_source(s, token, force_direct_parquet=True)
          first_row = next(it)
          dpq = True
        else:
          raise
      def _prepend(r, inner):
        yield r
        yield from inner
      iters.append(_prepend(first_row, it))
      active_specs.append(s)
      active_w.append(float(w))
      direct_pq.append(dpq)
      print(f"  [corpus] Verified {s['name']} ({s['repo']}, w={w:.2f}, direct_pq={dpq})", flush=True)
    except Exception as exc:
      print(f"  [corpus WARNING] Skipping unavailable source {s['name']} ({s['repo']}): {exc}", flush=True)

  assert active_specs, "No Section-6 corpus source could be opened!"
  w_arr = np.array(active_w, dtype=np.float64)
  w_arr /= w_arr.sum()

  yielded = 0
  while True:
    src_i = int(rng.choice(len(iters), p=w_arr))
    s = active_specs[src_i]
    try:
      row = next(iters[src_i])
    except Exception as exc:
      if ("CastError" in type(exc).__name__ or "cast" in str(exc).lower()) and not direct_pq[src_i]:
        direct_pq[src_i] = True
      time.sleep(1.0)
      iters[src_i] = _open_hf_source(s, token, force_direct_parquet=direct_pq[src_i])
      row = next(iters[src_i])
    text = row.get(s["text_field"], "")
    if not _is_clean_text(text):
      continue
    if len(text) > MAX_DOC_CHARS:
      start = int(rng.integers(0, len(text) - MAX_DOC_CHARS + 1))
      text = text[start : start + MAX_DOC_CHARS]
    if yielded < skip_docs:
      yielded += 1
      continue
    yielded += 1
    yield text


def _download_donor_tokenizer(out_json: Path, tmp_dir: Path, token: str | None) -> Path:
  if out_json.exists() and out_json.stat().st_size > 1_000_000:
    print(f"[reuse] {out_json}", flush=True)
    return out_json
  for rel in ("tokenizer.json", "tokenizer-compat/tokenizer.json"):
    try:
      local_p = hf_hub_download(DONOR_REPO, rel, token=token, local_dir=str(tmp_dir))
      payload = json.loads(Path(local_p).read_text(encoding="utf-8"))
      model_obj = payload.get("model", {})
      if not model_obj.get("merges"):
        prefix = rel.rsplit("/", 1)[0] + "/" if "/" in rel else ""
        try:
          mp = hf_hub_download(DONOR_REPO, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
          lines = [ln.strip() for ln in Path(mp).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
          model_obj["merges"] = lines
          payload["model"] = model_obj
        except Exception:
          pass
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"Downloaded donor tokenizer from {DONOR_REPO}/{rel}", flush=True)
      return out_json
    except Exception:
      continue
  for prefix in ("", "tokenizer-compat/"):
    try:
      vp = hf_hub_download(DONOR_REPO, prefix + "vocab.json", token=token, local_dir=str(tmp_dir))
      mp = hf_hub_download(DONOR_REPO, prefix + "merges.txt", token=token, local_dir=str(tmp_dir))
      vocab = json.loads(Path(vp).read_text(encoding="utf-8"))
      merges = [ln.strip() for ln in Path(mp).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
      added_tokens = []
      try:
        tcp = hf_hub_download(DONOR_REPO, prefix + "tokenizer_config.json", token=token, local_dir=str(tmp_dir))
        tcfg = json.loads(Path(tcp).read_text(encoding="utf-8"))
        for tid_str, info in (tcfg.get("added_tokens_decoder") or {}).items():
          added_tokens.append({"id": int(tid_str), "content": str(info["content"]), "special": bool(info.get("special", True))})
      except Exception:
        pass
      payload = {
          "version": "1.0",
          "added_tokens": added_tokens,
          "pre_tokenizer": {
              "type": "Sequence",
              "pretokenizers": [
                  {"type": "Split", "pattern": {"Regex": QWEN_PRETOKEN_PATTERN_UNICODE}},
                  {"type": "ByteLevel", "add_prefix_space": False},
              ],
          },
          "model": {"type": "BPE", "vocab": vocab, "merges": merges},
      }
      out_json.write_text(json.dumps(payload), encoding="utf-8")
      print(f"Assembled donor_tokenizer.json from {DONOR_REPO}/{prefix}", flush=True)
      return out_json
    except Exception:
      continue
  raise FileNotFoundError(f"Could not download Qwen4 tokenizer from {DONOR_REPO}")


def _dequant_fp8(w_f32: np.ndarray, scale: np.ndarray | None, block_size: tuple[int, int] | None) -> np.ndarray:
  if scale is None:
    return w_f32
  sc = np.asarray(scale, dtype=np.float32)
  if sc.ndim == 0 or sc.size == 1:
    return w_f32 * float(sc.reshape(-1)[0])
  if sc.ndim == 1 and sc.shape[0] == w_f32.shape[0]:
    return w_f32 * sc[:, None]
  if sc.ndim == 2 and w_f32.ndim == 2:
    r_rep, c_rep = block_size if block_size else (max(1, (w_f32.shape[0] + sc.shape[0] - 1) // sc.shape[0]), max(1, (w_f32.shape[1] + sc.shape[1] - 1) // sc.shape[1]))
    sc_full = np.repeat(np.repeat(sc, r_rep, axis=0), c_rep, axis=1)[: w_f32.shape[0], : w_f32.shape[1]]
    return w_f32 * sc_full
  return w_f32 * sc


def _load_f32(handle: Any, key: str, avail: set[str], global_fp8_scale: float | None, fp8_block_size: tuple[int, int] | None) -> np.ndarray:
  t = handle.get_tensor(key)
  is_fp8 = "float8" in str(getattr(t, "dtype", "")).lower()
  arr = t.float().cpu().numpy()
  scaled = False
  for suffix in ("_scale_inv", ".weight_scale_inv", "_scale", ".weight_scale"):
    cand = (key + suffix) if suffix.startswith("_") else (key.rsplit(".", 1)[0] + suffix)
    if cand in avail and cand != key:
      sc_arr = handle.get_tensor(cand).float().cpu().numpy()
      arr = _dequant_fp8(arr, sc_arr, fp8_block_size)
      scaled = True
      break
  if not scaled and is_fp8 and global_fp8_scale is not None:
    arr = arr * float(global_fp8_scale)
  return arr


def _compute_svd_lm_head(lm_head_f32: np.ndarray, small_to_donor: np.ndarray, out_dim: int) -> np.ndarray:
  w_sub = np.asarray(lm_head_f32[small_to_donor], dtype=np.float32)
  gram = (w_sub.T @ w_sub).astype(np.float64)
  _, eigvecs = np.linalg.eigh(gram)
  proj = w_sub @ eigvecs[:, -out_dim:][:, ::-1].astype(np.float32)
  rms = float(np.sqrt(np.mean(np.square(proj)) + 1e-12))
  if rms > 0.0:
    proj = proj * (0.02 / rms)
  return proj.astype(np.float32)


_FORK_OT: Any = None


def _mp_encode_chunk(texts: list[str]) -> tuple[bytes, bytes, bytes, bytes, int]:
  ot = _FORK_OT
  encoded = [ot.encode(t, add_eos=True) for t in texts]
  if not encoded:
    return b"", b"", b"", b"", 0
  s = np.concatenate([e.small_ids for e in encoded]).astype(np.uint16, copy=False)
  u0 = np.concatenate([e.donor_u0 for e in encoded]).astype(np.int32, copy=False)
  u1 = np.concatenate([e.donor_u1 for e in encoded]).astype(np.int32, copy=False)
  u2 = np.concatenate([e.donor_u2 for e in encoded]).astype(np.int32, copy=False)
  return s.tobytes(), u0.tobytes(), u1.tobytes(), u2.tobytes(), int(s.size)


def _pack_split(pool: Any, out_dir: Path, split_name: str, target_tokens: int, doc_iter: Iterator[str], workers: int = 8) -> dict[str, Any]:
  f_s = out_dir / f"{split_name}_small_ids.u16"
  f_0 = out_dir / f"{split_name}_donor_u0.i32"
  f_1 = out_dir / f"{split_name}_donor_u1.i32"
  f_2 = out_dir / f"{split_name}_donor_u2.i32"
  if f_s.exists() and f_s.stat().st_size == target_tokens * 2:
    print(f"[reuse] {split_name} split ({target_tokens:,d} tok)", flush=True)
    return {"n_tokens": int(target_tokens), "small_ids": f_s.name, "donor_u0": f_0.name, "donor_u1": f_1.name, "donor_u2": f_2.name, "small_dtype": "uint16"}

  written = 0
  pbar = tqdm(total=target_tokens, desc=f"pretok-{split_name}", unit="tok", unit_scale=True)
  with open(f_s, "wb") as fp_s, open(f_0, "wb") as fp_0, open(f_1, "wb") as fp_1, open(f_2, "wb") as fp_2:
    while written < target_tokens:
      # Feed 8 workers x 32 docs = 256 docs per wave in parallel across all 8 CPU cores!
      chunks = [[next(doc_iter) for _ in range(32)] for _ in range(workers)]
      for sb, b0, b1, b2, n_tok in pool.imap(_mp_encode_chunk, chunks):
        if n_tok == 0:
          continue
        rem = target_tokens - written
        if n_tok > rem:
          sb = sb[: rem * 2]
          b0 = b0[: rem * 4]
          b1 = b1[: rem * 4]
          b2 = b2[: rem * 4]
          n_tok = rem
        fp_s.write(sb)
        fp_0.write(b0)
        fp_1.write(b1)
        fp_2.write(b2)
        written += n_tok
        pbar.update(n_tok)
        if written >= target_tokens:
          break
  pbar.close()
  return {"n_tokens": int(written), "small_ids": f_s.name, "donor_u0": f_0.name, "donor_u1": f_1.name, "donor_u2": f_2.name, "small_dtype": "uint16"}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out-dir", type=str, default="yam_v3_ab/qwen4_donor_16k")
  ap.add_argument("--tmp-dir", type=str, default="/home/user/.tmp_qwen4")
  ap.add_argument("--val-tokens", type=int, default=4_194_304)
  ap.add_argument("--train-tokens", type=int, default=300_000_000)
  ap.add_argument("--skip-pretok", action="store_true")
  ap.add_argument("--seed", type=int, default=42)
  args = ap.parse_args()

  out_dir = Path(args.out_dir)
  tmp_dir = Path(args.tmp_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  tmp_dir.mkdir(parents=True, exist_ok=True)
  token = os.environ.get("HF_TOKEN") or None
  t0 = time.perf_counter()

  # --- Step 1: Config, Tokenizer, Lossless 16k Pruning ---
  cfg_file = hf_hub_download(DONOR_REPO, "config.json", token=token, local_dir=str(tmp_dir))
  donor_cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
  idx_file = hf_hub_download(DONOR_REPO, "model.safetensors.index.json", token=token, local_dir=str(tmp_dir))
  weight_map: dict[str, str] = json.loads(Path(idx_file).read_text(encoding="utf-8")).get("weight_map", {})

  donor_tok_path = _download_donor_tokenizer(out_dir / "donor_tokenizer.json", tmp_dir, token)
  donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tok_path)
  subset_path = out_dir / "qwen4_subset_16k.json"
  if subset_path.exists():
    over_tok = OverTokenizer.load_with_donor(subset_path, donor_bpe=donor_bpe)
    print(f"[reuse] {subset_path} (V_out={over_tok.small_bpe.vocab_size})", flush=True)
  else:
    print("Sampling 2,000 Section-6 docs for frequency-guided lossless 16k BPE pruning...", flush=True)
    doc_it = _iter_section6_texts(seed=args.seed)
    sample_texts = [next(doc_it) for _ in range(2000)]
    small_bpe, s2d = prune_bpe_vocab(donor_bpe=donor_bpe, target_vocab_size=TARGET_VOCAB_SIZE, sample_texts=sample_texts, ascii_only=True)
    over_tok = OverTokenizer(small_bpe=small_bpe, donor_bpe=donor_bpe, small_to_donor=s2d)
    over_tok.save_subset(subset_path)
    print(f"Saved {subset_path} (V_out={over_tok.small_bpe.vocab_size})", flush=True)

  # --- Step 2: Extract embed_tokens (FP16) + SVD lm_head (RMS=0.02) + Layer-2 PLE/Engram (NF4 g=32) ---
  qcfg = donor_cfg.get("quantization_config") or donor_cfg.get("text_config", {}).get("quantization_config") or {}
  raw_bs = qcfg.get("weight_block_size")
  fp8_bs = (int(raw_bs[0]), int(raw_bs[1])) if isinstance(raw_bs, (list, tuple)) and len(raw_bs) == 2 else None

  embed_key = next((k for k in weight_map if k.endswith("embed_tokens.weight")), None)
  lm_head_key = next((k for k in weight_map if k.endswith("lm_head.weight")), None)
  ple_re = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
  ple_keys = sorted([k for k in weight_map if PLE_LAYER_HINT in k and ple_re.search(k)], key=lambda k: int(ple_re.search(k).group(1)))
  if not ple_keys:
    ple_keys = sorted([k for k in weight_map if ".ple." in k and ple_re.search(k)], key=lambda k: int(ple_re.search(k).group(1)))
  ple_prefix = ple_keys[0].split("ngram_embedding.")[0] if ple_keys else ""
  mult_key = next((k for k in weight_map if k.startswith(ple_prefix) and "multipliers" in k), None)
  hvoc_key = next((k for k in weight_map if k.startswith(ple_prefix) and "heads_vocab_sizes" in k), None)
  hoff_key = next((k for k in weight_map if k.startswith(ple_prefix) and "heads_offsets" in k), None)
  ple_scale_key = next((k for k in weight_map if k.startswith(ple_prefix) and (k.endswith("ngram_embedding.weight_scale") or k.endswith("ngram_embedding.weight_scale_inv"))), None)
  print(f"Keys: embed={embed_key} | lm_head={lm_head_key} | PLE shards={len(ple_keys)} | PLE scale={ple_scale_key}", flush=True)

  ple_by_file: dict[str, list[tuple[int, str]]] = {}
  for ord_i, k in enumerate(ple_keys):
    ple_by_file.setdefault(weight_map[k], []).append((ord_i, k))

  embed_path = out_dir / "donor_embed_fp16.npy"
  lm_path = out_dir / "lm_head_init_16k.npy"
  engram_bin = out_dir / "engram_int4.bin"
  engram_sc = out_dir / "engram_scales.npy"
  meta_cache = out_dir / ".ple_meta_cache.json"

  ckpt_mult = ckpt_hvoc = ckpt_hoff = None
  ple_global_scale: float | None = None

  # 2a. Embed + LM head
  if not (embed_path.exists() and lm_path.exists()):
    em_shards: dict[str, list[str]] = {}
    if embed_key:
      em_shards.setdefault(weight_map[embed_key], []).append(embed_key)
    target_lm = lm_head_key or embed_key
    if target_lm:
      em_shards.setdefault(weight_map[target_lm], []).append(target_lm)
    for mk in (mult_key, hvoc_key, hoff_key, ple_scale_key):
      if mk and mk in weight_map and weight_map[mk] not in ple_by_file:
        em_shards.setdefault(weight_map[mk], []).append(mk)
    for sf, keys_in_sf in em_shards.items():
      print(f"Downloading {sf} for {keys_in_sf}...", flush=True)
      lp = hf_hub_download(DONOR_REPO, sf, token=token, local_dir=str(tmp_dir))
      try:
        with safe_open(lp, framework="pt", device="cpu") as f:
          avail = set(f.keys())
          if embed_key in keys_in_sf and not embed_path.exists():
            emb = _load_f32(f, embed_key, avail, None, fp8_bs).astype(np.float16)
            np.save(embed_path, emb)
            print(f"  Saved {embed_path.name} {emb.shape}", flush=True)
            del emb
          if target_lm in keys_in_sf and not lm_path.exists():
            lm_f32 = _load_f32(f, target_lm, avail, None, fp8_bs)
            lm_init = _compute_svd_lm_head(lm_f32, over_tok.small_to_donor, SVD_LM_HEAD_DIM)
            np.save(lm_path, lm_init)
            print(f"  Saved {lm_path.name} {lm_init.shape} (rms={np.sqrt(np.mean(lm_init**2)):.4f})", flush=True)
            del lm_f32, lm_init
          if mult_key and mult_key in keys_in_sf:
            ckpt_mult = f.get_tensor(mult_key).long().cpu().numpy()
          if hvoc_key and hvoc_key in keys_in_sf:
            ckpt_hvoc = f.get_tensor(hvoc_key).long().cpu().numpy()
          if hoff_key and hoff_key in keys_in_sf:
            ckpt_hoff = f.get_tensor(hoff_key).long().cpu().numpy()
          if ple_scale_key and ple_scale_key in keys_in_sf:
            ple_global_scale = float(_load_f32(f, ple_scale_key, avail, None, fp8_bs).reshape(-1)[0])
            print(f"  Global FP8 PLE scale = {ple_global_scale:.8f}", flush=True)
      finally:
        if os.path.exists(lp):
          os.remove(lp)
        gc.collect()
  else:
    print(f"[reuse] {embed_path.name} & {lm_path.name}", flush=True)

  emb_shape = list(np.load(embed_path, mmap_mode="r").shape)
  lm_shape = list(np.load(lm_path, mmap_mode="r").shape)
  donor_embed_meta = {"file": embed_path.name, "shape": emb_shape, "dtype": "float16"}
  lm_head_meta = {"file": lm_path.name, "shape": lm_shape, "dtype": "float32"}

  # 2b. Stream PLE shards -> NF4_g32
  if not (engram_bin.exists() and engram_sc.exists() and meta_cache.exists()):
    ple_files = list(ple_by_file.keys())
    if ple_scale_key and ple_scale_key in weight_map and weight_map[ple_scale_key] in ple_files:
      sf0 = weight_map[ple_scale_key]
      ple_files.remove(sf0)
      ple_files.insert(0, sf0)

    ple_head_dim: int | None = None
    eff_group: int | None = None
    next_ord = 0
    row_cursor = 0
    deferred: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    scales_chunks: list[np.ndarray] = []

    pbar = tqdm(ple_files, desc="qwen4-ple-nf4", unit="file")
    with open(engram_bin, "wb") as fb:
      for sf in pbar:
        lp = hf_hub_download(DONOR_REPO, sf, token=token, local_dir=str(tmp_dir))
        try:
          with safe_open(lp, framework="pt", device="cpu") as f:
            avail = set(f.keys())
            if ple_global_scale is None and ple_scale_key and ple_scale_key in avail:
              ple_global_scale = float(_load_f32(f, ple_scale_key, avail, None, fp8_bs).reshape(-1)[0])
              print(f"  [PLE] global FP8 scale={ple_global_scale:.8f} from {sf}", flush=True)
            if ckpt_mult is None and mult_key and mult_key in avail:
              ckpt_mult = f.get_tensor(mult_key).long().cpu().numpy()
            if ckpt_hvoc is None and hvoc_key and hvoc_key in avail:
              ckpt_hvoc = f.get_tensor(hvoc_key).long().cpu().numpy()
            if ckpt_hoff is None and hoff_key and hoff_key in avail:
              ckpt_hoff = f.get_tensor(hoff_key).long().cpu().numpy()
            for ord_i, k in ple_by_file[sf]:
              w_f32 = _load_f32(f, k, avail, ple_global_scale, fp8_bs)
              if ple_head_dim is None:
                ple_head_dim = int(w_f32.shape[1])
                eff_group = min(ENGRAM_GROUP_SIZE, ple_head_dim)
                print(f"  [PLE] head_dim={ple_head_dim}, group={eff_group}, sample RMS={np.sqrt(np.mean(w_f32[:4096]**2)):.4f}", flush=True)
              p_c, s_c = pack_rows_4bit(w_f32, quant_format=ENGRAM_QUANT_FORMAT, group_size=eff_group)
              deferred[ord_i] = (p_c, s_c)
              while next_ord in deferred:
                pw, sw = deferred.pop(next_ord)
                fb.write(np.ascontiguousarray(pw).tobytes())
                scales_chunks.append(sw)
                row_cursor += int(pw.shape[0])
                next_ord += 1
              del w_f32, p_c, s_c
        finally:
          if os.path.exists(lp):
            os.remove(lp)
          gc.collect()
        pbar.set_postfix(rows=f"{row_cursor/1e6:.1f}M")

    assert not deferred and next_ord == len(ple_keys)
    scales_all = np.concatenate(scales_chunks, axis=0)
    np.save(engram_sc, scales_all)
    del scales_chunks, scales_all

    cfg_vocab = int(donor_cfg.get("text_config", donor_cfg).get("vocab_size", donor_bpe.vocab_size))
    ref_mult = qwen4_build_multipliers(vocab_size=cfg_vocab, ngram_size=3, ple_layer_index=0, seed=1234)
    ref_hvoc, ref_hoff, _ = qwen4_build_head_vocabs_and_offsets(base=10_000_000, n_heads=16, divisible_by=512)
    mult = ckpt_mult if ckpt_mult is not None else ref_mult
    hvoc = ckpt_hvoc if ckpt_hvoc is not None else ref_hvoc
    hoff = ckpt_hoff if ckpt_hoff is not None else ref_hoff
    engram_meta = {
        "packed_file": engram_bin.name,
        "scales_file": engram_sc.name,
        "quant_format": ENGRAM_QUANT_FORMAT,
        "group_size": int(eff_group),
        "num_rows": int(row_cursor),
        "head_dim": int(ple_head_dim),
        "heads_per_ngram": int(len(hvoc) // 2),
        "n_heads": int(len(hvoc)),
        "multipliers": mult.tolist(),
        "head_vocabs": hvoc.tolist(),
        "head_offsets": hoff.tolist(),
    }
    meta_cache.write_text(json.dumps(engram_meta, indent=2))
    print(f"Finished NF4 Engram: {row_cursor:,d} x {ple_head_dim} ({engram_bin.stat().st_size/1024**3:.2f} GiB)", flush=True)
  else:
    engram_meta = json.loads(meta_cache.read_text())
    print(f"[reuse] {engram_bin.name} ({engram_meta['num_rows']:,d} x {engram_meta['head_dim']})", flush=True)

  # Quick self-verify unpack
  mm = np.memmap(engram_bin, dtype=np.uint8, mode="r", shape=(engram_meta["num_rows"], engram_meta["head_dim"] // 2))
  sc = np.load(engram_sc, mmap_mode="r")
  sample = gather_dequant_4bit_rows(mm, sc, np.arange(8, dtype=np.int64), quant_format=ENGRAM_QUANT_FORMAT, group_size=engram_meta["group_size"], out_dtype=np.float32)
  assert np.all(np.isfinite(sample)), "Non-finite values in unpacked NF4 Engram!"
  print(f"[verify] NF4 sample unpack OK: shape={sample.shape}, rms={np.sqrt(np.mean(sample**2)):.4f}", flush=True)

  # --- Step 3: Pretokenize fixed Section-6 val & train splits (fork Pool BEFORE opening HF streams!) ---
  pretok_meta = None
  if not args.skip_pretok:
    import multiprocessing as mp
    global _FORK_OT
    _FORK_OT = over_tok
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=8) as pool:
      doc_it = _iter_section6_texts(seed=args.seed + 100)
      val_meta = _pack_split(pool, out_dir, "val", args.val_tokens, doc_it, workers=8)
      train_meta = _pack_split(pool, out_dir, "train", args.train_tokens, doc_it, workers=8)
    pretok_meta = {"train": train_meta, "val": val_meta}

  manifest = {
      "format_version": 1,
      "donor_repo": DONOR_REPO,
      "donor_vocab_size": int(over_tok.donor_bpe.vocab_size),
      "small_vocab_size": int(over_tok.small_bpe.vocab_size),
      "donor_eos_id": int(over_tok.donor_eos_id) if over_tok.donor_eos_id is not None else 0,
      "small_eos_id": int(over_tok.small_eos_id) if over_tok.small_eos_id is not None else 0,
      "donor_tokenizer_file": "donor_tokenizer.json",
      "subset_tokenizer_file": "qwen4_subset_16k.json",
      "donor_embed": donor_embed_meta,
      "lm_head_init": lm_head_meta,
      "engram_int4": engram_meta,
      "pretokenized": pretok_meta,
  }
  (out_dir / "qwen4_donor_manifest.json").write_text(json.dumps(manifest, indent=2))
  shutil.rmtree(tmp_dir, ignore_errors=True)
  print(f"ALL DONE in {(time.perf_counter() - t0)/60:.1f} min -> {out_dir / 'qwen4_donor_manifest.json'}", flush=True)
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


if __name__ == "__main__":
  main()
