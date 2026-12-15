"""Two-pass word-chunk-aligned Over-Tokenizer for Loom-YAM v2 + Donor Engram (e.g. Qwen4-35B-A3B).

Design overview (see `docs/loom_yam_v2_brainstorm.md` Section 5.1):
  - **Pass 1 (Small Output Vocab `V_out`, e.g. 16,384 on T4x2 or 32,768 on TPU):**
    Slices raw text into word chunks ("pre-tokens", `w`) using the donor tokenizer's exact
    pre-tokenization regex, then BPE-tokenizes each `w` into clean output IDs `small_ids`
    (zero rare/CJK/glitch tokens in the LM head).
  - **Pass 2 (Donor 248k Over-Embedding + Exact 2-gram / 3-gram Engram Alignment):**
    For every output piece `j` inside word chunk `w` (ending at byte offset `o_j` inside `w`),
    runs the donor 248k BPE on the causal prefix `w[:o_j]` (never peeking ahead!) and combines
    with the last 2 committed donor token IDs `[A, B]` from strictly earlier word chunks:
      - `donor_u0[t]`: donor token ending at the exact same byte offset as `small_ids[t]`
        (for stolen donor input embedding lookup).
      - `(donor_u1[t], donor_u0[t])`: 2-gram donor pair (for 8 bigram Engram heads).
      - `(donor_u2[t], donor_u1[t], donor_u0[t])`: 3-gram donor triple (for 8 trigram heads).
    Whenever a word chunk finishes (`j == len(pieces) - 1`), `w[:o_j] == w`, so `(u2, u1, u0)`
    matches the donor model's own native tokenization **100% exactly**.

Speed:
  - Because both passes share the exact same pre-tokenizer regex, every word chunk `w` is
    independent and pure -> results are cached in a dictionary keyed by `w` and warmed in
    parallel across CPU threads (`encode_batch`). Since the top ~50k word chunks cover >95%
    of English/code text, both passes collapse into a regex split + dictionary lookup.
  - Works with zero external dependencies (pure Python + NumPy, automatically using the
    `regex` package for full Unicode `\\p{L}/\\p{N}` support when installed on Kaggle).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Iterable, NamedTuple, Sequence

import numpy as np

try:
  import regex as _regex_mod  # Full Unicode \p{L}, \p{N} support (preinstalled on Kaggle)

  _HAS_REGEX = True
except ImportError:  # pragma: no cover - fallback for minimal local venvs
  _regex_mod = None
  _HAS_REGEX = False


# Exact Qwen2.5 / Qwen3 / Qwen4 GPT-4-style pre-tokenization pattern (requires `regex`)
QWEN_PRETOKEN_PATTERN_UNICODE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Stdlib `re` fallback when `regex` is unavailable (mathematically complete partition of Unicode:
# `[^\W\d_]` = letters, `\d` = digits, `[\W_]` = non-letter/non-digit including `_`!)
QWEN_PRETOKEN_PATTERN_STDLIB = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:(?![\r\n])[\W_])?[^\W\d_]+"
    r"|\d"
    r"| ?(?:(?!\s)[\W_])+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
  """Standard GPT-2 / Qwen bijective byte (0..255) -> printable Unicode character map."""
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = bs[:]
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return dict(zip(bs, (chr(c) for c in cs)))


@lru_cache(maxsize=1)
def unicode_to_bytes() -> dict[str, int]:
  """Inverse of `bytes_to_unicode()`."""
  return {ch: b for b, ch in bytes_to_unicode().items()}


_B2U = bytes_to_unicode()
_U2B = unicode_to_bytes()
_B2U_LUT = tuple(_B2U[i] for i in range(256))


def bytes_to_bpe_str(data: bytes) -> str:
  """Encode raw UTF-8 bytes into GPT-2/Qwen byte-level BPE symbol characters."""
  lut = _B2U_LUT
  return "".join(lut[b] for b in data)


def bpe_str_to_bytes(bpe_str: str) -> bytes:
  """Decode GPT-2/Qwen byte-level BPE symbol characters back to exact raw bytes."""
  u2b = _U2B
  return bytes(u2b[ch] for ch in bpe_str)


def compile_pretoken_regex(pattern: str | None = None):
  """Compile a pre-tokenizer regex using `regex` when available, else stdlib `re`."""
  if _HAS_REGEX and _regex_mod is not None:
    pat = pattern or QWEN_PRETOKEN_PATTERN_UNICODE
    return _regex_mod.compile(pat), pat
  if pattern is not None and (r"\p{" in pattern or r"\P{" in pattern):
    pat = QWEN_PRETOKEN_PATTERN_STDLIB
    return re.compile(pat), pat
  pat = pattern or QWEN_PRETOKEN_PATTERN_STDLIB
  return re.compile(pat), pat


def _extract_regex_from_hf_json(data: dict[str, Any]) -> str | None:
  """Extract the first Split regex pattern from a HuggingFace `tokenizer.json` dict."""
  pre = data.get("pre_tokenizer")
  if not isinstance(pre, dict):
    return None
  stack = [pre]
  while stack:
    node = stack.pop(0)
    if not isinstance(node, dict):
      continue
    if node.get("type") == "Split":
      pat = node.get("pattern")
      if isinstance(pat, dict) and isinstance(pat.get("Regex"), str):
        return pat["Regex"]
    if isinstance(node.get("pretokenizers"), list):
      stack.extend(node["pretokenizers"])
  return None


def _parse_merge_entry(entry: Any) -> tuple[str, str]:
  """Parse a HuggingFace BPE merge entry (handles both `'a b'` strings and `['a', 'b']` lists)."""
  if isinstance(entry, str):
    parts = entry.split(" ")
    if len(parts) != 2:
      raise ValueError(f"Malformed BPE merge string: {entry!r}")
    return parts[0], parts[1]
  if isinstance(entry, (list, tuple)) and len(entry) == 2:
    return str(entry[0]), str(entry[1])
  raise ValueError(f"Unsupported BPE merge entry: {entry!r}")


class ByteLevelBPE:
  """Lightweight, lossless Byte-Level BPE encoder/decoder compatible with HuggingFace `tokenizer.json`."""

  def __init__(
      self,
      vocab: dict[str, int],
      merges: Sequence[tuple[str, str]],
      special_tokens: dict[str, int] | None = None,
      eos_token_id: int | None = None,
      pad_token_id: int | None = None,
      pretoken_pattern: str | None = None,
  ) -> None:
    self.vocab: dict[str, int] = dict(vocab)
    self.id_to_token: dict[int, str] = {i: t for t, i in self.vocab.items()}
    self.special_tokens: dict[str, int] = dict(special_tokens or {})
    for tok, tid in self.special_tokens.items():
      self.vocab.setdefault(tok, tid)
      self.id_to_token.setdefault(tid, tok)

    self.merges: list[tuple[str, str]] = [
        (a, b) for a, b in merges if (a in self.vocab and b in self.vocab and (a + b) in self.vocab)
    ]
    self.merge_ranks: dict[tuple[str, str], int] = {
        pair: rank for rank, pair in enumerate(self.merges)
    }
    self.vocab_size: int = (max(self.id_to_token) + 1) if self.id_to_token else 0
    self.eos_token_id: int | None = eos_token_id
    self.pad_token_id: int = 0 if pad_token_id is None else int(pad_token_id)
    self.pretoken_pattern: str | None = pretoken_pattern

    # Pre-cache single-byte symbol IDs for guaranteed lossless fallback
    self._byte_char_ids: dict[str, int] = {}
    for b in range(256):
      ch = _B2U_LUT[b]
      if ch in self.vocab:
        self._byte_char_ids[ch] = self.vocab[ch]

  @classmethod
  def from_hf_tokenizer_json(cls, path: str | Path) -> "ByteLevelBPE":
    """Load a Byte-Level BPE model directly from a HuggingFace `tokenizer.json` file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model = data.get("model", {})
    if model.get("type") not in (None, "BPE"):
      raise ValueError(f"Expected BPE model in {path}, got {model.get('type')!r}")

    vocab = {str(k): int(v) for k, v in model["vocab"].items()}
    merges = [_parse_merge_entry(m) for m in model.get("merges", [])]
    special_tokens: dict[str, int] = {}
    eos_id: int | None = None
    pad_id: int | None = None
    for item in data.get("added_tokens", []):
      content = str(item["content"])
      tid = int(item["id"])
      if item.get("special", False) or content not in vocab:
        special_tokens[content] = tid
      lower = content.lower()
      if eos_id is None and ("endoftext" in lower or "im_end" in lower or lower in ("</s>", "<eos>")):
        eos_id = tid
      if pad_id is None and ("pad" in lower or "endoftext" in lower):
        pad_id = tid

    pattern = _extract_regex_from_hf_json(data)
    return cls(
        vocab=vocab,
        merges=merges,
        special_tokens=special_tokens,
        eos_token_id=eos_id,
        pad_token_id=pad_id if pad_id is not None else (eos_id or 0),
        pretoken_pattern=pattern,
    )

  def encode_byte_str(self, bpe_str: str) -> tuple[int, ...]:
    """Run greedy rank-ordered BPE merges on a byte-mapped string `bpe_str`."""
    n = len(bpe_str)
    if n == 0:
      return ()
    if n == 1:
      return (self.vocab[bpe_str],)

    # Fast path: single-token vocabulary hit only if valid via merges? No — in BPE, a vocab
    # entry might have higher-priority internal splits if unmerged, so always run merges!
    word = list(bpe_str)
    ranks = self.merge_ranks
    vocab = self.vocab

    while len(word) > 1:
      best_rank = 1 << 60
      best_pair: tuple[str, str] | None = None
      for i in range(len(word) - 1):
        pair = (word[i], word[i + 1])
        r = ranks.get(pair)
        if r is not None and r < best_rank:
          best_rank = r
          best_pair = pair
      if best_pair is None:
        break
      a, b = best_pair
      merged = a + b
      new_word: list[str] = []
      i = 0
      wlen = len(word)
      while i < wlen:
        if i + 1 < wlen and word[i] == a and word[i + 1] == b:
          new_word.append(merged)
          i += 2
        else:
          new_word.append(word[i])
          i += 1
      word = new_word

    return tuple(vocab[sym] for sym in word)

  def encode_pretoken(self, pretoken: str) -> tuple[int, ...]:
    """BPE-encode a single pre-token string into token IDs."""
    return self.encode_byte_str(bytes_to_bpe_str(pretoken.encode("utf-8")))

  def encode_pretoken_with_ends(self, pretoken: str) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    """Encode a pre-token and return `(ids, byte_end_offsets, byte_mapped_str)`."""
    bstr = bytes_to_bpe_str(pretoken.encode("utf-8"))
    ids = self.encode_byte_str(bstr)
    id_to_tok = self.id_to_token
    ends: list[int] = []
    pos = 0
    for tid in ids:
      pos += len(id_to_tok[tid])
      ends.append(pos)
    return ids, tuple(ends), bstr

  def token_bytes(self, tid: int) -> bytes:
    """Return exact raw bytes for a non-special token ID (empty bytes for special tokens)."""
    tok = self.id_to_token[tid]
    if tok in self.special_tokens:
      return b""
    return bpe_str_to_bytes(tok)

  def decode_ids(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
    """Losslessly decode a sequence of token IDs back to UTF-8 text."""
    chunks: list[bytes] = []
    id_to_tok = self.id_to_token
    specials = self.special_tokens
    for tid in ids:
      tok = id_to_tok[int(tid)]
      if tok in specials:
        if not skip_special_tokens:
          chunks.append(tok.encode("utf-8"))
        continue
      chunks.append(bpe_str_to_bytes(tok))
    return b"".join(chunks).decode("utf-8", errors="replace")

  def to_dict(self) -> dict[str, Any]:
    return {
        "vocab": self.vocab,
        "merges": [[a, b] for a, b in self.merges],
        "special_tokens": self.special_tokens,
        "eos_token_id": self.eos_token_id,
        "pad_token_id": self.pad_token_id,
        "pretoken_pattern": self.pretoken_pattern,
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "ByteLevelBPE":
    return cls(
        vocab={str(k): int(v) for k, v in data["vocab"].items()},
        merges=[(str(a), str(b)) for a, b in data["merges"]],
        special_tokens={str(k): int(v) for k, v in data.get("special_tokens", {}).items()},
        eos_token_id=data.get("eos_token_id"),
        pad_token_id=data.get("pad_token_id"),
        pretoken_pattern=data.get("pretoken_pattern"),
    )


def _is_clean_ascii_token(tok_str: str) -> bool:
  """Return True if a byte-level BPE token decodes strictly to printable ASCII / whitespace."""
  try:
    raw = bpe_str_to_bytes(tok_str)
  except KeyError:
    return False
  return all(b in (9, 10, 13) or 32 <= b <= 126 for b in raw)


def prune_bpe_vocab(
    donor_bpe: ByteLevelBPE,
    target_vocab_size: int = 16_384,
    sample_texts: Iterable[str] | None = None,
    donor_token_counts: dict[int, int] | None = None,
    ascii_only: bool = False,
    keep_special_tokens: bool = True,
) -> tuple[ByteLevelBPE, np.ndarray]:
  """Build a clean, lossless, transitive-closed `V_out` subset of a donor Byte-Level BPE.

  Guarantees:
    1. All 256 base byte tokens are ALWAYS included (100% lossless fallback, zero `<unk>`).
    2. For every kept merged token `ab`, both parent symbols `a` and `b` from the donor's
       merge rule `(a, b) -> ab` are also kept (transitive BPE closure), so BPE merges
       produce valid, consistent tokens without unreachable dead entries.
    3. Returns `small_to_donor` (`int32[V_out]`) mapping every small output ID `y` to its
       exact row in the donor model's `lm_head` / `embed_tokens`.

  Args:
    donor_bpe: Full donor BPE (e.g., Qwen4-35B-A3B 248k vocab).
    target_vocab_size: Desired `V_out` (e.g., `16_384` for T4x2 `small_150m`, `32_768` for TPU).
    sample_texts: Optional corpus sample to count token frequencies (e.g. English + code + math).
    donor_token_counts: Optional precomputed `{donor_id: count}` frequencies.
    ascii_only: If True, only keep non-byte merged tokens that decode strictly to ASCII/code
      (drops CJK/Arabic/Cyrillic/rare multilingual clutter while keeping all 256 raw bytes!).
    keep_special_tokens: Preserve donor EOS/PAD special tokens in the subset.

  Returns:
    `(small_bpe, small_to_donor)` where `small_to_donor` has shape `[small_bpe.vocab_size]`.
  """
  if target_vocab_size < 256:
    raise ValueError(f"target_vocab_size must be >= 256 for lossless bytes, got {target_vocab_size}")

  # Build reverse merge tree: merged_sym -> (left_sym, right_sym) using earliest donor merge
  parents: dict[str, tuple[str, str]] = {}
  for a, b in donor_bpe.merges:
    ab = a + b
    if ab not in parents:
      parents[ab] = (a, b)

  # 1. Seed mandatory tokens: all 256 single bytes + optional special tokens
  kept_syms: list[str] = []
  kept_set: set[str] = set()

  def _add_sym(sym: str) -> None:
    if sym not in kept_set and sym in donor_bpe.vocab:
      kept_set.add(sym)
      kept_syms.append(sym)

  for b in range(256):
    _add_sym(_B2U_LUT[b])

  special_list: list[str] = []
  if keep_special_tokens:
    # Keep EOS & PAD first, plus up to 16 special tokens if room permits
    priority_specials: list[str] = []
    if donor_bpe.eos_token_id is not None and donor_bpe.eos_token_id in donor_bpe.id_to_token:
      priority_specials.append(donor_bpe.id_to_token[donor_bpe.eos_token_id])
    if donor_bpe.pad_token_id in donor_bpe.id_to_token:
      ptok = donor_bpe.id_to_token[donor_bpe.pad_token_id]
      if ptok not in priority_specials:
        priority_specials.append(ptok)
    for tok in donor_bpe.special_tokens:
      if tok not in priority_specials:
        priority_specials.append(tok)
    for tok in priority_specials:
      if len(kept_syms) < target_vocab_size:
        _add_sym(tok)
        special_list.append(tok)

  # 2. Rank candidate merged tokens by corpus frequency (or donor merge rank if no corpus given)
  counts: Counter[int] = Counter()
  if donor_token_counts is not None:
    counts.update(donor_token_counts)
  elif sample_texts is not None:
    pat, _ = compile_pretoken_regex(donor_bpe.pretoken_pattern)
    w_cache: dict[str, tuple[int, ...]] = {}
    for text in sample_texts:
      for w in pat.findall(text):
        ids = w_cache.get(w)
        if ids is None:
          ids = donor_bpe.encode_pretoken(w)
          w_cache[w] = ids
        counts.update(ids)

  # Candidates: all merged symbols present in donor_bpe.vocab
  candidates: list[tuple[int, int, str]] = []
  for rank, (a, b) in enumerate(donor_bpe.merges):
    ab = a + b
    if ab in kept_set or ab not in donor_bpe.vocab:
      continue
    if ascii_only and not _is_clean_ascii_token(ab):
      continue
    tid = donor_bpe.vocab[ab]
    freq = counts.get(tid, 0)
    # Sort descending by freq, breaking ties by lower donor merge rank (earlier BPE merge = cleaner!)
    candidates.append((-freq, rank, ab))
  candidates.sort()

  # 3. Greedily add top candidates along with their missing transitive merge ancestors
  def _missing_ancestors(sym: str) -> list[str]:
    needed: list[str] = []
    seen_local: set[str] = set()
    stack = [sym]
    while stack:
      cur = stack.pop()
      if cur in kept_set or cur in seen_local:
        continue
      seen_local.add(cur)
      needed.append(cur)
      par = parents.get(cur)
      if par is not None:
        stack.append(par[0])
        stack.append(par[1])
    return needed

  for _, _, sym in candidates:
    if len(kept_syms) >= target_vocab_size:
      break
    if sym in kept_set:
      continue
    needed = _missing_ancestors(sym)
    if len(kept_syms) + len(needed) <= target_vocab_size:
      # Add ancestors before child for clean ordering
      for s in reversed(needed):
        _add_sym(s)

  # 4. Build compact small vocab & exact small_to_donor mapping
  small_vocab = {sym: idx for idx, sym in enumerate(kept_syms)}
  small_to_donor = np.array([donor_bpe.vocab[sym] for sym in kept_syms], dtype=np.int32)
  small_specials = {tok: small_vocab[tok] for tok in special_list if tok in small_vocab}

  # Keep donor merges whose inputs and outputs are all inside small_vocab (preserving rank order)
  small_merges = [
      (a, b) for a, b in donor_bpe.merges if (a in small_vocab and b in small_vocab and (a + b) in small_vocab)
  ]

  eos_small = None
  if donor_bpe.eos_token_id is not None:
    eos_tok = donor_bpe.id_to_token.get(donor_bpe.eos_token_id)
    if eos_tok in small_vocab:
      eos_small = small_vocab[eos_tok]
  pad_tok = donor_bpe.id_to_token.get(donor_bpe.pad_token_id)
  pad_small = small_vocab[pad_tok] if (pad_tok in small_vocab) else (eos_small or 0)

  small_bpe = ByteLevelBPE(
      vocab=small_vocab,
      merges=small_merges,
      special_tokens=small_specials,
      eos_token_id=eos_small,
      pad_token_id=pad_small,
      pretoken_pattern=donor_bpe.pretoken_pattern,
  )
  return small_bpe, small_to_donor


class OverTokenizedSequence(NamedTuple):
  """Aligned two-pass token streams for one sequence (exact length `T`)."""

  small_ids: np.ndarray  # int32[T] in [0, V_out) — output / LM head targets
  donor_u0: np.ndarray  # int32[T] in [0, V_donor) — donor token ending at same byte (embedding!)
  donor_u1: np.ndarray  # int32[T] in [0, V_donor) — t-1 donor token (2-gram Engram)
  donor_u2: np.ndarray  # int32[T] in [0, V_donor) — t-2 donor token (3-gram Engram)


@dataclass(frozen=True)
class _ChunkEntry:
  """Cached two-pass tokenization for one independent word chunk `w`."""

  small_ids: tuple[int, ...]
  prefix_donor_tails: tuple[tuple[int, ...], ...]  # Each length 1..3 (last <=3 donor IDs of w[:end_j])
  full_donor_tail: tuple[int, ...]  # Length 1..2 (last <=2 donor IDs of full w to carry forward)


class OverTokenizerStreamState:
  """Exact causal O(1) streaming state for single-token autoregressive decoding.

  Maintains the active partial word-chunk buffer and the last 2 committed donor token IDs
  `[prev2, prev1]`, emitting `(donor_u2, donor_u1, donor_u0)` for every generated `small_id`.
  Matches full-sequence `OverTokenizer.encode(text)` bit-for-bit on all non-lookahead text
  (only consecutive spaces immediately before a word can differ by 1 space token due to
  Qwen/GPT-4's `\\s+(?!\\S)` regex lookahead, and resynchronize immediately on the next char).
  """

  def __init__(self, tok: "OverTokenizer") -> None:
    self._tok = tok
    pad = tok.donor_pad_id
    self.prev2: int = pad
    self.prev1: int = pad
    self._buf_bytes: bytes = b""

  def _advance_donor_history(self, donor_ids: tuple[int, ...]) -> None:
    for tid in donor_ids:
      self.prev2 = self.prev1
      self.prev1 = tid

  def push_small_id(self, small_id: int) -> tuple[int, int, int]:
    """Push one generated small-vocab token and return `(donor_u2, donor_u1, donor_u0)`."""
    tok = self._tok
    if tok.small_bpe.id_to_token[small_id] in tok.small_bpe.special_tokens:
      # Flush any buffered word chunk before emitting a special token
      if self._buf_bytes:
        self._flush_complete_chunks(force_all=True)
      donor_id = int(tok.small_to_donor[small_id])
      u2, u1, u0 = self.prev2, self.prev1, donor_id
      self._advance_donor_history((donor_id,))
      return u2, u1, u0

    self._buf_bytes += tok.small_bpe.token_bytes(small_id)
    return self._emit_from_buffer()

  def _flush_complete_chunks(self, force_all: bool = False) -> None:
    if not self._buf_bytes:
      return
    try:
      buf_str = self._buf_bytes.decode("utf-8")
    except UnicodeDecodeError:
      if force_all:
        ids = self._tok.donor_bpe.encode_byte_str(bytes_to_bpe_str(self._buf_bytes))
        self._advance_donor_history(ids)
        self._buf_bytes = b""
      return
    chunks = self._tok._split_pretokens(buf_str)
    if force_all:
      for ch in chunks:
        self._advance_donor_history(self._tok.donor_bpe.encode_pretoken(ch))
      self._buf_bytes = b""

  def _emit_from_buffer(self) -> tuple[int, int, int]:
    # Try decoding current buffer as UTF-8 to detect completed word-chunk boundaries.
    # If mid-UTF-8 multibyte char, keep raw bytes in the active chunk!
    try:
      buf_str = self._buf_bytes.decode("utf-8")
      chunks = self._tok._split_pretokens(buf_str)
      if len(chunks) > 1:
        # Commit all strictly completed preceding word chunks except the active trailing chunk
        for done_w in chunks[:-1]:
          self._advance_donor_history(self._tok.donor_bpe.encode_pretoken(done_w))
        active_w = chunks[-1]
        self._buf_bytes = active_w.encode("utf-8")
      donor_cur = self._tok.donor_bpe.encode_byte_str(bytes_to_bpe_str(self._buf_bytes))
    except UnicodeDecodeError:
      donor_cur = self._tok.donor_bpe.encode_byte_str(bytes_to_bpe_str(self._buf_bytes))

    tail = donor_cur[-3:]
    if len(tail) == 1:
      return self.prev2, self.prev1, tail[0]
    if len(tail) == 2:
      return self.prev1, tail[0], tail[1]
    return tail[0], tail[1], tail[2]


class OverTokenizer:
  """Fast, word-chunk-cached two-pass Over-Tokenizer for Loom-YAM v2 + Donor Engram."""

  def __init__(
      self,
      small_bpe: ByteLevelBPE,
      donor_bpe: ByteLevelBPE,
      small_to_donor: np.ndarray,
      pretoken_pattern: str | None = None,
      max_cache_size: int = 200_000,
      max_pretoken_chars: int = 64,
  ) -> None:
    self.small_bpe = small_bpe
    self.donor_bpe = donor_bpe
    self.small_to_donor = np.asarray(small_to_donor, dtype=np.int32)
    if self.small_to_donor.shape != (small_bpe.vocab_size,):
      raise ValueError(
          f"small_to_donor shape {self.small_to_donor.shape} != ({small_bpe.vocab_size},)"
      )
    pattern = pretoken_pattern or donor_bpe.pretoken_pattern or small_bpe.pretoken_pattern
    self._pretoken_re, self.pretoken_pattern = compile_pretoken_regex(pattern)
    self.donor_pad_id = int(donor_bpe.pad_token_id)
    self.small_eos_id = small_bpe.eos_token_id
    self.donor_eos_id = donor_bpe.eos_token_id
    self._max_cache_size = int(max_cache_size)
    self._max_pretoken_chars = int(max_pretoken_chars)
    self._chunk_cache: dict[str, _ChunkEntry] = {}

  def _split_pretokens(self, text: str) -> list[str]:
    """Regex pre-tokenize and cap oversized unbroken strings (base64/hex/minified) to avoid O(L^3) BPE."""
    raw = self._pretoken_re.findall(text)
    cap = self._max_pretoken_chars
    if cap <= 0:
      return raw
    out: list[str] = []
    for w in raw:
      if len(w) <= cap:
        out.append(w)
      else:
        for i in range(0, len(w), cap):
          out.append(w[i : i + cap])
    return out

  @classmethod
  def from_hf_donor(
      cls,
      donor_tokenizer_json: str | Path,
      target_vocab_size: int = 16_384,
      sample_texts: Iterable[str] | None = None,
      donor_token_counts: dict[int, int] | None = None,
      ascii_only: bool = False,
  ) -> "OverTokenizer":
    """Load a HuggingFace BPE `tokenizer.json` (e.g. Qwen4-35B-A3B) and prune `V_out`."""
    donor_bpe = ByteLevelBPE.from_hf_tokenizer_json(donor_tokenizer_json)
    small_bpe, small_to_donor = prune_bpe_vocab(
        donor_bpe=donor_bpe,
        target_vocab_size=target_vocab_size,
        sample_texts=sample_texts,
        donor_token_counts=donor_token_counts,
        ascii_only=ascii_only,
    )
    return cls(small_bpe=small_bpe, donor_bpe=donor_bpe, small_to_donor=small_to_donor)

  def _compute_chunk_entry(self, word_chunk: str) -> _ChunkEntry:
    small_ids, ends, bstr = self.small_bpe.encode_pretoken_with_ends(word_chunk)
    donor_full = self.donor_bpe.encode_byte_str(bstr)
    prefix_tails: list[tuple[int, ...]] = []
    n_pieces = len(small_ids)
    for j in range(n_pieces):
      if j == n_pieces - 1:
        # Last piece completes the word chunk -> exact donor tokenization (zero extra work!)
        d_ids = donor_full
      else:
        # Mid-word piece -> causal donor BPE strictly on bytes <= ends[j]
        d_ids = self.donor_bpe.encode_byte_str(bstr[: ends[j]])
      prefix_tails.append(d_ids[-3:])
    return _ChunkEntry(
        small_ids=small_ids,
        prefix_donor_tails=tuple(prefix_tails),
        full_donor_tail=donor_full[-2:],
    )

  def _get_chunk_entry(self, word_chunk: str) -> _ChunkEntry:
    entry = self._chunk_cache.get(word_chunk)
    if entry is None:
      entry = self._compute_chunk_entry(word_chunk)
      if len(self._chunk_cache) < self._max_cache_size:
        self._chunk_cache[word_chunk] = entry
    return entry

  def warm_cache_parallel(self, texts: Sequence[str], num_workers: int = 4) -> int:
    """Split texts into word chunks and populate the cache for all unseen chunks in parallel."""
    unseen: set[str] = set()
    split_fn = self._split_pretokens
    cache = self._chunk_cache
    for text in texts:
      for w in split_fn(text):
        if w not in cache:
          unseen.add(w)
    if not unseen:
      return 0

    unseen_list = list(unseen)
    if num_workers <= 1 or len(unseen_list) < 64:
      entries = [self._compute_chunk_entry(w) for w in unseen_list]
    else:
      with ThreadPoolExecutor(max_workers=num_workers) as pool:
        entries = list(pool.map(self._compute_chunk_entry, unseen_list))

    room = max(0, self._max_cache_size - len(cache))
    for w, entry in zip(unseen_list[:room], entries[:room]):
      cache[w] = entry
    return len(unseen_list)

  def encode(self, text: str, add_eos: bool = False) -> OverTokenizedSequence:
    """Two-pass encode a single document into aligned `(small_ids, donor_u0, donor_u1, donor_u2)`."""
    chunks = self._split_pretokens(text)
    out_small: list[int] = []
    out_u0: list[int] = []
    out_u1: list[int] = []
    out_u2: list[int] = []

    prev2 = self.donor_pad_id
    prev1 = self.donor_pad_id
    get_entry = self._get_chunk_entry

    for w in chunks:
      entry = get_entry(w)
      for sid, tail in zip(entry.small_ids, entry.prefix_donor_tails):
        out_small.append(sid)
        tlen = len(tail)
        if tlen == 1:
          out_u2.append(prev2)
          out_u1.append(prev1)
          out_u0.append(tail[0])
        elif tlen == 2:
          out_u2.append(prev1)
          out_u1.append(tail[0])
          out_u0.append(tail[1])
        else:
          out_u2.append(tail[0])
          out_u1.append(tail[1])
          out_u0.append(tail[2])

      ft = entry.full_donor_tail
      if len(ft) == 1:
        prev2 = prev1
        prev1 = ft[0]
      elif len(ft) >= 2:
        prev2 = ft[0]
        prev1 = ft[1]

    if add_eos and self.small_eos_id is not None:
      eos_d = int(self.small_to_donor[self.small_eos_id])
      out_small.append(self.small_eos_id)
      out_u2.append(prev2)
      out_u1.append(prev1)
      out_u0.append(eos_d)

    return OverTokenizedSequence(
        small_ids=np.asarray(out_small, dtype=np.int32),
        donor_u0=np.asarray(out_u0, dtype=np.int32),
        donor_u1=np.asarray(out_u1, dtype=np.int32),
        donor_u2=np.asarray(out_u2, dtype=np.int32),
    )

  def encode_batch(
      self,
      texts: Sequence[str],
      num_workers: int = 4,
      add_eos: bool = False,
  ) -> list[OverTokenizedSequence]:
    """Parallel two-pass batch encoding (warms unseen word chunks across threads first)."""
    self.warm_cache_parallel(texts, num_workers=num_workers)
    if num_workers <= 1 or len(texts) < 8:
      return [self.encode(t, add_eos=add_eos) for t in texts]
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
      return list(pool.map(lambda t: self.encode(t, add_eos=add_eos), texts))

  def decode_small(self, small_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
    """Decode small-vocab output IDs back to exact UTF-8 text."""
    return self.small_bpe.decode_ids(small_ids, skip_special_tokens=skip_special_tokens)

  def stream_state(self) -> OverTokenizerStreamState:
    """Create a fresh causal streaming state for single-token autoregressive decoding."""
    return OverTokenizerStreamState(self)

  def save_subset(self, path: str | Path) -> Path:
    """Save the pruned small BPE + `small_to_donor` map to a compact JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "small_bpe": self.small_bpe.to_dict(),
        "small_to_donor": self.small_to_donor.tolist(),
        "pretoken_pattern": self.pretoken_pattern,
    }
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out

  @classmethod
  def load_with_donor(
      cls,
      subset_json: str | Path,
      donor_bpe: ByteLevelBPE,
  ) -> "OverTokenizer":
    """Reload a previously pruned `V_out` subset paired with its full donor BPE."""
    payload = json.loads(Path(subset_json).read_text(encoding="utf-8"))
    small_bpe = ByteLevelBPE.from_dict(payload["small_bpe"])
    small_to_donor = np.asarray(payload["small_to_donor"], dtype=np.int32)
    return cls(
        small_bpe=small_bpe,
        donor_bpe=donor_bpe,
        small_to_donor=small_to_donor,
        pretoken_pattern=payload.get("pretoken_pattern"),
    )


# Default 64-bit odd mixing primes for multi-head 2-gram & 3-gram Engram hashing
_ENGRAM_PRIMES_A = np.array(
    [
        0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
        0x27D4EB2F165667C5, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9, 0xD6E8FEB86659FD93,
    ],
    dtype=np.uint64,
)
_ENGRAM_PRIMES_B = np.array(
    [
        0xA24BAED4963EE407, 0x9FB21C651E98DF25, 0x517CC1B727220A95, 0x6C62272E07BB0142,
        0xE08C1D668B756F82, 0xF39CC0605CEDC834, 0x9E3779B97F4A7C15, 0xB5297A4D1E35A7BD,
    ],
    dtype=np.uint64,
)
_ENGRAM_PRIMES_C = np.array(
    [
        0xD1B54A32D192ED03, 0x94D049BB133111E5, 0x3C79AC492BA7B653, 0x1C69B3F74AC4AE35,
        0x8E31C6253A5E2B79, 0x7A4D1E35A7BDB529, 0x4CF5AD432745937F, 0xDB4F0B9175AE2165,
    ],
    dtype=np.uint64,
)


def compute_engram_hashes(
    u2: np.ndarray,
    u1: np.ndarray,
    u0: np.ndarray,
    n_heads_2: int = 8,
    n_heads_3: int = 8,
    table_size: int = 10_000_000,
) -> tuple[np.ndarray, np.ndarray]:
  """Vectorized multi-head 2-gram and 3-gram hash IDs for CPU-mmapped Engram lookup.

  Args:
    u2, u1, u0: `int32[...]` donor token IDs from `OverTokenizedSequence`.
    n_heads_2: Number of bigram hash heads (Qwen4-35B-A3B uses 8).
    n_heads_3: Number of trigram hash heads (Qwen4-35B-A3B uses 8).
    table_size: Entries per head table (Qwen4-35B-A3B uses 10,000,000).

  Returns:
    `(h2 [..., n_heads_2], h3 [..., n_heads_3])` as `int32` indices in `[0, table_size)`.
  """
  if not (0 < n_heads_2 <= len(_ENGRAM_PRIMES_A)) or not (0 < n_heads_3 <= len(_ENGRAM_PRIMES_A)):
    raise ValueError(
        f"n_heads_2 ({n_heads_2}) and n_heads_3 ({n_heads_3}) must be in [1, {len(_ENGRAM_PRIMES_A)}]"
    )
  u0_u = (np.asarray(u0, dtype=np.uint64) + np.uint64(1))[..., None]
  u1_u = (np.asarray(u1, dtype=np.uint64) + np.uint64(1))[..., None]
  u2_u = (np.asarray(u2, dtype=np.uint64) + np.uint64(1))[..., None]

  pa2 = _ENGRAM_PRIMES_A[:n_heads_2]
  pb2 = _ENGRAM_PRIMES_B[:n_heads_2]
  h2_raw = (u0_u * pa2) ^ (u1_u * pb2)
  h2_raw ^= h2_raw >> np.uint64(30)
  h2 = (h2_raw % np.uint64(table_size)).astype(np.int32)

  pa3 = _ENGRAM_PRIMES_A[:n_heads_3]
  pb3 = _ENGRAM_PRIMES_B[:n_heads_3]
  pc3 = _ENGRAM_PRIMES_C[:n_heads_3]
  h3_raw = (u0_u * pa3) ^ (u1_u * pb3) ^ (u2_u * pc3)
  h3_raw ^= h3_raw >> np.uint64(30)
  h3 = (h3_raw % np.uint64(table_size)).astype(np.int32)

  return h2, h3


# =============================================================================
# Bit-Exact Qwen4-35B-A3B PLE / Engram Hash & Symmetric Per-Row INT4 Helpers
# =============================================================================
def _splitmix64(v: int) -> int:
  mask = (1 << 64) - 1
  v = (v + 0x9E3779B97F4A7C15) & mask
  v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
  v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
  return (v ^ (v >> 31)) & mask


def _is_prime_int(n: int) -> bool:
  if n < 2:
    return False
  if n % 2 == 0:
    return n == 2
  d = 3
  while d * d <= n:
    if n % d == 0:
      return False
    d += 2
  return True


def qwen4_build_multipliers(
    vocab_size: int = 248_320,
    ngram_size: int = 3,
    ple_layer_index: int = 0,
    seed: int = 1234,
) -> np.ndarray:
  """Exact Qwen4-35B-A3B splitmix64 odd hash multipliers (`int64[ngram_size]`).

  Matches Qwen4-Exp / HuggingFace `modeling_qwen4_exp` (`build_ngram_layer_multipliers`,
  also documented in `ninfer-all/docs/maintainer/qwen4-exp-model.md`).
  For `(248320, 3, 0, 1234)` reproduces `[23703573157769, 20109073645365, 8052911324071]`
  bit-for-bit, guaranteeing `tok * m < 2^63` so signed and unsigned 64-bit math agree.
  """
  max_long = (1 << 63) - 1
  half = (max_long // vocab_size) // 2
  base_seed = seed + 10007 * ple_layer_index
  mask = (1 << 64) - 1
  out = []
  for i in range(ngram_size):
    val = _splitmix64((base_seed + 0x9E3779B97F4A7C15 * (i + 1)) & mask)
    out.append(2 * (val % half) + 1)
  return np.asarray(out, dtype=np.int64)


def qwen4_build_head_vocabs_and_offsets(
    base: int = 10_000_000,
    n_heads: int = 16,
    divisible_by: int = 128,
) -> tuple[np.ndarray, np.ndarray, int]:
  """Compute the exact Qwen4-35B-A3B per-head prime vocab sizes, offsets, and padded row count."""
  vocabs: list[int] = []
  cand = max(2, int(base))
  while len(vocabs) < n_heads:
    if _is_prime_int(cand):
      vocabs.append(cand)
    cand += 1
  vocabs_arr = np.asarray(vocabs, dtype=np.int64)
  offsets_arr = np.zeros(n_heads, dtype=np.int64)
  if n_heads > 1:
    offsets_arr[1:] = np.cumsum(vocabs_arr[:-1], dtype=np.int64)
  raw_total = int(np.sum(vocabs_arr))
  padded_total = ((raw_total + divisible_by - 1) // divisible_by) * divisible_by
  return vocabs_arr, offsets_arr, padded_total


def compute_qwen4_ple_rows(
    u2: np.ndarray,
    u1: np.ndarray,
    u0: np.ndarray,
    multipliers: np.ndarray,
    head_vocabs: np.ndarray,
    head_offsets: np.ndarray,
    heads_per_ngram: int = 8,
) -> np.ndarray:
  """Compute exact Qwen4-35B-A3B PLE table row indices (`int64[..., 2 * heads_per_ngram]`).

  Heads `0..heads_per_ngram-1` are 2-gram lookups (`mixed2 = (u0*m0) ^ (u1*m1)`);
  heads `heads_per_ngram..2*heads_per_ngram-1` are 3-gram lookups (`mixed3 = mixed2 ^ (u2*m2)`).
  """
  u0_i = np.asarray(u0, dtype=np.int64)
  u1_i = np.asarray(u1, dtype=np.int64)
  u2_i = np.asarray(u2, dtype=np.int64)
  m = np.asarray(multipliers, dtype=np.int64)
  hv = np.asarray(head_vocabs, dtype=np.int64)
  ho = np.asarray(head_offsets, dtype=np.int64)

  mixed2 = np.bitwise_xor(u0_i * m[0], u1_i * m[1])
  mixed3 = np.bitwise_xor(mixed2, u2_i * m[2])

  rows2 = (mixed2[..., None] % hv[:heads_per_ngram]) + ho[:heads_per_ngram]
  rows3 = (mixed3[..., None] % hv[heads_per_ngram : 2 * heads_per_ngram]) + ho[
      heads_per_ngram : 2 * heads_per_ngram
  ]
  return np.concatenate([rows2, rows3], axis=-1)


def pack_rows_int4(rows_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Symmetric per-row INT4 pack (`[-7, 7]` stored as unsigned nibbles `[0..14]` in `uint8`).

  Args:
    rows_f32: `[N, D]` float array (`D` even, e.g. `128`).

  Returns:
    `(packed uint8[N, D // 2], scales float16[N])`.
  """
  x = np.asarray(rows_f32, dtype=np.float32)
  if x.ndim != 2 or x.shape[1] % 2 != 0:
    raise ValueError(f"Expected 2D array with even width, got {x.shape}")
  max_abs = np.max(np.abs(x), axis=1)
  scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float16)
  inv_scale = np.where(scales > 0.0, 1.0 / scales.astype(np.float32), 0.0)[:, None]
  q = np.clip(np.rint(x * inv_scale), -7.0, 7.0).astype(np.int16) + 7  # [0..14]
  lo = q[:, 0::2].astype(np.uint8)
  hi = q[:, 1::2].astype(np.uint8)
  packed = (lo | (hi << np.uint8(4))).astype(np.uint8)
  return packed, scales


def gather_dequant_int4_rows(
    packed_table: np.ndarray,
    scales: np.ndarray,
    row_ids: np.ndarray,
    out_dtype: Any = np.float16,
) -> np.ndarray:
  """Gather & dequantize INT4 rows from a memmapped `[N, D // 2]` table on CPU."""
  idx = np.asarray(row_ids, dtype=np.int64)
  raw = packed_table[idx]  # [..., D // 2] uint8
  sc = scales[idx].astype(np.float32)[..., None]  # [..., 1]
  lo = (raw & np.uint8(0x0F)).astype(np.float32) - 7.0
  hi = ((raw >> np.uint8(4)) & np.uint8(0x0F)).astype(np.float32) - 7.0
  out = np.empty(raw.shape[:-1] + (raw.shape[-1] * 2,), dtype=np.float32)
  out[..., 0::2] = lo * sc
  out[..., 1::2] = hi * sc
  return out.astype(out_dtype)


# =============================================================================
# Grouped 4-bit (NF4 / FP4-E2M1 / MXFP4) with 1-Byte UE5M3 or E8M0 Scales
# =============================================================================
# Unsigned 8-bit FP8 scale (UE5M3, bias=16): exact 0.0 + range [3.8e-6 .. 61,440.0]
# Fits natively in FP16 without overflow while avoiding MXFP4 E8M0 power-of-2 waste.
_UE5M3_CODES = np.arange(256, dtype=np.int32)
_UE5M3_E = _UE5M3_CODES >> 3
_UE5M3_M = _UE5M3_CODES & 7
_UE5M3_LUT_F32 = np.where(
    _UE5M3_E == 0,
    (_UE5M3_M / 8.0) * (2.0**-15),
    (1.0 + _UE5M3_M / 8.0) * np.exp2(_UE5M3_E - 16),
).astype(np.float32)
_UE5M3_LUT_F16 = _UE5M3_LUT_F32.astype(np.float16)
_UE5M3_MID_F32 = (0.5 * (_UE5M3_LUT_F32[:-1] + _UE5M3_LUT_F32[1:])).astype(np.float32)

# OCP MXFP4 E8M0 scale: code 0 -> 0.0, code 1..254 -> 2^(code - 127)
_E8M0_CODES = np.arange(256, dtype=np.int32)
_E8M0_LUT_F32 = np.where(
    _E8M0_CODES == 0, 0.0, np.exp2(np.clip(_E8M0_CODES - 127, -126, 127))
).astype(np.float32)
_E8M0_LUT_F16 = np.clip(_E8M0_LUT_F32, 0.0, 65504.0).astype(np.float16)

# Exact QLoRA NF4 16-level codebook in [-1, 1] (optimal for Gaussian/heavy-tailed embeddings)
_NF4_CODEBOOK = np.array(
    [
        -1.0,
        -0.6961928,
        -0.52507305,
        -0.39491749,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.33791524,
        0.44070983,
        0.562617,
        0.72295684,
        1.0,
    ],
    dtype=np.float32,
)

# Standard FP4 E2M1 normalized by 1/6 to [-1, 1] (sorted 16 levels)
_FP4_E2M1_CODEBOOK = (
    np.array(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=np.float32,
    )
    / 6.0
)


def _build_4bit_luts(codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Precompute 1024-entry uint8 encode LUT + (256, 2) byte-pair decode LUTs (L1-cache friendly)."""
  mid = 0.5 * (codebook[:-1] + codebook[1:])
  grid = np.linspace(-1.0, 1.0, 1024, dtype=np.float32)
  enc_lut = np.searchsorted(mid, grid).astype(np.uint8)
  b = np.arange(256, dtype=np.int32)
  dec_f32 = np.empty((256, 2), dtype=np.float32)
  dec_f32[:, 0] = codebook[b & 0x0F]
  dec_f32[:, 1] = codebook[(b >> 4) & 0x0F]
  return enc_lut, dec_f32, dec_f32.astype(np.float16)


_NF4_ENC_LUT, _NF4_DEC_F32, _NF4_DEC_F16 = _build_4bit_luts(_NF4_CODEBOOK)
_FP4_ENC_LUT, _FP4_DEC_F32, _FP4_DEC_F16 = _build_4bit_luts(_FP4_E2M1_CODEBOOK)


def pack_rows_4bit(
    rows_f32: np.ndarray,
    quant_format: str = "nf4_g32",
    group_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
  """Pack 2D float rows `[N, D]` into 4-bit nibbles + compact scales.

  Supported `quant_format` modes:
    - `"nf4_g32"` (default): Grouped QLoRA NF4 + 1-byte unsigned FP8 (UE5M3) scale per group.
    - `"fp4_g32"`: Grouped FP4-E2M1 + 1-byte unsigned FP8 (UE5M3) scale per group.
    - `"mxfp4_g32"`: OCP MXFP4 (grouped FP4-E2M1 + 1-byte power-of-2 E8M0 scale per group).
    - `"int4_row"`: Legacy symmetric per-row INT4 + FP16 scale (`pack_rows_int4`).

  Returns:
    `(packed uint8[N, D // 2], scales)` where `scales` is `uint8[N, D // eff_g]` for
    grouped formats or `float16[N]` for `"int4_row"`.
  """
  if quant_format == "int4_row":
    return pack_rows_int4(rows_f32)

  x = np.asarray(rows_f32, dtype=np.float32)
  if x.ndim != 2 or x.shape[1] % 2 != 0:
    raise ValueError(f"Expected 2D array with even width, got {x.shape}")
  n_rows, dim = x.shape
  eff_g = min(int(group_size), dim)
  if eff_g <= 0 or eff_g % 2 != 0 or dim % eff_g != 0:
    raise ValueError(f"Width {dim} must be divisible by even group_size {eff_g}")
  n_groups = dim // eff_g

  xg = x.reshape(n_rows, n_groups, eff_g)
  max_abs = np.max(np.abs(xg), axis=-1)  # [N, G]

  if quant_format in ("nf4_g32", "fp4_g32"):
    # Round to nearest UE5M3 scale (beats ceiling rounding on heavy tails: ~10.4% vs ~11.4% rel RMSE)
    scales_u8 = np.searchsorted(_UE5M3_MID_F32, max_abs).astype(np.uint8)
    scales_f32 = _UE5M3_LUT_F32[scales_u8]
    enc_lut = _NF4_ENC_LUT if quant_format == "nf4_g32" else _FP4_ENC_LUT
  elif quant_format == "mxfp4_g32":
    # Ceiling power-of-2 E8M0 scale so max_abs <= scale (code 0 reserved for exact zero group)
    pos = max_abs > 0.0
    exp_ceil = np.where(pos, np.ceil(np.log2(np.where(pos, max_abs, 1.0))), -127.0)
    scales_u8 = np.where(pos, np.clip(exp_ceil + 127.0, 1.0, 254.0), 0.0).astype(np.uint8)
    scales_f32 = _E8M0_LUT_F32[scales_u8]
    enc_lut = _FP4_ENC_LUT
  else:
    raise ValueError(f"Unknown quant_format {quant_format!r}")

  safe_s = np.where(scales_f32 > 0.0, scales_f32, 1.0)
  inv_s = np.where(scales_f32 > 0.0, 511.5 / safe_s, 0.0)[..., None]
  bin_idx = np.clip((xg * inv_s + 512.0).astype(np.int32), 0, 1023)
  q = enc_lut[bin_idx].reshape(n_rows, dim)
  packed = (q[:, 0::2] | (q[:, 1::2] << np.uint8(4))).astype(np.uint8)
  return packed, scales_u8


def gather_dequant_4bit_rows(
    packed_table: np.ndarray,
    scales: np.ndarray,
    row_ids: np.ndarray,
    quant_format: str = "nf4_g32",
    group_size: int = 32,
    out_dtype: Any = np.float16,
) -> np.ndarray:
  """Fast L1-cache byte-pair LUT gather & dequantize for CPU-mmapped 4-bit Engram tables."""
  if quant_format == "int4_row":
    return gather_dequant_int4_rows(packed_table, scales, row_ids, out_dtype=out_dtype)

  idx = np.asarray(row_ids, dtype=np.int64)
  raw = packed_table[idx]  # [..., D // 2] uint8
  dim = raw.shape[-1] * 2
  eff_g = min(int(group_size), dim)
  n_groups = dim // eff_g

  use_f16 = np.dtype(out_dtype) == np.float16
  if quant_format == "nf4_g32":
    dec_lut = _NF4_DEC_F16 if use_f16 else _NF4_DEC_F32
    scale_lut = _UE5M3_LUT_F16 if use_f16 else _UE5M3_LUT_F32
  elif quant_format == "fp4_g32":
    dec_lut = _FP4_DEC_F16 if use_f16 else _FP4_DEC_F32
    scale_lut = _UE5M3_LUT_F16 if use_f16 else _UE5M3_LUT_F32
  elif quant_format == "mxfp4_g32":
    dec_lut = _FP4_DEC_F16 if use_f16 else _FP4_DEC_F32
    scale_lut = _E8M0_LUT_F16 if use_f16 else _E8M0_LUT_F32
  else:
    raise ValueError(f"Unknown quant_format {quant_format!r}")

  out = dec_lut[raw].reshape(raw.shape[:-1] + (n_groups, eff_g))
  sc = scale_lut[scales[idx]]  # [..., n_groups]
  out *= sc[..., None]
  out = out.reshape(raw.shape[:-1] + (dim,))
  return out if out.dtype == np.dtype(out_dtype) else out.astype(out_dtype)


