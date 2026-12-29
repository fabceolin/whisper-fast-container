"""Merge a plain ASR transcript with a hotwords pass (acoustic or LLM JSON).

Provides:
- `merge(plain, boosted, hotwords, *, require_phonetic=False)`: keeps the plain transcript
  intact and takes only short spans (<= 3 words, <= +1 added word) from `boosted` that
  insert a glossary term where `plain` lacks it (or fix the canonical casing of the same
  term). When `require_phonetic=True` (used for text-only LLM passes that cannot re-hear
  the audio), also verifies phonetic proximity between `old` and `new` so LLM guesses
  like "debit card" -> "Databricks" or "Spider" -> "ProSil" are blocked.
- `llm_hotwords_pass(plain, hotwords, ollama_url, ollama_model)`: fast structured JSON
  pass against local Ollama / ollamamq (`think=false`, `temperature=0`). Raises on HTTP
  or JSON failure (never silently falls back).
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
import urllib.request

# A span longer than this on either side is not a misheard name.
MAX_SPAN_WORDS = 3
# A fix may add at most this many words. A misheard name has about the same length; a longer
# span adds words that nobody said ("right?" -> "Tiberius as well.", seen 2026-12-08).
MAX_ADDED_WORDS = 1

# Minimum phonetic similarity required when the boosted text came from a text-only LLM pass.
DEFAULT_PHONETIC_THRESHOLD = 0.58

DEFAULT_OLLAMA_URL = "http://ollamamq.ollama.svc.cluster.local:11435/c/whisper/api/chat"
DEFAULT_OLLAMA_MODEL = "qwen3.6-35b-a3b-mtp:UD-IQ4_XS"

LLM_SYSTEM_PROMPT = """You fix ONLY clear phonetic mishearings of glossary terms in a speech-to-text transcript.
Return ONLY valid JSON: {"replacements": [{"old": "<exact substring from transcript>", "new": "<corrected substring using glossary term>"}]}

Strict rules:
1. "old" MUST appear verbatim in the transcript and be 1 to 3 words long.
2. "new" MUST use a term from the Glossary and sound phonetically similar to "old" in context (e.g. "Rosa" -> "RoHS", "Cartic" -> "Kartik", "Cloud" -> "Claude", "Exospace" -> "Extra Space", "data breaks" -> "Databricks").
3. NEVER replace unrelated normal words that sound different (e.g. NEVER replace "debit card" with "Databricks", NEVER replace "Spider" with "ProSil").
4. If unsure, DO NOT include it. Precision matters more than recall.
5. Output JSON only, no markdown fences, no commentary."""


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm(word: str) -> str:
    return re.sub(r"\W", "", _strip_accents(word)).lower()


def _phonetic_key(text: str) -> str:
    """Language-agnostic EN/PT phonetic skeleton for guarding text-only LLM fixes."""
    s = re.sub(r"[^a-z0-9]", "", _strip_accents(text).lower())
    if not s:
        return ""
    # Common PT + EN phonetic digraphs and equivalents
    for src, dst in (
        ("ph", "f"),
        ("bh", "f"),
        ("th", "t"),
        ("dh", "d"),
        ("kh", "k"),
        ("gh", "g"),
        ("ck", "k"),
        ("qu", "k"),
        ("ch", "x"),
        ("sh", "x"),
        ("lh", "l"),
        ("nh", "n"),
        ("wh", "v"),
        ("w", "v"),
        ("y", "i"),
        ("z", "s"),
        ("q", "k"),
        ("x", "ks"),
    ):
        s = s.replace(src, dst)
    s = re.sub(r"c(?=[ei])", "s", s)
    s = s.replace("c", "k")
    s = s.replace("h", "")
    # Collapse consecutive duplicate letters
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def _consonant_key(text: str) -> str:
    k = _phonetic_key(text)
    if not k:
        return ""
    # Keep first char + non-vowels so short words like "extra" / "arvind" keep anchor
    return k[0] + re.sub(r"[aeiou]", "", k[1:])


def phonetic_similarity(old: str, new: str) -> float:
    """Return combined phonetic similarity in [0, 1] between two short spans."""
    o_raw = _norm(old)
    n_raw = _norm(new)
    if not o_raw or not n_raw:
        return 0.0
    if o_raw == n_raw:
        return 1.0
    o_ph, n_ph = _phonetic_key(old), _phonetic_key(new)
    o_cs, n_cs = _consonant_key(old), _consonant_key(new)
    r_ph = difflib.SequenceMatcher(None, o_ph, n_ph, autojunk=False).ratio()
    r_cs = difflib.SequenceMatcher(None, o_cs, n_cs, autojunk=False).ratio()
    # Weighted blend: consonant skeleton prevents vowel-only coincidence while full phonetic
    # key catches short vowel-rich words ("Cloud" <-> "Claude", "Rosa" <-> "RoHS").
    return 0.5 * r_ph + 0.5 * r_cs


def phonetically_plausible(old: str, new: str, threshold: float = DEFAULT_PHONETIC_THRESHOLD) -> bool:
    """True when `old` and `new` are close enough phonetically for a text-only LLM fix."""
    if _norm(old) == _norm(new):
        return True
    # Reject absurd single-letter swaps like "X" -> "Extra" only if too short? No, "X" in
    # "X space" -> "Extra Space" is legitimate when paired, whereas isolated 1-char "X" -> "Extra"
    # has phonetic "ks" vs "kstr" = 0.67! Check overall span similarity.
    return phonetic_similarity(old, new) >= threshold


def term_tokens(hotwords: str) -> set[str]:
    """Normalized words of the hotwords terms that look like names.

    A word looks like a name when it has an uppercase letter or a digit ("Odalys", "QuorvaTech",
    "L0"). Lowercase words of a term ("to" in "T1 to T9") are common words: a substitution
    that only adds them is not a name fix.
    """
    tokens = set()
    for term in re.split(r"[,;\n]", hotwords):
        for word in term.split():
            if any(c.isupper() or c.isdigit() for c in word):
                norm = _norm(word)
                if norm:
                    tokens.add(norm)
    return tokens


def canonical_case_tokens(hotwords: str) -> dict[str, str]:
    """Map normalized name-like glossary token -> exact canonical spelling."""
    mapping: dict[str, str] = {}
    for term in re.split(r"[,;\n]", hotwords):
        for word in term.split():
            if any(c.isupper() or c.isdigit() for c in word):
                clean = re.sub(r"^\W+|\W+$", "", word)
                norm = _norm(clean)
                if norm and norm not in mapping:
                    mapping[norm] = clean
    return mapping


def _is_canonical_case_upgrade(old_words: list[str], new_words: list[str], canon: dict[str, str]) -> bool:
    """True if old and new have the exact same normalized words and new improves glossary casing."""
    if len(old_words) != len(new_words):
        return False
    if [_norm(w) for w in old_words] != [_norm(w) for w in new_words]:
        return False
    improved = False
    for ow, nw in zip(old_words, new_words):
        key = _norm(ow)
        if key in canon:
            o_core = re.sub(r"^\W+|\W+$", "", ow)
            n_core = re.sub(r"^\W+|\W+$", "", nw)
            if o_core != canon[key] and n_core == canon[key]:
                improved = True
    return improved


def merge(
    plain: str,
    boosted: str,
    hotwords: str,
    *,
    require_phonetic: bool = False,
    phonetic_threshold: float = DEFAULT_PHONETIC_THRESHOLD,
) -> tuple[str, list[tuple[str, str]]]:
    """Return the plain text with the name fixes of the boosted text, and the list of fixes.

    The plain text is returned unchanged when there is no fix.
    """
    names = term_tokens(hotwords)
    if not names or not boosted.strip():
        return plain, []

    canon = canonical_case_tokens(hotwords)
    plain_words = plain.split()
    boosted_words = boosted.split()
    matcher = difflib.SequenceMatcher(
        None,
        [_norm(w) for w in plain_words],
        [_norm(w) for w in boosted_words],
        autojunk=False,
    )

    out: list[str] = []
    fixes: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        old = plain_words[i1:i2]
        new = boosted_words[j1:j2]
        if op == "equal":
            for ow, nw in zip(old, new):
                key = _norm(ow)
                if key in canon:
                    o_core = re.sub(r"^\W+|\W+$", "", ow)
                    n_core = re.sub(r"^\W+|\W+$", "", nw)
                    if o_core != canon[key] and n_core == canon[key]:
                        out.append(nw)
                        fixes.append((ow, nw))
                        continue
                out.append(ow)
            continue

        old_str = " ".join(old)
        new_str = " ".join(new)
        is_name_fix = (
            op == "replace"
            and len(old) <= MAX_SPAN_WORDS
            and len(new) <= MAX_SPAN_WORDS
            and len(new) - len(old) <= MAX_ADDED_WORDS
            and any(_norm(w) in names for w in new)
            and not any(_norm(w) in names for w in old)
        )
        if is_name_fix and (
            not require_phonetic or phonetically_plausible(old_str, new_str, threshold=phonetic_threshold)
        ):
            out.extend(new)
            fixes.append((old_str, new_str))
        else:
            out.extend(old)

    if not fixes:
        return plain, []
    return " ".join(out), fixes


def _chunk_text_for_llm(text: str, max_words: int = 2000) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.?!])\s+", text.strip())
    chunks, cur, cur_w = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and cur_w + w > max_words:
            chunks.append(" ".join(cur))
            cur, cur_w = [s], w
        else:
            cur.append(s)
            cur_w += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def apply_json_replacements(
    plain: str,
    replacements: list[dict],
    *,
    require_phonetic: bool = False,
    phonetic_threshold: float = DEFAULT_PHONETIC_THRESHOLD,
) -> str:
    """Apply literal word-boundary replacements from LLM JSON output to produce a boosted draft.

    Filtering per rule before substitution prevents a rejected rule from contaminating an
    adjacent valid rule inside the same SequenceMatcher replace opcode.
    """
    text = plain
    seen: set[tuple[str, str]] = set()
    for item in sorted(replacements, key=lambda x: len(str(x.get("old", ""))), reverse=True):
        if not isinstance(item, dict):
            continue
        old = str(item.get("old", "")).strip()
        new = str(item.get("new", "")).strip()
        if not old or not new or old == new or (old, new) in seen:
            continue
        if len(old.split()) > MAX_SPAN_WORDS or len(new.split()) > MAX_SPAN_WORDS:
            continue
        if require_phonetic and not phonetically_plausible(old, new, threshold=phonetic_threshold):
            continue
        seen.add((old, new))
        pat = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)")
        text = pat.sub(new, text)
    return text


def llm_hotwords_pass(
    plain: str,
    hotwords: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 180,
) -> tuple[str, list[tuple[str, str]]]:
    """Run fast JSON-diff LLM hotwords pass via Ollama/ollamamq and filter with `merge()`.

    Raises explicitly on network, HTTP, or JSON errors — never silently falls back.
    """
    if not hotwords.strip() or not plain.strip():
        return plain, []

    chunks = _chunk_text_for_llm(plain)
    boosted_chunks: list[str] = []
    for chunk in chunks:
        payload = {
            "model": ollama_model,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 1024},
            "messages": [
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": f"Glossary: {hotwords}\n\nTranscript:\n{chunk}"},
            ],
        }
        req = urllib.request.Request(
            ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["message"]["content"].strip()
        parsed = json.loads(content)
        replacements = parsed.get("replacements")
        if not isinstance(replacements, list):
            raise ValueError(f"LLM hotwords response missing 'replacements' list: {content[:200]!r}")
        boosted_chunks.append(apply_json_replacements(chunk, replacements, require_phonetic=True))

    boosted = " ".join(boosted_chunks)
    return merge(plain, boosted, hotwords, require_phonetic=True)
