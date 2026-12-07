"""I/O conventions and candidate cleaning for generative propose (shared by
ape/opro/evoprompt/protegi/spo).

``GEN_MARKER`` appears in generation requests so mock/debug can tell generation
calls from evaluation calls; candidate parsing is unified through
``extract_candidates`` (a profile dispatch over ``clean_instruction`` /
``parse_instructions``), so every generative method shares one parser.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal

GEN_MARKER = "###GEN###"
OUT_START = "###OUT###"
OUT_END = "###END###"

#: Extraction profiles — one per candidate-yield convention (see ``extract_candidates``).
ExtractProfile = Literal["lines", "single_bracket", "single_tag"]
LINES: ExtractProfile = "lines"
SINGLE_BRACKET: ExtractProfile = "single_bracket"
SINGLE_TAG: ExtractProfile = "single_tag"

#: Hard cap on a ``single_tag`` body (the per-line cap of the ``lines`` profile is ``_MAX_LEN``).
MAX_BODY_LEN = 2000

#: A completion that echoes this meta-prompt marker text back inside the bracket slice
#: is prompt echo, not a candidate (the official OPRO filter).
_ECHO_MARKER = "INS"

__all__ = [
    "FEEDBACK_END",
    "FEEDBACK_START",
    "GEN_MARKER",
    "ExtractProfile",
    "LINES",
    "MAX_BODY_LEN",
    "OUT_END",
    "OUT_START",
    "SINGLE_BRACKET",
    "SINGLE_TAG",
    "accept_candidate",
    "clean_instruction",
    "extract_candidates",
    "parse_gradients",
    "parse_instructions",
    "render_reference",
    "render_sample_reference",
]

_MAX_LEN = 500
_PREFIX_RE = re.compile(r"^(instruction|input|output|answer|response)\s*[:：]\s*", re.I)
_NUMBERED_RE = re.compile(r"^\s*\d+[.)]\s*")

#: contract/meta tokens in ANY shape — full markers, truncated marker residue
#: (a completion killed mid-``OUT_START`` leaves a bare ``###OUT``), echoed
#: ``###`` headers, or a sibling contract's tags (``<analyse>`` …). Two hash
#: signs are never part of an instruction.
_META_FRAGMENT_RE = re.compile(
    r"#{2,}|</?(?:analyse|analysis|modification|prompt|start|end)\b", re.I
)
#: one alphabetic word: ≥2 letters, apostrophes/hyphens internal
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]+")


def accept_candidate(text: str) -> str:
    """The candidate gate for every generative method (m4rb2 audit, 2026-12-07:
    50 champions across ape/opro/evoprompt/protegi were fragments — ``"and"``,
    ``"{"``, ``"90"``, ``"###OUT"``). These SCORE: classify-mode task rendering
    puts the choices in the user message, so the instruction slot is flavor and
    any garbage rides the raw baseline through a noisy val window — only the
    published artifact is waste. Disqualify, returning ``""``:

    * any contract/meta token in any shape, truncated residue included;
    * anything that is not a statement: fewer than two whitespace tokens, or
      no alphabetic word of ≥2 letters (``"Answer now."`` / ``"Think A."``,
      the toy-seed and mock shapes, stay admissible; ``"and"`` / ``"90"`` /
      ``"json"`` do not);
    * unbalanced square brackets — truncation residue, not a template.
    """
    stripped = text.strip()
    if not stripped or _META_FRAGMENT_RE.search(stripped):
        return ""
    if len(stripped.split()) < 2 or not _WORD_RE.search(stripped):
        return ""
    if stripped.count("[") != stripped.count("]"):
        return ""
    return stripped


def _strip_noise(text: str) -> str:
    text = text.strip().strip("`").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    text = _PREFIX_RE.sub("", text).strip()
    return text.strip().strip('"').strip("'").strip()


def clean_instruction(text: str) -> str:
    """Clean a single instruction: strip think/fences/prefixes/quotes → take
    the first segment → cap-check. Empty string = parse failure. An overlong
    line FAILS the cap (the historical truncation fed the dead ``len(item)
    <= _MAX_LEN`` check in ``parse_instructions`` and shipped the cap-cut
    champions of the m4rb2 audit)."""
    if OUT_START in text:
        text = text.split(OUT_START, 1)[1].split(OUT_END, 1)[0]
    text = _strip_noise(text)
    for line in text.splitlines():
        candidate = _strip_noise(_NUMBERED_RE.sub("", line))
        if candidate:
            return candidate if len(candidate) <= _MAX_LEN else ""
    return ""


def parse_instructions(text: str) -> list[str]:
    """One meta-prompt yields multiple candidates (OPRO convention): split by
    line, strip numbering, clean, drop empty and overlong entries."""
    if OUT_START in text:
        text = text.split(OUT_START, 1)[1].split(OUT_END, 1)[0]
    out: list[str] = []
    for line in text.splitlines():
        item = clean_instruction(line)
        if item and len(item) <= _MAX_LEN and item not in out:
            out.append(item)
    return out


def _first_bracket_slice(text: str) -> str:
    """Content of the first ``[...]`` slice, regex-free; empty when the pair is
    missing or inverted (an unparsable completion)."""
    start = text.find("[")
    end = text.find("]")
    if start < 0 or end < 0 or end <= start:
        return ""
    return text[start + 1 : end]


#: Opening/closing tokens of one critique reason (official ProTeGi ``_get_gradients``:
#: "Wrap each reason with <START> and <END>").
FEEDBACK_START = "<START>"
FEEDBACK_END = "<END>"

#: Fallback split for an untagged critique completion ("1. … 2. …" / one per line).
_REASON_SPLIT_RE = re.compile(r"\s*\d+\s*[.)]\s+")


def _tagged_gradients(text: str) -> list[str]:
    """Reasons from a tagged critique completion: the text between each
    ``<START>`` and the next ``<END>`` (an unclosed final segment runs to the
    end). Text before the first ``<START>`` is preamble and discarded."""
    out: list[str] = []
    for segment in text.split(FEEDBACK_START)[1:]:
        reason = clean_instruction(segment.split(FEEDBACK_END, 1)[0])
        if reason and reason not in out:
            out.append(reason)
    return out


def _untagged_gradients(text: str) -> list[str]:
    """Reasons from an untagged completion: number-split, then one reason per
    line. A whitespace-only numbered part yields no line and contributes
    nothing (``clean_instruction('')`` was always empty)."""
    out: list[str] = []
    for part in _REASON_SPLIT_RE.split(text):
        for line in part.strip().splitlines():
            reason = clean_instruction(line)
            if reason and reason not in out:
                out.append(reason)
    return out


def parse_gradients(text: str) -> list[str]:
    """Split a critique (∇) completion into individual gradient texts.

    The official feedback convention wraps every reason in ``<START>``/``<END>``;
    an untagged completion falls back to numbered/line splitting (a model that
    ignores the wrapping directive still contributes its reasons, cleaned via
    ``clean_instruction``). Empty or duplicate reasons are dropped."""
    if FEEDBACK_START in text:
        return _tagged_gradients(text)
    return _untagged_gradients(text)


def extract_candidates(text: str, profile: ExtractProfile) -> list[str]:
    """Parse the candidates out of one raw generation completion.

    The papers do not agree on how a completion carries candidates, so a strategy
    opts into the profile its method ships with instead of inheriting a
    one-size line-split:

    * ``lines`` — one candidate per line (``parse_instructions``, unchanged);
    * ``single_bracket`` — at most one candidate: the first ``[...]`` slice,
      cleaned and dropped when it echoes the generation marker or comes out empty;
    * ``single_tag`` — at most one candidate: the whole ``OUT_START``/``OUT_END``
      body verbatim (newlines preserved, no per-line cleaning), capped at
      ``MAX_BODY_LEN``. Untagged completions fall back to the full text.

    Empty output always means "this completion yielded nothing" — the caller keeps
    its previous candidates. Every yielded candidate passes ``accept_candidate``:
    the profiles parse, the gate disqualifies (m4rb2 junk-champion audit).
    """
    if profile == LINES:
        return [c for line in parse_instructions(text) if (c := accept_candidate(line))]
    if profile == SINGLE_BRACKET:
        candidate = accept_candidate(_strip_noise(_first_bracket_slice(text)))
        if not candidate or _ECHO_MARKER in candidate:
            return []
        return [candidate]
    if profile == SINGLE_TAG:
        body = text.split(OUT_START, 1)[1] if OUT_START in text else text
        body = body.split(OUT_END, 1)[0].strip()
        # a body over the cap is a cap-cut, not a candidate (disqualify, never truncate)
        if not body or len(body) > MAX_BODY_LEN:
            return []
        return [c] if (c := accept_candidate(body)) else []
    raise ValueError(f"unknown extraction profile: {profile!r}")


def render_reference(value: object) -> str:
    """Render one sample reference as a natural-language demo answer.

    A list/tuple reference (the KIE-style multi-value answer) is joined with
    ``", "`` — dropping it through ``str`` verbatim would leak Python repr
    syntax into a natural-language demo line (``Output: ['a', 'b']`` instead
    of ``Output: a, b``). Scalars pass through ``str`` unchanged; the join is
    top-level only (a nested list is str'd as a unit, per the shipped tasks'
    single-level value shape)."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def render_sample_reference(references: Mapping[str, object]) -> str:
    """Render a sample's ground truth by the shared reference-key convention.

    ``label`` wins whenever the key exists (every pre-existing task), because
    position must not decide: KIE stores its ``entities`` list before
    ``label``. Tasks keyed differently (``math_qa``'s ``answer``) render their
    first reference value; no references render as the empty string."""
    if "label" in references:
        return render_reference(references["label"])
    return render_reference(next(iter(references.values()), ""))
