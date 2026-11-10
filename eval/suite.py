"""Suite files: which texts, voices, seeds and request variants to run (TOML)."""

from __future__ import annotations

import base64
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class SuiteError(ValueError):
    """The suite file is missing something or refers to a file that does not exist."""


@dataclass(frozen=True)
class Voice:
    id: str
    ref_audio: Path
    prompt_text: str | None = None

    def ref_audio_base64(self) -> str:
        if not self.ref_audio.is_file():
            raise SuiteError(f"Reference audio for voice '{self.id}' not found: {self.ref_audio}")
        return base64.b64encode(self.ref_audio.read_bytes()).decode("ascii")


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    language: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Variant:
    id: str
    params: dict[str, Any] = field(default_factory=dict)
    endpoint_id: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Job:
    variant: Variant
    voice: Voice
    case: Case
    seed: int

    @property
    def key(self) -> str:
        return f"{self.variant.id}/{self.voice.id}__{self.case.id}__s{self.seed}"


@dataclass(frozen=True)
class Suite:
    name: str
    path: Path
    language: str
    seeds: list[int]
    defaults: dict[str, Any]
    voices: list[Voice]
    cases: list[Case]
    variants: list[Variant]

    def jobs(
        self,
        variants: list[str] | None = None,
        cases: list[str] | None = None,
        seeds: list[int] | None = None,
    ) -> list[Job]:
        """Every variant x voice x case x seed, optionally filtered by variant/case ids and seeds."""
        for wanted, items, kind in ((variants, self.variants, "variant"), (cases, self.cases, "case")):
            unknown = set(wanted or []) - {i.id for i in items}
            if unknown:
                raise SuiteError(f"Unknown {kind}(s): {sorted(unknown)}")
        chosen_variants = [v for v in self.variants if not variants or v.id in variants]
        chosen_cases = [c for c in self.cases if not cases or c.id in cases]
        return [
            Job(variant, voice, case, seed)
            for variant in chosen_variants
            for voice in self.voices
            for case in chosen_cases
            for seed in (seeds or self.seeds)
        ]

    def request_params(self, variant: Variant) -> dict[str, Any]:
        """Suite defaults overlaid with the variant's own request fields."""
        return {**self.defaults, **variant.params}


def _unique(items: list[Any], kind: str) -> None:
    ids = [i.id for i in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SuiteError(f"Duplicate {kind} ids: {dupes}")


def load_suite(path: str | Path) -> Suite:
    """Parse a suite file. Relative ref_audio paths resolve against the suite file's folder."""
    path = Path(path).resolve()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SuiteError(f"Cannot read suite {path}: {exc}") from exc

    def need(table: dict[str, Any], key: str, where: str) -> Any:
        if key not in table:
            raise SuiteError(f"{where}: missing '{key}'")
        return table[key]

    voices = [
        Voice(
            id=need(v, "id", "[[voices]]"),
            ref_audio=(path.parent / Path(need(v, "ref_audio", "[[voices]]")).expanduser()).resolve(),
            prompt_text=v.get("prompt_text") or None,
        )
        for v in data.get("voices", [])
    ]
    cases = [
        Case(
            id=need(c, "id", "[[cases]]"),
            text=need(c, "text", "[[cases]]").strip(),
            language=c.get("language"),
            note=c.get("note", ""),
        )
        for c in data.get("cases", [])
    ]
    variants = [
        Variant(
            id=need(v, "id", "[[variants]]"),
            params=dict(v.get("params", {})),
            endpoint_id=v.get("endpoint_id"),
            note=v.get("note", ""),
        )
        for v in data.get("variants", [])
    ] or [Variant(id="default")]

    for items, kind in ((voices, "voice"), (cases, "case"), (variants, "variant")):
        _unique(items, kind)
    if not voices:
        raise SuiteError("Suite needs at least one [[voices]] entry")
    if not cases:
        raise SuiteError("Suite needs at least one [[cases]] entry")

    return Suite(
        name=data.get("name", path.stem),
        path=path,
        language=data.get("language", "auto"),
        seeds=[int(s) for s in data.get("seeds") or [11]],
        defaults=dict(data.get("defaults", {})),
        voices=voices,
        cases=cases,
        variants=variants,
    )
