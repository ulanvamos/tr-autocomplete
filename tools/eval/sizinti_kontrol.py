#!/usr/bin/env python3
"""Günlük Türkçe test seti için sızıntı ve iç tekrar kontrolü.

Her cümleyi `data/dev` ve `data/heldout` altındaki bütün dosyalarla karşılaştırır:
  1. Birebir eşleşme (Türkçe küçük harf, noktalama atılmış, boşluklar sadeleştirilmiş).
  2. 8 kelimelik ortak dizi (8 kelimeden kısa cümlelerde yalnızca birebir karşılaştırma).

Ayrıca setin kendi içindeki tekrarları da (birebir ve 8 kelimelik ortak dizi) kontrol eder.
Hiç eşleşme yoksa çıkış kodu 0, varsa 1 döner.
"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

MIN_OVERLAP_WORDS = 8

DEFAULT_SET = Path("benches/replay_eval/data/gunluk/sentetik")
DEFAULT_DEV = (
    Path.home() / ".gemini" / "antigravity" / "scratch" / "tr-autocomplete" / "data" / "dev"
)
DEFAULT_HELDOUT = (
    Path.home() / ".gemini" / "antigravity" / "scratch" / "tr-autocomplete" / "data" / "heldout"
)


def tr_lower(text: str) -> str:
    """Türkçe kurallarına uygun küçük harfe çevirir (İ -> i, I -> ı)."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("İ", "i").replace("I", "ı")
    text = text.lower()
    return text.replace("\u0307", "")


def normalize_tokens(text: str) -> list[str]:
    """Küçük harfe çevirip noktalama/işaretleri atar, kelime listesi döndürür."""
    lowered = tr_lower(text)
    out: list[str] = []
    for ch in lowered:
        category = unicodedata.category(ch)
        if category[0] in ("L", "N"):
            out.append(ch)
        elif ch.isspace():
            out.append(" ")
    return "".join(out).split()


def read_corpus_lines(directories: list[Path]) -> tuple[list[tuple[str, int, list[str]]], int]:
    """Verilen klasörlerdeki bütün dosyaları satır satır okur ve normalize eder."""
    lines: list[tuple[str, int, list[str]]] = []
    file_count = 0
    for directory in directories:
        if not directory.exists():
            raise FileNotFoundError(f"Korpüs klasörü bulunamadı: {directory}")
        files = sorted(p for p in directory.rglob("*") if p.is_file())
        file_count += len(files)
        for path in files:
            raw = path.read_text(encoding="utf-8", errors="replace")
            rel = path.relative_to(directory).as_posix()
            for line_no, line in enumerate(raw.splitlines(), start=1):
                stripped = line.strip().lstrip("\ufeff")
                if not stripped or stripped.startswith("#"):
                    continue
                tokens = normalize_tokens(stripped)
                if tokens:
                    lines.append((rel, line_no, tokens))
    return lines, file_count


def read_set_sentences(set_dir: Path) -> list[tuple[str, int, str, list[str]]]:
    """Sentetik setteki bütün .txt dosyalarını satır satır okur."""
    if not set_dir.exists():
        raise FileNotFoundError(f"Set klasörü bulunamadı: {set_dir}")
    files = sorted(p for p in set_dir.rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"Set klasöründe .txt dosyası yok: {set_dir}")
    sentences: list[tuple[str, int, str, list[str]]] = []
    for path in files:
        raw = path.read_text(encoding="utf-8")
        rel = path.relative_to(set_dir).as_posix()
        for line_no, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip().lstrip("\ufeff")
            if not stripped or stripped.startswith("#"):
                continue
            sentences.append((rel, line_no, stripped, normalize_tokens(stripped)))
    return sentences


def ngrams(tokens: list[str], size: int) -> list[tuple[str, ...]]:
    if len(tokens) < size:
        return []
    return [tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Günlük Türkçe test seti için sızıntı ve iç tekrar kontrolü."
    )
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, help="Sentetik set klasörü")
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV, help="data/dev klasörü")
    parser.add_argument(
        "--heldout", type=Path, default=DEFAULT_HELDOUT, help="data/heldout klasörü"
    )
    args = parser.parse_args()

    set_sentences = read_set_sentences(args.set)
    corpus_lines, corpus_file_count = read_corpus_lines([args.dev, args.heldout])

    # --- Dış sızıntı indeksleri ---
    exact_index: dict[str, list[tuple[str, int]]] = defaultdict(list)
    overlap_index: dict[tuple[str, ...], tuple[str, int]] = {}
    for rel, line_no, tokens in corpus_lines:
        exact_index[" ".join(tokens)].append((rel, line_no))
        for gram in ngrams(tokens, MIN_OVERLAP_WORDS):
            overlap_index.setdefault(gram, (rel, line_no))

    exact_leaks: list[str] = []
    overlap_leaks: list[str] = []
    sentences_with_exact_leak = 0
    sentences_with_overlap_leak = 0

    for rel, line_no, text, tokens in set_sentences:
        location = f"{rel}:{line_no}"
        norm = " ".join(tokens)
        exact_hits = exact_index.get(norm, [])
        if exact_hits:
            sentences_with_exact_leak += 1
            for hit_rel, hit_line in exact_hits:
                exact_leaks.append(
                    f"  {location} == korpüs {hit_rel}:{hit_line}\n    cümle: {text}"
                )
        if len(tokens) >= MIN_OVERLAP_WORDS:
            seen_grams: set[tuple[str, ...]] = set()
            for gram in ngrams(tokens, MIN_OVERLAP_WORDS):
                if gram in seen_grams:
                    continue
                seen_grams.add(gram)
                hit = overlap_index.get(gram)
                if hit is not None:
                    sentences_with_overlap_leak += 1
                    overlap_leaks.append(
                        f"  {location} ~ korpüs {hit[0]}:{hit[1]} ({MIN_OVERLAP_WORDS} kelime): "
                        f"{' '.join(gram)}\n    cümle: {text}"
                    )
                    break

    # --- Set içi tekrar indeksleri ---
    internal_exact: list[str] = []
    internal_overlap: list[str] = []
    seen_sentences: dict[str, tuple[str, int]] = {}
    gram_owner: dict[tuple[str, ...], tuple[int, str, int]] = {}
    reported_pairs: set[tuple[int, int]] = set()

    for idx, (rel, line_no, text, tokens) in enumerate(set_sentences):
        location = f"{rel}:{line_no}"
        norm = " ".join(tokens)
        if norm in seen_sentences:
            first_loc = seen_sentences[norm]
            first_rel, first_line = first_loc
            internal_exact.append(
                f"  {location} == {first_rel}:{first_line}\n    cümle: {text}"
            )
        else:
            seen_sentences[norm] = (rel, line_no)
        if len(tokens) >= MIN_OVERLAP_WORDS:
            for gram in ngrams(tokens, MIN_OVERLAP_WORDS):
                owner = gram_owner.get(gram)
                if owner is None:
                    gram_owner[gram] = (idx, rel, line_no)
                    continue
                owner_idx, owner_rel, owner_line = owner
                if owner_idx == idx:
                    continue
                pair = (min(idx, owner_idx), max(idx, owner_idx))
                if pair in reported_pairs:
                    continue
                reported_pairs.add(pair)
                internal_overlap.append(
                    f"  {location} ~ {owner_rel}:{owner_line} ({MIN_OVERLAP_WORDS} kelime): "
                    f"{' '.join(gram)}\n    cümle: {text}"
                )

    print(f"Set: {args.set} ({len(set_sentences)} cümle)")
    print(f"Korpüs: {corpus_file_count} dosya, {len(corpus_lines)} satır")
    print(f"Birebir normalize: TR küçük harf, noktalama atılmış, boşluklar sadeleştirilmiş")
    print(f"Ortak dizi: {MIN_OVERLAP_WORDS} kelime (kısa cümlelerde yalnızca birebir)")
    print()
    print(f"Birebir sızıntı: {sentences_with_exact_leak} cümle ({len(exact_leaks)} eşleşme)")
    print(
        f"{MIN_OVERLAP_WORDS} kelimelik ortak dizi sızıntısı: "
        f"{sentences_with_overlap_leak} cümle ({len(overlap_leaks)} eşleşme)"
    )
    print(f"Set içi birebir tekrar: {len(internal_exact)} çift")
    print(f"Set içi {MIN_OVERLAP_WORDS} kelimelik ortak dizi: {len(internal_overlap)} çift")

    if exact_leaks:
        print("\nBirebir sızıntılar:")
        print("\n".join(exact_leaks))
    if overlap_leaks:
        print(f"\n{MIN_OVERLAP_WORDS} kelimelik ortak dizi sızıntıları:")
        print("\n".join(overlap_leaks))
    if internal_exact:
        print("\nSet içi birebir tekrarlar:")
        print("\n".join(internal_exact))
    if internal_overlap:
        print(f"\nSet içi {MIN_OVERLAP_WORDS} kelimelik ortak diziler:")
        print("\n".join(internal_overlap))

    total = len(exact_leaks) + len(overlap_leaks) + len(internal_exact) + len(internal_overlap)
    print(f"\nSONUÇ: {total}")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
