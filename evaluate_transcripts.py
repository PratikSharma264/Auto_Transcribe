"""Score ASR CSV outputs against Common Voice clip reference TSV files."""

from __future__ import annotations

import argparse
import csv
import unicodedata
from pathlib import Path


DEFAULT_TRANSCRIPTS = (
    "transcripts_whisper_large_v3_turbo.csv",
    "transcripts_dragneel_nepali.csv",
    "transcripts_ngo_nepali_v2.csv",
    "transcripts_wav2vec2_nepali.csv",
    "transcripts_dragneel_whisper_medium.csv",
)


def clip_basename(value: str) -> str:
    return (value or "").replace("\\", "/").rsplit("/", 1)[-1]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("\u200c", "").replace("\u200d", "")
    output: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in {"L", "M", "N"}:
            output.append(char.casefold())
        else:
            output.append(" ")
    return " ".join("".join(output).split())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ref_item != hyp_item),
            ))
        previous = current
    return previous[-1]


def load_references(paths: list[Path]) -> dict[str, str]:
    references: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Reference TSV not found: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames or not {"path", "sentence"}.issubset(reader.fieldnames):
                raise ValueError(f"{path} must contain Common Voice `path` and `sentence` columns")
            for row in reader:
                key = clip_basename(row.get("path", ""))
                sentence = row.get("sentence", "")
                if not key:
                    continue
                previous = references.get(key)
                if previous is not None and normalize(previous) != normalize(sentence):
                    raise ValueError(f"Conflicting reference sentences found for {key}")
                references[key] = sentence
    return references


def score_csv(csv_path: Path, references: dict[str, str]) -> dict[str, int | float | str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Transcript CSV not found: {csv_path}")

    rows = 0
    matched = 0
    completed = 0
    missing_reference = 0
    exact_matches = 0
    word_errors = 0
    reference_words = 0
    char_errors = 0
    reference_chars = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            key = clip_basename(row.get("filename", ""))
            if key not in references:
                missing_reference += 1
                continue
            matched += 1
            completed += row.get("status", "") == "done"
            ref = normalize(references[key])
            hyp = normalize(row.get("transcript", "")) if row.get("status", "") == "done" else ""
            exact_matches += row.get("status", "") == "done" and hyp == ref
            ref_words = ref.split()
            hyp_words = hyp.split()
            word_errors += edit_distance(ref_words, hyp_words)
            reference_words += len(ref_words)
            ref_chars = list("".join(ref_words))
            hyp_chars = list("".join(hyp_words))
            char_errors += edit_distance(ref_chars, hyp_chars)
            reference_chars += len(ref_chars)

    return {
        "model": csv_path.name,
        "rows": rows,
        "matched": matched,
        "completed": completed,
        "missing_reference": missing_reference,
        "exact_matches": exact_matches,
        "exact_match_percent": 100 * exact_matches / max(1, matched),
        "wer": 100 * word_errors / max(1, reference_words),
        "cer": 100 * char_errors / max(1, reference_chars),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Calculate ground-truth WER and CER for ASR transcript CSVs.")
    parser.add_argument("--references", nargs="+", required=True, type=Path,
                        help="Common Voice TSVs with `path` and `sentence` columns")
    parser.add_argument("--transcripts", nargs="+", type=Path,
                        default=[Path(path) for path in DEFAULT_TRANSCRIPTS],
                        help="Transcript CSVs to score (default: all five model outputs)")
    args = parser.parse_args()

    try:
        references = load_references(args.references)
        if not references:
            raise ValueError("No clip references were loaded")
        results = [score_csv(path, references) for path in args.transcripts]
    except (OSError, ValueError) as exc:
        print(f"Evaluation error: {exc}")
        return 2

    print(f"Loaded {len(references)} unique reference clips.")
    print("model,rows,matched,done,missing_reference,exact_matches,exact_match%,WER%,CER%")
    for result in results:
        print(
            f"{result['model']},{result['rows']},{result['matched']},{result['completed']},"
            f"{result['missing_reference']},{result['exact_matches']},{result['exact_match_percent']:.2f},"
            f"{result['wer']:.2f},{result['cer']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
