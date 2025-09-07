"""
Command‑line interface for the TextRank summarizer.

This script allows users to summarise a text document from the command line.  It
reads a plain‑text file, applies the TextRank summariser from
`text_summarizer.py`, and either prints the summary to stdout or writes it to
an output file.
"""

from __future__ import annotations

import argparse
import sys

from .text_summarizer import TextRankSummarizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarise a text document using TextRank")
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input text file to summarise",
    )
    parser.add_argument(
        "--output",
        help="Optional path to save the summary.  If omitted, the summary is printed to stdout.",
    )
    parser.add_argument(
        "--num_sentences",
        type=int,
        default=3,
        help="Number of sentences to include in the summary (default: 3)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Read the input document
    try:
        with open(args.input, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        print(f"Error reading input file: {exc}", file=sys.stderr)
        return 1

    summarizer = TextRankSummarizer()
    summary_sentences = summarizer.summarize(text, top_n=args.num_sentences)
    summary_text = "\n".join(summary_sentences)

    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8") as out:
                out.write(summary_text)
        except OSError as exc:
            print(f"Error writing output file: {exc}", file=sys.stderr)
            return 1
    else:
        print(summary_text)

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())