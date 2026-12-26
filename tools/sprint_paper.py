"""Build the English 40L paper offline with the pinned Python Typst binding."""

import argparse
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs/benchmarks/40l"
SOURCE = DATA / "study.typ"
OUTPUT = DATA / "40L-Study.pdf"


def main():
    import typst

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare the PDF without rewriting it")
    args = parser.parse_args()
    try:
        data, warnings = typst.compile_with_warnings(
            str(SOURCE), root=str(DATA), ignore_system_fonts=True
        )
    except typst.TypstError as error:
        raise SystemExit(getattr(error, "diagnostic", str(error))) from error
    if warnings:
        raise SystemExit("\n".join(getattr(w, "diagnostic", str(w)) for w in warnings))
    if args.check:
        if data != OUTPUT.read_bytes():
            raise SystemExit(f"{OUTPUT.name} differs from the build. Check the Typst version.")
    else:
        OUTPUT.write_bytes(data)
    print(f"{OUTPUT.name} / {len(data):,} bytes")


if __name__ == "__main__":
    main()
