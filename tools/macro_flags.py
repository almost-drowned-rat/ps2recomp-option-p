#!/usr/bin/env python3
"""Apply structure.py's last pass, macro_flags_unread, to a game's lifted code as it is.

    python engine/tools/macro_flags.py --game games/<name>            # count what would change
    python engine/tools/macro_flags.py --game games/<name> --apply    # and write it

Lifting a game again takes hours (God of War II about 2.5); this pass is the last one structure_function makes,
on the finished text, and the lifted files are that text: what it writes is what a new lift gives (the rest of the
lifter unchanged). VU0 macro FMACs whose MAC and STATUS the next FMAC overwrites unread become Cop2NoFlags
(ps2rt/lifted.h) - the same results and the same flags at every reader. Running it twice changes nothing more.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ps2decomp import structure  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", required=True, help="the game's folder (games/<name>)")
    parser.add_argument("--apply", action="store_true", help="write the files (default: count only)")
    args = parser.parse_args()
    folder = Path(args.game) / "src" / "lifted"
    files = sorted(folder.glob("*.cpp"))
    if not files:
        print("no lifted code in %s" % folder)
        return 1
    changed_files = changed_lines = flagged = chains = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        lines = text.split("\n")
        # The last passes, as structure_function makes them: unread flags, then chains (2026-12-02). Run on files
        # the first pass already went through, the second still applies (each pass changes nothing it made).
        out = structure.macro_chains(structure.macro_flags_unread(lines))
        n = sum(1 for a, b in zip(lines, out) if a != b) + abs(len(out) - len(lines))
        flagged += sum(1 for line in out if line.lstrip().startswith(("Cop2(c, ", "Cop2NoFlags(c, ")))
        chains += sum(1 for line in out if line.lstrip().startswith("MacroChain<"))
        if n:
            changed_files += 1
            changed_lines += n
            if args.apply:
                path.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("%s: %d FMAC lines left alone, %d MacroChains; %d lines changed in %d of %d files%s"
          % (folder, flagged, chains, changed_lines, changed_files, len(files), "" if args.apply else " (not written)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
