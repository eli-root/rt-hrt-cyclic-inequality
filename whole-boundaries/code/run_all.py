#!/usr/bin/env python3
"""Run all checks of the paper:   python3 run_all.py   (less than a minute; numpy is needed for the last one only)."""
import importlib
import sys
import time

CHECKS = (("check_rule", "the rule for the light rays (Section 4)"),
          ("check_cut", "without the maximin formula the inequalities can fail (Section 6)"),
          ("check_false_inequality", "the method does not prove inequalities that are reported to fail (Section 7)"),
          ("check_sphere", "the construction on two explicit spacetimes (Section 5.9)"))


def main():
    ok = True
    for name, title in CHECKS:
        print("=" * 110 + "\n" + name + ": " + title + "\n" + "=" * 110, flush=True)
        start = time.time()
        try:
            module = importlib.import_module(name)
        except ImportError:
            print("numpy is not installed; skipped\n")
            ok = False
            continue
        ok &= bool(module.main())
        print("(%.0f s)\n" % (time.time() - start), flush=True)
    print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED OR WAS SKIPPED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
