"""Summarize paired stop trials. Python standard library only."""
import argparse
import json
from pathlib import Path


def summarize(rows):
    records = {(r["speed"], r["start"], r["mode"]): r for r in rows}
    if not rows or len(records) != len(rows):
        raise ValueError("Empty report or duplicate condition")
    finished = sum(not r["fell"] and r["duration"] == 20 for r in rows)
    print(f"Completed without falling: {finished}/{len(rows)}")
    if finished != len(rows):
        raise ValueError("Incomplete trials: inspect raw metrics before comparing")
    wins = total = 0
    print("m/s   pairs   max excursion (cm)   latest settling (s)")
    print("              immediate / near     immediate / near")
    for speed in sorted({r["speed"] for r in rows}):
        starts = sorted({r["start"] for r in rows if r["speed"] == speed})
        early, late = [[records[speed, start, mode] for start in starts]
                       for mode in ("immediate", "near_rest")]
        total += len(starts)
        wins += sum(b["peak_m"] < a["peak_m"] for a, b in zip(early, late))
        def worst(group, field):
            values = [r[field] for r in group]
            return float("inf") if None in values else max(values)
        print(f'{speed:4.2f}   {len(starts):3d}      '
              f'{100*worst(early,"peak_m"):5.1f}   / {100*worst(late,"peak_m"):5.1f}    '
              f'{worst(early,"settle_s"):5.2f}   / {worst(late,"settle_s"):5.2f}')
    print(f"Smaller peak displacement with near-rest release: {wins}/{total}")
    return wins, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "evidence/stop-summary.json")
    summarize(json.loads(parser.parse_args().file.read_text()))
