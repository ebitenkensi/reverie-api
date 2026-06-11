#!/usr/bin/env python3
"""Usage: python3 scripts/calibrate.py server.log [more.log ...]  (or stdin)

reverie-api のサーバーログから記憶検索の類似度分布と推奨閾値を集計する。
"""
import fileinput
import re
import sys
from collections import Counter
from statistics import median

RE_ANSI = re.compile(r"\x1b\[[0-9;]*m")  # tracing fmt は既定でANSI色付き
RE_CANDIDATE = re.compile(
    r"injection candidate\b.*?memory_id=(\d+).*?similarity=(-?[\d.]+(?:[eE][+-]?\d+)?)"
)
RE_MERGED = re.compile(r"merged memory (\d+): similarity (-?[\d.]+)")
RE_LATENCY = re.compile(
    r"injection pipeline finished\b.*?elapsed=([\d.]+)\s*(s|ms|µs|us|ns)\b.*?injected=(true|false)"
)
UNIT_TO_MS = {"s": 1e3, "ms": 1.0, "µs": 1e-3, "us": 1e-3, "ns": 1e-6}


def parse(lines):
    sims, hits, merges, latencies = [], Counter(), [], {True: [], False: []}
    for line in lines:
        line = RE_ANSI.sub("", line)
        if m := RE_CANDIDATE.search(line):
            hits[int(m.group(1))] += 1
            sims.append(float(m.group(2)))
        elif m := RE_MERGED.search(line):
            merges.append((int(m.group(1)), float(m.group(2))))
        elif m := RE_LATENCY.search(line):
            ms = float(m.group(1)) * UNIT_TO_MS[m.group(2)]
            latencies[m.group(3) == "true"].append(ms)
    return sims, hits, merges, latencies


def percentile(sorted_xs, p):
    i = (len(sorted_xs) - 1) * p
    lo, hi = int(i), min(int(i) + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (i - lo)


def histogram(xs, width=0.02, bar_max=50):
    lo = int(min(xs) / width) * width - (width if min(xs) < 0 else 0)
    counts = Counter(int((x - lo) / width) for x in xs)
    peak = max(counts.values())
    for b in range(max(counts) + 1):
        n = counts.get(b, 0)
        bar = "#" * max(1 if n else 0, round(n * bar_max / peak))
        yield f"  [{lo + b * width:6.3f}, {lo + (b + 1) * width:6.3f})  {n:5d}  {bar}"


def top_gaps(sorted_xs, n=3):
    """ソート済み列のギャップ上位n件 [(gap, midpoint), ...] を返す。

    最大ギャップは外れ値との隙間を拾いがちなので、候補を複数提示して
    ヒストグラムと突き合わせて人間が谷を選ぶ。"""
    pairs = zip(sorted_xs, sorted_xs[1:])
    gaps = sorted(((b - a, (a + b) / 2) for a, b in pairs), reverse=True)
    return gaps[:n]


def fmt_stats(xs):
    s = sorted(xs)
    return (
        f"n={len(s)}  min={s[0]:.4f}  p25={percentile(s, 0.25):.4f}  "
        f"median={median(s):.4f}  p75={percentile(s, 0.75):.4f}  max={s[-1]:.4f}"
    )


def report(sims, hits, merges, latencies, out=sys.stdout):
    w = out.write
    w("== injection candidate similarity ==\n")
    if not sims:
        w("  (該当ログなし)\n")
    else:
        w(f"  {fmt_stats(sims)}\n\n")
        for row in histogram(sims):
            w(row + "\n")
        gaps = top_gaps(sorted(sims))
        w("\n== threshold candidates (ギャップ上位、ヒストグラムの谷と突き合わせて選ぶ) ==\n")
        if len(sims) < 2 or gaps[0][0] < 0.05:
            g = gaps[0][0] if gaps else 0.0
            w(f"  分離不能 (最大ギャップ {g:.4f} < 0.05)。閾値で切れる分布ではない。\n")
        else:
            for gap, mid in gaps:
                w(f"  {mid:.4f}  (ギャップ {gap:.4f})\n")
        w("\n== top memory_id hits (万能マッチャー検出) ==\n")
        for mid_, n in hits.most_common(10):
            w(f"  memory_id={mid_:<6} hits={n}\n")
    w("\n== merged memories ==\n")
    if not merges:
        w("  (該当ログなし)\n")
    for mid_, sim in merges:
        w(f"  memory_id={mid_:<6} similarity={sim:.3f}\n")
    w("\n== injection latency ==\n")
    for injected in (True, False):
        xs = sorted(latencies[injected])
        if not xs:
            w(f"  injected={str(injected).lower()}: (該当ログなし)\n")
        else:
            w(
                f"  injected={str(injected).lower():5} n={len(xs)}  "
                f"min={xs[0]:.1f}ms  median={median(xs):.1f}ms  max={xs[-1]:.1f}ms\n"
            )


def main():
    report(*parse(fileinput.input()))


if __name__ == "__main__":
    main()
