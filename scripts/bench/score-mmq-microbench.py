#!/usr/bin/env python3
"""Score mmq-microbench.sh's results.jsonl: the packed-weight MMQ kernels against the Q4_K kernel.

Each line is one PackedMmqMicrobench reading: shape, mode, type, rep (the process), ms (median of the rounds in that
process) and device_bytes. Within each rep, a type's speed relative to Q4_K is Q4_K's ms over its own ms, so the
ratio is taken between kernels timed side by side in one process. Per shape, mode and type the score is the median
of those ratios over the reps, with their min and max:

  PASS   median >= THRESHOLD (0.85: within 15% of the Q4_K kernel's speed)
  MISS   median below it
  NOISY  the reps' ratios spread more than 15% of their median: re-run, not scored

For the GEMV modes (gemv, rows8), which read each weight byte once, the effective weight bandwidth (device bytes per
second, GB/s) is printed beside, and its ratio to Q4_K's: a kernel that reads more bytes per weight than Q4_K (Q8_0)
can be slower at the same bandwidth. Reported, not scored.

Usage: score-mmq-microbench.py RESULTS.jsonl [--threshold 0.85]   prints Markdown; exit 0 all PASS, 1 otherwise
       score-mmq-microbench.py --selftest
"""
import json
import statistics
import sys

REFERENCE = 'Q4_K'
MODES = ['gemv', 'rows8', 'gemm64', 'gemm512']
GEMV_MODES = {'gemv', 'rows8'}
DISPERSION = 0.15


def score(lines, threshold):
    """Returns (rows, verdicts): rows are dicts per shape, mode and non-reference type; verdicts per type."""
    ms = {}      # (shape, mode, type) -> {rep: ms}
    nbytes = {}  # (shape, type) -> device bytes
    for r in lines:
        ms.setdefault((r['shape'], r['mode'], r['type']), {})[r['rep']] = r['ms']
        nbytes[(r['shape'], r['type'])] = r['device_bytes']
    shapes = list(dict.fromkeys(k[0] for k in ms))
    types = [t for t in dict.fromkeys(k[2] for k in ms) if t != REFERENCE]
    rows, verdicts = [], {t: 'PASS' for t in types}
    for shape in shapes:
        for mode in MODES:
            ref = ms.get((shape, mode, REFERENCE))
            if not ref:
                continue
            for t in types:
                own = ms.get((shape, mode, t))
                if not own:
                    continue
                reps = sorted(set(ref) & set(own))
                ratios = [ref[k] / own[k] for k in reps]
                med = statistics.median(ratios)
                spread = (max(ratios) - min(ratios)) / med
                verdict = 'NOISY' if spread > DISPERSION else 'PASS' if med >= threshold else 'MISS'
                if verdict != 'PASS' and verdicts[t] != 'NOISY':
                    verdicts[t] = verdict
                row = {'shape': shape, 'mode': mode, 'type': t, 'reps': len(reps),
                       'ms': statistics.median(own[k] for k in reps),
                       'ref_ms': statistics.median(ref[k] for k in reps),
                       'ratio': med, 'min': min(ratios), 'max': max(ratios), 'spread': spread, 'verdict': verdict}
                if mode in GEMV_MODES:
                    gbps = nbytes[(shape, t)] / (row['ms'] * 1e-3) / 1e9
                    ref_gbps = nbytes[(shape, REFERENCE)] / (row['ref_ms'] * 1e-3) / 1e9
                    row['gbps'], row['gbps_ratio'] = gbps, gbps / ref_gbps
                rows.append(row)
    return rows, verdicts


def markdown(rows, verdicts, threshold):
    out = [f'Score: each kernel\'s speed relative to {REFERENCE} (Q4_K ms / its ms, per process), median of the '
           f'processes; PASS at >= {threshold:.2f}; NOISY when the processes spread more than '
           f'{DISPERSION:.0%} of the median.', '',
           '| Shape | Mode | Type | ms (median) | Q4_K ms | x Q4_K speed: median | min | max | Spread | Verdict '
           '| Weight GB/s (x Q4_K) |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        bw = f"{r['gbps']:.0f} ({r['gbps_ratio']:.2f})" if 'gbps' in r else ''
        out.append(f"| {r['shape']} | {r['mode']} | {r['type']} | {r['ms']:.4f} | {r['ref_ms']:.4f} | "
                   f"{r['ratio']:.3f} | {r['min']:.3f} | {r['max']:.3f} | {r['spread']:.1%} | {r['verdict']} | {bw} |")
    out += ['', '| Type | Verdict (every row) |', '|---|---|']
    out += [f'| {t} | {v} |' for t, v in verdicts.items()]
    return '\n'.join(out)


def selftest():
    def line(rep, mode, t, ms, b=1000):
        return {'shape': '8x256', 'mode': mode, 'type': t, 'rep': rep, 'ms': ms, 'device_bytes': b}
    data = []
    for rep, q4k in [(1, 1.0), (2, 1.1), (3, 0.9)]:
        for mode in MODES:
            data.append(line(rep, mode, 'Q4_K', q4k, 1000))
            data.append(line(rep, mode, 'FAST', q4k / 0.95, 1000))   # 0.95x every rep: PASS
            data.append(line(rep, mode, 'SLOW', q4k / 0.80, 2000))   # 0.80x: MISS
            data.append(line(rep, mode, 'WOBBLY', q4k / {1: 0.8, 2: 1.0, 3: 0.9}[rep]))  # 0.8 .. 1.0: NOISY
    rows, verdicts = score(data, 0.85)
    assert verdicts == {'FAST': 'PASS', 'SLOW': 'MISS', 'WOBBLY': 'NOISY'}, verdicts
    gemv = {r['type']: r for r in rows if r['mode'] == 'gemv'}
    assert abs(gemv['FAST']['ratio'] - 0.95) < 1e-9 and abs(gemv['SLOW']['min'] - 0.80) < 1e-9
    assert abs(gemv['SLOW']['gbps_ratio'] - 1.6) < 1e-9, gemv['SLOW']   # twice the bytes at 0.8x the speed
    assert 'gbps' not in next(r for r in rows if r['mode'] == 'gemm512')
    assert len(rows) == 3 * len(MODES)
    # a type missing in one mode is scored where present; the threshold is a parameter
    rows, verdicts = score([d for d in data if not (d['type'] == 'SLOW' and d['mode'] == 'gemv')], 0.75)
    assert verdicts['SLOW'] == 'PASS' and sum(r['type'] == 'SLOW' for r in rows) == len(MODES) - 1
    assert '| SLOW | PASS |' in markdown(rows, verdicts, 0.75)
    print('score-mmq-microbench selftest: ok')


def main(argv):
    if argv[1:] == ['--selftest']:
        selftest()
        return 0
    threshold = 0.85
    if len(argv) == 4 and argv[2] == '--threshold':
        threshold = float(argv[3])
    elif len(argv) != 2:
        print(__doc__.strip().splitlines()[-2], file=sys.stderr)
        return 2
    lines = [json.loads(s) for s in open(argv[1]) if s.strip()]
    rows, verdicts = score(lines, threshold)
    if not rows:
        print('no rows to score', file=sys.stderr)
        return 2
    print(markdown(rows, verdicts, threshold))
    return 0 if all(v == 'PASS' for v in verdicts.values()) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
