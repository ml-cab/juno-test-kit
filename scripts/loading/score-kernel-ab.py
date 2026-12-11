#!/usr/bin/env python3
"""Score kernel-ab.sh's results.jsonl: per bench, shape or type, batch and variant, the median over rounds of each
side's median ms/call, and B/A. Threshold: B/A <= 1.05 for the production variants. A row whose repetitions (all
rounds, one side) spread more than 15% of their median is NOISY and not scored. Prints a Markdown table."""
import json
import statistics
import sys

THRESHOLD = 1.05
PRODUCTION = {'gemm', 'decode-batch', 'single-calls', 'a-float-ws', 'a-float-per-row', 'd-int-gemm'}

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
groups = {}
for r in rows:
    key = (r['bench'], r.get('shape') or r.get('type') or '', r.get('batch', ''), r['variant'])
    side = groups.setdefault(key, {'A': [], 'B': [], 'Areps': [], 'Breps': []})
    side[r['side']].append(r['median_ms'])
    side[r['side'] + 'reps'].extend(r.get('ms') or r.get('ms_per_call') or [])

def spread(v):
    m = statistics.median(v)
    return (max(v) - min(v)) / m if v and m else 0.0

print('| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |')
print('|---|---|---|---|---|---|---|---|---|')
fails = noisy = scored = 0
for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
    g = groups[key]
    if not g['A'] or not g['B']:
        continue
    a, b = statistics.median(g['A']), statistics.median(g['B'])
    sa, sb = spread(g['Areps']), spread(g['Breps'])
    ratio = b / a
    gated = key[0] == 'float-path' or key[3] in PRODUCTION
    if not gated:
        verdict = 'reported'
    elif max(sa, sb) > 0.15:
        verdict = 'NOISY'
        noisy += 1
    else:
        scored += 1
        verdict = 'PASS' if ratio <= THRESHOLD else 'FAIL'
        fails += verdict == 'FAIL'
    print(f'| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {a:.3f} | {b:.3f} | {ratio:.3f} | {sa:.0%} / {sb:.0%} | {verdict} |')
print()
print(f'scored {scored}, failed {fails}, noisy {noisy} (threshold B/A <= {THRESHOLD}; spread > 15% is NOISY)')
sys.exit(1 if fails else 0)
