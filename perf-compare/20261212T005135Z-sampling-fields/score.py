# Scores the four-model A/B: median over rounds of each run's median; ratios B/A; dispersion per side.
import json, statistics as st, sys
import os; S = os.environ['AB_DIR'] + '/ab4'
MODELS = [('tinyllama-1.1b', 'TinyLlama 1.1B Q4_K_M'), ('qwen2.5-3b', 'Qwen2.5-3B Q4_K_M'),
          ('phi-3.5-mini', 'Phi-3.5-mini Q4_K_M')]
R = {'pp': 'prefill t/s', 'tg': 'generation t/s', 'alloc': 'generation allocation per token in recording',
     'gc': 'generation GC pause in token span'}
def med(side, rnd, m, key):
    r = json.load(open(f'{S}/{side}{rnd}/{m}/report.json'))
    return st.median([x for x in r['readings'] if x['name'] == R[key]][0]['values'])
rows, tsv, ok = [], ['model\tside\tround\tpp\ttg\talloc_per_token\tgc_ms'], True
for m, title in MODELS:
    v = {s: {k: [med(s, i, m, k) for i in (1, 2, 3)] for k in R} for s in 'AB'}
    for s in 'AB':
        for i in range(3):
            tsv.append('\t'.join([m, s, str(i + 1)] + ['%.4f' % v[s][k][i] for k in R]))
    M = {s: {k: st.median(v[s][k]) for k in R} for s in 'AB'}
    pp, tg, al = (M['B'][k] / M['A'][k] for k in ('pp', 'tg', 'alloc'))
    spread = max((max(v[s][k]) - min(v[s][k])) / st.median(v[s][k]) * 100 for s in 'AB' for k in ('pp', 'tg'))
    gc_ok = M['B']['gc'] <= max(1.25 * M['A']['gc'], 5.0)
    p = pp >= 0.95 and tg >= 0.98 and al <= 1.10 and gc_ok and spread <= 15
    ok &= p
    rows.append(f"| {title} | {M['A']['pp']:.2f} | {M['B']['pp']:.2f} | **{pp:.3f}** | {M['A']['tg']:.2f} | {M['B']['tg']:.2f} | "
                f"**{tg:.3f}** | {M['A']['alloc']/1024:,.0f} KiB | {M['B']['alloc']/1024:,.0f} KiB | **{al:.3f}** | "
                f"{M['A']['gc']:.2f} / {M['B']['gc']:.2f} | {spread:.1f}% | {'PASS' if p else 'FAIL'} |")
open(f'{S}/results.tsv', 'w').write('\n'.join(tsv) + '\n')
print('\n'.join(rows)); print('VERDICT', 'PASS' if ok else 'FAIL')
