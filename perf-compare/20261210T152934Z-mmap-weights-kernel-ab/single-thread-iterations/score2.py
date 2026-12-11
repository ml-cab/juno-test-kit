import sys, statistics as st, collections
# lines: "<side> <round> | <shape> | <batch> | <variant> | <median ms> | ..."
d = collections.defaultdict(list)
for line in open(sys.argv[1]):
    p = [x.strip() for x in line.split('|')]
    side, rnd = p[0].split()
    d[(p[1], int(p[2]), p[3], side)].append(float(p[4]))
sides = sorted({k[3] for k in d})
others = [s for s in sides if s != 'A']
keys = sorted({k[:3] for k in d}, key=lambda k: (k[0], k[1], k[2]))
print('| Shape | Batch | Variant | A ms | ' + ' | '.join(f'{s}/A' for s in others) + ' | spread A / ' + ' / '.join(others) + ' |')
print('|---|---|---|---|' + '---|' * len(others) + '---|')
for k in keys:
    a = d[k + ('A',)]
    ma = st.median(a)
    sp = lambda v: f'{(max(v) - min(v)) / st.median(v) * 100:.0f}%'
    row = [k[0], str(k[1]), k[2], f'{ma:.3f}'] + [f'{st.median(d[k + (s,)]) / ma:.3f}' for s in others]
    row.append(' / '.join(sp(d[k + (s,)]) for s in sides))
    print('| ' + ' | '.join(row) + ' |')
