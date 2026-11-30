#!/usr/bin/env python3
"""scripts/plots.py -- τα γραφήματα της αναφοράς από τα ωμά δεδομένα του results/.

    python3 scripts/plots.py        -> results/plots/*.svg

Χωρίς εξωτερικές βιβλιοθήκες (καθαρή Python, SVG με το χέρι), ώστε να τρέχει παντού.
Διαβάζει results/timings.csv, depth.csv, direct.csv, crossover.csv (γράφονται από scripts/measure.sh).
"""
import csv
import math
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'plots')
PHASES = ['P', 'attr', 'tree', 'cm', 'walk']
PHASE_GR = {'P': 'P', 'attr': 'έλξη', 'tree': 'δέντρο', 'cm': 'κέντρα', 'walk': 'διάσχιση'}
MODEL_GR = {'omp': 'OpenMP', 'pthreads': 'Pthreads', 'cilk': 'OpenCilk'}
SHORT = {'k49_norm_10NN': 'k49', 'com-Amazon': 'Amazon', 'coPapersDBLP': 'DBLP'}
INK = ['#1b1b1b', '#9a3324', '#3e5f7d', '#8a8a8a', '#b5852b']   # μελάνι, τούβλο, σχιστόλιθος, γκρι, ώχρα
FONT = 'Charter, Georgia, serif'


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ['threads', 'n', 'nnz', 'L', 'reps', 'm']:
            if k in r:
                r[k] = int(r[k])
        for k in PHASES + ['total', 'direct', 'theta', 't_bh', 't_direct']:
            if k in r:
                r[k] = float(r[k])
    return rows


def last(rows, **key):
    """Η τελευταία γραμμή που ταιριάζει (αν μια μέτρηση ξανάγινε, κρατάμε την πιο πρόσφατη)."""
    hit = [r for r in rows if all(r[k] == v for k, v in key.items())]
    return hit[-1] if hit else None


def marker(shape, x, y, color):
    s = 3.2
    if shape == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{s}" fill="{color}"/>'
    if shape == 1:
        return (f'<rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s}" height="{2 * s}" fill="white" '
                f'stroke="{color}" stroke-width="1.3"/>')
    if shape == 2:
        return (f'<path d="M{x:.1f},{y - s - 0.6:.1f} L{x + s + 0.6:.1f},{y + s:.1f} '
                f'L{x - s - 0.6:.1f},{y + s:.1f} Z" fill="{color}"/>')
    if shape == 3:
        return (f'<path d="M{x:.1f},{y - s - 0.8:.1f} L{x + s + 0.8:.1f},{y:.1f} L{x:.1f},{y + s + 0.8:.1f} '
                f'L{x - s - 0.8:.1f},{y:.1f} Z" fill="white" stroke="{color}" stroke-width="1.3"/>')
    return (f'<path d="M{x - s:.1f},{y - s:.1f} L{x + s:.1f},{y + s:.1f} M{x - s:.1f},{y + s:.1f} '
            f'L{x + s:.1f},{y - s:.1f}" stroke="{color}" stroke-width="1.5"/>')


def chart(series, xlabel, ylabel, logy=False, w=420, h=240, ideal=None, xfmt=None, mr=112):
    """series: λίστα από (όνομα, [(x, y), ...]). Επιστρέφει κείμενο SVG (χωρίς τίτλο: τον λέει η λεζάντα)."""
    ml, mt, mb = 48, 12, 40
    pts = [p for _, s in series for p in s if p[1] > 0 or not logy]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    if ideal:
        ys += [ideal(x) for x in (x0, x1)]
    if logy:
        y0, y1 = math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys)))
        fy = lambda y: mt + (h - mt - mb) * (1 - (math.log10(y) - y0) / max(y1 - y0, 1e-9))
        yt = [10 ** e for e in range(y0, y1 + 1)]
        ylab = lambda v: f'10<tspan dy="-5" font-size="8">{int(round(math.log10(v)))}</tspan>'
    else:
        y0, y1 = 0, max(ys) * 1.06
        fy = lambda y: mt + (h - mt - mb) * (1 - (y - y0) / (y1 - y0))
        step = 1
        while y1 / step > 6:
            step *= 2
        yt = [k * step for k in range(int(y1 / step) + 1)]
        ylab = lambda v: f'{v:g}'
    fx = lambda x: ml + (w - ml - mr) * (x - x0) / max(x1 - x0, 1e-9)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="{FONT}" font-size="10.5" fill="#1b1b1b">',
         f'<rect width="{w}" height="{h}" fill="white"/>']
    for v in yt:
        y = fy(v)
        s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#ececec" stroke-width="0.8"/>')
        s.append(f'<line x1="{ml - 3}" y1="{y:.1f}" x2="{ml}" y2="{y:.1f}" stroke="#1b1b1b" stroke-width="0.8"/>')
        s.append(f'<text x="{ml - 6}" y="{y + 3.5:.1f}" text-anchor="end">{ylab(v)}</text>')
    prev = -1e9
    for x in sorted(set(xs)):
        if fx(x) - prev < 34:
            continue
        prev = fx(x)
        s.append(f'<line x1="{fx(x):.1f}" y1="{h - mb}" x2="{fx(x):.1f}" y2="{h - mb + 3}" '
                 f'stroke="#1b1b1b" stroke-width="0.8"/>')
        s.append(f'<text x="{fx(x):.1f}" y="{h - mb + 14}" text-anchor="middle">'
                 f'{xfmt(x) if xfmt else f"{x:g}"}</text>')
    s.append(f'<path d="M{ml},{mt} V{h - mb} H{w - mr}" fill="none" stroke="#1b1b1b" stroke-width="0.9"/>')
    s.append(f'<text x="{(ml + w - mr) / 2}" y="{h - 7}" text-anchor="middle" font-style="italic">{xlabel}</text>')
    s.append(f'<text x="12" y="{(mt + h - mb) / 2}" text-anchor="middle" font-style="italic" '
             f'transform="rotate(-90 12 {(mt + h - mb) / 2})">{ylabel}</text>')
    if ideal:
        s.append(f'<line x1="{fx(x0):.1f}" y1="{fy(ideal(x0)):.1f}" x2="{fx(x1):.1f}" y2="{fy(ideal(x1)):.1f}" '
                 f'stroke="#9a9a9a" stroke-width="0.9" stroke-dasharray="3 3"/>')
    for k, (name, pts_) in enumerate(series):
        color = INK[k % len(INK)]
        pts_ = [p for p in pts_ if p[1] > 0 or not logy]
        if not pts_:
            continue
        d = ' '.join(f'{fx(x):.1f},{fy(y):.1f}' for x, y in pts_)
        s.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="1.4"/>')
        for x, y in pts_:
            s.append(marker(k % 5, fx(x), fy(y), color))
    names = [n for n, _ in series] + (['ιδανική (= p)'] if ideal else [])
    for k, name in enumerate(names):
        lx, ly = w - mr + 10, mt + 12 + 15 * k
        if ideal and k == len(names) - 1:
            s.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="#9a9a9a" '
                     f'stroke-dasharray="3 3"/>')
        else:
            color = INK[k % len(INK)]
            s.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="1.4"/>')
            s.append(marker(k % 5, lx + 9, ly - 4, color))
        s.append(f'<text x="{lx + 24}" y="{ly}">{name}</text>')
    s.append('</svg>')
    return '\n'.join(s)


def save(name, svg):
    if svg:
        with open(os.path.join(OUT, name), 'w') as f:
            f.write(svg)
        print('wrote results/plots/' + name)


def main():
    os.makedirs(OUT, exist_ok=True)
    T = read('timings.csv')
    graphs = [g for g in SHORT if any(r['graph'] == g for r in T)]
    versions = [v for v in ['omp', 'pthreads', 'cilk'] if any(r['version'] == v for r in T)]

    for g in graphs:
        seq = last(T, graph=g, version='seq', threads=1)
        if not seq:
            continue
        ps = sorted({r['threads'] for r in T if r['graph'] == g and r['version'] != 'seq'})
        # (1) επιτάχυνση του συνόλου ως προς τη σειριακή, ανά μοντέλο
        series = [(MODEL_GR[v], [(p, seq['total'] / r['total']) for p in ps
                                 if (r := last(T, graph=g, version=v, threads=p))]) for v in versions]
        save(f'speedup_{SHORT[g]}.svg', chart(series, 'νήματα p', 'επιτάχυνση', ideal=lambda x: x))
        # (2) χρόνος κάθε φάσης ως προς p (OpenMP), λογαριθμικά
        series = [(PHASE_GR[ph], [(p, r[ph]) for p in ps if (r := last(T, graph=g, version='omp', threads=p))])
                  for ph in PHASES]
        save(f'phases_{SHORT[g]}.svg', chart(series, 'νήματα p', 'χρόνος (s)', logy=True))
        # (3) επιτάχυνση ΑΝΑ ΦΑΣΗ (OpenMP)
        series = [(PHASE_GR[ph], [(p, seq[ph] / r[ph]) for p in ps
                                  if (r := last(T, graph=g, version='omp', threads=p)) and r[ph] > 0])
                  for ph in PHASES]
        save(f'phase_speedup_{SHORT[g]}.svg', chart(series, 'νήματα p', 'επιτάχυνση', ideal=lambda x: x))

    # (4) βάθος quadtree: δέντρο + κέντρα + διαδρομή ως προς L
    D = read('depth.csv')
    series = []
    for g in [g for g in SHORT if any(r['graph'] == g for r in D)]:
        Ls = sorted({r['L'] for r in D if r['graph'] == g})
        series.append((SHORT[g], [(L, r['tree'] + r['cm'] + r['walk']) for L in Ls
                                  if (r := last(D, graph=g, L=L))]))
    save('depth.svg', chart(series, 'βάθος L', 'χρόνος Barnes–Hut (s)', logy=True))

    # (5) απευθείας άπωση στον k49 ως προς p, μαζί με το Barnes-Hut
    R = read('direct.csv')
    if R:
        ps = sorted({r['threads'] for r in R})
        save('direct_k49.svg', chart(
            [('απευθείας O(n²)', [(p, last(R, threads=p)['direct']) for p in ps]),
             ('Barnes–Hut', [(p, (r := last(R, threads=p))['tree'] + r['cm'] + r['walk']) for p in ps])],
            'νήματα p', 'χρόνος (s)', logy=True))

    # (6) πάνω από ποιο m κερδίζει το Barnes-Hut (σημεία του k49), 1 νήμα και 8 νήματα (OpenMP)
    C = read('crossover.csv')
    if C:
        series = []
        for v, lab in [('seq', '1 νήμα'), ('omp', '8 νήματα')]:
            rows = [r for r in C if r['version'] == v]
            if rows:
                series.append((f'απευθ., {lab}', [(math.log2(r['m']), r['t_direct']) for r in rows]))
                series.append((f'B–H, {lab}', [(math.log2(r['m']), r['t_bh']) for r in rows]))
        save('crossover.svg', chart(series, 'πλήθος σημείων m', 'χρόνος (s)', logy=True, w=440, mr=132,
                                    xfmt=lambda x: (f'{round(2 ** x)}' if 2 ** x < 1000 else f'{2 ** x / 1000:.1f}k')))


if __name__ == '__main__':
    main()
