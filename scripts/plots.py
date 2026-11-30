#!/usr/bin/env python3
"""scripts/plots.py -- τα γραφήματα της αναφοράς από τα ωμά δεδομένα του results/.

    python3 scripts/plots.py        -> results/plots/*.svg

Χωρίς εξωτερικές βιβλιοθήκες (καθαρή Python, SVG με το χέρι), ώστε να τρέχει παντού.
Διαβάζει results/timings.csv, results/depth.csv, results/direct.csv (γράφονται από scripts/measure.sh).
"""
import csv
import math
import os
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'plots')
PHASES = ['P', 'attr', 'tree', 'cm', 'walk']
COLORS = {'omp': '#2a6fdb', 'pthreads': '#d9822b', 'cilk': '#2b9a66', 'seq': '#555555',
          'P': '#2a6fdb', 'attr': '#d9822b', 'tree': '#8e44ad', 'cm': '#c0392b', 'walk': '#2b9a66',
          'k49_norm_10NN': '#2a6fdb', 'com-Amazon': '#d9822b', 'coPapersDBLP': '#2b9a66'}
SHORT = {'k49_norm_10NN': 'k49', 'com-Amazon': 'Amazon', 'coPapersDBLP': 'DBLP'}


def read(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ['threads', 'n', 'nnz', 'L', 'reps']:
            r[k] = int(r[k])
        for k in PHASES + ['total', 'direct', 'theta']:
            r[k] = float(r[k])
    return rows


def last(rows, **key):
    """Η τελευταία γραμμή που ταιριάζει (αν μια μέτρηση ξανάγινε, κρατάμε την πιο πρόσφατη)."""
    hit = [r for r in rows if all(r[k] == v for k, v in key.items())]
    return hit[-1] if hit else None


def chart(series, title, xlabel, ylabel, logy=False, w=460, h=300, ideal=None, mr=120, xfmt=None):
    """series: λίστα από (όνομα, χρώμα, [(x, y), ...]). Επιστρέφει κείμενο SVG."""
    ml, mt, mb = 56, 30, 42
    pts = [p for _, _, s in series for p in s if p[1] > 0 or not logy]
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
        ylab = lambda v: f'{v:g}'
    else:
        y0, y1 = 0, max(ys) * 1.08
        fy = lambda y: mt + (h - mt - mb) * (1 - (y - y0) / (y1 - y0))
        step = 10 ** math.floor(math.log10(y1 / 5)) if y1 > 0 else 1
        while y1 / step > 7:
            step *= 2
        yt = [k * step for k in range(int(y1 / step) + 1)]
        ylab = lambda v: f'{v:g}'
    fx = lambda x: ml + (w - ml - mr) * (x - x0) / max(x1 - x0, 1e-9)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
         f'font-family="Helvetica, Arial, sans-serif" font-size="11">',
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<text x="{ml}" y="18" font-size="12" font-weight="bold">{title}</text>']
    for v in yt:
        y = fy(v)
        s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        s.append(f'<text x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end">{ylab(v)}</text>')
    prev = -1e9
    for x in sorted(set(xs)):               # ετικέτες άξονα x, χωρίς να πέφτουν η μία πάνω στην άλλη
        if fx(x) - prev < 34:
            continue
        prev = fx(x)
        s.append(f'<text x="{fx(x):.1f}" y="{h - mb + 15}" text-anchor="middle">{xfmt(x) if xfmt else f"{x:g}"}</text>')
    s.append(f'<line x1="{ml}" y1="{h - mb}" x2="{w - mr}" y2="{h - mb}" stroke="#333"/>')
    s.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" stroke="#333"/>')
    s.append(f'<text x="{(ml + w - mr) / 2}" y="{h - 8}" text-anchor="middle">{xlabel}</text>')
    s.append(f'<text x="14" y="{(mt + h - mb) / 2}" text-anchor="middle" '
             f'transform="rotate(-90 14 {(mt + h - mb) / 2})">{ylabel}</text>')
    if ideal:
        s.append(f'<line x1="{fx(x0):.1f}" y1="{fy(ideal(x0)):.1f}" x2="{fx(x1):.1f}" '
                 f'y2="{fy(ideal(x1)):.1f}" stroke="#999" stroke-dasharray="4 3"/>')
        ly = mt + 14 + 16 * len(series)     # το «ideal» μπαίνει στο υπόμνημα, κάτω από τις σειρές
        s.append(f'<line x1="{w - mr + 8}" y1="{ly - 4}" x2="{w - mr + 26}" y2="{ly - 4}" '
                 f'stroke="#999" stroke-dasharray="4 3"/>')
        s.append(f'<text x="{w - mr + 30}" y="{ly}" fill="#777">ideal (= p)</text>')
    for k, (name, color, pts_) in enumerate(series):
        pts_ = [p for p in pts_ if p[1] > 0 or not logy]
        if not pts_:
            continue
        d = ' '.join(f'{fx(x):.1f},{fy(y):.1f}' for x, y in pts_)
        s.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x, y in pts_:
            s.append(f'<circle cx="{fx(x):.1f}" cy="{fy(y):.1f}" r="2.6" fill="{color}"/>')
        ly = mt + 14 + 16 * k
        s.append(f'<line x1="{w - mr + 8}" y1="{ly - 4}" x2="{w - mr + 26}" y2="{ly - 4}" '
                 f'stroke="{color}" stroke-width="2"/>')
        s.append(f'<text x="{w - mr + 30}" y="{ly}">{name}</text>')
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
        series = []
        for v in versions:
            pts = [(p, seq['total'] / r['total']) for p in ps if (r := last(T, graph=g, version=v, threads=p))]
            series.append((v, COLORS[v], pts))
        save(f'speedup_{SHORT[g]}.svg', chart(series, f'{SHORT[g]}: speedup of the gradient (vs sequential)',
                                              'threads p', 'speedup', ideal=lambda x: x))
        # (2) χρόνος κάθε φάσης ως προς p (OpenMP), λογαριθμικός άξονας
        series = []
        for ph in PHASES:
            pts = [(p, r[ph]) for p in ps if (r := last(T, graph=g, version='omp', threads=p))]
            series.append((ph, COLORS[ph], pts))
        save(f'phases_{SHORT[g]}.svg', chart(series, f'{SHORT[g]}: time per phase (OpenMP)', 'threads p',
                                             'seconds (log)', logy=True))
        # (3) επιτάχυνση ΑΝΑ ΦΑΣΗ (OpenMP)
        series = []
        for ph in PHASES:
            pts = [(p, seq[ph] / r[ph]) for p in ps
                   if (r := last(T, graph=g, version='omp', threads=p)) and r[ph] > 0]
            series.append((ph, COLORS[ph], pts))
        save(f'phase_speedup_{SHORT[g]}.svg', chart(series, f'{SHORT[g]}: speedup per phase (OpenMP)',
                                                    'threads p', 'speedup', ideal=lambda x: x))

    # (4) βάθος quadtree: χρόνος διαδρομής + κατασκευής ως προς L
    D = read('depth.csv')
    series = []
    for g in [g for g in SHORT if any(r['graph'] == g for r in D)]:
        Ls = sorted({r['L'] for r in D if r['graph'] == g})
        pts = [(L, r['tree'] + r['cm'] + r['walk']) for L in Ls if (r := last(D, graph=g, L=L))]
        series.append((SHORT[g], COLORS[g], pts))
    save('depth.svg', chart(series, 'Barnes-Hut time (tree + cm + walk) vs depth L', 'depth L (leaves 2^L x 2^L)',
                            'seconds (log)', logy=True))

    # (6) πάνω από ποιο m κερδίζει το Barnes-Hut (σημεία του k49), σειριακή και OpenMP
    path = os.path.join(RES, 'crossover.csv')
    if os.path.exists(path):
        with open(path) as f:
            C = list(csv.DictReader(f))
        series = []
        for v, lab in [('seq', '1 thread'), ('omp', 'OpenMP')]:
            rows = [r for r in C if r['version'] == v]
            if not rows:
                continue
            p = rows[0]['threads']
            name = lab if v == 'seq' else f'{lab}, p={p}'
            series.append((f'direct, {name}', '#c0392b' if v == 'seq' else '#e8a09a',
                           [(int(r['m']), float(r['t_direct'])) for r in rows]))
            series.append((f'BH, {name}', '#2b9a66' if v == 'seq' else '#8fd3b3',
                           [(int(r['m']), float(r['t_bh'])) for r in rows]))
        # άξονας x λογαριθμικός: τα m διπλασιάζονται, οπότε τα δείχνουμε ως log2(m)
        series = [(n_, c_, [(math.log2(x), y) for x, y in pts]) for n_, c_, pts in series]
        save('crossover.svg', chart(series, 'k49 points: Barnes-Hut vs direct repulsion',
                                    'm = number of points (log scale)', 'seconds (log)', logy=True, w=600, mr=170,
                                    xfmt=lambda x: f'{round(2 ** x)}'))

    # (5) απευθείας άπωση στον k49 ως προς p, μαζί με το Barnes-Hut
    R = read('direct.csv')
    if R:
        ps = sorted({r['threads'] for r in R})
        dpts = [(p, last(R, threads=p)['direct']) for p in ps]
        bpts = [(p, (r := last(R, threads=p))['tree'] + r['cm'] + r['walk']) for p in ps]
        save('direct_k49.svg', chart([('direct O(n^2)', '#c0392b', dpts), ('Barnes-Hut', '#2b9a66', bpts)],
                                     'k49: direct vs Barnes-Hut repulsion (OpenMP)', 'threads p',
                                     'seconds (log)', logy=True))


if __name__ == '__main__':
    main()
