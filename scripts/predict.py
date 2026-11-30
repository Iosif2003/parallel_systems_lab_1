#!/usr/bin/env python3
"""scripts/predict.py -- Βήμα 12: πρόβλεψη των χρόνων του coPapersDBLP ΠΡΙΝ τον τρέξουμε.

    python3 scripts/predict.py      -> results/prediction_dblp.md και results/prediction_dblp.csv

Μοντέλο (ένα μέγεθος ανά φάση, γραμμένο από πριν, οδηγός §34):
    P          ∝ nnz           (DBLP χωρίς βάρη, όπως το Amazon: ομοιόμορφες γραμμές + συμμετρικοποίηση)
    attr       ∝ nnz           (ένα πέρασμα στις ακμές)
    tree       ∝ n             (σταθερό πλέγμα: ένα πέρασμα στα σημεία)
    cm         ∝ 4^L κελιά     (όλα τα κελιά όλων των επιπέδων)
    walk       ∝ n log n       (κάθε σημείο ~log n κελιά)
Βάση: οι ΜΕΤΡΗΜΕΝΟΙ χρόνοι του com-Amazon για την ίδια εκδοχή και τα ίδια νήματα,
επί τον λόγο DBLP / Amazon του μεγέθους. Ο k49 δίνει έναν έλεγχο συνέπειας (k49 -> Amazon).
Χρησιμοποιεί ΜΟΝΟ τα results/timings.csv του k49 και του Amazon.
"""
import csv
import math
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')
PHASES = ['P', 'attr', 'tree', 'cm', 'walk']

# Τα μεγέθη του DBLP είναι γνωστά από την εκφώνηση / το αρχείο του γράφου (όχι από εκτέλεση):
DBLP = {'n': 540486, 'nnz': 30491458}


def depth(n):  # το ίδιο με το qt_default_depth του src/quadtree.c
    return max(1, min(11, round(math.log(n / 4) / math.log(4))))


def size(ph, n, nnz, L):
    return {'P': nnz, 'attr': nnz, 'tree': n, 'cm': 4 ** L, 'walk': n * math.log(n)}[ph]


def main():
    with open(os.path.join(RES, 'timings.csv')) as f:
        rows = list(csv.DictReader(f))
    # ΜΟΝΟ k49 και Amazon: οι γραμμές του DBLP αγνοούνται, οπότε το script βγάζει την ίδια
    # πρόβλεψη και αφού μετρηθεί ο DBLP (όποιος θέλει, την ξαναβγάζει και την ελέγχει).
    rows = [r for r in rows if r['graph'] in ('k49_norm_10NN', 'com-Amazon')]
    last = {}
    for r in rows:  # αν μια μέτρηση ξανάγινε, κρατάμε την τελευταία
        last[(r['graph'], r['version'], int(r['threads']))] = r
    amz = {k[1:]: v for k, v in last.items() if k[0] == 'com-Amazon'}
    k49 = {k[1:]: v for k, v in last.items() if k[0] == 'k49_norm_10NN'}

    a = next(iter(amz.values()))
    na, nnza, La = int(a['n']), int(a['nnz']), int(a['L'])
    Ld = depth(DBLP['n'])
    ratio = {ph: size(ph, DBLP['n'], DBLP['nnz'], Ld) / size(ph, na, nnza, La) for ph in PHASES}

    out = []
    for (v, p), r in sorted(amz.items(), key=lambda x: (x[0][0] != 'seq', x[0][0], x[0][1])):
        pred = {ph: float(r[ph]) * ratio[ph] for ph in PHASES}
        out.append((v, p, pred, sum(pred.values())))

    with open(os.path.join(RES, 'prediction_dblp.csv'), 'w') as f:
        f.write('version,threads,' + ','.join(PHASES) + ',total\n')
        for v, p, pred, tot in out:
            f.write(f'{v},{p},' + ','.join(f'{pred[ph]:.6f}' for ph in PHASES) + f',{tot:.6f}\n')

    L = ['# Πρόβλεψη χρόνων για το coPapersDBLP (πριν την εκτέλεση)', '',
         'Μοντέλο: P, attr ∝ nnz · tree ∝ n · cm ∝ 4^L · walk ∝ n log n (οδηγός §34).',
         'Βάση: μετρημένοι χρόνοι του com-Amazon (ίδια εκδοχή, ίδια νήματα) × λόγος μεγέθους DBLP/Amazon.',
         f'Μεγέθη: Amazon n = {na}, nnz = {nnza}, L = {La} · DBLP n = {DBLP["n"]}, nnz = {DBLP["nnz"]}, L = {Ld}.', '',
         '| φάση | μέγεθος | λόγος DBLP/Amazon | έλεγχος: μετρημένος λόγος Amazon/k49 (seq) vs μοντέλο |',
         '|---|---|---|---|']
    kseq, aseq = k49.get(('seq', 1)), amz.get(('seq', 1))
    for ph, what in zip(PHASES, ['nnz', 'nnz', 'n', '4^L', 'n log n']):
        chk = ''
        if kseq and aseq and float(kseq[ph]) > 0:
            kn, knnz, kL = int(kseq['n']), int(kseq['nnz']), int(kseq['L'])
            model = size(ph, na, nnza, La) / size(ph, kn, knnz, kL)
            chk = f'{float(aseq[ph]) / float(kseq[ph]):.2f} vs {model:.2f}'
            if ph == 'P':
                chk += ' (ο k49 έχει βάρη/διχοτόμηση: δεν συγκρίνεται)'
        L.append(f'| {ph} | {what} | {ratio[ph]:.2f} | {chk} |')
    L += ['', '| εκδοχή | p | P | attr | tree | cm | walk | σύνολο (s) |', '|---|---|---|---|---|---|---|---|']
    for v, p, pred, tot in out:
        L.append(f'| {v} | {p} | ' + ' | '.join(f'{pred[ph]:.4f}' for ph in PHASES) + f' | **{tot:.4f}** |')
    with open(os.path.join(RES, 'prediction_dblp.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def compare():
    """Αν έχει μετρηθεί ο DBLP: πρόβλεψη vs μέτρηση ανά φάση -> results/prediction_vs_measured.md"""
    with open(os.path.join(RES, 'timings.csv')) as f:
        meas = {}
        for r in csv.DictReader(f):
            if r['graph'] == 'coPapersDBLP':
                meas[(r['version'], int(r['threads']))] = r
    if not meas:
        return
    with open(os.path.join(RES, 'prediction_dblp.csv')) as f:
        pred = {(r['version'], int(r['threads'])): r for r in csv.DictReader(f)}
    L = ['# coPapersDBLP: πρόβλεψη vs μέτρηση', '',
         'λόγος = μέτρηση / πρόβλεψη (1 = ακριβώς· > 1 = πιο αργό από την πρόβλεψη)', '',
         '| εκδοχή | p | φάση | πρόβλεψη (s) | μέτρηση (s) | λόγος |', '|---|---|---|---|---|---|']
    for key in sorted(pred, key=lambda k: (k[0] != 'seq', k[0], k[1])):
        if key not in meas or key[1] not in (1, 4, 8):
            continue
        for ph in PHASES + ['total']:
            a, b = float(pred[key][ph]), float(meas[key][ph])
            L.append(f'| {key[0]} | {key[1]} | {ph} | {a:.4f} | {b:.4f} | {b / a:.2f} |')
    with open(os.path.join(RES, 'prediction_vs_measured.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
    compare()
