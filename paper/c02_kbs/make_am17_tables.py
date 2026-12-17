"""Writes sections/am17_tables.tex (supplement S12 tables) from runs/C02-am17/am17.json and am17_figure.csv, with the AM-16
first run (runs/C02-am16_asrun_superseded_F1/am16.json) and plan-conforming run (runs/C02-am16/am16.json) for the comparison table.
Run from the project root:
  C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -I paper/c02_kbs/make_am17_tables.py"""
import csv
import json

BS = chr(92)
EOL = BS + BS
a = json.load(open('runs/C02-am17/am17.json'))
r16 = json.load(open('runs/C02-am16/am16.json'))
s16 = json.load(open('runs/C02-am16_asrun_superseded_F1/am16.json'))
fig = {r['table']: r for r in csv.DictReader(open('runs/C02-am17/am17_figure.csv'))}
pt, e = a['per_table'], a['estimands']
RERUN = {'196', '982', '46929', '46950'}


def f3(x):
    return '--' if x in (None, '') else f'{float(x):.3f}'


def sg(x):
    return '--' if x is None else f'{x:+.3f}'.replace('-', '$-$')


def pc(x):
    return '--' if x is None else f'{100 * x:+.1f}'.replace('-', '$-$')


def lab(t):
    return t + ('$^\\dagger$' if t in RERUN else '')


o = []
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16/AM-17: violation pair rate (VPR) per table, 14 tier-A tables. TabPFN-3.5 is the signed H1 value (arm A1); '
         'TabICLv2 is arm A13 (8 estimators; A1 uses 2). $d$ is TabICLv2 minus TabPFN-3.5 (G-2). Residual VPR is that of the repaired TabICLv2 '
         'arms (G-3), read at all three seeds on the four single-feature tables only; PAVA is isotonic projection on the grid, sort is monotone '
         'rearrangement and A15 is prediction rule reshaping. A dagger marks the four tables rerun in AM-17 with the corrected neighbour set. '
         'Dashes mark a value that the frozen design does not provide.}' + BS + 'label{tab:am16:vpr}')
o.append(BS + 'begin{tabular}{lrrrrrr}' + BS + 'toprule')
o.append('Table & TabPFN-3.5 & TabICLv2 & $d$ & PAVA & Sort & A15' + EOL + BS + 'midrule')
for t in a['table_set']:
    o.append(f"{lab(t)} & {f3(fig[t]['tabpfn35_vpr'])} & {f3(pt['A13'][t])} & {sg(e['G2']['per_table'].get(t))} & "
             f"{f3(pt['A13r_pava'].get(t))} & {f3(pt['A13r_sort'].get(t))} & {f3(pt['A13r_a15'].get(t))}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

g4 = e['G4']
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16/AM-17: change in loss from the repair of TabICLv2 (G-4), in per cent of the unrepaired loss, ratio of seed means, '
         'on the 4 single-feature tables only (the four AM-17 rerun tables are not part of this table). The median hides table 1510, whose unrepaired loss is small.}'
         + BS + 'label{tab:am16:loss}')
o.append(BS + 'begin{tabular}{lrrr}' + BS + 'toprule')
o.append('Table & PAVA & Sort & A15' + EOL + BS + 'midrule')
for t in g4['A13r_pava']['per_table']:
    o.append(f"{t} & {pc(g4['A13r_pava']['per_table'][t])} & {pc(g4['A13r_sort']['per_table'][t])} & "
             f"{pc(g4['A13r_a15']['per_table'][t])}" + EOL)
o.append(BS + 'midrule')
o.append(f"Median & {pc(g4['A13r_pava']['median'])} & {pc(g4['A13r_sort']['median'])} & {pc(g4['A13r_a15']['median'])}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

g1, g2 = e['G1'], e['G2']
q1, q2 = r16['estimands']['G1'], r16['estimands']['G2']
f1, f2 = s16['estimands']['G1'], s16['estimands']['G2']


def row(g1, g2):
    return (f"{g1['k']} of {g1['n']}", f"{g1['hl']:.3f} [{g1['interval']['lo']:.3f}, {g1['interval']['hi']:.3f}]",
            f"{g2['above']} / {g2['below']}, {g2['n2']}", sg(g2['median']))


c = [row(f1, f2), row(q1, q2), row(g1, g2)]
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16/AM-17: the three runs side by side. The AM-16 first run dropped table 42192 under a cell rule stricter than the '
         'one of H1 (fix 2); it is superseded and is not a result. G-1: tables above 0.05 of $n$, median per-table VPR with its exact 95\\% interval over '
         'the tables. G-2: tables where TabICLv2 is above and below TabPFN-3.5, $n_2$, and the median difference.}' + BS + 'label{tab:am16:runs}')
o.append(BS + 'setlength' + BS + 'tabcolsep{4pt}' + BS + 'begin{tabular}{lccc}' + BS + 'toprule')  # S36 F31
o.append('Quantity & ' + BS + 'shortstack{AM-16 first run' + EOL + '(superseded)} & ' + BS + 'shortstack{AM-16' + EOL + 'plan-conforming} & AM-17' + EOL + BS + 'midrule')  # S36 F31: two-line headers
o.append('Tables & ' + f"{f1['n']} & {q1['n']} & {g1['n']}" + EOL)
for i, name in enumerate(['G-1 above 0.05 of $n$', 'G-1 median [exact interval]', 'G-2 above / below, $n_2$', 'G-2 median difference']):
    o.append(f"{name} & {c[0][i]} & {c[1][i]} & {c[2][i]}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

g5 = a['G5']
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-17 (G-5): TabICLv2 VPR on the four tables rerun with the corrected neighbour set, beside the pre-correction value from the '
         'main run. The pre-correction values are superseded and enter no pooled statistic (G-1, G-2 and the medians use the corrected values only).}'
         + BS + 'label{tab:am17:g5}')
o.append(BS + 'begin{tabular}{lrrr}' + BS + 'toprule')
o.append('Table & Corrected (AM-17) & Pre-correction, superseded & Above 0.05 (corrected)' + EOL + BS + 'midrule')
for t in g5['corrected']:
    o.append(f"{t} & {f3(g5['corrected'][t])} & {f3(g5['pre_correction_superseded'][t])} & "
             f"{'yes' if g5['corrected'][t] > 0.05 else 'no'}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')
open('paper/c02_kbs/sections/am17_tables.tex', 'w').write('\n'.join(o) + '\n')
print('ok', len(a['table_set']), 'crossings', g5['crossings'])
