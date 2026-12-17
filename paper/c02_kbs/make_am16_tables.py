"""Writes sections/am16_tables.tex (supplement S12 tables) from runs/C02-am16/am16.json, runs/C02-am16/am16_figure.csv and the
superseded as-run file runs/C02-am16_asrun_superseded_F1/am16.json. Run from the project root:
  C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -I paper/c02_kbs/make_am16_tables.py"""
import csv
import json

BS = chr(92)
EOL = BS + BS
a = json.load(open('runs/C02-am16/am16.json'))
s = json.load(open('runs/C02-am16_asrun_superseded_F1/am16.json'))
fig = {r['table']: r for r in csv.DictReader(open('runs/C02-am16/am16_figure.csv'))}
pt, e = a['per_table'], a['estimands']


def f3(x):
    return '--' if x in (None, '') else f'{float(x):.3f}'


def sg(x):
    return '--' if x is None else f'{x:+.3f}'.replace('-', '$-$')


def pc(x):
    return '--' if x is None else f'{100 * x:+.1f}'.replace('-', '$-$')


o = []
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16: violation pair rate (VPR) per table. TabPFN-3.5 is the signed H1 value (arm A1); '
         'TabICLv2 is arm A13 (8 estimators; A1 uses 2). $d$ is TabICLv2 minus TabPFN-3.5 (G-2). Residual VPR is that of the repaired TabICLv2 '
         'arms (G-3), read at all three seeds on the four single-feature tables only; PAVA is isotonic projection on the grid, sort is monotone '
         'rearrangement and A15 is prediction rule reshaping. Dashes mark a value that the frozen design does not provide.}'
         + BS + 'label{tab:am16:vpr}')
o.append(BS + 'begin{tabular}{lrrrrrr}' + BS + 'toprule')
o.append('Table & TabPFN-3.5 & TabICLv2 & $d$ & PAVA & Sort & A15' + EOL + BS + 'midrule')
for t in a['table_set']:
    o.append(f"{t} & {f3(fig[t]['tabpfn35_vpr'])} & {f3(pt['A13'][t])} & {sg(e['G2']['per_table'].get(t))} & "
             f"{f3(pt['A13r_pava'].get(t))} & {f3(pt['A13r_sort'].get(t))} & {f3(pt['A13r_a15'].get(t))}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

g4 = e['G4']
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16: change in loss from the repair of TabICLv2 (G-4), in per cent of the unrepaired loss, ratio of seed means, '
         'on the four single-feature tables. The median hides table 1510, whose unrepaired loss is small.}' + BS + 'label{tab:am16:loss}')
o.append(BS + 'begin{tabular}{lrrr}' + BS + 'toprule')
o.append('Table & PAVA & Sort & A15' + EOL + BS + 'midrule')
for t in g4['A13r_pava']['per_table']:
    o.append(f"{t} & {pc(g4['A13r_pava']['per_table'][t])} & {pc(g4['A13r_sort']['per_table'][t])} & "
             f"{pc(g4['A13r_a15']['per_table'][t])}" + EOL)
o.append(BS + 'midrule')
o.append(f"Median & {pc(g4['A13r_pava']['median'])} & {pc(g4['A13r_sort']['median'])} & {pc(g4['A13r_a15']['median'])}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

g1, g2 = e['G1'], e['G2']
g1s, g2s = s['estimands']['G1'], s['estimands']['G2']
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Exploratory AM-16: the plan-conforming run beside the first run. The first run dropped table 42192 under a cell rule that was '
         'stricter than the one of H1 (fix 2); it is superseded and is not a result. G-1: tables above 0.05 of $n$, median per-table VPR with its '
         'exact 95\\% interval over the tables. G-2: tables where TabICLv2 is above and below TabPFN-3.5, and the median difference.}'
         + BS + 'label{tab:am16:runs}')
o.append(BS + 'begin{tabular}{lcc}' + BS + 'toprule')
o.append('Quantity & Plan-conforming run & First run (superseded)' + EOL + BS + 'midrule')
o.append(f"G-1 above 0.05 of $n$ & {g1['k']} of {g1['n']} & {g1s['k']} of {g1s['n']}" + EOL)
o.append(f"G-1 median [exact 95\\% interval] & {g1['hl']:.3f} [{g1['interval']['lo']:.3f}, {g1['interval']['hi']:.3f}] & "
         f"{g1s['hl']:.3f} [{g1s['interval']['lo']:.3f}, {g1s['interval']['hi']:.3f}]" + EOL)
o.append(f"G-2 above / below, $n_2$ & {g2['above']} / {g2['below']}, {g2['n2']} & {g2s['above']} / {g2s['below']}, {g2s['n2']}" + EOL)
o.append(f"G-2 median difference & {sg(g2['median'])} & {sg(g2s['median'])}" + EOL)
o.append(f"Not evaluable & {', '.join(a['not_evaluable']) or 'none'} & {', '.join(s['not_evaluable']) or 'none'}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')
open('paper/c02_kbs/sections/am16_tables.tex', 'w').write('\n'.join(o) + '\n')
print('ok', len(a['table_set']))
