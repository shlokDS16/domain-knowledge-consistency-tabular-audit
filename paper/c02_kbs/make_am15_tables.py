"""Writes sections/am15_tables.tex (supplement S12 tables) from runs/C02-am15-flips/flips.json,
runs/C02-am15-rule/analysis.json and runs/C02-am15-rule/stat_check_s31.json. Run from the project root:
  C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -I paper/c02_kbs/make_am15_tables.py"""
import json

BS = chr(92)
EOL = BS + BS
f = json.load(open('runs/C02-am15-flips/flips.json'))
a = json.load(open('runs/C02-am15-rule/analysis.json'))
s = json.load(open('runs/C02-am15-rule/stat_check_s31.json'))


def pc(x):
    return f'{100 * x:.2f}'


def key(t):
    return (not t.isdigit(), int(t) if t.isdigit() else 0, t)


tabs = sorted(f['tables'], key=key)
conv = f['A3_conversion_PFR_over_VPR']['values']
o = []
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Decision-flip values per table at the primary threshold and tolerance $10^{-3}$, in per cent. '
         'DFR: share of probe rows with a wrong-way flip; PFR: share of admissible pairs; Conv.: flip pairs over violating pairs. '
         'A1 is unrepaired TabPFN-3.5 and A3 is LightGBM.}' + BS + 'label{tab:am15:flips}')
o.append(BS + 'begin{tabular}{lrrrrrr}' + BS + 'toprule')
o.append('Table & DFR A1 & DFR A3 & PFR A1 & PFR A3 & Conv. A1 & Conv. A3' + EOL + BS + 'midrule')
for t in tabs:
    o.append(f"{t} & {pc(f['A1']['dfr'][t])} & {pc(f['A3']['dfr'][t])} & {pc(f['A1']['pfr'][t])} & "
             f"{pc(f['A3']['pfr'][t])} & {pc(conv['A1'][t])} & {pc(conv['A3'][t])}" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')

pt = a['per_table']
ov = s['overlay_anchor_sensitivity']['per_table']
o.append(BS + 'begin{table}[!htb]' + BS + 'centering' + BS + 'footnotesize')
o.append(BS + 'caption{Per-table regret of the validation-based choice in log loss against the fixed per-table better action (oracle). '
         'T is the repaired foundation model (A2) and G the inner-selected tree. Tables 982 and 46929 (marked $^{' + BS + 'dagger}$) '
         'enter only the post hoc analysis with the corrected anchor; the always-T and always-G values are not computed for them here.}'
         + BS + 'label{tab:am15:rule}')
o.append(BS + 'begin{tabular}{lcrrr}' + BS + 'toprule')
o.append('Table & Oracle & Regret & Always T & Always G' + EOL + BS + 'midrule')
for t in sorted(pt, key=int):
    v = pt[t]
    o.append(f"{t} & {'T' if v['oracle'] == 'A2' else 'G'} & {v['regret']:.4f} & {v['always_T']:.4f} & {v['always_G']:.4f}" + EOL)
for t in ('982', '46929'):
    v = ov[t]
    o.append(f"{t}$^{{{BS}dagger}}$ & {'T' if v['oracle'] == 'A2' else 'G'} & {v['regret']:.4f} & -- & --" + EOL)
o.append(BS + 'bottomrule' + BS + 'end{tabular}' + BS + 'end{table}')
open('paper/c02_kbs/sections/am15_tables.tex', 'w').write('\n'.join(o) + '\n')
print('ok', len(pt), len(tabs))
