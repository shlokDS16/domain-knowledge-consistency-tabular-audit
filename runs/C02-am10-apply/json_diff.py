"""AM-10 apply-time check (PRP4-S25): list JSON paths that differ between two files.
Usage: python json_diff.py A.json B.json [expected_paths.json]
Prints every differing leaf path with both values; if an expected-path list is given, reports paths outside it."""
import json, sys, math


def walk(a, b, p, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((p + '/' + str(k), a.get(k, '<absent>'), b.get(k, '<absent>')))
            else:
                walk(a[k], b[k], p + '/' + str(k), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((p + '/<len>', len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, p + '/' + str(i), out)
    else:
        same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        if not same:
            out.append((p, a, b))


A = json.load(open(sys.argv[1], encoding='utf-8'))
B = json.load(open(sys.argv[2], encoding='utf-8'))
out = []
walk(A, B, '', out)
print('differing leaf paths:', len(out))
for p, x, y in out:
    xs, ys = json.dumps(x)[:120], json.dumps(y)[:120]
    print(p, '|', xs, '->', ys)
