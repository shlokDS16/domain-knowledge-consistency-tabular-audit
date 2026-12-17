"""Figure A: schematic of the audit protocol (sign file -> tables -> probe pairs -> VPR per table -> H1 / H1c -> repairs -> loss price and time multiple).
Schematic only; no data are read. Terms and arm names follow paper/c02_kbs/sections/methods.tex, data.tex, prereg.tex. Only number shown: the 0.05 anchor.
Run from the project root:  python -I analysis/revamp/figures/fig_audit_protocol.py   (needs matplotlib; env prp4-lattice312 works)
Writes runs/C02-fig-audit-protocol/MANIFEST.json and paper/c02_kbs/figures/audit_protocol.{pdf,png}."""
import hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "paper/c02_kbs/figures"
OUT = ROOT / "runs/C02-fig-audit-protocol"
SRC = [ROOT / f"paper/c02_kbs/sections/{n}.tex" for n in ("methods", "data", "prereg")]
BLUE, ORANGE = "#0072B2", "#D55E00"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    mm = 25.4
    W, H = 190.0, 64.0
    fig = plt.figure(figsize=(W / mm, H / mm))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, fc, ec="#333333", ls="-", lw=0.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))

    def txt(x, y, s, **k):
        k.setdefault("ha", "center"); k.setdefault("va", "center"); k.setdefault("fontsize", 7); k.setdefault("zorder", 4); k.setdefault("linespacing", 1.15)
        ax.text(x, y, s, **k)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#222222", shrinkA=0, shrinkB=0, zorder=3))

    w, gap = 22.2, 5.0
    x0 = 1.5
    X = [x0 + i * (w + gap) for i in range(7)]
    y0, h = 4.0, 44.0
    cy = y0 + h / 2
    GREY, LB, LO = "#ececec", "#cfe3f3", "#f7d9c4"

    # 1 sign file
    box(X[0], y0, w, h, GREY)
    txt(X[0] + w / 2, y0 + h - 5.5, "Documented\nsign file", fontweight="bold")
    txt(X[0] + w / 2, cy - 4, "direction per\nfeature, with\nthe cited source")
    txt(X[0] + w / 2, y0 + 5.5, "written before\nany table\nwas opened")
    # 2 tables
    box(X[1], y0, w, h, GREY)
    txt(X[1] + w / 2, y0 + h - 5.5, "Tables", fontweight="bold")
    box(X[1] + 1.5, cy - 1.0, w - 3, 14.0, "white", lw=0.7)
    txt(X[1] + w / 2, cy + 6.0, "tier A\nconfirmatory", fontsize=7)
    box(X[1] + 1.5, y0 + 2.5, w - 3, 14.0, "white", ls=(0, (3, 2)), lw=0.7)
    txt(X[1] + w / 2, y0 + 9.5, "tier B\nexploratory", fontsize=7)
    # 3 probe pairs (mini schematic)
    box(X[2], y0, w, h, LB, ec=BLUE)
    txt(X[2] + w / 2, y0 + h - 5.5, "Adjacent\nprobe pairs", fontweight="bold")
    px = [X[2] + 3.0 + i * 3.2 for i in range(6)]
    py = [cy - 1.5, cy + 0.5, cy + 2.8, cy + 1.4, cy + 4.6, cy + 6.4]
    ax.plot(px, py, color="#555555", lw=0.8, zorder=3)
    ax.plot(px, py, "o", ms=2.8, color="#555555", zorder=4)
    ax.plot(px[2:4], py[2:4], "-", color=ORANGE, lw=1.8, zorder=5)
    ax.plot(px[2:4], py[2:4], "o", ms=3.2, color=ORANGE, zorder=6)
    arrow(X[2] + 3.0, cy - 5.2, X[2] + w - 3.0, cy - 5.2)
    txt(X[2] + w / 2, cy - 8.0, "feature value", fontsize=7)
    txt(X[2] + w / 2, y0 + 8.5, "violating pair\nin orange", color=ORANGE, fontsize=7, fontweight="bold")
    # 4 VPR per table
    box(X[3], y0, w, h, LB, ec=BLUE)
    txt(X[3] + w / 2, y0 + h - 5.5, "Violation\npair rate", fontweight="bold")
    txt(X[3] + w / 2, cy - 1.5, "share of pairs\nagainst the\ndocumented\ndirection;\none value\nper table")
    # 5 tests
    bw = w + 0
    box(X[4], cy + 1.0, bw, h / 2 - 1.0, LB, ec=BLUE)
    txt(X[4] + bw / 2, cy + 18.0, "H1", fontweight="bold")
    txt(X[4] + bw / 2, cy + 9.8, "TabPFN-3.5 (A1)\nagainst the\n0.05 anchor")
    box(X[4], y0, bw, h / 2 - 1.0, LB, ec=BLUE)
    txt(X[4] + bw / 2, y0 + 18.0, "H1c", fontweight="bold")
    txt(X[4] + bw / 2, y0 + 9.8, "same-probe\ncontrast with\nunconstrained\nLightGBM (A3)")
    # 6 repairs
    box(X[5], cy + 1.0, w, h / 2 - 1.0, LO, ec=ORANGE)
    txt(X[5] + w / 2, cy + 17.0, "Post-hoc\nrepairs", fontweight="bold")
    txt(X[5] + w / 2, cy + 8.6, "of TabPFN-3.5:\nA2, A8, A15,\nA16")
    box(X[5], y0, w, h / 2 - 1.0, "white", ec=ORANGE, lw=1.3)
    txt(X[5] + w / 2, y0 + 17.0, "Native\nmonotone", fontweight="bold")
    txt(X[5] + w / 2, y0 + 8.0, "boosted trees:\nA4, A6, A17\n(H2b contrast)")
    # 7 report
    box(X[6], y0, w, h, "white", ls=(0, (3, 2)))
    txt(X[6] + w / 2, y0 + h - 5.5, "Report", fontweight="bold")
    txt(X[6] + w / 2, cy - 3.5, "loss price\nof each repair\n(E2)\n\nprediction-time\nmultiple\n(E4)")
    # arrows
    for i in (0, 1, 2):
        arrow(X[i] + w + 0.6, cy, X[i + 1] - 0.6, cy)
    arrow(X[3] + w + 0.6, cy + 1.0 + (h / 2 - 1.0) / 2, X[4] - 0.6, cy + 1.0 + (h / 2 - 1.0) / 2)
    arrow(X[3] + w + 0.6, y0 + (h / 2 - 1.0) / 2, X[4] - 0.6, y0 + (h / 2 - 1.0) / 2)
    arrow(X[4] + w + 0.6, cy + 1.0 + (h / 2 - 1.0) / 2, X[5] - 0.6, cy + 1.0 + (h / 2 - 1.0) / 2)
    arrow(X[5] + w + 0.6, cy + 1.0 + (h / 2 - 1.0) / 2, X[6] - 0.6, cy + 1.0 + (h / 2 - 1.0) / 2)
    arrow(X[5] + w + 0.6, y0 + (h / 2 - 1.0) / 2, X[6] - 0.6, y0 + (h / 2 - 1.0) / 2)
    # frozen band
    bx0, bx1 = X[0] - 0.5, X[5] + w + 0.5
    ax.add_patch(Rectangle((bx0, 53.0), bx1 - bx0, 9.5, fc="#d9d9d9", ec="#555555", lw=0.8, zorder=1))
    txt((bx0 + bx1) / 2, 59.2, "Frozen plan and hash lists", fontweight="bold")
    txt((bx0 + bx1) / 2, 55.4, "confirmatory tests: H1, H1c and H2b (Holm family)", fontsize=7)
    ax.plot([bx0 + 1, bx0 + 1], [48.6, 53.0], color="#555555", lw=0.8, zorder=1)
    ax.plot([bx1 - 1, bx1 - 1], [48.6, 53.0], color="#555555", lw=0.8, zorder=1)
    txt(X[6] + w / 2, 57.8, "exploratory,\nno Holm slot", fontsize=7, color="#333333")
    FIG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "audit_protocol.pdf")
    fig.savefig(FIG / "audit_protocol.png", dpi=300)
    script = Path(__file__).resolve()
    man = dict(figure="paper/c02_kbs/figures/audit_protocol.pdf", script=str(script.relative_to(ROOT)).replace("\\", "/"), script_md5=md5(script),
               inputs={str(p.relative_to(ROOT)).replace("\\", "/"): md5(p) for p in SRC}, note="schematic; no data read; terms from the three section files",
               outputs={e: md5(FIG / f"audit_protocol.{e}") for e in ("pdf", "png")})
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
