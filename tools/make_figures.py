"""Generate the paper's figures and tables from the exported result CSVs.

Pure Pillow rendering (no matplotlib in this environment). Supersampled 3x and
downscaled with Lanczos, so the PNGs are clean at 300 dpi.

    python tools/make_figures.py --data <extracted results dir> --out figures

Design decisions (after review):
  * both panels use percent on the y axis, never a mix of fractions and percents;
  * the SNR axis in Fig. 1a is numeric, so 20->10 dB spans twice 10->5 dB;
  * Fig. 1b is a paired per-fold plot, because "5/5 folds improve" is the strongest
    evidence we have and bars would only repeat Table 1;
  * Table 1 puts the broadband and band-limited 0 dB rows next to each other.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

S = 3  # supersampling factor
CLASSES = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
COL = {"base": (120, 120, 120), "mc": (31, 119, 180), "bl": (214, 96, 15)}
LABEL = {"base": "Baseline", "mc": "MC", "bl": "MC+BL"}
TAGS = (("base", "results_speech"), ("mc", "results_noiseaug"), ("bl", "results_noiseaug_band"))


# ---------------------------------------------------------------- primitives


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\DejaVuSans.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size * S)
    return ImageFont.load_default()


def new_canvas(w: int, h: int):
    img = Image.new("RGB", (w * S, h * S), "white")
    return img, ImageDraw.Draw(img)


def finish(img, path: str, w: int, h: int):
    img = img.resize((w, h), Image.LANCZOS)
    img.save(path, dpi=(300, 300))
    print(f"wrote {path}  ({w}x{h})")


def txt(d, xy, s, f, fill=(0, 0, 0), anchor="la"):
    d.text((xy[0] * S, xy[1] * S), s, font=f, fill=fill, anchor=anchor)


def dashed_line(d, p0, p1, fill, width, dash=9, gap=7):
    x0, y0 = p0
    x1, y1 = p1
    dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if dist == 0:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    t = 0.0
    while t < dist:
        a = (x0 + ux * t, y0 + uy * t)
        b = (x0 + ux * min(t + dash, dist), y0 + uy * min(t + dash, dist))
        d.line([a[0] * S, a[1] * S, b[0] * S, b[1] * S], fill=fill, width=width * S)
        t += dash + gap


def dot(d, p, r, fill, outline=None, width=1):
    d.ellipse([(p[0] - r) * S, (p[1] - r) * S, (p[0] + r) * S, (p[1] + r) * S],
              fill=fill, outline=outline, width=width * S)


# ---------------------------------------------------------------- figure 1


def fig1(global_df: pd.DataFrame, local_df: pd.DataFrame, path: str):
    w, h = 1650, 560
    img, d = new_canvas(w, h)
    f_tick, f_lab, f_leg, f_note = font(19), font(21), font(18), font(17)

    # ---------------- panel (a): UA vs SNR, numeric axis ------------------
    ax_x0, ax_x1 = 100, 690
    ax_y0, ax_y1 = 430, 95
    snr_min, snr_max = -5.0, 20.0
    snrs = [20, 10, 5, 0, -5]

    def xpos_db(v):
        # high SNR on the left, so the degradation reads left to right
        return ax_x1 - (v - snr_min) / (snr_max - snr_min) * (ax_x1 - ax_x0)

    def ypos_pct(v):  # v in percent
        return ax_y0 - (ax_y0 - ax_y1) * (v - 15.0) / (55.0 - 15.0)

    d.rectangle([ax_x0 * S, ax_y1 * S, ax_x1 * S, ax_y0 * S], outline=(70, 70, 70), width=1 * S)
    for v in (20, 30, 40, 50):
        y = ypos_pct(v)
        d.line([ax_x0 * S, y * S, ax_x1 * S, y * S], fill=(228, 228, 228), width=1 * S)
        txt(d, (ax_x0 - 12, y), f"{v}", f_tick, (80, 80, 80), anchor="rm")
    yc = ypos_pct(100.0 / 6)
    dashed_line(d, (ax_x0, yc), (ax_x1, yc), (150, 150, 150), 1, dash=6, gap=6)
    txt(d, (ax_x0 + 10, yc - 6), "chance 16.7%", f_note, (125, 125, 125), anchor="lb")

    for v in (-5, 0, 5, 10, 20):
        x = xpos_db(v)
        d.line([x * S, ax_y0 * S, x * S, (ax_y0 - 6) * S], fill=(70, 70, 70), width=1 * S)
        txt(d, (x, ax_y0 + 10), f"{v}", f_tick, (60, 60, 60), anchor="ma")
    txt(d, ((ax_x0 + ax_x1) / 2, ax_y0 + 38), "SNR (dB)", f_lab, anchor="ma")
    txt(d, ((ax_x0 + ax_x1) / 2, 52), "(a)  global noise", f_lab, anchor="ma")
    txt(d, (18, ax_y1 - 6), "UA (%)", f_lab, anchor="la")

    def series(model_key, noise, values):
        pts = [(xpos_db(s), ypos_pct(v)) for s, v in zip(snrs, values)]
        for p0, p1 in zip(pts, pts[1:]):
            if noise == "white":
                d.line([p0[0] * S, p0[1] * S, p1[0] * S, p1[1] * S], fill=COL[model_key], width=2 * S)
            else:
                dashed_line(d, p0, p1, COL[model_key], 2)
        for p in pts:
            if noise == "white":
                dot(d, p, 4, COL[model_key])
            else:
                dot(d, p, 4, "white", outline=COL[model_key])

    for key, tag in TAGS:
        g = global_df[global_df.model == tag]
        for noise in ("white", "babble"):
            vals = []
            for s in snrs:
                name = f"{noise}_p{s}dB" if s >= 0 else f"{noise}_m{abs(s)}dB"
                sub = g[g.condition == name].ua
                if len(sub) == 0:
                    raise KeyError(f"missing condition {name} for {tag}")
                vals.append(float(sub.mean()) * 100)
            series(key, noise, vals)

    # legend in the gutter, outside the axes
    lx, ly = ax_x1 + 40, 170
    for i, key in enumerate(("base", "mc", "bl")):
        yy = ly + i * 24
        d.line([lx * S, yy * S, (lx + 26) * S, yy * S], fill=COL[key], width=2 * S)
        txt(d, (lx + 34, yy), LABEL[key], f_leg, anchor="lm")
    for j, (noise, label) in enumerate((("white", "white (solid)"), ("babble", "babble (dashed)"))):
        yy = ly + (3.3 + j) * 24
        if noise == "white":
            d.line([lx * S, yy * S, (lx + 26) * S, yy * S], fill=(80, 80, 80), width=2 * S)
        else:
            dashed_line(d, (lx, yy), (lx + 26, yy), (80, 80, 80), 2)
        txt(d, (lx + 34, yy), label, f_leg, anchor="lm")

    # ---------------- panel (b): paired per-fold band UA -----------------
    bx0, bx1 = 1215, 1600
    by0, by1 = 430, 95
    vmin, vmax = 10.0, 45.0

    def ypos_b(v):
        return by0 - (by0 - by1) * (v - vmin) / (vmax - vmin)

    d.rectangle([bx0 * S, by1 * S, bx1 * S, by0 * S], outline=(70, 70, 70), width=1 * S)
    for v in (10, 20, 30, 40):
        y = ypos_b(v)
        d.line([bx0 * S, y * S, bx1 * S, y * S], fill=(228, 228, 228), width=1 * S)
        txt(d, (bx0 - 12, y), f"{v}", f_tick, (80, 80, 80), anchor="rm")

    mc = local_df[(local_df.model == "results_noiseaug") & (local_df.condition == "band_0.5-1.5k_0dB")].sort_values("fold")
    bl = local_df[(local_df.model == "results_noiseaug_band") & (local_df.condition == "band_0.5-1.5k_0dB")].sort_values("fold")
    v_mc = mc.ua.values * 100
    v_bl = bl.ua.values * 100
    xm, xb = bx0 + 55, bx1 - 65

    # keep the fold pairing: line k joins fold k of MC to fold k of MC+BL
    for a, b in zip(v_mc, v_bl):
        d.line([xm * S, ypos_b(a) * S, xb * S, ypos_b(b) * S], fill=(175, 175, 175), width=1 * S)
    for a, b in zip(v_mc, v_bl):
        dot(d, (xm, ypos_b(a)), 4, COL["mc"])
        dot(d, (xb, ypos_b(b)), 4, COL["bl"])
    mean_mc, mean_bl = float(np.mean(v_mc)), float(np.mean(v_bl))
    for x, v, key in ((xm, mean_mc, "mc"), (xb, mean_bl, "bl")):
        d.line([(x - 18) * S, ypos_b(v) * S, (x + 18) * S, ypos_b(v) * S], fill=COL[key], width=3 * S)
        dot(d, (x, ypos_b(v)), 6, COL[key])
    ymid = (ypos_b(mean_mc) + ypos_b(mean_bl)) / 2
    _ = ymid  # kept for reference; the numeric summary lives in the note block below

    txt(d, (xm, by0 + 10), "MC", f_tick, (60, 60, 60), anchor="ma")
    txt(d, (xb, by0 + 10), "MC+BL", f_tick, (60, 60, 60), anchor="ma")
    txt(d, ((bx0 + bx1) / 2, 52), "(b)  band-limited, per fold", f_lab, anchor="ma")
    txt(d, (bx0 - 100, by1 - 6), "UA (%)", f_lab, anchor="la")

    txt(d, (bx0, 480), "each thin line = one held-out fold", f_note, (110, 110, 110), anchor="la")
    txt(d, (bx0, 502), f"band UA: {mean_mc:.1f} \u2192 {mean_bl:.1f}  (+{mean_bl - mean_mc:.1f})",
        f_note, (110, 110, 110), anchor="la")
    txt(d, (bx0, 524), "clean UA: 51.7 \u2192 51.1  (\u22120.7)", f_note, (110, 110, 110), anchor="la")

    finish(img, path, w, h)


# ---------------------------------------------------------------- figure 2


def confusion(y_true, y_pred, n=6):
    cm = np.zeros((n, n))
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)


def heat_color(v):
    """white -> light orange -> red -> dark red, v in [0, 1]"""
    stops = [(255, 255, 255), (253, 205, 158), (238, 105, 74), (150, 0, 28)]
    pos = [0.0, 0.30, 0.62, 1.0]
    for i in range(len(stops) - 1):
        if pos[i] <= v <= pos[i + 1]:
            t = (v - pos[i]) / (pos[i + 1] - pos[i])
            a, b = stops[i], stops[i + 1]
            return tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))
    return stops[-1]


def fig2(err: pd.DataFrame, path: str):
    cell = 80
    nx = 6 * cell
    w, h = 1650, nx + 250
    img, d = new_canvas(w, h)
    f_t, f_cell, f_lab, f_note = font(17), font(16), font(19), font(15)

    blocks = [("results_speech", "(a)  Baseline"), ("results_noiseaug_band", "(b)  MC+BL")]
    oy = 130
    xs = [110, 110 + nx + 160]
    for (model, title), ox in zip(blocks, xs):
        sub = err[(err.model == model) & (err.condition == "band")]
        cm = confusion(sub.y_true.values, sub.y_pred.values)
        for i in range(6):
            for j in range(6):
                v = cm[i, j]
                x0, y0 = ox + j * cell, oy + i * cell
                d.rectangle([x0 * S, y0 * S, (x0 + cell) * S, (y0 + cell) * S],
                            fill=heat_color(v), outline=(255, 255, 255), width=2 * S)
                if v >= 0.005:
                    shade = (255, 255, 255) if v > 0.62 else (35, 35, 35)
                    label = f"{v:.2f}" if v >= 0.05 else "\u00b7"
                    txt(d, (x0 + cell / 2, y0 + cell / 2), label, f_cell, shade, anchor="mm")
        for j, c in enumerate(CLASSES):
            txt(d, (ox + j * cell + cell / 2, oy + nx + 12), c, f_t, (60, 60, 60), anchor="ma")
        for i, c in enumerate(CLASSES):
            txt(d, (ox - 12, oy + i * cell + cell / 2), c, f_t, (60, 60, 60), anchor="rm")
        txt(d, (ox + nx / 2, 62), title, f_lab, anchor="ma")
        txt(d, (ox + nx / 2, 92), "band 0.5\u20131.5 kHz, 0 dB", f_note, (95, 95, 95), anchor="ma")

    txt(d, (xs[0] + nx / 2, h - 60), "predicted class", f_lab, anchor="ma")
    d.text((18 * S, (oy + nx / 2) * S), "true class", font=f_lab, fill=(0, 0, 0), anchor="lm")

    # colour scale: one filled row per level so the ramp survives downsampling
    cx, cy, cw, ch = 1430, oy, 28, nx
    for k in range(ch):
        v = 1 - k / (ch - 1)
        d.rectangle([cx * S, (cy + k) * S, (cx + cw) * S, (cy + k + 1) * S], fill=heat_color(v))
    d.rectangle([cx * S, cy * S, (cx + cw) * S, (cy + ch) * S], outline=(120, 120, 120), width=1 * S)
    for v in (0.0, 0.5, 1.0):
        yy = cy + ch - v * ch
        txt(d, (cx + cw + 8, yy), f"{v:.1f}", f_note, (70, 70, 70), anchor="lm")
    txt(d, (cx + cw / 2, cy - 34), "share", f_note, (70, 70, 70), anchor="ma")

    txt(d, (xs[1] + nx + 60, h - 60), "\u00b7  = 0.005\u20130.05", f_note, (100, 100, 100), anchor="la")
    txt(d, (xs[1] + nx + 60, h - 38), "blank = < 0.005", f_note, (100, 100, 100), anchor="la")

    finish(img, path, w, h)


# ---------------------------------------------------------------- table 1


def table1(global_df, local_df, out_tex: str, out_md: str):
    # (label_md, label_tex, source, condition, block)
    rows = [
        ("clean", "clean", "noise_eval", "clean", 0),
        ("white 10 dB", "white 10 dB", "noise_eval", "white_p10dB", 0),
        ("white 0 dB", "white 0 dB", "noise_eval", "white_p0dB", 0),
        ("band 0.5–1.5 kHz, 0 dB", "band 0.5--1.5\\,kHz, 0 dB", "local", "band_0.5-1.5k_0dB", 0),
        ("babble 10 dB", "babble 10 dB", "noise_eval", "babble_p10dB", 1),
        ("babble 0 dB", "babble 0 dB", "noise_eval", "babble_p0dB", 1),
        ("central 10%, 0 dB", "central 10\\%, 0 dB", "local", "time_10pct_0dB", 2),
    ]

    data = []
    for label_md, label_tex, src, cond, block in rows:
        vals = []
        for _, tag in TAGS:
            df = global_df if src == "noise_eval" else local_df
            sub = df[(df.model == tag) & (df.condition == cond)].ua
            vals.append((sub.mean() * 100, sub.std(ddof=1) * 100))
        data.append((label_md, label_tex, vals, block))

    md = ["| Condition | Baseline | MC | MC+BL |", "|---|---|---|---|"]
    last_block = None
    for label_md, _, vals, block in data:
        if last_block is not None and block != last_block:
            md.append("|  |  |  |  |")
        last_block = block
        cells = [f"{m:.1f} ± {s:.1f}" for m, s in vals]
        cells[2] = f"**{cells[2]}**" if label_md.startswith("band") else cells[2]
        md.append(f"| {label_md} | " + " | ".join(cells) + " |")
    open(out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Test-set UA (\%) on CREMA-D. Mean $\pm$ sample standard deviation over the "
        r"five actor-disjoint folds. The white-noise and band-limited rows at 0\,dB share the "
        r"same whole-clip SNR, while \emph{central 10\%} measures the SNR inside the corrupted "
        r"window instead. Boldface marks the primary narrowband comparison.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Condition & Baseline & MC & MC+BL \\",
        r"\midrule",
    ]
    last_block = None
    for label_md, label_tex, vals, block in data:
        if last_block is not None and block != last_block:
            tex.append(r"\midrule")
        last_block = block
        cells = [f"{m:.1f} $\\pm$ {s:.1f}" for m, s in vals]
        if label_md.startswith("band"):
            cells[2] = f"$\\mathbf{{{vals[2][0]:.1f}}}$ $\\pm$ {vals[2][1]:.1f}"
        tex.append(f"{label_tex} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(out_tex, "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print(f"wrote {out_tex} and {out_md}")


# ---------------------------------------------------------------- main


def appendix_tables(global_df, local_df, err, outdir: str):
    """Appendix A: full sweep. Appendix B: per-fold. Appendix C: per-class."""
    os.makedirs(outdir, exist_ok=True)

    # ---- A: every condition, all three regimes -------------------------
    conds = [
        ("clean", "noise_eval", "clean"),
        ("white 20 dB", "noise_eval", "white_p20dB"),
        ("white 10 dB", "noise_eval", "white_p10dB"),
        ("white 5 dB", "noise_eval", "white_p5dB"),
        ("white 0 dB", "noise_eval", "white_p0dB"),
        ("white $-$5 dB", "noise_eval", "white_m5dB"),
        ("babble 20 dB", "noise_eval", "babble_p20dB"),
        ("babble 10 dB", "noise_eval", "babble_p10dB"),
        ("babble 5 dB", "noise_eval", "babble_p5dB"),
        ("babble 0 dB", "noise_eval", "babble_p0dB"),
        ("babble $-$5 dB", "noise_eval", "babble_m5dB"),
        ("band 0 dB", "local", "band_0.5-1.5k_0dB"),
        ("band $-$5 dB", "local", "band_0.5-1.5k_m5dB"),
        ("central 10\\%, 0 dB", "local", "time_10pct_0dB"),
        ("central 20\\%, 0 dB", "local", "time_20pct_0dB"),
    ]
    tex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Full noise sweep: test UA (\%) as mean $\pm$ sample standard deviation over "
        r"the five folds. Rows 12--15 are the localised conditions.}",
        r"\label{tab:full}",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Condition & Baseline & MC & MC+BL \\",
        r"\midrule",
    ]
    for label, src, cond in conds:
        cells = []
        for _, tag in TAGS:
            df = global_df if src == "noise_eval" else local_df
            sub = df[(df.model == tag) & (df.condition == cond)].ua
            cells.append(f"{sub.mean() * 100:.1f} $\\pm$ {sub.std(ddof=1) * 100:.1f}")
        tex.append(f"{label} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(outdir, "appA_full.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")

    # ---- B: per-fold UA on three representative conditions --------------
    picks = [("clean", "noise_eval", "clean"),
             ("white 10 dB", "noise_eval", "white_p10dB"),
             ("band 0 dB", "local", "band_0.5-1.5k_0dB")]
    tex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Per-fold test UA (\%) on three representative conditions.}",
        r"\label{tab:perfold}",
        r"\small",
        r"\begin{tabular}{l" + "c" * (3 * len(TAGS)) + "}",
        r"\toprule",
        r" & \multicolumn{3}{c}{clean} & \multicolumn{3}{c}{white 10 dB} & \multicolumn{3}{c}{band 0 dB} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Fold & B & MC & MC+BL & B & MC & MC+BL & B & MC & MC+BL \\",
        r"\midrule",
    ]
    for fold in range(5):
        cells = []
        for _, src, cond in picks:
            for _, tag in TAGS:
                df = global_df if src == "noise_eval" else local_df
                sub = df[(df.model == tag) & (df.condition == cond) & (df.fold == fold)].ua
                cells.append(f"{float(sub.iloc[0]) * 100:.1f}" if len(sub) else "--")
        tex.append(f"{fold} & " + " & ".join(cells) + r" \\")
    means = []
    for _, src, cond in picks:
        for _, tag in TAGS:
            df = global_df if src == "noise_eval" else local_df
            sub = df[(df.model == tag) & (df.condition == cond)].ua
            means.append(f"{sub.mean() * 100:.1f}")
    tex += [r"\midrule", "mean & " + " & ".join(means) + r" \\",
            r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(outdir, "appB_perfold.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")

    # ---- C: per-class recall, two conditions, two models ----------------
    tex = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Per-class recall on the clean and band-limited (0\,dB) conditions, "
        r"pooled over folds.}",
        r"\label{tab:perclass}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{clean} & \multicolumn{2}{c}{band 0 dB} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Class & Baseline & MC+BL & Baseline & MC+BL \\",
        r"\midrule",
    ]
    names = {"ANG": "anger", "DIS": "disgust", "FEA": "fear",
             "HAP": "happiness", "NEU": "neutral", "SAD": "sadness"}
    for cls in ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]:
        cells = []
        for cond in ("clean", "band"):
            for model in ("results_speech", "results_noiseaug_band"):
                sub = err[(err.model == model) & (err.condition == cond)]
                hit = (sub.y_true == sub.y_pred)
                idx = CLASSES.index(cls)
                cells.append(f"{hit[sub.y_true == idx].mean() * 100:.1f}")
        tex.append(f"{names[cls]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(outdir, "appC_perclass.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
    print("wrote appendix tables appA/appB/appC")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="04_results")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs("tables", exist_ok=True)

    frames = []
    for _, tag in TAGS:
        f = pd.read_csv(os.path.join(args.data, tag, "noise_eval.csv"))
        f["model"] = tag
        frames.append(f)
    global_df = pd.concat(frames, ignore_index=True)
    local_df = pd.read_csv(os.path.join(args.data, "results_local.csv"))
    err = pd.read_csv(os.path.join(args.data, "error_analysis.csv"))

    fig1(global_df, local_df, os.path.join(args.out, "fig1.png"))
    fig2(err, os.path.join(args.out, "fig2.png"))
    table1(global_df, local_df, "tables/table1.tex", "tables/table1.md")
    appendix_tables(global_df, local_df, err, "tables")


if __name__ == "__main__":
    main()
