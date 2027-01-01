"""Draw the four figures of the paper and the six supplementary figures (greyscale, disclosed-cases model in colour)."""
import json, struct
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import config as C, engine as E, inference as I, supplement as S

INK, MID, LIGHT, HI = "#111111", "#6e6e6e", "#b5b5b5", "#c8401f"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                     "axes.edgecolor": INK, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3,
                     "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42})
GREY = LinearSegmentedColormap.from_list("g", ["#f2f2f2", "#1f1f1f"])
STYLE = {"random": ("Random cases", INK, "-", 1.4), "disclosed": ("Disclosed cases", HI, "-", 2.0),
         "corrected": ("Corrected", INK, (0, (4, 1.6)), 1.2), "all": ("All cases", LIGHT, "-", 1.4)}
WIDTH = 6.9                                                      # inches, two journal columns


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


def outlines():
    """Read country polygons from the Natural Earth shapefile. Returns {ISO3 code: [array of points]}."""
    f = Path(__file__).parent / "outlines" / "ne_110m_admin_0_countries"
    b = f.with_suffix(".dbf").read_bytes()
    n, head, size = struct.unpack("<IHH", b[4:12])
    pos, start = {}, 1
    for k in range(32, head - 1, 32):
        pos[b[k:k + 11].split(b"\0")[0].decode()] = (start, b[k + 16])
        start += b[k + 16]
    a, l = pos["ADM0_A3"]
    codes = [b[head + i * size + a:head + i * size + a + l].decode("latin1").strip() for i in range(n)]
    s, at, out = f.with_suffix(".shp").read_bytes(), 100, {}
    for code in codes:
        length = struct.unpack(">i", s[at + 4:at + 8])[0] * 2
        r = s[at + 8:at + 8 + length]
        parts, points = struct.unpack("<2i", r[36:44])
        cut = list(struct.unpack(f"<{parts}i", r[44:44 + 4 * parts])) + [points]
        xy = np.frombuffer(r, "<f8", points * 2, 44 + 4 * parts).reshape(-1, 2)
        out[code] = [xy[i:j] for i, j in zip(cut[:-1], cut[1:])]
        at += 8 + length
    return out


def map_figure(d):
    v = d[(d.sv == 1) & d.file.isin(list(C.LATEST.values()))]
    share = v.groupby("iso").apply(lambda x: 100 * np.average(1 - x.told, weights=x.dweight), include_groups=False)
    shp = outlines()
    fig, ax = plt.subplots(figsize=(WIDTH, 6.2))
    lo, hi = 10 * np.floor(share.min() / 10), 10 * np.ceil(share.max() / 10)
    norm = plt.Normalize(lo, hi)
    for code, polys in shp.items():
        fc = GREY(norm(share[code])) if code in share.index else "white"
        ax.add_collection(PolyCollection(polys, facecolor=fc, edgecolor=INK if code in share.index else LIGHT, linewidth=.5 if code in share.index else .35, zorder=2 if code in share.index else 1))
    place = {"AFG": (61, 41.5), "PAK": (59.5, 21), "IND": (74, 5.0), "NPL": (90, 37), "MMR": (89, 11.5), "KHM": (106, 3.2), "PHL": (133, 17), "TLS": (124, -16), "PNG": (150, 3.5)}
    point = {"AFG": (66, 34), "PAK": (67.5, 27.5), "IND": (78, 12), "NPL": (85, 28.4), "MMR": (95.5, 18), "KHM": (105, 12), "PHL": (124.5, 12), "TLS": (125.9, -8.9), "PNG": (145, -5.6)}
    names = {iso: c for _, _, c, iso, _ in C.SURVEYS}
    for code, (x, y) in place.items():
        px, py = point[code]
        ax.plot([x, px], [y, py], color=INK, lw=.5, zorder=3)
        ax.text(x, y, f"{names[code]}\n{share[code]:.0f}%", ha="center", va="center", fontsize=7.5, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set(xlim=(55, 160), ylim=(-19, 45)); ax.set_aspect(1.05); ax.axis("off")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, GREY), ax=ax, orientation="horizontal", shrink=.38, aspect=28, pad=.02)
    cb.set_label("Women who never told anyone, % of women who experienced sexual violence"); cb.outline.set_linewidth(.5)
    save(fig, "figure_1")


def curves():
    c = pd.read_csv(C.TAB / "flagged_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    for ax, g, lab in zip(axes, ("never told", "told"), ("a  Women who never told anyone", "b  Women who told someone")):
        x = c[c.group == g].pivot(index="flagged", columns="model", values="found")
        ax.plot([0, 100], [0, 100], color=LIGHT, lw=.6, ls=":")
        for m in ("all", "random", "corrected", "disclosed"):
            name, col, ls, lw = STYLE[m]
            ax.plot(np.r_[0, x.index], np.r_[0, x[m]], color=col, ls=ls, lw=lw, label=name)
        ax.set_title(lab, loc="left", fontsize=8.5, fontweight="bold"); ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Women flagged, %")
        z = ax.inset_axes([.58, .10, .39, .39])                 # the shares of women a service could follow up
        for m in ("all", "random", "corrected", "disclosed"):
            _, col, ls, lw = STYLE[m]
            z.plot(np.r_[0, x.index], np.r_[0, x[m]], color=col, ls=ls, lw=lw)
        top = np.ceil(x.loc[20].max() / 5) * 5
        z.set(xlim=(5, 20), ylim=(0, top)); z.tick_params(labelsize=6.5); z.spines[["top", "right"]].set_visible(True)
    axes[0].set_ylabel("Women found, %"); axes[0].legend(loc="upper left", fontsize=7.5, handlelength=2.6)
    fig.tight_layout(w_pad=1.6); save(fig, "figure_2")


def heat(est):
    labs = [g[0] for g in E.GROUPS]
    m = pd.DataFrame({c: [est.get(f"change, {g}|{c}", np.nan) for g in labs] for c in C.COUNTRIES}, index=labs)
    m.insert(0, "All nine", [est[f"change, {g}"] for g in labs])
    size = np.nanquantile(np.abs(m.to_numpy()), .97)
    fig, ax = plt.subplots(figsize=(WIDTH, .27 * len(labs) + 1.0))
    cmap = LinearSegmentedColormap.from_list("d", ["#2b2b2b", "#ffffff"])
    ax.imshow(np.clip(m.to_numpy(), -size, 0), cmap=cmap, vmin=-size, vmax=0, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            x = m.iloc[i, j]
            if np.isfinite(x):
                ax.text(j, i, ("0.0" if abs(x) < .05 else f"{x:+.1f}".replace("-", "−")), ha="center", va="center", fontsize=7, color="white" if x < -.55 * size else INK)
    ax.set_xticks(range(m.shape[1]), [c.replace("Papua New Guinea", "Papua New\nGuinea").replace("Timor-Leste", "Timor-\nLeste") for c in m.columns], fontsize=6.8)
    ax.set_yticks(range(len(labs)), labs); ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.spines[:].set_visible(False); ax.axvline(.5, color="white", lw=4)
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-size, 0), cmap), ax=ax, orientation="horizontal", shrink=.4, aspect=30, pad=.03)
    cb.set_label("Change in risk rank (increases in white)"); cb.outline.set_linewidth(.5)
    save(fig, "figure_3")


def learning():
    c = pd.read_csv(C.TAB / "learning_curve.csv")
    top = json.loads((C.TAB / "learning_curve_all.json").read_text())["all"]
    g = c.groupby("share")["rank"].agg(["mean", "min", "max"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    x = 100 * g.index
    ax.fill_between(x, g["min"], g["max"], color="#dddddd", lw=0)
    ax.plot(x, g["mean"], color=INK, lw=1.4, marker="o", ms=3.5)
    ax.axhline(c.disclosed.iloc[0], color=HI, lw=1.6); ax.axhline(top, color=MID, lw=1, ls=(0, (4, 1.6)))
    ax.annotate("Disclosed cases", (101, c.disclosed.iloc[0]), xytext=(0, -4), textcoords="offset points", ha="right", va="top", fontsize=7.5)
    ax.annotate("All cases", (1, top), xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", fontsize=7.5)
    ax.annotate("Corrected", (60, g["mean"].loc[.6]), xytext=(0, -5), textcoords="offset points", ha="center", va="top", fontsize=7.5)
    ax.set(xlim=(0, 102), xlabel="Women with survey answers, %", ylabel="Average risk rank,\nwomen who never told anyone")
    save(fig, "figure_4")


def supplementary(d, est):
    q = pd.read_parquet(C.DATA / "scores.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3))                                     # S4 calibration
    for ax, name, y, lab in zip(axes, ("all", "disclosed"), (q.sv, q.told), ("a  All cases", "b  Disclosed cases")):
        b = pd.qcut(q[f"p_{name}"].rank(method="first"), 20, labels=False)
        g = q.assign(y=y.astype(float), b=b).groupby("b").apply(lambda x: pd.Series({"p": np.average(x[f"p_{name}"], weights=x.weight), "o": np.average(x.y, weights=x.weight)}), include_groups=False) * 100
        lim = 1.05 * g.to_numpy().max()
        ax.plot([0, lim], [0, lim], color=LIGHT, lw=.8); ax.plot(g.p, g.o, "o", ms=4, color=HI if name == "disclosed" else INK, mec="white", mew=.5)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted, %", ylabel="Observed, %"); ax.set_title(lab, loc="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(); save(fig, "figure_S4")
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 5.2), sharex=True)                      # S5 change in rank by country
    q["change"] = q.rank_disclosed - q.rank_random
    bins = np.arange(-40, 41, 2)
    for ax, c in zip(axes.flat, C.COUNTRIES):
        x = q[(q.country == c) & (q.sv == 1)]
        for t, col, lab in ((1, LIGHT, "Told someone"), (0, INK, "Never told anyone")):
            k = x[x.told == t]
            h, _ = np.histogram(k.change.clip(-40, 40), bins, weights=100 * k.weight / k.weight.sum())
            ax.fill_between(bins[:-1], h, step="post", color=col, lw=0, alpha=1) if t else ax.step(bins[:-1], h, where="post", color=col, lw=1.1, label=lab)
            if t: ax.plot([], [], color=col, lw=5, label=lab)
        ax.set_title(c, loc="left", fontsize=8); ax.set_ylim(0); ax.axvline(0, color=MID, lw=.5, ls=":")
    axes[1, 0].set_ylabel("Women, %"); axes[2, 1].set_xlabel("Risk rank, disclosed cases minus random cases")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7.5, handlelength=1.4, frameon=False); save(fig, "figure_S5")
    p = pd.read_csv(C.TAB / "placebo_draws.csv")                                           # S6 telling assigned at random
    labs = {"H1": "Change, never told anyone", "H2": "Change, never told minus told", "H3 union": "In a union", "H3 nocash": "No paid work for cash", "H3 nosay": "No say in decisions",
            "H4, corrected approved 40": "Gain from the correction"}
    p["H4, corrected approved 40"] = pd.read_csv(C.TAB / "placebo_gain.csv")["corrected approved 40"].reindex(p.index)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.6))
    for ax, letter, (k, lab) in zip(axes.flat, "abcdef", labs.items()):
        ax.hist(p[k].dropna(), 15, color=LIGHT, edgecolor="white", linewidth=.4); ax.axvline(est[k], color=HI, lw=1.8)
        ax.set_title(f"$\\bf{{{letter}}}$  {lab}", fontsize=7.6, loc="left"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    axes[1, 1].set_xlabel("Rank points"); fig.tight_layout(w_pad=1.2, h_pad=1.2); save(fig, "figure_S6")
    t = pd.read_csv(C.TAB / "tuning.csv")                                                  # S2 penalties
    fig, axes = plt.subplots(1, t.label.nunique(), figsize=(WIDTH, 2.3))
    for ax, (lab, x) in zip(np.atleast_1d(axes), t.groupby("label", sort=False)):
        for (a, g), ls in zip(x.groupby("a"), ("-", (0, (4, 1.6)), (0, (1, 1)), (0, (6, 1, 1, 1)))):
            ax.plot(g.lam, g.loss, color=INK, ls=ls, lw=1, label=f"{a:g}")
        b = x.loc[x.loss.idxmin()]
        ax.plot(b.lam, b.loss, "o", color=HI, ms=4); ax.set_xscale("log"); ax.set_title(lab.capitalize(), loc="left", fontsize=8)
        ax.set_ylim(x.loss.min() - .05 * np.ptp(x.loss), np.quantile(x.loss, .9)); ax.tick_params(labelsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel("Log loss, held-out women"); np.atleast_1d(axes)[0].legend(title="Share of L1", fontsize=6.5, title_fontsize=6.5)
    fig.supxlabel("Penalty", fontsize=8); fig.tight_layout(); save(fig, "figure_S2")
    k = pd.read_csv(C.TAB / "coefficients.csv").set_index("term")                          # S3 coefficients of two models
    k = k[(k.index != "intercept") & ~k.index.str.startswith("file=")]                     # answers of the women only
    k["gap"] = k.disclosed - k.random
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    ax.plot(k.random, k.gap, "o", ms=4.2, color=INK, mec="white", mew=.4)
    lo, hi = k.random.min(), k.random.max(); right = hi + .12 * (hi - lo); top = k.gap.abs().nlargest(8).index
    ax.plot([lo - .05 * (hi - lo), hi + .06 * (hi - lo)], [0, 0], color=LIGHT, lw=.8, zorder=0)
    ys = k.gap[top].sort_values(ascending=False); step = .075 * (k.gap.max() - k.gap.min()); at = ys.to_numpy().copy()
    for _ in range(200):                                                                  # names in one column, moved apart until none overlap
        for i in range(len(at) - 1):
            short = step - (at[i] - at[i + 1])
            if short > 1e-9: at[i] += short / 2; at[i + 1] -= short / 2
    for t, y in zip(ys.index, at):
        group, answer = S.term(t)
        ax.plot([k.random[t], right - .01 * (hi - lo)], [k.gap[t], y], color=MID, lw=.4, zorder=0)
        ax.text(right, y, f"{group}, {answer[:1].lower() + answer[1:]}", fontsize=6.8, va="center")
    ax.set(xlabel="Log-odds, random cases", ylabel="Log-odds, disclosed minus random cases", xlim=(lo - .05 * (hi - lo), right + .75 * (hi - lo)))
    ax.set_xticks([x for x in ax.get_xticks() if lo - .05 * (hi - lo) <= x <= hi + .1]); ax.spines["bottom"].set_bounds(lo - .05 * (hi - lo), right); fig.tight_layout(); save(fig, "figure_S3")
    v = d[d.sv == 1]                                                                       # S1 never told by age and country
    a = v.assign(age=pd.cut(v.age, [14, 19, 24, 29, 34, 39, 44, 49], labels=[17, 22, 27, 32, 37, 42, 47]).astype(float))
    fig, axes = plt.subplots(3, 3, figsize=(WIDTH, 4.8), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, C.COUNTRIES):
        g = a[a.country == c].groupby("age").apply(lambda x: pd.Series({"m": 100 * np.average(1 - x.told, weights=x.dweight), "n": len(x)}), include_groups=False)
        g = g[g.n >= 25]
        ax.plot(g.index, g.m, color=INK, lw=1.2, marker="o", ms=3); ax.set_title(c, loc="left", fontsize=8); ax.set(ylim=(0, 100), xticks=[17, 27, 37, 47])
    axes[1, 0].set_ylabel("Never told anyone, %"); axes[2, 1].set_xlabel("Age in years, middle of the age group"); fig.tight_layout(); save(fig, "figure_S1")


if __name__ == "__main__":
    C.FIG.mkdir(parents=True, exist_ok=True)
    d = E.women()
    est = pd.read_csv(C.TAB / "estimates.csv", index_col=0)["estimate"]
    map_figure(d); curves(); heat(est); learning(); supplementary(d, est)
    print("figures written")
