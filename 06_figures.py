"""
06_make_paper_figures.py
========================
Assembles the per-scenario PNGs that scripts 01-05 already wrote into
`results/` into the multi-panel figures referenced by the manuscript.

RUN THIS LAST, after 01-04 have been run for all four scenarios and 05 once.
It re-reads existing output only; it does not re-train anything.

INPUT FILES IT LOOKS FOR (all inside RESULTS_DIR)
-------------------------------------------------
  from 01_dataset_summary.py
      hist_cascade_n1load.png   hist_cascade_n2load.png
      hist_cascade_n1wind.png   hist_cascade_n2wind.png

  from 04_interpretability.py
      perm_importance_n1load.png  perm_importance_n2load.png
      perm_importance_n1wind.png  perm_importance_n2wind.png
      shap_summary_n1load.png     shap_summary_n2load.png
      shap_summary_n1wind.png     shap_summary_n2wind.png

  from 02_main_benchmark.py
      benchmark_n1load.csv  benchmark_n2load.csv
      benchmark_n1wind.csv  benchmark_n2wind.csv

  from 01_dataset_summary.py
      dataset_summary.csv

  from 05_aggregate_results.py
      paper_tables/fig_f1_comparison.png

OUTPUT (written to RESULTS_DIR/paper_figures/, ready for \includegraphics)
--------------------------------------------------------------------------
  fig_cascade_hist.png     -> new Fig. (cascade-size distributions)
  fig_perm_importance.png  -> replaces Permutation_importance_scenarios.png
  fig_shap_summary.png     -> replaces n1n2.pdf
  fig_confusion.png        -> new Fig. (confusion matrices)
  fig_f1_comparison.png    -> replaces final_correct_plot.pdf  (copied)

NOTE ON THE CONFUSION MATRICES
------------------------------
02_main_benchmark.py saves confusion figures as 2x3 grids of ALL six models
(confusion_<scen>_4F_stratified.png), which cannot be tiled into a clean
four-panel figure. This script therefore redraws the confusion matrix for the
best model in each scenario from the per-class recall and the class counts
already logged in benchmark_*.csv and dataset_summary.csv. Because each sample
is tested exactly once per repeat, the counts follow directly:

    row0 total = N_REPEATS * class0 ,  TN = Recall_C0 * row0 , FP = row0 - TN
    row1 total = N_REPEATS * class1 ,  TP = Recall_C1 * row1 , FN = row1 - TP

Recall in the CSV is the unweighted mean over folds rather than the pooled
value, so counts can differ from the exact pooled totals by well under 1%.
If you want exact counts instead, add these three lines to the end of the
model loop in 02_main_benchmark.py (just before `fold_scores[name] = f1s`):

    pd.DataFrame(cm_total, index=['true0','true1'],
                 columns=['pred0','pred1']).to_csv(os.path.join(
        OUTPUT_DIR, f"cm_{ACTIVE_SCENARIO}_{name}_{k_features}F_"
                    f"{'grouped' if groups_vec is not None else 'stratified'}.csv"))

rerun 02, and this script will pick those files up automatically.
"""

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# EDIT THIS IF YOUR results/ FOLDER IS SOMEWHERE ELSE
# ============================================================

RESULTS_DIR = "results"
OUT_DIR = os.path.join(RESULTS_DIR, "paper_figures")

N_REPEATS = 5          # must match N_REPEATS in config.py
DPI = 400

# ============================================================


SCEN_LABEL = {
    'n1load': 'N-1 Load',
    'n2load': 'N-2 Load',
    'n1wind': 'N-1 Wind',
    'n2wind': 'N-2 Wind'
}


# Panel orders. These MUST match the (a)-(d) order stated in each caption.

ORDER_ABCD_LOADFIRST = [
    'n1load',
    'n2load',
    'n1wind',
    'n2wind'
]

ORDER_ABCD_PERM = [
    'n1load',
    'n2load',
    'n1wind',
    'n2wind'
]

ORDER_ABCD_SHAP = [
    'n1wind',
    'n1load',
    'n2wind',
    'n2load'
]


os.makedirs(OUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

def _font(size):
    for cand in (
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
        "Arial Bold.ttf"
    ):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue

    return ImageFont.load_default()


def tile_2x2(
    scenarios,
    pattern,
    out_name,
    letters=True,
    pad=14,
    bg="white"
):
    """Tile four PNGs into a 2x2 panel with (a)-(d) labels."""

    paths = [
        os.path.join(
            RESULTS_DIR,
            pattern.format(s=s)
        )
        for s in scenarios
    ]

    missing = [
        p for p in paths
        if not os.path.exists(p)
    ]

    if missing:
        print(
            f"[skip] {out_name}: missing "
            f"{[os.path.basename(m) for m in missing]}"
        )
        return False

    ims = [
        Image.open(p).convert("RGB")
        for p in paths
    ]

    # normalise panel size to the largest, preserving aspect ratio
    cw = max(i.width for i in ims)
    ch = max(i.height for i in ims)

    resized = []

    for im in ims:
        canvas = Image.new(
            "RGB",
            (cw, ch),
            bg
        )

        sc = min(
            cw / im.width,
            ch / im.height
        )

        im2 = im.resize(
            (
                int(im.width * sc),
                int(im.height * sc)
            ),
            Image.LANCZOS
        )

        canvas.paste(
            im2,
            (
                (cw - im2.width) // 2,
                (ch - im2.height) // 2
            )
        )

        resized.append(canvas)

    sheet = Image.new(
        "RGB",
        (
            2 * cw + 3 * pad,
            2 * ch + 3 * pad
        ),
        bg
    )

    pos = [
        (pad, pad),
        (2 * pad + cw, pad),
        (pad, 2 * pad + ch),
        (2 * pad + cw, 2 * pad + ch)
    ]

    for im, xy in zip(resized, pos):
        sheet.paste(im, xy)

    if letters:
        d = ImageDraw.Draw(sheet)

        f = _font(
            max(20, cw // 26)
        )

        for (x, y), lab in zip(pos, "abcd"):
            d.text(
                (x + 6, y + 4),
                f"({lab})",
                fill="black",
                font=f
            )

    sheet.save(
        os.path.join(OUT_DIR, out_name),
        dpi=(DPI, DPI)
    )

    print(
        f"[ok]   {out_name}  "
        f"({sheet.width}x{sheet.height} px)"
    )

    return True


def best_model(
    scen,
    features=4,
    cv='RepeatedStratified'
):
    """Best model by macro F1 for a scenario,
    read from benchmark_<scen>.csv.
    """

    f = os.path.join(
        RESULTS_DIR,
        f"benchmark_{scen}.csv"
    )

    b = pd.read_csv(f)

    g = b[
        (b.Features == features) &
        (b.CV == cv)
    ]

    r = g.loc[
        g.F1_macro.idxmax()
    ]

    return r


def confusion_counts(
    scen,
    features=4
):
    """Exact pooled counts if cm_*.csv exists,
    else reconstruct from recalls.
    """

    r = best_model(
        scen,
        features
    )

    model = r.Model

    exact = os.path.join(
        RESULTS_DIR,
        f"cm_{scen}_{model}_{features}F_stratified.csv"
    )

    if os.path.exists(exact):

        cm = pd.read_csv(
            exact,
            index_col=0
        ).values.astype(float)

        return model, cm, True

    ds = pd.read_csv(
        os.path.join(
            RESULTS_DIR,
            "dataset_summary.csv"
        )
    )

    row = ds[
        ds.scenario == SCEN_LABEL[scen]
    ].iloc[0]

    n0 = float(row['class0']) * N_REPEATS
    n1 = float(row['class1']) * N_REPEATS

    tn = r.Recall_C0 * n0
    fp = n0 - tn

    tp = r.Recall_C1 * n1
    fn = n1 - tp

    return (
        model,
        np.array([
            [tn, fp],
            [fn, tp]
        ]),
        False
    )


def make_confusion_figure(
    out_name="fig_confusion.png"
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.6, 7.2),
        dpi=DPI
    )

    axes = axes.ravel()

    any_exact = False
    any_approx = False


    for ax, scen, lab in zip(
        axes,
        ORDER_ABCD_LOADFIRST,
        "abcd"
    ):

        try:

            model, cm, exact = confusion_counts(
                scen
            )

        except (
            FileNotFoundError,
            IndexError
        ) as e:

            ax.axis('off')

            ax.set_title(
                f"({lab}) {SCEN_LABEL[scen]} - missing"
            )

            print(
                f"[warn] confusion panel {scen}: {e}"
            )

            continue


        any_exact |= exact
        any_approx |= not exact


        # ----------------------------------------------------
        # Calculate row-normalized confusion matrix
        # ----------------------------------------------------

        rates = (
            cm /
            cm.sum(
                axis=1,
                keepdims=True
            ).clip(min=1)
        )


        # ----------------------------------------------------
        # Draw confusion matrix
        # ----------------------------------------------------

        ax.imshow(
            rates,
            cmap='Greys',
            vmin=0,
            vmax=1
        )


        # ----------------------------------------------------
        # Add counts and percentages
        # ----------------------------------------------------

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,.0f}\n"
                    f"({rates[i, j] * 100:.1f}%)",

                    ha='center',
                    va='center',

                    fontsize=9,

                    color=(
                        'white'
                        if rates[i, j] > 0.55
                        else 'black'
                    )
                )


        # ----------------------------------------------------
        # FIXED Y-AXIS LABELS
        #
        # IMPORTANT:
        # Set ticks and labels only ONCE.
        # ----------------------------------------------------

        ax.set_yticks([0, 1])

        ax.set_yticklabels(
            [
                'True Class 0',
                'True Class 1'
            ],

            fontsize=8,

            rotation=90,

            va='center',
            ha='center'
        )


        # ----------------------------------------------------
        # X-axis labels
        # ----------------------------------------------------

        ax.set_xticks([0, 1])

        ax.set_xticklabels(
            [
                'Pred. Class 0',
                'Pred. Class 1'
            ],

            fontsize=8
        )


        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------

        ax.set_title(
            f"({lab}) "
            f"{SCEN_LABEL[scen]} - {model}",
            fontsize=10
        )


        # ----------------------------------------------------
        # Axis limits
        # ----------------------------------------------------

        ax.set_xlim(
            -0.5,
            1.5
        )

        ax.set_ylim(
            1.5,
            -0.5
        )


        # ----------------------------------------------------
        # Border around confusion matrix
        # ----------------------------------------------------

        for sp in ax.spines.values():

            sp.set_visible(True)
            sp.set_color('black')


    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------

    fig.tight_layout(
        pad=1.2
    )

    fig.subplots_adjust(
        left=0.10
    )


    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    fig.savefig(
        os.path.join(
            OUT_DIR,
            out_name
        ),

        dpi=DPI,

        bbox_inches='tight'
    )

    plt.close(fig)


    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    kind = (
        "exact pooled counts"
        if any_exact and not any_approx
        else
        "reconstructed counts"
        if any_approx and not any_exact
        else
        "mixed"
    )

    print(
        f"[ok]   {out_name}  ({kind})"
    )


def copy_f1():

    src = os.path.join(
        RESULTS_DIR,
        "paper_tables",
        "fig_f1_comparison.png"
    )

    if not os.path.exists(src):

        print(
            "[skip] fig_f1_comparison.png: "
            "run 05_aggregate_results.py first"
        )

        return

    shutil.copy(
        src,
        os.path.join(
            OUT_DIR,
            "fig_f1_comparison.png"
        )
    )

    print(
        "[ok]   fig_f1_comparison.png  (copied)"
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

if __name__ == '__main__':

    print(
        f"Reading from : "
        f"{os.path.abspath(RESULTS_DIR)}"
    )

    print(
        f"Writing to   : "
        f"{os.path.abspath(OUT_DIR)}\n"
    )


    # --------------------------------------------------------
    # Cascade histogram
    # --------------------------------------------------------

    tile_2x2(
        ORDER_ABCD_LOADFIRST,
        "hist_cascade_{s}.png",
        "fig_cascade_hist.png"
    )


    # --------------------------------------------------------
    # Permutation importance
    # --------------------------------------------------------

    tile_2x2(
        ORDER_ABCD_PERM,
        "perm_importance_{s}.png",
        "fig_perm_importance.png"
    )


    # --------------------------------------------------------
    # SHAP summary
    # --------------------------------------------------------

    tile_2x2(
        ORDER_ABCD_SHAP,
        "shap_summary_{s}.png",
        "fig_shap_summary.png"
    )


    # --------------------------------------------------------
    # Confusion matrices
    # --------------------------------------------------------

    make_confusion_figure()


    # --------------------------------------------------------
    # F1 comparison
    # --------------------------------------------------------

    copy_f1()


    # --------------------------------------------------------
    # Print best model per scenario
    # --------------------------------------------------------

    print(
        "\nBest model per scenario "
        "(4F, repeated stratified CV):"
    )

    for s in ORDER_ABCD_LOADFIRST:

        try:

            r = best_model(s)

            print(
                f"  {SCEN_LABEL[s]:10s} "
                f"{r.Model:5s} "
                f"acc={r.Accuracy:.2f}% "
                f"F1={r.F1_macro:.3f}"
            )

        except Exception as e:

            print(
                f"  {SCEN_LABEL[s]:10s} "
                f"unavailable ({e})"
            )


    print(
        "\nCheck these against the model names "
        "hard-coded in the Fig. caption for "
        "the confusion matrices, and update "
        "the caption if they differ."
    )

    print(
        f"\nCopy the five PNGs in "
        f"{OUT_DIR} next to your .tex file."
    )