"""LaTeX tables of the project's results, ready to paste into the paper.

    python experiments/gen_latex.py                      # every table, both styles
    python experiments/gen_latex.py dirfar_defenses --style single

Each table is printed to stdout and written under ``experiments/tables/`` as
``<table>_<style>.tex``. Two styles per table:

* ``single`` -- a ``table`` that fits one column of a two-column paper, and
* ``double`` -- a ``table*`` spanning both columns, which has room for more operating points.

Every table needs ``\\usepackage{booktabs}``; nothing else beyond core LaTeX.

**The numbers come from the same machinery as the figures.** The curves are built by
``plot_results.build_curves``, restricted to the one family and known configuration a table reads,
so a value here is the value the corresponding figure draws (``ConfigIdentification.dir_at``
reads it off the drawn curve). Corpus and defense names follow the cross-dataset figures'
spelling (``plot_results.CROSS_DATASET_LABELS``), since both go in the paper.

Tables are a registry (:data:`TABLES`), name -> builder, so adding one is a function and a line.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np

import plot_results as P

TABLES_DIR = P.REPO_ROOT / "experiments" / "tables"

#: Spelling of the two styles in the file names and on the command line.
STYLES = ("single", "double")


# --- shared formatting ---------------------------------------------------------

def format_rate(value: float | None, leading_zero: bool = True) -> str:
    """A share to three decimals, ``--`` when missing, ``$<$0.001`` when positive but below it.

    The floor case exists for the chance rows: WildChat's proportional guesser identifies a
    few users in ten thousand, which three decimals would print as a misleading flat zero.
    ``leading_zero=False`` writes ``.237`` for ``0.237``, the usual convention for a quantity
    bounded by 1, where a table is short of width.
    """
    if value is None or not np.isfinite(value):
        return "--"
    text = "$<$0.001" if 0 < value < 0.0005 else f"{value:.3f}"
    return text if leading_zero else text.replace("0.", ".", 1)


def format_se(se: float | None, leading_zero: bool = True) -> str:
    r"""A standard error as a smaller subscript after its value, or nothing if there is none.

    ``\textsubscript`` is in the LaTeX kernel, so no package is needed. Three decimals, like the
    value it qualifies.
    """
    if se is None or not np.isfinite(se):
        return ""
    text = f"{se:.3f}" if leading_zero else f"{se:.3f}".replace("0.", ".", 1)
    return rf"\textsubscript{{$\pm${text}}}"


def format_far(far: float) -> str:
    """An operating point as the figures' FAR axis writes it: ``0.05``, ``0.1``, ``1.0``."""
    return "1.0" if far == 1.0 else f"{far:g}"


def latex_escape(text: str) -> str:
    """Escape the LaTeX specials that can occur in a label here."""
    for char, escaped in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                          ("_", r"\_"), ("#", r"\#")):
        text = text.replace(char, escaped)
    return text


def wrap_table(style: str, caption: str, label: str, body: list[str], preamble: str,
               size: str = r"\small") -> str:
    """The float around a tabular: ``table`` for one column, ``table*`` across both."""
    environment = "table*" if style == "double" else "table"
    return "\n".join([
        preamble,
        rf"\begin{{{environment}}}[t]",
        r"\centering",
        size,
        *body,
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\end{{{environment}}}",
        "",
    ])


# --- table: DIR at fixed FARs, by defense -------------------------------------

#: The defenses this table compares, in row order. ``embad_gemini`` and DP-MLM
#: (``dp_mlm_var_a10``, SWE-Chat only) are left out by choice (2026-12-20): ``embad_summary`` is
#: the EmBad arm the paper reports. A defense with no run on a corpus simply has no row in that
#: corpus's block (single style) or shows ``--`` (double style).
DIRFAR_DEFENSES = (P.NO_DEFENSE, "styleremix", "openanonymity", "embad_summary")

#: Row labels: the cross-dataset figures' spelling ("EmBad" for the summary arm), with DP-MLM
#: shortened from the registry's "DP-MLM ± (A=0.1)" -- it is the only DP-MLM arm in the table.
DIRFAR_DEFENSE_LABELS = {**P.CROSS_DATASET_DEFENSE_LABELS, "dp_mlm_var_a10": "DP-MLM"}

#: The corpora with defended runs, in block order. VisionArena-Chat has none.
DIRFAR_DATASETS = ("wildchat", "swe_chat")

#: Defended runs exist for this representation only.
DIRFAR_FEATURE = "gemini_embedding_2"

#: The attacks a table may be drawn for (``--attack``); the default is the logistic regression
#: (2026-12-20), the strongest attack measured on both corpora.
DIRFAR_ATTACKS = ("nearest_neighbor", "wccn", "logistic_sgd")
DIRFAR_DEFAULT_ATTACK = "logistic_sgd"

#: Spelled out where the table names its attack, in the caption.
ATTACK_PROSE = {"nearest_neighbor": "nearest-neighbor", "wccn": "nearest-centroid",
                "logistic_sgd": "logistic-regression"}

#: The known side [0, 75%), as on the cross-dataset DIR-FAR figure.
DIRFAR_CONFIG = "known0075"

#: Operating points, by default the cross-dataset figure's x ticks plus 0.03 and 0.3 in their
#: place (2026-12-20). FAR 1.0 rejects nothing, so it is the closed-set top-1.
DIRFAR_DEFAULT_FARS = (0.01, 0.03, 0.1, 0.3, 1.0)

#: The single-column table's operating points: the same minus 0.01 (2026-12-20). One column has
#: room for four once every cell carries its standard error.
DIRFAR_SINGLE_FARS = (0.03, 0.1, 0.3, 1.0)


def dirfar_curves(attack: str, level: str, jobs: int, bootstrap: int) -> dict:
    """``{(dataset, defense): ConfigIdentification}`` for one attack, at :data:`DIRFAR_CONFIG`.

    One build per corpus, restricted to the one curve family and configuration the table reads.
    Diagnostics from the plotter go to stderr, keeping stdout pure LaTeX.

    ``bootstrap`` replicates give each curve its ``ci_se`` column (the standard error a cell
    prints). Only the table's own runs are read even then: every run of a corpus scores the same
    test quarter, so they all carry the same users, and the resampled universe -- hence every
    replicate, under the fixed seed -- is the one a full ``plot_results.py --bands`` sweep draws.
    """
    family = "identification_authors" if level == "author" else "identification"
    curves = {}
    with contextlib.redirect_stdout(sys.stderr):
        runs = [run for run in P.discover_runs(P.RESULTS_DIR)
                if run.dataset in DIRFAR_DATASETS and run.defense in DIRFAR_DEFENSES
                and run.feature == DIRFAR_FEATURE and run.attack == attack]
        for dataset in DIRFAR_DATASETS:
            group = [run for run in runs if run.dataset == dataset]
            if not group:
                continue
            built = P.build_curves(group, bootstrap, jobs, needed=group,
                                   configs={DIRFAR_CONFIG}, families={family})[family]
            for run in group:
                curve = built.get(run, {}).get(DIRFAR_CONFIG)
                if curve is not None:
                    curves[(run.dataset, run.defense)] = curve
    return curves


def se_at(curve, far: float) -> float:
    """The curve's bootstrap standard error at one FAR (NaN without replicates)."""
    table = curve.curve
    if "ci_se" not in table.columns:
        return float("nan")
    return float(np.interp(far, table["false_accept_rate"], table["ci_se"]))


def chance_at(curve, far: float) -> float:
    """The drawn chance line at one FAR, read the way :func:`P.draw_identification_panel` does."""
    table = curve.curve
    column = ("random_proportional" if table["random_proportional"].notna().all() else "random")
    return float(np.interp(far, table["false_accept_rate"], table[column]))


def dirfar_defenses_tables(args) -> dict[str, str]:
    """DIR of one attack at several FAR operating points, one row per defense.

    Every cell is the DIR-FAR curve read at that FAR (``ConfigIdentification.dir_at``), i.e. the
    value the figure draws there. **The two styles lay the same numbers out differently**:

    * ``double`` puts the corpora side by side, one block of FAR columns each, with a row per
      defense; a defense a corpus has no run of (DP-MLM on WildChat) shows ``--``.
    * ``single`` stacks the corpora as row groups under one block of FAR columns, which is what
      fits a column's width.

    **A low FAR on SWE-Chat is interpolation, not measurement**: its known side leaves 22
    out-of-set users, so one of them is ~0.045 of FAR, and between attained operating points the
    curve is a straight line. The caption prints the counts so a reader can judge that.

    The ``Random guessing`` row is the figure's grey dashed line at the same FAR: a chance
    detector in front of the proportional guesser, which depends only on the corpus and the known
    side.
    """
    level, attack, fars = args.level, args.attack, tuple(args.far)
    curves = dirfar_curves(attack, level, args.jobs, args.bootstrap)
    unit = "users" if level == "author" else "documents"

    # Population counts per corpus, from its undefended curve: the in-set / out-of-set split is
    # the same for every defense of a corpus, since a defense moves no author and no known-side
    # cut.
    reference, counts = {}, {}
    for dataset in DIRFAR_DATASETS:
        first = curves.get((dataset, P.NO_DEFENSE)) or next(
            (curve for (name, _), curve in curves.items() if name == dataset), None)
        if first is None:
            continue
        reference[dataset] = first
        total = first.n_users if first.level == "author" else first.n_documents
        counts[dataset] = (total - first.n_ood, first.n_ood)
    datasets = [dataset for dataset in DIRFAR_DATASETS if dataset in reference]
    defenses = [defense for defense in DIRFAR_DEFENSES
                if any((dataset, defense) in curves for dataset in datasets)]

    def cells(dataset: str, defense: str | None) -> list[str]:
        """One corpus's FAR cells for a defense, or for the chance line when ``defense`` is None."""
        if defense is None:
            return [format_rate(chance_at(reference[dataset], far)) for far in fars]
        curve = curves.get((dataset, defense))
        return [format_rate(curve.dir_at(far)) if curve is not None else "--" for far in fars]

    far_headers = " & ".join(format_far(far) for far in fars)
    listed = (", ".join(format_far(far) for far in fars[:-1]) + f" and {format_far(fars[-1])}"
              if len(fars) > 1 else format_far(fars[0]))
    population = "; ".join(
        f"{P.CROSS_DATASET_LABELS[dataset]}: {counts[dataset][0]:,} in-set and "
        f"{counts[dataset][1]:,} out-of-set {unit}" for dataset in datasets)
    what = ("the share of in-set users linked at least once by a document that is both accepted "
            "and ranked top-1" if level == "author" else
            "the share of in-set documents both accepted and ranked top-1")
    who = ("the share of out-of-set users with any document accepted" if level == "author" else
           "the share of out-of-set documents accepted")
    caption = (f"Detection-and-identification rate (DIR) of the {ATTACK_PROSE[attack]} attack on "
               f"the embedding, by defense, at FAR {listed}, with the known side [0, 75\\%). "
               f"DIR is {what}; FAR is {who}."
               + (" At FAR 1.0 nothing is rejected, so that column is the closed-set top-1."
                  if 1.0 in fars else "")
               + f" {population}.")
    preamble = (f"% Generated by experiments/gen_latex.py dirfar_defenses -- do not edit by hand.\n"
                f"% Attack {attack}; level {level}; known side {DIRFAR_CONFIG}; feature "
                f"{DIRFAR_FEATURE}; requires \\usepackage{{booktabs}}.")
    label = "tab:dirfar-defenses"
    tables = {}

    if "double" in args.styles:
        width = len(fars)
        spec = "l" + ("c" * width) * len(datasets)
        header = " & ".join(
            rf"\multicolumn{{{width}}}{{c}}{{{latex_escape(P.CROSS_DATASET_LABELS[dataset])}}}"
            for dataset in datasets)
        rules = " ".join(rf"\cmidrule(lr){{{2 + index * width}-{1 + (index + 1) * width}}}"
                         for index in range(len(datasets)))
        rows = [" & ".join([latex_escape(DIRFAR_DEFENSE_LABELS[defense]),
                            *(cell for dataset in datasets for cell in cells(dataset, defense))])
                + r" \\" for defense in defenses]
        chance = " & ".join(["Random guessing",
                             *(cell for dataset in datasets for cell in cells(dataset, None))])
        body = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                rf" & {header} \\", rules,
                rf"Defense / FAR & {' & '.join([far_headers] * len(datasets))} \\", r"\midrule",
                *rows, r"\midrule", chance + r" \\", r"\bottomrule", r"\end{tabular}"]
        tables["double"] = wrap_table("double", caption, label, body, preamble)

    if "single" in args.styles:
        # **Its own layout, by request (2026-12-20)**: a two-row header -- "Defense" centred
        # down both rows (`multirow`), "FAR" over the operating points -- each cell's bootstrap
        # standard error as a subscript, and the lowest DIR of each corpus and FAR in bold.
        #
        # **Sized to fit a 241 pt column (ACM, USENIX; IEEE's is 252 pt)**: four columns of
        # value plus SE measured 309 pt at the double table's settings. Each of these was needed,
        # measured in a two-column `article`: \footnotesize, no leading zeros (".237"), 3 pt
        # column padding, none at the outer edges (`@{}`), and no indent under the corpus rows.
        # Together ~239 pt.
        single_fars = tuple(args.single_far)
        spec = "@{}l" + "c" * len(single_fars) + "@{}"
        lines = []
        for position, dataset in enumerate(datasets):
            if position:
                lines.append(r"\midrule")
            # `@{}l`, like the table's own first column, so the heading lines up with its rows.
            lines.append(rf"\multicolumn{{{1 + len(single_fars)}}}{{@{{}}l}}"
                         rf"{{\textit{{{latex_escape(P.CROSS_DATASET_LABELS[dataset])}}}}} \\")
            present = [defense for defense in defenses if (dataset, defense) in curves]
            # Lowest DIR per FAR, compared at the printed precision, so cells that read the same
            # are bolded together rather than one winning on a digit nobody sees. The chance row
            # is not a defense and never competes.
            shown = {(defense, far): round(curves[(dataset, defense)].dir_at(far), 3)
                     for defense in present for far in single_fars}
            lowest = {far: min(shown[(defense, far)] for defense in present)
                      for far in single_fars}
            for defense in present:
                curve = curves[(dataset, defense)]
                row = [latex_escape(DIRFAR_DEFENSE_LABELS[defense])]
                for far in single_fars:
                    value = format_rate(curve.dir_at(far), leading_zero=False)
                    if shown[(defense, far)] == lowest[far]:
                        value = rf"\textbf{{{value}}}"
                    row.append(value + format_se(se_at(curve, far), leading_zero=False))
                lines.append(" & ".join(row) + r" \\")
            lines.append(" & ".join(["Random guessing",
                                     *(format_rate(chance_at(reference[dataset], far),
                                                   leading_zero=False)
                                       for far in single_fars)]) + r" \\")
        listed_single = (", ".join(format_far(far) for far in single_fars[:-1])
                         + f" and {format_far(single_fars[-1])}" if len(single_fars) > 1
                         else format_far(single_fars[0]))
        caption_single = (
            caption.replace(f"at FAR {listed},", f"at FAR {listed_single},")
            + f" Subscripts are standard errors from {args.bootstrap:,} bootstrap resamples of "
              f"users; bold marks the lowest DIR per corpus and FAR.")
        if 1.0 not in single_fars:
            caption_single = caption_single.replace(
                " At FAR 1.0 nothing is rejected, so that column is the closed-set top-1.", "")
        body = [r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                rf"\multirow{{2}}{{*}}{{Defense}} & \multicolumn{{{len(single_fars)}}}{{c}}{{FAR}} \\",
                rf"\cmidrule(lr){{2-{1 + len(single_fars)}}}",
                rf" & {' & '.join(format_far(far) for far in single_fars)} \\", r"\midrule",
                *lines, r"\bottomrule", r"\end{tabular}"]
        tables["single"] = wrap_table(
            "single", caption_single, f"{label}-single", body,
            preamble.replace(r"requires \usepackage{booktabs}.",
                             r"requires \usepackage{booktabs} and \usepackage{multirow}."),
            size=r"\footnotesize")
    return tables


#: Every table this script can write, name -> builder. A builder takes the parsed arguments and
#: returns ``{style: LaTeX source}`` for the styles requested.
TABLES = {
    "dirfar_defenses": dirfar_defenses_tables,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tables", nargs="*", default=[], metavar="TABLE",
                        help=f"Tables to write (default: all). One of: {', '.join(TABLES)}.")
    parser.add_argument("--style", choices=(*STYLES, "both"), default="both",
                        help="single: a one-column `table`; double: a two-column `table*`; "
                             "both (default).")
    parser.add_argument("--far", nargs="+", type=float, default=list(DIRFAR_DEFAULT_FARS),
                        help=f"FAR operating points, the table's columns (default: "
                             f"{' '.join(format_far(far) for far in DIRFAR_DEFAULT_FARS)}; 1.0 "
                             f"is the closed-set top-1).")
    parser.add_argument("--single-far", nargs="+", type=float, default=list(DIRFAR_SINGLE_FARS),
                        help=f"FAR operating points in the single-column table (default: "
                             f"{' '.join(format_far(far) for far in DIRFAR_SINGLE_FARS)}).")
    parser.add_argument("--bootstrap", type=int, default=P.BOOTSTRAP_REPLICATES,
                        help=f"Bootstrap resamples of users behind the standard errors (default: "
                             f"{P.BOOTSTRAP_REPLICATES}, the number the figures publish with "
                             f"--bands; 0 drops the SEs).")
    parser.add_argument("--attack", choices=DIRFAR_ATTACKS, default=DIRFAR_DEFAULT_ATTACK,
                        help=f"Which attack's DIR to tabulate (default: {DIRFAR_DEFAULT_ATTACK}).")
    parser.add_argument("--level", choices=("author", "doc"), default="author",
                        help="Count users (author, the default; the cross-dataset figure's "
                             "level) or documents.")
    parser.add_argument("--output-dir", type=Path, default=TABLES_DIR,
                        help=f"Where the .tex files go (default: {TABLES_DIR}).")
    parser.add_argument("--jobs", type=int, default=P.default_workers(),
                        help="Worker processes for the curve build.")
    args = parser.parse_args()
    unknown = [name for name in args.tables if name not in TABLES]
    if unknown:
        parser.error(f"unknown table(s) {', '.join(unknown)}; choose from {', '.join(TABLES)}")
    args.styles = STYLES if args.style == "both" else (args.style,)
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.tables or TABLES:
        for style, source in TABLES[name](args).items():
            path = args.output_dir / f"{name}_{style}.tex"
            path.write_text(source)
            print(source)
            print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
