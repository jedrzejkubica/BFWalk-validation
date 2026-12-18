############################################################################################
# Copyright (C) Jędrzej Kubica, Nicolas Thierry-Mieg, 2026
#
# This file was written by Jędrzej Kubica and Nicolas Thierry-Mieg
# (CNRS, France) Nicolas.Thierry-Mieg@univ-grenoble-alpes.fr
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with this program.
# If not, see <https://www.gnu.org/licenses/>.
############################################################################################

import os
import sys
import argparse
import logging
import pathlib
import re

import matplotlib.pyplot


def parse_go_results(go_results_file):
    '''
    Parse GO enrichment table from PANTHER.
    Returns:
    - terms: list of dicts, one dict per GO term
    '''
    terms = []
    with open(go_results_file) as f:
        # first 5 lines of the file are empty (bug in PANTHER?)
        for i in range(5):
            line = f.readline()
            if line.strip():
                raise Exception(f"line {i + 1} should be empty: {line.strip()}")

        # analysis info should start with "Analysis Type..."
        line = f.readline()
        if not line.startswith("Analysis Type"):
            raise Exception(f"line 6 should start with Analysis Type: {line.strip()}")

        # log the analysis info 
        while not line.startswith("GO biological process complete"):
            if not line:
                raise Exception("header line not found")
            if line.strip():
                logger.info(line.strip().replace("\t", " "))
            line = f.readline()

        # read terms
        for line in f:
            if not line.strip():
                continue
            (term, ref, count, expected, direction, fold, p, fdr) = line.rstrip("\n").split("\t")
            match = re.search(r"\((GO:\d+)\)", term)
            terms.append({
                "go_id": match.group(1) if match else "",
                "term": re.sub(r"\s*\(GO:\d+\)", "", term),
                "count": int(count),
                "ref": int(ref),
                "expected": float(expected),
                "direction": direction,
                "fold": float(fold.strip("<> ")),  # >x becomes x
                "p": float(p),
                "fdr": float(fdr),
            })
    return(terms)


def main(go_results_file, fdr_cutoff=0.05, out_table="significant_terms.tsv",
         out_plot="dotplot.png", top=20, label_width=4.5):

    logger.info(f"Parsing GO enrichment results from {go_results_file}")

    terms = parse_go_results(go_results_file)

    # keep significant terms
    significant_terms = []
    for term in terms:
        if (term["fdr"] < fdr_cutoff) and (term["direction"] == "+"):
            significant_terms.append(term)

    # sort by FDR
    fdr_index = []
    for i in range(len(significant_terms)):
        fdr_index.append((significant_terms[i]["fdr"], i))
    fdr_index.sort()
    sorted_terms = []
    for (fdr, i) in fdr_index:
        sorted_terms.append(significant_terms[i])
    significant_terms = sorted_terms
    logger.info(f"Found {len(significant_terms)} significant terms at FDR < {fdr_cutoff}")

    columns = ["go_id", "term", "count", "ref", "expected", "fold", "p", "fdr"]
    with open(out_table, "w") as f:
        f.write("\t".join(columns) + "\n")
        for term in significant_terms:
            f.write("\t".join(str(term[column]) for column in columns) + "\n")
    logger.info(f"Saved table to {out_table}")

    # dot plot of the top terms
    top_terms = significant_terms[:top]
    top_terms.reverse()

    # fixed margins (in inches) instead of tight_layout(), so that the axes sit at
    # the same position in every output image whatever the length of the GO term
    # names: panels (a, b, c, d...) assembled from several dotplots then line up
    margin_left = label_width
    margin_right = 1.0     # room for the colorbar and its label
    margin_top = 0.3
    margin_bottom = 0.6
    cbar_gap = 0.15
    cbar_width = 0.15
    axes_width = 3.0
    axes_height = 0.35 * len(top_terms) + 0.6
    fig_width = margin_left + axes_width + cbar_gap + cbar_width + margin_right
    fig_height = margin_bottom + axes_height + margin_top

    fig = matplotlib.pyplot.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes([margin_left / fig_width, margin_bottom / fig_height,
                       axes_width / fig_width, axes_height / fig_height])
    cax = fig.add_axes([(margin_left + axes_width + cbar_gap) / fig_width, margin_bottom / fig_height,
                        cbar_width / fig_width, axes_height / fig_height])
    # dot size is proportional to the number of proteins annotated to each term
    plot = ax.scatter([t["fold"] for t in top_terms],
                      [t["term"] for t in top_terms],
                      s=[t["count"] * 5 for t in top_terms],
                      c=[t["fdr"] for t in top_terms],
                      cmap="Reds_r",
                      edgecolors="grey")
    fig.colorbar(plot, cax=cax, label="FDR")
    ax.set_xlabel("Fold enrichment")
    # no bbox_inches="tight": it would crop each image differently and undo the alignment
    fig.savefig(out_plot, dpi=300)
    matplotlib.pyplot.close(fig)

    logger.info(f"Saved plot to {out_plot}")


if __name__ == "__main__":
    script_name = os.path.basename(sys.argv[0])
    # configure logging, sub-modules will inherit this config
    logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.DEBUG)
    # set up logger: we want script name rather than 'root'
    logger = logging.getLogger(script_name)
    # silence matplotlib debug messages
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(
        prog=script_name,
        description="""
        Parse a GO enrichment table from Panther: keep over-represented terms below the FDR cutoff, save them as TSV and plot the top GO terms.
        """)
    parser.add_argument('--go_results',
                        help="Path to the PANTHER GO enrichment table TXT file",
                        type=pathlib.Path,
                        required=True)
    parser.add_argument('--fdr',
                        help="FDR cutoff (default: 0.05)",
                        type=float,
                        required=False,
                        default=0.05)
    parser.add_argument('--out_table',
                        help="Path to the output table of significant GO terms (default: significant_terms.tsv)",
                        type=pathlib.Path,
                        required=False,
                        default="significant_terms.tsv")
    parser.add_argument('--out_plot',
                        help="Path to the output plot (default: dotplot.png)",
                        type=pathlib.Path,
                        required=False,
                        default="dotplot.png")
    parser.add_argument('--top',
                        help="Number of top terms to plot (default: 20)",
                        type=int,
                        required=False,
                        default=20)
    parser.add_argument('--label_width',
                        help="Space reserved for the GO term labels, in inches; use the same value " +
                        "for all panels of a figure, increase it if long labels are cut (default: 4.5)",
                        type=float,
                        required=False,
                        default=4.5)

    args = parser.parse_args()

    try:
        main(args.go_results,
             fdr_cutoff=args.fdr,
             out_table=args.out_table,
             out_plot=args.out_plot,
             top=args.top,
             label_width=args.label_width)

    except Exception as e:
        # details on the issue should be in the exception name, print to stderr and die
        sys.stderr.write(f"ERROR in {script_name} : {repr(e)}\n")
        sys.exit(1)