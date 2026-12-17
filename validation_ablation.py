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
import pathlib
import logging

import scipy
import statistics
import numpy
import networkx
import matplotlib.pyplot

sys.path.append("/home/kubicaj/Software/BFWalk")
import data_parser

# set up logger, using inherited config, in case we get called as a module
logger = logging.getLogger(__name__)

matplotlib.pyplot.set_loglevel('warning')


def parse_ranks(ranks_file):
    """
    Parses a TSV ranks file (with header) with two columns: NODE, RANK

    Returns:
    - node2rank: dict with key=node, value=rank
    """
    node2rank = {}
    
    with open(ranks_file, 'r') as f:
        header = f.readline()
        if not header.startswith("NODE\t"):
            raise Exception("Ranks file problem, wrong format")

        for line in f:
            split_line = line.rstrip().split("\t")
            if len(split_line) != 2:
                raise Exception(f"Invalid line in ranks file: {line}")

            (node, rank) = split_line
            try:
                rank = int(rank)
            except ValueError:
                raise Exception(f"Invalid rank value in ranks file: {rank} is not an integer")
            node2rank[node] = rank

    return(node2rank)


def generate_random_ranks(n_left_out, network_size):
    """
    Generate ranks with a random classifier

    arguments:
    - n_left_out: number of left-out genes
    - network_size: total number of nodes in the network

    returns:
    - random_ranks: list of average ranks for the left-out genes across n iterations
    """

    # use the integers method of a Generator instance instead of numpy.random.randint
    # https://numpy.org/doc/2.1/reference/random/generated/numpy.random.randint.html
    rng = numpy.random.default_rng()

    # 1D numpy array for left-out gene ranks
    # size=len(left-out genes)
    random_ranks = numpy.zeros(n_left_out, dtype=numpy.uint64)

    n = 10000  # 10,000 iterations for convergence
    for i in range(n):
        # 1D numpy array for left-out gene ranks
        # size=len(left-out genes)
        tmp = rng.integers(low=1, high=network_size, endpoint = True, size=random_ranks.shape, dtype=numpy.uint64)
        tmp = numpy.sort(tmp)
        random_ranks += tmp

    for j in range(len(random_ranks)):
        avg_rank = random_ranks[j] / n
        random_ranks[j] = avg_rank
    
    return(random_ranks)


def ranks_to_curve(ranks, network_size):
    """
    Computes a curve and AUC of rank vs cumulative distributions of left-out nodes

    arguments:
    - ranks: list of ranks for the left-out nodes
    - network_size: total number of nodes in the network

    returns:
    - curve: list of cumulative distributions of left-out nodes
    - AUC: normalized area under the curve
    """
    curve = []
    
    for i in range(1, network_size + 1):
        curve.append(sum(rank <= i for rank in ranks))

    AUC = 0.0
    for i in range(1, len(curve)):
        AUC += (curve[i] + curve[i-1]) / 2

    max_possible = (len(curve) - 1) * len(ranks)  # maximum area: all left-out ranked at the top (rank=1)
    AUC_norm = AUC / max_possible

    return(curve, AUC_norm)


def plot_CDF(BFWalk_curve_alpha03, BFWalk_AUC_alpha03, random_curve, random_AUC, network_size, pheno="", out="CDF.png",
             BFWalk_curve_outdegree=None, BFWalk_AUC_outdegree=None, BFWalk_curve_withBacktrack=None, BFWalk_AUC_withBacktrack=None):
    x = range(network_size)
    matplotlib.pyplot.plot(x, BFWalk_curve_alpha03, label="BFWalk (AUC={:.3f})".format(BFWalk_AUC_alpha03), color="#E1BE6A")
    if BFWalk_curve_outdegree:
        matplotlib.pyplot.plot(x, BFWalk_curve_outdegree, label="BFWalk out-degree (AUC={:.3f})".format(BFWalk_AUC_outdegree), color="#40B0A6")
    if BFWalk_curve_withBacktrack:
        matplotlib.pyplot.plot(x, BFWalk_curve_withBacktrack, label="BFWalk with backtracking (AUC={:.3f})".format(BFWalk_AUC_withBacktrack), color="#D41159")
    matplotlib.pyplot.plot(x, random_curve, label="random (AUC={:.3f})".format(random_AUC), color="#004D40")

    matplotlib.pyplot.xlabel("rank x", fontsize=12)
    matplotlib.pyplot.ylabel("Number of left-out genes where rank <= x", fontsize=12)
    matplotlib.pyplot.title(pheno)
    matplotlib.pyplot.xticks(fontsize=11)
    matplotlib.pyplot.yticks(fontsize=11)
    matplotlib.pyplot.legend(loc='lower right', fontsize=12)

    matplotlib.pyplot.savefig(out, dpi=500)

    logger.info(f"CDF curve saved to {out}")


def format_pvalue(pvalue):
    """
    Returns a p-value in the scientific notation, eg. p < 0.05*
    """
    p = '{:.2e}'.format(pvalue)

    if pvalue <= 0.0001:
        return "p < 10^-4****"
    elif pvalue <= 0.001:
        return "p < 10^-3***"
    elif pvalue <= 0.01:
        return "p < 0.01**"
    elif pvalue <= 0.05:
        return "p < 0.05*"    
    return f"p = {p}"


def main(network_file, BFWalk_ranks_file, BFWalk_ranks_file_outdegreeNorm, BFWalk_ranks_file_withBacktrack,
         cdf_path=None, pheno="", weighted=False, directed=False):
    
    logger.info(f"Parsing network {network_file}")
    (edge_list, node2idx, idx2node) = data_parser.parse_network(network_file, weighted, directed)

    # construct a networkx Graph from the edge list
    edge_list_no_weights = []
    for edge in edge_list:
        edge_list_no_weights.append((idx2node[edge[0]], idx2node[edge[1]]))
    interactome = networkx.from_edgelist(edge_list_no_weights)

    # calculate the mean and median degree of nodes in the network
    network_degrees = []
    for node in interactome.nodes():
        network_degrees.append(interactome.degree(node))
    logger.info(f"node degree mean: {round(statistics.mean(network_degrees))}, median: {round(statistics.median(network_degrees))}")

    logger.info("Parsing BFWalk ranks")
    BFWalk_node2rank = parse_ranks(BFWalk_ranks_file)
    BFWalk_node2rank_outdegree = parse_ranks(BFWalk_ranks_file_outdegreeNorm)
    BFWalk_node2rank_withBacktrack = parse_ranks(BFWalk_ranks_file_withBacktrack)
    logger.info(f"Found {len(BFWalk_node2rank)} left-out nodes")

    logger.info("Calculating CDF curves and AUCs")
    (BFWalk_curve, BFWalk_AUC) = ranks_to_curve(BFWalk_node2rank.values(), len(node2idx))
    logger.info(f"AUC: {BFWalk_AUC:.3f} (BFWalk)")

    optional_kwargs = {}  # dict for plotting
    (BFWalk_curve_outdegree, BFWalk_AUC_outdegree) = ranks_to_curve(BFWalk_node2rank_outdegree.values(), len(node2idx))
    logger.info(f"AUC: {BFWalk_AUC_outdegree:.3f} (BFWalk out-degree)")
    optional_kwargs.update({'BFWalk_curve_outdegree': BFWalk_curve_outdegree, 'BFWalk_AUC_outdegree': BFWalk_AUC_outdegree})

    (BFWalk_curve_withBacktrack, BFWalk_AUC_withBacktrack) = ranks_to_curve(BFWalk_node2rank_withBacktrack.values(), len(node2idx))
    logger.info(f"AUC: {BFWalk_AUC_withBacktrack:.3f} (BFWalk with backtrack)")
    optional_kwargs.update({'BFWalk_curve_withBacktrack': BFWalk_curve_withBacktrack, 'BFWalk_AUC_withBacktrack': BFWalk_AUC_withBacktrack})

    random_ranks = generate_random_ranks(len(BFWalk_node2rank), len(node2idx))
    (random_curve, random_AUC) = ranks_to_curve(random_ranks, len(node2idx))


    phenotype=""
    if pheno == "MMAF":
        phenotype = "multiple morphological abnormalities\nof the sperm flagella"
    elif pheno == "HYPCARD":
        phenotype = "hypertrophic cardiomyopathy"
    elif pheno == "CKD":
        phenotype = "chronic kidney disease"
    elif pheno == "DYSCHROM":
        phenotype = "dyschromatopsia"
    else:
        phenotype = pheno

    cdf_path.parent.mkdir(parents=True, exist_ok=True)  # Path.parent of a bare filename returns Path("."), and mkdir on "."
    plot_CDF(BFWalk_curve=BFWalk_curve,
             BFWalk_AUC=BFWalk_AUC,
             random_curve=random_curve,
             random_AUC=random_AUC,
             network_size=len(interactome.nodes()),
             pheno=phenotype,
             out=cdf_path,
             **optional_kwargs)


if __name__ == "__main__":
    script_name = os.path.basename(sys.argv[0])
    # configure logging, sub-modules will inherit this config
    logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.DEBUG)
    # set up logger: we want script name rather than 'root'
    logger = logging.getLogger(script_name)

    parser = argparse.ArgumentParser(
        prog=script_name,
        description="""
        Validation of BFWalk ranks by plotting the cumulative distribution function (CDF) of left-out genes ranks.
        The CDF curve shows the number of left-out genes with rank <= x for each rank x.
        The area under the curve (AUC) is also calculated and shown in the legend.
        """)
    parser.add_argument('--network',
                        help="Path to the network SIF file",
                        type=pathlib.Path,
                        required=True)
    parser.add_argument('--BFWalk_ranks_file',
                        help="Path to the BFWalk ranks file (TSV with header, columns: NODE, RANK)",
                        type=pathlib.Path,
                        required=True)
    parser.add_argument('--BFWalk_ranks_file_outdegreeNorm',
                        help="Path to the BFWalk ranks file (TSV with header, columns: NODE, RANK)",
                        type=pathlib.Path,
                        required=True)
    parser.add_argument('--BFWalk_ranks_file_withBacktrack',
                        help="Path to the BFWalk ranks file (TSV with header, columns: NODE, RANK)",
                        type=pathlib.Path,
                        required=True)
    parser.add_argument('--cdf',
                        help="Path to the output figure for the CDF curve (default: CDF.png)",
                        type=pathlib.Path,
                        required=False,
                        default="CDF.png")
    parser.add_argument('--pheno',
                        help="Name of the phenotype (for plotting only)",
                        type=str,
                        required=False,
                        default=""),
    parser.add_argument('--weighted',
                        help="Whether the network is weighted (default: False)",
                        action='store_true',
                        required=False)
    parser.add_argument('--directed',
                        help="Whether the network is directed (default: False)",
                        action='store_true',
                        required=False)

    args = parser.parse_args()

    try:
        main(args.network,
             args.BFWalk_ranks_file,
             BFWalk_ranks_file_outdegreeNorm=args.BFWalk_ranks_file_outdegreeNorm,
             BFWalk_ranks_file_withBacktrack=args.BFWalk_ranks_file_withBacktrack,
             cdf_path=args.cdf,
             pheno=args.pheno,
             weighted=args.weighted,
             directed=args.directed)

    except Exception as e:
        # details on the issue should be in the exception name, print to stderr and die
        sys.stderr.write(f"ERROR in {script_name} : {repr(e)}\n")
        sys.exit(1)
