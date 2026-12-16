"""
Leave-one-out validation for DSD as implemented in GLIDER (https://github.com/kap-devkota/GLIDER),
but adapted to network propagation: score(v) = sum of GLIDE similarities G[v,s] over all seeds s != v

Same formula as glide(A, alpha, beta, delta, gamma=1, local="cw") in glidetools, but only
the columns of G corresponding to seeds are calculated. The network must be undirected
and unweighted.
"""

import os
import sys
import logging
import pathlib
import argparse

import numpy
import scipy.linalg
import scipy.sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

PATH_TO_BFWalk = "/home/kubicaj/Software/BFWalk"
sys.path.append(PATH_TO_BFWalk)
import data_parser

logger = logging.getLogger(__name__)


def glide_similarities(A, seeds, alpha, beta, delta):
    '''
    arguments:
    - A: sparse binary adjacency matrix of a connected network
    - seeds: array of seed indexes in A

    returns:
    - G: array of GLIDE similarities, one row per node and one column per seed
    '''
    degrees = numpy.asarray(A.sum(axis=1)).ravel()

    # DSD embedding: (I - P + W)^-1, P = transition matrix, rows of W = stationary distribution
    M = (scipy.sparse.diags(-1 / degrees) @ A).toarray(order='F')
    M += degrees / degrees.sum()
    M[numpy.diag_indices_from(M)] += 1
    embedding = scipy.linalg.inv(M, overwrite_a=True)

    # global term: distances between embeddings
    diagonal = (seeds, numpy.arange(len(seeds)))
    D = cdist(embedding, embedding[seeds])
    D[diagonal] = 1  # avoid dividing by 0

    # local term: normalized common neighbors
    L = 2 * (A @ A[:, seeds]).toarray() / numpy.sqrt(numpy.outer(degrees, degrees[seeds]))

    G = numpy.exp(alpha / (1 + beta * D)) * L + delta / D
    G[diagonal] = 0  # ignore self-similarity
    
    return G


def save_TSV(node2value, column, out_file):
    with open(out_file, 'w') as f:
        f.write(f"NODE\t{column}\n")
        for (node, value) in node2value.items():
            f.write(f"{node}\t{value}\n")


def main(network_file, seeds_file, out_dir, alpha, beta, delta):
    # same parsers as BFWalk: same nodes, same seeds, same order
    (network, node2idx, _) = data_parser.parse_network(network_file, weighted=False, directed=False)
    seeds = list(dict.fromkeys(data_parser.parse_seeds(seeds_file, node2idx)[0]))  # no duplicates
    num_nodes = len(node2idx)

    # adjacency matrix, without self-loops
    (sources, dests) = zip(*[(s, d) for (s, d, _) in network if s != d])
    A = scipy.sparse.csr_matrix((numpy.ones(len(sources)), (sources, dests)), shape=(num_nodes, num_nodes))

    # GLIDE distances between components are meaningless: only keep the largest component
    labels = connected_components(A, directed=False)[1]
    component = numpy.flatnonzero(labels == numpy.bincount(labels).argmax())
    idx2row = {idx: row for (row, idx) in enumerate(component.tolist())}
    seed2row = {s: idx2row[node2idx[s]] for s in seeds if node2idx[s] in idx2row}
    logger.info("Largest component has %i/%i nodes and %i/%i seeds",
                len(component), num_nodes, len(seed2row), len(seeds))
    if len(seed2row) < 2:
        raise Exception("need at least 2 seeds in the largest component")

    logger.info("Calculating GLIDE similarities")
    G = glide_similarities(A[component][:, component], numpy.array(list(seed2row.values())),
                           alpha, beta, delta)

    # leave-one-out: G doesn't depend on the seeds, just ignore the left-out seed's column.
    # ties get the best rank, seeds not in the component get scores 0
    ranks = dict.fromkeys(seeds, num_nodes)
    for (col, (seed, row)) in enumerate(seed2row.items()):
        scores = numpy.delete(G, col, axis=1).sum(axis=1)
        ranks[seed] = int((scores > scores[row]).sum()) + 1
    save_TSV(ranks, "RANK", os.path.join(out_dir, "ranks_LOO.tsv"))

    # scores of all nodes using all seeds, 0 for nodes not in the component
    scores = numpy.zeros(num_nodes)
    scores[component] = G.sum(axis=1)
    save_TSV(dict(zip(node2idx, scores.tolist())), "SCORE", os.path.join(out_dir, "scores.tsv"))
    logger.info("Done!")


if __name__ == "__main__":
    script_name = os.path.basename(sys.argv[0])
    logging.basicConfig(format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S',
                        level=logging.DEBUG)
    logger = logging.getLogger(script_name)

    parser = argparse.ArgumentParser(prog=script_name, description="Leave-one-out validation for GLIDE")
    parser.add_argument('--network', help='network in SIF format', type=pathlib.Path, required=True)
    parser.add_argument('--seeds', help='TXT file with 1 seed per line', type=pathlib.Path, required=True)
    parser.add_argument('--out', help='output directory', type=pathlib.Path, required=True)
    parser.add_argument('--alpha', help='GLIDE alpha', type=float, default=0.1)
    parser.add_argument('--beta', help='GLIDE beta', type=float, default=1000)
    parser.add_argument('--delta', help='GLIDE delta (> 0)', type=float, default=1)
    args = parser.parse_args()

    try:
        os.makedirs(args.out, exist_ok=True)
        main(args.network, args.seeds, args.out, args.alpha, args.beta, args.delta)
    except Exception as e:
        sys.stderr.write(f"ERROR in {script_name} : {repr(e)}\n")
        sys.exit(1)