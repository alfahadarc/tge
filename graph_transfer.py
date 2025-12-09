import os
import argparse
import torch

# List of your graph files
GRAPH_FILES = [
    "cora-ConCompo.txt",
    "maayan-vidal-ConCompo.txt",
    "moreno_propro-ConCompo.txt",
    "pgp-ConCompo.txt",
    "powergrid-ConCompo.txt",
    "tntp-Chicago-ConCompo.txt",
]


def edgelist_to_adj(path, zero_indexed=True, undirected=True):
    """
    Read an edge list file and return an adjacency matrix (torch.Tensor).
    File format: one 'u v' edge per line (integers).
    """
    # First pass: infer number of nodes from max node ID
    max_id = -1
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u, v = map(int, line.split())
            if not zero_indexed:
                u -= 1
                v -= 1
            max_id = max(max_id, u, v)

    num_nodes = max_id + 1
    print(f"[INFO] Inferred num_nodes={num_nodes} from {os.path.basename(path)}")

    # Second pass: build adjacency
    A = torch.zeros((num_nodes, num_nodes), dtype=torch.int)

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u, v = map(int, line.split())
            if not zero_indexed:
                u -= 1
                v -= 1
            A[u, v] = 1
            if undirected:
                A[v, u] = 1

    return A


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in_dir",
        type=str,
        default=".",
        help="Directory where the TXT graphs are stored",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="mydata",
        help="Directory to save the .pt adjacency files",
    )
    parser.add_argument(
        "--one_indexed",
        action="store_true",
        help="Use this if your txt uses node IDs 1..N (common in many datasets)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    for fname in GRAPH_FILES:
        in_path = os.path.join(args.in_dir, fname)
        if not os.path.isfile(in_path):
            print(f"[WARN] File not found, skipping: {in_path}")
            continue

        print(f"[INFO] Processing {in_path}")
        A = edgelist_to_adj(
            in_path,
            zero_indexed=not args.one_indexed,
            undirected=True,
        )
        print("    Adjacency shape:", A.shape)

        base = os.path.splitext(fname)[0]  # e.g., "cora-ConCompo"
        out_path = os.path.join(args.out_dir, base + ".pt")
        torch.save(A, out_path)
        print(f"    Saved: {out_path}")
