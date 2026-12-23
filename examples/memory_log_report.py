"""Tables from a --memory-log file (dragonfly_sim/utils/memory_log.py; wing_opt_rans.py, wing_derivative_study.py):

    python memory_log_report.py memory.jsonl                         # one line per phase
    python memory_log_report.py memory.jsonl --items 15              # and the 15 largest matrices / arrays of each
    python memory_log_report.py memory.jsonl --phase "block solved"  # only the phases whose label contains this

Sums over the ranks in GiB (largest rank: --largest). The resident size rss splits into
  file         libraries, which every rank's rss counts although the node holds them once (compare pss)
  items        the PETSc matrices, factors and arrays found from the flow model (--items lists them)
  other heap   the heap in use that is not in the items: C++ objects (mesh, forms, vectors, Krylov bases), compiled code
  non-heap     private memory outside the heap in use: freed but not yet returned to the system, Python objects, code
peak is the largest rss since the previous line.
"""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--items", type=int, default=0, help="list this many of the largest items per phase")
    p.add_argument("--phase", default="", help="only phases whose label contains this text")
    p.add_argument("--largest", action="store_true", help="the largest rank's numbers instead of the sums")
    args = p.parse_args()
    with open(args.file) as f:
        entries = [json.loads(line) for line in f]
    columns = ("peak", "rss", "pss", "file", "items", "other heap", "non-heap", "heap", "jax")
    print("{} ranks; GiB, {}".format(entries[0]["ranks"], "largest rank" if args.largest else "sum over the ranks"))
    head = "{:>8s} {:<52s}".format("time [s]", "phase (state at its end)")
    print(head + "".join("{:>11s}".format(c) for c in columns))
    for e in entries:
        if args.phase not in e["label"]:
            continue
        v = dict(e["largest" if args.largest else "total"])
        v["non-heap"] = v["rss"] - v["file"] - v["heap"]
        items = sum(e["items"].values())
        v["items"] = v["other heap"] = float("nan")
        if not args.largest:                # items are only stored as sums
            v["items"], v["other heap"] = items, v["heap"] - items
        head = "{:>8.0f} {:<52s}".format(e["time"], e["label"][:52])
        print(head + "".join("{:>11.2f}".format(v[c]) for c in columns))
        for name, size in sorted(e["items"].items(), key=lambda kv: -kv[1])[:args.items]:
            print("{:>20.3f}  {}".format(size, name))


if __name__ == "__main__":
    main()
