"""跑作业要求的全部工况，结果写成 CSV。

    python run_all.py                       # Case 1-4 全部
    python run_all.py --case case1 case3    # 指定工况
    python run_all.py --schemes quick       # 指定格式
    python run_all.py --list                # 列出计算矩阵
    python run_all.py --config x.json       # 由输入文件驱动单个算例
"""

import argparse
import json
import os
import time

import numpy as np

from cases import CASES
from fvm2d import diagonal_profile, solve, tag
from fvm2d.boundaries import Adiabatic, Convective, Dirichlet
from fvm2d.output import write_diagonal_csv, write_field_csv, write_summary_csv

OUT = "results"


def load_config(path):
    """从 JSON 读一个算例 (附加要求: 输入文件控制)。"""
    d = json.load(open(path, encoding="utf-8-sig"))
    bcs = {}
    for side, spec in d["boundaries"].items():
        kind = spec.get("type", "dirichlet")
        if kind == "convective":
            bcs[side] = Convective(spec["h"], spec["phi0"])
        elif kind == "adiabatic":
            bcs[side] = Adiabatic()
        else:
            bcs[side] = Dirichlet(spec["value"])
    case = dict(Gamma=d["Gamma"], u=d["u"], v=d["v"], bcs=bcs,
                runs=[(int(d["Nx"]), float(d.get("r", 1.0)))],
                schemes=[d.get("scheme", "central")])
    return d.get("name", "custom"), case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+")
    ap.add_argument("--schemes", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name, c in CASES.items():
            print(f"{name}: Gamma={c['Gamma']:g} u={c['u']:g} v={c['v']:g}")
            print(f"    grids  {[(n, r) for n, r in c['runs']]}")
            print(f"    schemes {c['schemes']}")
        return

    todo = dict([load_config(args.config)]) if args.config else \
        {name: CASES[name] for name in (args.case or CASES)}

    os.makedirs(f"{OUT}/fields", exist_ok=True)
    os.makedirs(f"{OUT}/diagonals", exist_ok=True)

    rows, diags = [], {}
    t0 = time.perf_counter()
    for name, case in todo.items():
        for (N, r) in case["runs"]:
            for scheme in (args.schemes or case["schemes"]):
                g, phi, res = solve(case, scheme, N, r)
                t = tag(name, scheme, N, r)
                write_field_csv(f"{OUT}/fields/{t}.csv", g, phi)
                s, dphi = diagonal_profile(g, phi)
                diags.setdefault((name, scheme), []).append((t, s, dphi))
                rows.append(dict(case=name, scheme=scheme, N=N, r=r,
                                 Gamma=case["Gamma"], u=case["u"],
                                 v=case["v"], phi_min=float(phi.min()),
                                 phi_max=float(phi.max()),
                                 residual=res))
                print(f"{t:30s} min={phi.min():9.4f} "
                      f"max={phi.max():9.4f} res={res:.1e}")

    write_summary_csv(f"{OUT}/summary.csv", rows)
    for (name, scheme), items in diags.items():
        write_diagonal_csv(f"{OUT}/diagonals/{name}_{scheme}.csv", items)

    print(f"\n{len(rows)} runs, {time.perf_counter() - t0:.1f}s")
    print(f"结果写到 {OUT}/ (fields/, diagonals/, summary.csv)")


if __name__ == "__main__":
    main()
