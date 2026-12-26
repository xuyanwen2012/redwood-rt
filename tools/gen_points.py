#!/usr/bin/env python3
"""Writes random input points: 4 float32 values each, with no header.

NN and KNN read them as 4-D points, Barnes-Hut as x, y, z and mass.
"""
import argparse

import numpy as np

LOW, HIGH = 0.0, 1024.0

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", help="file to write")
parser.add_argument("-n", "--num-points", type=int, default=1024 * 1024)
parser.add_argument("--distribution", choices=["uniform", "normal"],
                    default="uniform")
parser.add_argument("--unit-mass", action="store_true",
                    help="set the 4th value to 1, for Barnes-Hut")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
shape = (args.num_points, 4)
if args.distribution == "uniform":
    points = rng.uniform(LOW, HIGH, size=shape)
else:
    points = rng.normal((LOW + HIGH) / 2, (HIGH - LOW) / 6, size=shape)
if args.unit_mass:
    points[:, 3] = 1

points.astype(np.float32).tofile(args.output)
