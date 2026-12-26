# Tools

- `gen_points.py` writes random input files. It needs NumPy. For example, the files in `data/` hold the same kind of points as:

  ```sh
  tools/gen_points.py 1m_nn_uniform_4f.dat
  tools/gen_points.py 1m_nn_normal_4f.dat --distribution normal
  tools/gen_points.py 2m_bh_uniform_4f.dat -n 2097152 --unit-mass
  ```

- `run-benchmarks.sh` runs the kernel benchmarks on each backend and writes JSON to `results/`.
- `sycl-docker.sh` builds and tests the SYCL backend in Intel's oneAPI container.
