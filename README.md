# Redwood heterogeneous framework

Redwood is a framework for tree traversal workloads on shared-memory heterogeneous systems,
such as an SoC whose CPU and integrated GPU use the same memory. The CPU walks the tree while an
accelerator computes the nodes. Grove is the benchmark suite
built on it. This is the code repository for the paper:

> **Redwood: Flexible and Portable Heterogeneous Tree Traversal Workloads**<br>
> Yanwen Xu, Ang Li, Tyler Sorensen<br>
> ISPASS 2023 · [Paper](https://xuyanwen2012.github.io/publications/pdf-ispass.pdf) · [Slides](https://xuyanwen2012.github.io/publications/pdf-ispass-slides.pdf) · [DOI](https://doi.org/10.1109/ISPASS57527.2023.00028) · [Cite](#citation)

## Quick start

The CPU backend needs only CMake 3.20 and a C++17 compiler:

```sh
git clone https://github.com/xuyanwen2012/redwood-rt.git
cd redwood-rt
cmake -B build
cmake --build build -j
./build/examples/nn data/1m_nn_uniform_4f.dat --verify 100
```

`--verify 100` recomputes the first 100 queries by brute force and compares. To run the tests, use `ctest --test-dir build`. Configuring downloads GoogleTest. Without a network, add `-DREDWOOD_BUILD_TESTS=OFF`.

## Backends

Pick one with `-DREDWOOD_BACKEND`. The same programs and tests run on all of them.

| Backend | Configure with | Needs |
| --- | --- | --- |
| `cpu` (default) | `cmake -B build` | Nothing else. It runs the leaf kernels serially and is the reference for the tests. |
| `cuda` | `cmake -B build-cuda -DREDWOOD_BACKEND=cuda` | CUDA Toolkit and CMake 3.24, or an explicit `-DCMAKE_CUDA_ARCHITECTURES=89` |
| `sycl` | `cmake -B build-sycl -DREDWOOD_BACKEND=sycl -DCMAKE_CXX_COMPILER=icpx` | Intel oneAPI, or Docker with `tools/sycl-docker.sh` |

Tested in December 2026 with GCC 13 and Clang 18 (CPU), CUDA 13.5 on an RTX 4070 Ti SUPER and CUDA 13.2 on a Jetson Orin Nano (CUDA), and oneAPI 2026.2 on an x86 CPU device (SYCL). The current code has not been run on the paper's Jetson boards or on an Intel GPU.

The paper also evaluates Duet, a CPU-FPGA system. That backend ran in a simulator, [gem5-duet](https://github.com/angl-dev/gem5-duet/tree/Yanwen), and is not part of the current code. What this repository had of it is under the [`archive/master`](https://github.com/xuyanwen2012/redwood-rt/tree/archive/master/accelerator/duet) tag.

## Workloads

Grove has nine workloads: three programs with three metrics each.

| Program | Computes | `--metric` |
| --- | --- | --- |
| `nn` | Nearest neighbor, k-d tree | `euclidean`, `manhattan`, `chebyshev` |
| `knn` | 32 nearest neighbors, k-d tree | `euclidean`, `manhattan`, `chebyshev` |
| `barnes` | Barnes-Hut, octree | `gravity`, `gaussian`, `tophat` |

`gaussian` and `tophat` only act over a distance of about 0.1, so they need bodies that close together. In the files in `data/`, whose coordinates go up to 1024, their sums are almost all zero. Use random bodies in a smaller space instead, such as `--extent 10`.

Each takes an input file, or generates random points when there is none. These options matter most for performance:

| Option | Meaning |
| --- | --- |
| `-l`, `--leaf` | Maximum leaf node size. Larger leaves move work from the CPU to the accelerator. The default of 32 suits the CPU. On an RTX 4070 Ti SUPER, `knn` is slower than the CPU baseline with 32 and faster with 256, so sweep it for your device. |
| `-b`, `--batch_size` | Leaf nodes sent to the accelerator at once |
| `-t`, `--thread` | CPU threads, each with its own two work streams |
| `-c`, `--cpu` | Baseline that computes everything on the CPU: plain recursion without batches |

Run a program with `--help` for the rest. For example, to compare the accelerator with the CPU baseline:

```sh
./build-cuda/examples/nn data/1m_nn_uniform_4f.dat -l 256
./build-cuda/examples/nn data/1m_nn_uniform_4f.dat -l 32 --cpu
```

## How it works

A query walks the tree on the CPU. When it reaches a leaf, it does not compute the distances itself. It puts the leaf into a batch and lets the next query run. Once every query of the batch waits for a leaf, the accelerator reduces them all in one kernel launch while the CPU works on a second batch. Barnes-Hut queries do not have to wait, so there a batch is launched when it is full. Both sides work on the same shared memory, so nothing is copied explicitly.

| Path | Contents |
| --- | --- |
| `include/Redwood/` | The backend interface: shared memory, streams and leaf kernels |
| `include/Functors/` | Distance metrics and interactions |
| `accelerator/` | One directory per backend |
| `examples/knn/`, `examples/barnes/` | The trees, the traversals and the programs |
| `tests/`, `benchmarks/` | GoogleTest and Google Benchmark suites, for any backend |

To add a backend, implement `Core.hpp`, `Usm.hpp` and `Kernel.hpp` in a new directory under `accelerator/`, and add it to the backend selection in `CMakeLists.txt`. `accelerator/cpu/` is the shortest example.

## Related work, and when this fits

The comparison below follows Section VII of the [paper](https://xuyanwen2012.github.io/publications/redwood/#sec-vii).

| Work | How Redwood differs |
| --- | --- |
| Tree traversals for a CPU, a discrete GPU or a discrete FPGA | Each targets one type of processor. Redwood uses the CPU and the accelerator together. |
| Adaptive CPU-GPU partitioning and work stealing | Both processors run identical tasks. Redwood gives the traversal to the CPU and the node computations to the accelerator. |
| A Fast Multipole Method with a similar CPU-GPU split | Its split is not flexible. In Redwood, the leaf node size moves work from one side to the other. |

The paper is relevant if your work is about:

- splitting work between a CPU and an integrated GPU or FPGA that share memory
- Barnes-Hut, nearest neighbor or k-nearest neighbor search on such a chip
- benchmarks for shared-memory heterogeneous systems

For applications that are not tree traversals, see [BetterTogether](https://github.com/ucsc-redwood/better-together) (IISWC 2025), which pipelines the stages of an application across the CPU cores and the integrated GPU.

## Version history

The [`archive/master`](https://github.com/xuyanwen2012/redwood-rt/tree/archive/master) tag keeps the code as it was in 2023. An earlier SYCL version is in [new-redwood](https://github.com/xuyanwen2012/new-redwood).

Results from the current code are not comparable with those of the 2023 code, which had errors that changed how much work a query does:

- **NN:** batched results could go to the wrong query.
- **k-d tree:** for some input sizes, a leaf held one point too many and overwrote its neighbor.
- **Barnes-Hut:** node boxes were half their real size, so `theta` acted as if it were twice as large. Distant nodes were also weighted by the query's mass instead of their own.
- **KNN and Barnes-Hut:** the programs did not use the accelerator.

## Paper errata

Found while updating this repository in December 2026:

- **Section IV-A:** Barnes-Hut uses θ = 0.1, not 0.01. The 2022 code halved the size of node boxes, so the equivalent here is `--theta 0.2`.
- **Section VI:** the highest speedup on the Jetson Nano is about 7.6× (NN Euclidean, Fig. 4), not 6.9× (NN Manhattan).
- **Fig. 2:** the 8.12× speedup is for KNN Euclidean on the Jetson Xavier with leaf size 512, not for NN on the Jetson Nano with leaf size 1024.
- **Table III:** the average CPU leaf size on the Jetson Nano is 145, not 115. The ratio of 2.26 is correct.
- **Fig. 5:** at leaf size 512, Duet is at about 9.6×, but Section VI-A says 7.58×. We cannot tell which is right.

## Citation

If you use Redwood or Grove in your research, please cite:

```bibtex
@inproceedings{xu2023redwood,
  title     = {Redwood: Flexible and Portable Heterogeneous Tree Traversal Workloads},
  author    = {Xu, Yanwen and Li, Ang and Sorensen, Tyler},
  booktitle = {2023 IEEE International Symposium on Performance Analysis of Systems and Software (ISPASS)},
  year      = {2023},
  pages     = {201--213},
  publisher = {IEEE},
  doi       = {10.1109/ISPASS57527.2023.00028}
}
```
