# Redwood heterogeneous framework

Redwood is a framework for tree traversal workloads on shared-memory heterogeneous systems:
the CPU walks the tree while an accelerator computes the nodes. Grove is the benchmark suite
built on it. This is the code repository for the paper:

> **Redwood: Flexible and Portable Heterogeneous Tree Traversal Workloads**<br>
> Yanwen Xu, Ang Li, Tyler Sorensen<br>
> ISPASS 2023 · [Paper](https://xuyanwen2012.github.io/publications/pdf-ispass.pdf) · [Slides](https://xuyanwen2012.github.io/publications/pdf-ispass-slides.pdf) · [DOI](https://doi.org/10.1109/ISPASS57527.2023.00028) · [Cite](#citation)

## Redwood and Grove

Old SYCL backend was in https://github.com/xuyanwen2012/new-redwood

Old CUDA backend was in https://github.com/xuyanwen2012/redwood

## Getting Started

### Compile Backends

To start, the example accelerator code (e.g., CUDA, SYCL) are located in the `accelerator/cuda` folder.

```
cd ./accelerator/cuda/
make
```

It will build a static library. 'nvcc' is required. 

### Compile Applications

Example application code (e.g., nearest neighbor, barnus-hut) are located in the `examples` folder. And sample input data are located in 'data' folder. 

```
cd ./examples/nn/
make cuda
```

It will build a nn application using the CUDA backend. To run the application, `./cuda`

```
requires an input file ("data/input_nn_1m_4f.dat")
Redwood NN demo implementation
Usage:
  Nearest Neighbor (NN) [OPTION...] positional parameters

  -t, --thread arg      Number of threads (default: 1)
  -l, --leaf arg        Maximum leaf node size (default: 32)
  -b, --batch_size arg  Batch size (GPU) (default: 1024)
  -c, --cpu             Enable CPU baseline
  -h, --help            Print usage
```

Here are some example input arguments

```
// Running CPU baseline using `-c` flag
./cuda ../../data/1m_nn_uniform_nn_4f.dat -c

// Running GPU with large 
./cuda ../../data/1m_nn_uniform_nn_4f.dat -l 1024

```

## Gem5 Simulator Code

https://github.com/angl-dev/gem5-duet/tree/Yanwen

### Misc

`/usr/local/llvm-14.0/bin/clang-format`

## Some workloads lives in another repository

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
