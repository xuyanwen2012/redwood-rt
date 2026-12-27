// Nearest neighbor and k-nearest neighbor search over a k-d tree. Built twice:
// `nn` with K = 1 and `knn` with K = 32, the value used in the paper.
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "../LoadFile.hpp"
#include "../Utils.hpp"
#include "../cxxopts.hpp"
#include "Functors/DistanceMetrics.hpp"
#include "KdTree.hpp"
#include "Redwood.hpp"
#include "Traverse.hpp"

#ifndef REDWOOD_K
#define REDWOOD_K 1
#endif

constexpr int kK = REDWOOD_K;

struct Params {
  int num_threads;
  int leaf_size;
  int batch_size;
  int num_verify;
  bool cpu;
};

template <typename Functor>
int Run(const std::vector<Point4F>& points, const std::vector<Point4F>& queries,
        const Params& params) {
  redwood::Init(params.num_threads);

  const kdt::KdTree tree(points, params.leaf_size);
  std::cout << "Tree: " << tree.GetStats().num_leaf_nodes << " leaf nodes, "
            << tree.GetStats().num_branch_nodes << " branch nodes, depth "
            << tree.GetStats().max_depth << std::endl;

  redwood::UsmVector<Point4F> leaf_table(tree.LeafTableSize());
  tree.LoadLeafTable(leaf_table.data());
  redwood::UsmVector<int> leaf_sizes(tree.GetStats().num_leaf_nodes);
  tree.LoadLeafSizes(leaf_sizes.data());

  std::vector<float> results;
  if (params.cpu) {
    TimeTask("CPU traversal", [&] {
      results = TraverseCpu<kK, Functor>(tree, leaf_table.data(), queries,
                                         params.num_threads);
    });
  } else {
    LeafReducer<kK, Functor> reducer(leaf_table.data(), leaf_sizes.data(),
                                     params.leaf_size, params.num_threads,
                                     params.batch_size);
    TimeTask("Heterogeneous traversal", [&] {
      results = TraverseBatched(tree, reducer, queries, params.num_threads);
    });
  }

  for (std::size_t q = 0; q < queries.size() && q < 5; ++q) {
    std::cout << "Query " << q << ": distance to neighbor " << kK << " is "
              << results[q * kK + kK - 1] << '\n';
  }

  if (params.num_verify > 0) {
    const auto expected = BruteForce<kK, Functor>(
        points, queries, params.num_verify, params.num_threads);
    int wrong = 0;
    for (int q = 0; q < params.num_verify; ++q) {
      bool ok = true;
      for (int i = q * kK; i < (q + 1) * kK; ++i) {
        ok &= std::abs(results[i] - expected[i]) <= 1e-4f * (1 + expected[i]);
      }
      wrong += !ok;
    }
    std::cout << "Verified " << params.num_verify
              << " queries by brute force: " << wrong << " wrong" << std::endl;
    if (wrong > 0) return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

int main(int argc, char** argv) try {
  cxxopts::Options options(
      kK == 1 ? "nn" : "knn",
      "Redwood " + std::to_string(kK) + "-nearest-neighbor search");

  // clang-format off
  options.add_options()
    ("f,file", "Input points, 4 floats each (default: random points)", cxxopts::value<std::string>())
    ("n,points", "Number of random points when no file is given", cxxopts::value<int>()->default_value("1048576"))
    ("m,query", "Number of queries", cxxopts::value<int>()->default_value(kK == 1 ? "1048576" : "262144"))
    ("metric", "euclidean, manhattan or chebyshev", cxxopts::value<std::string>()->default_value("euclidean"))
    ("t,thread", "Number of CPU threads", cxxopts::value<int>()->default_value("1"))
    ("l,leaf", "Maximum leaf node size", cxxopts::value<int>()->default_value("32"))
    ("b,batch_size", "Leaf nodes per batch", cxxopts::value<int>()->default_value("1024"))
    ("c,cpu", "Run the CPU-only baseline", cxxopts::value<bool>()->default_value("false"))
    ("verify", "Check this many queries by brute force", cxxopts::value<int>()->default_value("0"))
    ("h,help", "Print usage");
  // clang-format on
  options.parse_positional({"file"});

  const auto args = options.parse(argc, argv);
  if (args.count("help")) {
    std::cout << options.help() << std::endl;
    return EXIT_SUCCESS;
  }

  const int num_queries = args["query"].as<int>();
  const int num_points = args["points"].as<int>();
  const Params params{args["thread"].as<int>(), args["leaf"].as<int>(),
                      args["batch_size"].as<int>(),
                      std::min(args["verify"].as<int>(), num_queries),
                      args["cpu"].as<bool>()};
  if (num_queries < 1 || num_points < 1 || params.num_threads < 1 ||
      params.leaf_size < 1 || params.batch_size < 1) {
    std::cerr << "Counts and sizes must be at least 1\n";
    return EXIT_FAILURE;
  }

  std::vector<Point4F> points;
  if (args.count("file")) {
    points = LoadFile<Point4F>(args["file"].as<std::string>());
  } else {
    points.resize(num_points);
    for (auto& p : points) p = RandPoint(0, 1024);
  }
  if (points.size() < static_cast<std::size_t>(kK)) {
    std::cerr << "Need at least " << kK << " points\n";
    return EXIT_FAILURE;
  }

  std::vector<Point4F> queries(num_queries);
  for (auto& q : queries) q = RandPoint(0, 1024);

  const auto metric = args["metric"].as<std::string>();
  std::cout << points.size() << " points, " << num_queries << " queries, "
            << metric << ", leaf size " << params.leaf_size << ", batch size "
            << params.batch_size << ", " << params.num_threads << " thread(s)"
            << std::endl;

  if (metric == "euclidean")
    return Run<dist::Euclidean>(points, queries, params);
  if (metric == "manhattan")
    return Run<dist::Manhattan>(points, queries, params);
  if (metric == "chebyshev")
    return Run<dist::Chebyshev>(points, queries, params);
  std::cerr << "Unknown metric: " << metric << '\n';
  return EXIT_FAILURE;
} catch (const std::exception& e) {
  std::cerr << "Error: " << e.what() << '\n';
  return EXIT_FAILURE;
}
