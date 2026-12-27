// Barnes-Hut: approximates, for each query, the sum of an interaction with
// every body, using an octree.
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "../LoadFile.hpp"
#include "../Utils.hpp"
#include "../cxxopts.hpp"
#include "Functors/DistanceMetrics.hpp"
#include "Octree.hpp"
#include "Redwood.hpp"
#include "Traverse.hpp"

struct Params {
  int num_threads;
  int leaf_size;
  int batch_size;
  int num_verify;
  float theta;
  bool cpu;
};

template <typename Functor>
int Run(const std::vector<Point4F>& bodies, const std::vector<Point4F>& queries,
        const Params& params) {
  redwood::Init(params.num_threads);

  const oct::Octree tree(bodies, params.leaf_size);
  std::cout << "Tree: " << tree.GetStats().num_leaf_nodes << " leaf nodes, "
            << tree.GetStats().num_branch_nodes << " branch nodes, depth "
            << tree.GetStats().max_depth << std::endl;

  redwood::UsmVector<Point4F> leaf_table(tree.LeafTableSize());
  tree.LoadLeafTable(leaf_table.data());
  redwood::UsmVector<int> leaf_sizes(tree.GetStats().num_leaf_nodes);
  tree.LoadLeafSizes(leaf_sizes.data());

  std::vector<double> results;
  if (params.cpu) {
    TimeTask("CPU traversal", [&] {
      results = TraverseCpu<Functor>(tree, leaf_table.data(), queries,
                                     params.theta, params.num_threads);
    });
  } else {
    LeafReducer<Functor> reducer(leaf_table.data(), leaf_sizes.data(),
                                 params.leaf_size, params.num_threads,
                                 params.batch_size);
    TimeTask("Heterogeneous traversal", [&] {
      results = TraverseBatched(tree, reducer, queries, params.theta,
                                params.num_threads);
    });
  }

  for (std::size_t q = 0; q < queries.size() && q < 5; ++q) {
    std::cout << "Query " << q << ": " << results[q] << '\n';
  }

  if (params.num_verify > 0) {
    // The tree is an approximation, so report the error instead of a verdict.
    const auto expected = BruteForce<Functor>(
        bodies, queries, params.num_verify, params.num_threads);
    double error = 0;
    double total = 0;
    for (int q = 0; q < params.num_verify; ++q) {
      error += std::abs(results[q] - expected[q]);
      total += std::abs(expected[q]);
    }
    std::cout << "Error against brute force over " << params.num_verify
              << " queries: ";
    if (total > 0) {
      std::cout << 100 * error / total << '%' << std::endl;
    } else {
      std::cout << "unknown, because every sum is zero. The bodies are too far "
                   "apart for this metric."
                << std::endl;
    }
  }
  return EXIT_SUCCESS;
}

int main(int argc, char** argv) try {
  cxxopts::Options options("barnes", "Redwood Barnes-Hut");

  // clang-format off
  options.add_options()
    ("f,file", "Input bodies as x, y, z, mass floats (default: random bodies)", cxxopts::value<std::string>())
    ("n,points", "Number of random bodies when no file is given", cxxopts::value<int>()->default_value("1048576"))
    ("extent", "Edge length of the cube that random bodies and queries fill", cxxopts::value<float>()->default_value("1024"))
    ("m,query", "Number of queries", cxxopts::value<int>()->default_value("4096"))
    ("metric", "gravity, gaussian or tophat", cxxopts::value<std::string>()->default_value("gravity"))
    ("theta", "Opening angle: smaller is more accurate", cxxopts::value<float>()->default_value("0.2"))
    ("t,thread", "Number of CPU threads", cxxopts::value<int>()->default_value("1"))
    ("l,leaf", "Maximum leaf node size", cxxopts::value<int>()->default_value("32"))
    ("b,batch_size", "Leaf nodes per batch", cxxopts::value<int>()->default_value("2048"))
    ("c,cpu", "Run the CPU-only baseline", cxxopts::value<bool>()->default_value("false"))
    ("verify", "Report the error of this many queries against brute force", cxxopts::value<int>()->default_value("0"))
    ("h,help", "Print usage");
  // clang-format on
  options.parse_positional({"file"});

  const auto args = options.parse(argc, argv);
  if (args.count("help")) {
    std::cout << options.help() << std::endl;
    return EXIT_SUCCESS;
  }

  const int num_queries = args["query"].as<int>();
  const int num_bodies = args["points"].as<int>();
  const float extent = args["extent"].as<float>();
  const Params params{args["thread"].as<int>(),
                      args["leaf"].as<int>(),
                      args["batch_size"].as<int>(),
                      std::min(args["verify"].as<int>(), num_queries),
                      args["theta"].as<float>(),
                      args["cpu"].as<bool>()};
  if (num_queries < 1 || num_bodies < 1 || params.num_threads < 1 ||
      params.leaf_size < 1 || params.batch_size < 1 || params.theta < 0 ||
      !(extent > 0)) {
    std::cerr << "Counts and sizes must be at least 1, theta at least 0 and "
                 "extent above 0\n";
    return EXIT_FAILURE;
  }

  std::vector<Point4F> bodies;
  if (args.count("file")) {
    bodies = LoadFile<Point4F>(args["file"].as<std::string>());
  } else {
    bodies.resize(num_bodies);
    for (auto& b : bodies) {
      b = RandPoint(0, extent);
      b.data[oct::kMass] = 1;
    }
  }

  std::vector<Point4F> queries(num_queries);
  for (auto& q : queries) q = RandPoint(0, extent);

  const auto metric = args["metric"].as<std::string>();
  std::cout << bodies.size() << " bodies, " << num_queries << " queries, "
            << metric << ", theta " << params.theta << ", leaf size "
            << params.leaf_size << ", batch size " << params.batch_size << ", "
            << params.num_threads << " thread(s)" << std::endl;

  if (metric == "gravity") return Run<dist::Gravity>(bodies, queries, params);
  if (metric == "gaussian") return Run<dist::Gaussian>(bodies, queries, params);
  if (metric == "tophat") return Run<dist::TopHat>(bodies, queries, params);
  std::cerr << "Unknown metric: " << metric << '\n';
  return EXIT_FAILURE;
} catch (const std::exception& e) {
  std::cerr << "Error: " << e.what() << '\n';
  return EXIT_FAILURE;
}
