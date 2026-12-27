#pragma once

#include "Point.hpp"

namespace redwood {

// The leaf reductions. All of them share these arguments:
//   u_lnt       leaf table: one row of max_leaf_size points per leaf
//   u_leaf_size number of points that each leaf's row really holds, at most
//               max_leaf_size. The kernels do not read the rest of the row.
//   u_q         query point of each slot
//   u_node_idx  leaf that each slot reduces, or a negative number to skip it
//   num_active  number of slots
//   u_out       result of each slot, folded into what is already there
//   functor     called as functor(leaf point, query point)
// The call returns at once. The results are ready after
// DeviceStreamSynchronize(tid, stream_id).

// Nearest-neighbor leaf reduction. For each slot i,
// u_out[i] = min(u_out[i], smallest distance to the leaf's points).
template <typename T, typename Functor>
void NearestNeighborKernel(int tid, int stream_id, const T* u_lnt,
                           int max_leaf_size, const int* u_leaf_size,
                           const T* u_q, const int* u_node_idx, int num_active,
                           float* u_out, Functor functor);

// Barnes-Hut leaf reduction. For each slot i,
// u_out[i] += sum of the interactions with the leaf's points.
template <typename T, typename Functor>
void BarnesKernel(int tid, int stream_id, const T* u_lnt, int max_leaf_size,
                  const int* u_leaf_size, const T* u_q, const int* u_node_idx,
                  int num_active, float* u_out, Functor functor);

// KNN leaf reduction. For each active slot i, merge the distances from u_q[i]
// to the points of leaf u_node_idx[i] into the running K-nearest set stored at
// u_out + i*K (sorted ascending; u_out[i*K + K-1] is the current k-th nearest).
// K is a compile-time constant (the paper fixes k = 32).
template <typename T, int K, typename Functor>
void KnnKernel(int tid, int stream_id, const T* u_lnt, int max_leaf_size,
               const int* u_leaf_size, const T* u_q, const int* u_node_idx,
               int num_active, float* u_out, Functor functor);

}  // namespace redwood
