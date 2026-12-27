#pragma once

#include <algorithm>
#include <vector>

#include "KdTree.hpp"
#include "LeafReducer.hpp"

// One nearest-neighbor query, written as a hand-rolled coroutine.
//
// The traversal is guided: whether to visit the far side of a split depends on
// the distances found in earlier leaves. So Resume() runs until it reaches a
// leaf, asks the reducer for it, and returns. The caller resumes it after the
// batch has been reduced. Running many executors in turn hides the latency.
template <int K, typename Functor>
class Executor {
 public:
  using Reducer = LeafReducer<K, Functor>;

  Executor(const kdt::KdTree& tree, Reducer& reducer, const int tid,
           const int stream_id, const int slot)
      : tree_(&tree),
        reducer_(&reducer),
        result_(reducer.Result(tid, stream_id, slot)),
        tid_(tid),
        stream_id_(stream_id),
        slot_(slot) {
    stack_.reserve(32);
  }

  [[nodiscard]] bool Finished() const { return finished_; }

  // `out` receives the K distances, nearest first, once the query finishes.
  void StartQuery(const Point4F& query, float* out) {
    query_ = query;
    out_ = out;
    finished_ = false;
    stack_.clear();
    result_->Reset();
    cur_ = tree_->Root();
    offset_ = {};
    Resume();
  }

  void Resume() {
    constexpr Functor functor;

    while (true) {
      while (cur_ != nullptr) {
        if (cur_->IsLeaf()) {
          reducer_->ReduceLeafNode(tid_, stream_id_, slot_, query_,
                                   cur_->leaf_id);
          cur_ = nullptr;  // continue from the stack when resumed
          return;
        }

        result_->Insert(functor(cur_->point, query_));

        const float split = cur_->point.data[cur_->axis];
        const float coord = query_.data[cur_->axis];
        const auto near = coord < split ? kdt::Dir::kLeft : kdt::Dir::kRight;
        Point4F far_offset = offset_;
        far_offset.data[cur_->axis] = coord - split;
        stack_.push_back({cur_->GetChild(kdt::FlipDir(near)), far_offset,
                          functor(coord, split)});
        cur_ = cur_->GetChild(near);
      }

      if (stack_.empty()) {
        std::copy_n(result_->rank, K, out_);
        finished_ = true;
        return;
      }

      const Pending next = stack_.back();
      stack_.pop_back();
      // The distance to the splitting plane is cheaper to check than the
      // distance to the far cell, and rules out most of them.
      const float worst = result_->WorstDist();
      if (next.split_dist < worst && functor(next.offset, Point4F{}) < worst) {
        cur_ = next.far_child;
        offset_ = next.offset;
      }
    }
  }

 private:
  struct Pending {
    const kdt::Node* far_child;
    Point4F offset;
    float split_dist;
  };

  const kdt::KdTree* tree_;
  Reducer* reducer_;
  KnnSet<float, K>* result_;
  int tid_;
  int stream_id_;
  int slot_;

  Point4F query_{};
  float* out_ = nullptr;
  const kdt::Node* cur_ = nullptr;
  Point4F offset_{};  // how far the query lies outside the cell of cur_
  std::vector<Pending> stack_;
  bool finished_ = true;
};
