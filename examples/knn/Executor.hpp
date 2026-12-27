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
        stack_.push_back(
            {cur_->GetChild(kdt::FlipDir(near)), coord - split, cur_->axis});
        cur_ = cur_->GetChild(near);
      }

      if (stack_.empty()) {
        std::copy_n(result_->rank, K, out_);
        finished_ = true;
        return;
      }

      const Pending next = stack_.back();
      stack_.pop_back();
      float& axis_offset = offset_.data[next.axis];
      if (next.far_child == nullptr) {
        axis_offset = next.offset;
        continue;
      }

      // The distance to the splitting plane is cheaper to check than the
      // distance to the far cell, and rules out most of them.
      const float worst = result_->WorstDist();
      if (!(functor(next.offset, 0.0f) < worst)) continue;
      const float old_offset = axis_offset;
      axis_offset = next.offset;
      if (functor(offset_, Point4F{}) < worst) {
        // Everything pushed from here on is popped before this entry, which
        // then puts the offset back for the rest of the stack.
        stack_.push_back({nullptr, old_offset, next.axis});
        cur_ = next.far_child;
      } else {
        axis_offset = old_offset;
      }
    }
  }

 private:
  // A far child that may still have to be visited, with the query's offset from
  // it on the axis of the split. Without a child, the entry only restores an
  // offset. Thousands of these stacks are live at once, so entries stay small
  // instead of each holding all four offsets.
  struct Pending {
    const kdt::Node* far_child;
    float offset;
    int axis;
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
