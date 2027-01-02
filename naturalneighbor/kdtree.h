#ifndef KDTREE_H_
#define KDTREE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geometry.h"

namespace kdtree {

// TODO: make this a public member type of kdtree
struct QueryResult {
    double value;
    double distance;
};

template <typename Data, typename Point = geometry::Point<double, 3>>
class kdtree {
public:
    kdtree() {}
    virtual ~kdtree() {}

    void add(Point point, Data data) {
        m_entries.push_back(Entry{point, data});
    }

    void build() {
        m_nodes.clear();
        m_values.clear();
        if (!m_entries.empty()) {
            if (m_entries.size() >= static_cast<std::size_t>(kNoChild)) {
                throw std::length_error("kdtree node count exceeds index capacity");
            }
            m_nodes.reserve(m_entries.size());
            m_values.reserve(m_entries.size());
            build_range(0, m_entries.size(), 0);
        }
    }

    QueryResult nearest_iterative(const Point &query) const {
        if (m_nodes.empty()) {
            throw std::exception {};
        }

        // build_range builds a balanced tree of depth <= floor(log2(N)) + 1.
        // For N < 2^32, at most 33 deferred subtrees can reside on the stack
        // simultaneously; 64 entries gives ample headroom with zero heap use.
        struct StackEntry {
            std::uint32_t index;
            double min_dist_sq;
        };
        StackEntry stack[64];
        std::size_t sp = 0;

        const FlatNode* const nodes = m_nodes.data();
        const Data* const values = m_values.data();

        const double q0 = query[0];
        const double q1 = query[1];
        const double q2 = query[2];

        double best_dist = std::numeric_limits<double>::max();
        double best_sum = values[0];
        std::size_t best_count = 0;

        std::uint32_t cur = 0;
        for (;;) {
            const FlatNode &node = nodes[cur];
            const double d0 = q0 - node.split[0];
            const double d1 = q1 - node.split[1];
            const double d2 = q2 - node.split[2];
            double d = d0 * d0;
            d += d1 * d1;
            d += d2 * d2;
            if (d < best_dist) {
                best_dist = d;
                best_sum = values[cur];
                best_count = 1;
            } else if (d == best_dist) {
                best_sum += values[cur];
                ++best_count;
            }

            const double dx = (node.axis == 0) ? d0 : ((node.axis == 1) ? d1 : d2);
            const std::uint32_t left_idx = node.has_left ? (cur + 1) : kNoChild;
            const std::uint32_t right_idx = node.right;
            const std::uint32_t near_idx = (dx <= 0.0) ? left_idx : right_idx;
            const std::uint32_t far_idx = (dx <= 0.0) ? right_idx : left_idx;

            if (far_idx != kNoChild) {
                const double dx2 = dx * dx;
                if (dx2 <= best_dist) {
                    stack[sp++] = StackEntry{far_idx, dx2};
                }
            }

            if (near_idx != kNoChild) {
                cur = near_idx;
                continue;
            }

            bool has_next = false;
            while (sp > 0) {
                const StackEntry &entry = stack[--sp];
                if (entry.min_dist_sq <= best_dist) {
                    cur = entry.index;
                    has_next = true;
                    break;
                }
            }
            if (!has_next) {
                break;
            }
        }

        const double best_val = (best_count <= 1)
            ? best_sum
            : (best_sum / static_cast<double>(best_count));
        return QueryResult{best_val, best_dist};
    }

private:
    static const std::uint32_t kNoChild = static_cast<std::uint32_t>(-1);

    struct Entry {
        Point split;
        Data data;
    };

    // Stored in DFS preorder: left child (when present) is at index + 1.
    // Compact 32-byte layout for Point<double, 3> fits two nodes per 64-byte cache line.
    struct FlatNode {
        Point split;
        std::uint32_t right;
        std::uint8_t axis;
        std::uint8_t has_left;
    };

    struct AxisLess {
        explicit AxisLess(int dim) : m_dimension(dim) {}
        bool operator()(const Entry &lhs, const Entry &rhs) const {
            return lhs.split[m_dimension] < rhs.split[m_dimension];
        }
        int m_dimension;
    };

    std::vector<Entry> m_entries;
    std::vector<FlatNode> m_nodes;
    std::vector<Data> m_values;

    std::uint32_t build_range(std::size_t begin, std::size_t end, int depth) {
        if (begin >= end) {
            return kNoChild;
        }
        const int axis = depth % 3;  // TODO: generalize over dimensions
        const std::size_t median = begin + (end - begin) / 2;
        std::nth_element(
            m_entries.begin() + begin,
            m_entries.begin() + median,
            m_entries.begin() + end,
            AxisLess(axis));

        const std::uint32_t node_idx = static_cast<std::uint32_t>(m_nodes.size());
        m_nodes.push_back(FlatNode{
            m_entries[median].split,
            kNoChild,
            static_cast<std::uint8_t>(axis),
            0
        });
        m_values.push_back(m_entries[median].data);

        const std::uint32_t left_idx = build_range(begin, median, depth + 1);
        const std::uint32_t right_idx = build_range(median + 1, end, depth + 1);
        m_nodes[node_idx].has_left = (left_idx != kNoChild) ? 1 : 0;
        m_nodes[node_idx].right = right_idx;
        return node_idx;
    }
};

} // namespace kdtree

#endif
