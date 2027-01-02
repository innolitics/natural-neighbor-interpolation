#include "gtest/gtest.h"

#include "geometry.h"
#include "kdtree.h"

using Point = geometry::Point<double, 3>;
using QueryResult = kdtree::QueryResult;
using KDTree = kdtree::kdtree<double, Point>;
using TreeData = std::initializer_list<std::initializer_list<double>>;

QueryResult query_tree(TreeData data, Point query) {
    KDTree tree {};
    for (std::vector<double> d : data) {
        tree.add({d[0], d[1], d[2]}, d[3]);
    }
    tree.build();
    return tree.nearest_iterative(query);
}

TEST(KdtreeTest, SinglePointTest) {
    double value {5.0};
    const TreeData tree_data {
        {0, 0, 0, value},
    };
    QueryResult result;

    result = query_tree(tree_data, {0, 0, 0});
    EXPECT_DOUBLE_EQ(0, result.distance);
    EXPECT_DOUBLE_EQ(value, result.value);

    result = query_tree(tree_data, {0, 0, 10});
    EXPECT_DOUBLE_EQ(100, result.distance);
    EXPECT_DOUBLE_EQ(value, result.value);

    result = query_tree(tree_data, {0, 0, -10});
    EXPECT_DOUBLE_EQ(100, result.distance);
    EXPECT_DOUBLE_EQ(value, result.value);
}

TEST(KdtreeTest, TwoPointTest) {
    double value1 {7.0};
    double value2 {5.0};
    const TreeData tree_data {
        {0, 0, 0, value1},
        {0, 0, 10, value2},
    };
    QueryResult result;
    result = query_tree(tree_data, {0, 0, 10});
    EXPECT_DOUBLE_EQ(0, result.distance);
    EXPECT_DOUBLE_EQ(value2, result.value);

    result = query_tree(tree_data, {-10, 0, 0});
    EXPECT_DOUBLE_EQ(100, result.distance);
    EXPECT_DOUBLE_EQ(value1, result.value);

    result = query_tree(tree_data, {0, 0, 0});
    EXPECT_DOUBLE_EQ(0, result.distance);
    EXPECT_DOUBLE_EQ(value1, result.value);

    result = query_tree(tree_data, {0, 0, 4});
    EXPECT_DOUBLE_EQ(16, result.distance);
    EXPECT_DOUBLE_EQ(value1, result.value);

    result = query_tree(tree_data, {0, 0, 6});
    EXPECT_DOUBLE_EQ(16, result.distance);
    EXPECT_DOUBLE_EQ(value2, result.value);
}


TEST(KdtreeTest, TestMiddlePoint) {
    double value1 {7.0};
    double value2 {5.0};
    double mean_value = (value1 + value2)/2.0;
    const TreeData tree_data {
        {0, 0, 0, value1},
        {0, 0, 10, value2},
    };
    QueryResult result;

    result = query_tree(tree_data, {0, 0, 5.0000});
    EXPECT_DOUBLE_EQ(25, result.distance);
    EXPECT_DOUBLE_EQ(mean_value , result.value);

    result = query_tree(tree_data, {-100, 100, 5.0000});
    EXPECT_DOUBLE_EQ(mean_value , result.value);

    result = query_tree(tree_data, {-100, 0, 5.0000});
    EXPECT_DOUBLE_EQ(mean_value , result.value);
}


TEST(KdtreeTest, TestCube) {
    double value000 {1};
    double value100 {2};
    double value010 {3};
    double value001 {4};
    double value110 {5};
    double value011 {6};
    double value101 {7};
    double value111 {8};

    const TreeData tree_data {
        {0, 0, 0, value000},
        {1, 0, 0, value100},
        {0, 1, 0, value010},
        {0, 0, 1, value001},
        {1, 1, 0, value110},
        {0, 1, 1, value011},
        {1, 0, 1, value101},
        {1, 1, 1, value111},
    };

    EXPECT_DOUBLE_EQ(query_tree(tree_data, {0, 0, 0}).value , value000);
    EXPECT_DOUBLE_EQ(query_tree(tree_data, {1, 1, 1}).value , value111);

    double bump = 0.000000000001;
    for (std::vector<double> d : tree_data) {
        EXPECT_DOUBLE_EQ(query_tree(tree_data, {
            0.5 + (d[0] == 0 ? -bump : bump),
            0.5 + (d[1] == 0 ? -bump : bump),
            0.5 + (d[2] == 0 ? -bump : bump)
        }).value , d[3]);
    }

    double average_of_all_values = 4.5;
    EXPECT_DOUBLE_EQ(query_tree(tree_data, {0.5, 0.5, 0.5}).value, average_of_all_values);
}

TEST(KdtreeTest, EmptyTreeThrows) {
    KDTree empty_tree {};
    EXPECT_THROW(empty_tree.nearest_iterative({0, 0, 0}), std::exception);

    KDTree unbuilt_tree {};
    unbuilt_tree.add({1, 2, 3}, 4.0);
    EXPECT_THROW(unbuilt_tree.nearest_iterative({1, 2, 3}), std::exception);
}

TEST(KdtreeTest, DuplicatePointsAndMultiWayTies) {
    const TreeData tree_data {
        {0, 0, 0, 1.25},
        {0, 0, 0, 3.75},
        {0, 0, 0, 10.0},
        {2, 0, 0, 2.0},
        {-2, 0, 0, 6.0},
        {0, 2, 0, 8.0},
        {0, -2, 0, 12.0},
    };

    // Three identical points at origin: exact distance 0, mean = (1.25 + 3.75 + 10.0) / 3 = 5.0.
    QueryResult r0 = query_tree(tree_data, {0, 0, 0});
    EXPECT_DOUBLE_EQ(0.0, r0.distance);
    EXPECT_DOUBLE_EQ(5.0, r0.value);

    // Equidistant 4-way tie at (1, 0, 0): three points at (0,0,0) + one at (2,0,0).
    QueryResult r1 = query_tree(tree_data, {1, 0, 0});
    EXPECT_DOUBLE_EQ(1.0, r1.distance);
    EXPECT_DOUBLE_EQ((1.25 + 3.75 + 10.0 + 2.0) / 4.0, r1.value);

    // Rebuild after additional adds preserves all entries.
    KDTree tree {};
    tree.add({0, 0, 0}, 10.0);
    tree.build();
    EXPECT_DOUBLE_EQ(10.0, tree.nearest_iterative({0, 0, 0}).value);
    tree.add({0, 0, 0}, 20.0);
    tree.build();
    EXPECT_DOUBLE_EQ(15.0, tree.nearest_iterative({0, 0, 0}).value);
}

TEST(KdtreeTest, RandomPointsMatchBruteForce) {
    std::vector<Point> pts;
    std::vector<double> vals;
    KDTree tree {};

    // Deterministic LCG for portable cross-platform test inputs.
    unsigned long long state = 0x123456789ABCDEFULL;
    auto next_unit = [&state]() -> double {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>((state >> 11) & ((1ULL << 53) - 1)) /
               static_cast<double>(1ULL << 53);
    };

    for (int i = 0; i < 200; ++i) {
        Point p(next_unit() * 50.0, next_unit() * 50.0, next_unit() * 50.0);
        double v = next_unit() * 200.0 - 100.0;
        pts.push_back(p);
        vals.push_back(v);
        tree.add(p, v);
    }
    tree.build();

    for (int q = 0; q < 500; ++q) {
        Point query = (q < 50)
            ? pts[q * 4]
            : Point(next_unit() * 55.0 - 2.5, next_unit() * 55.0 - 2.5, next_unit() * 55.0 - 2.5);
        double best_d = std::numeric_limits<double>::max();
        double best_sum = 0.0;
        int best_cnt = 0;
        for (std::size_t i = 0; i < pts.size(); ++i) {
            double d = query.comparable_distance(pts[i]);
            if (d < best_d) {
                best_d = d;
                best_sum = vals[i];
                best_cnt = 1;
            } else if (d == best_d) {
                best_sum += vals[i];
                ++best_cnt;
            }
        }
        QueryResult got = tree.nearest_iterative(query);
        EXPECT_DOUBLE_EQ(best_d, got.distance);
        EXPECT_NEAR(best_sum / best_cnt, got.value, 1e-12);
    }
}
