#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <algorithm>
#include <functional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "Python.h"
#include "numpy/arrayobject.h"

#include "kdtree.h"
#include "geometry.h"


typedef geometry::Point<double, 3> Point;

static char module_docstring[] = "Discrete natural neighbor interpolation in 3D.";

static char griddata_docstring[] = "Calculate the natural neighbor interpolation of a dataset.";

static PyObject* cnaturalneighbor_griddata(PyObject* self, PyObject* args);

static PyMethodDef module_methods[] = {
    {"griddata", cnaturalneighbor_griddata, METH_VARARGS, griddata_docstring},
    {NULL, NULL, 0, NULL}
};

/* 
The macros below are for backward compatibility with Python 2.
Here, the functions used to creating and initializing modules
differ in both their names and their signatures.

Module initialization 
    2: init<name>, void function (does not return a value)
    3: PyInit_<name>, returns either PyObject/NULL for success/failure
Module creation
    2: Py_InitModule3, takes three input arguments
    3: PyModule_Create, takes input args in a single struct

For more, see http://python3porting.com/cextensions.html
*/
#if PY_MAJOR_VERSION >= 3
    #define MOD_ERROR_VAL NULL
    #define MOD_SUCCESS_VAL(val) val
    #define MOD_INIT(name) PyMODINIT_FUNC PyInit_##name(void)
    #define MOD_DEF(ob, name, doc, methods) \
        static struct PyModuleDef module = { \
            PyModuleDef_HEAD_INIT, name, doc, -1, methods, }; \
        ob = PyModule_Create(&module);
#else
    #define MOD_ERROR_VAL
    #define MOD_SUCCESS_VAL(val)
    #define MOD_INIT(name) PyMODINIT_FUNC init##name(void)
    #define MOD_DEF(ob, name, doc, methods) \
        ob = Py_InitModule3(name, methods, doc);
#endif

MOD_INIT(cnaturalneighbor) {
    PyObject* m;

    MOD_DEF(m, "cnaturalneighbor", module_docstring, module_methods);

    if (m == NULL) {
        return MOD_ERROR_VAL;
    }

    import_array();

    return MOD_SUCCESS_VAL(m);
}

namespace {

// Exact integer floor(sqrt(x)).
// For x < 2^50, IEEE-754 double represents x exactly and sqrt(x) satisfies
// (k + 1) - sqrt((k + 1)^2 - 1) > 1 / (2*(k + 1)) > 0.5 * ulp(k + 1),
// so double sqrt never rounds up across the next integer boundary.
inline std::uint64_t isqrt_exact(std::uint64_t x) {
    std::uint64_t r = static_cast<std::uint64_t>(std::sqrt(static_cast<double>(x)));
    if (x < (1ULL << 50)) {
        return r;
    }
    while (r > 0 && r > x / r) {
        --r;
    }
    while ((r + 1) <= x / (r + 1)) {
        ++r;
    }
    return r;
}

// Convert the discrete open-ball predicate (d2 == 0 || d2 < distance_sq) over
// integer squared distances d2 in [0, max_grid_d2] into d2 <= max_d2.
inline std::uint64_t open_ball_max_d2(double distance_sq, std::uint64_t max_grid_d2) {
    if (!(distance_sq > 0.0)) {
        return 0;
    }
    if (distance_sq > static_cast<double>(max_grid_d2)) {
        return max_grid_d2;
    }
    const double ceil_d2 = std::ceil(distance_sq);
    if (ceil_d2 <= 1.0) {
        return 0;
    }
    return static_cast<std::uint64_t>(ceil_d2) - 1;
}

struct SphereRecord {
    std::size_t i;
    std::size_t j;
    std::size_t k;
    std::uint64_t max_d2;
    std::size_t r_i;
};

struct ValueGroup {
    double value;
    std::size_t begin;
    std::size_t end;
    std::size_t reach_i_min;
    std::size_t reach_i_max;
};

void query_slab(
        std::size_t i_begin,
        std::size_t i_end,
        std::size_t nj,
        std::size_t nk,
        std::uint64_t max_grid_d2,
        const kdtree::kdtree<double>* tree,
        double* nearest_values,
        std::uint64_t* nearest_max_d2,
        std::uint64_t* slab_max_d2) {
    std::uint64_t local_max_d2 = 0;
    for (std::size_t i = i_begin; i < i_end; ++i) {
        const std::size_t i_offset = i * nj * nk;
        for (std::size_t j = 0; j < nj; ++j) {
            const std::size_t ij_offset = i_offset + j * nk;
            for (std::size_t k = 0; k < nk; ++k) {
                const auto nearest = tree->nearest_iterative(Point(
                    static_cast<double>(i),
                    static_cast<double>(j),
                    static_cast<double>(k)));
                const std::uint64_t max_d2 = open_ball_max_d2(nearest.distance, max_grid_d2);
                nearest_values[ij_offset + k] = nearest.value;
                nearest_max_d2[ij_offset + k] = max_d2;
                if (max_d2 > local_max_d2) {
                    local_max_d2 = max_d2;
                }
            }
        }
    }
    *slab_max_d2 = local_max_d2;
}

template <bool kUseLut>
inline void accumulate_sphere_diff(
        const SphereRecord& sp,
        std::size_t slab_lo,
        std::size_t i_min,
        std::size_t i_max,
        std::size_t nj,
        std::size_t nk,
        std::size_t diff_stride,
        const std::uint32_t* isqrt_lut,
        std::int64_t* diff_mult) {
    const std::ptrdiff_t si = static_cast<std::ptrdiff_t>(sp.i);
    const std::ptrdiff_t sj = static_cast<std::ptrdiff_t>(sp.j);
    const std::ptrdiff_t sk = static_cast<std::ptrdiff_t>(sp.k);
    const std::ptrdiff_t snj = static_cast<std::ptrdiff_t>(nj);
    const std::ptrdiff_t snk = static_cast<std::ptrdiff_t>(nk);

    for (std::size_t i_roi = i_min; i_roi <= i_max; ++i_roi) {
        const std::ptrdiff_t di = static_cast<std::ptrdiff_t>(i_roi) - si;
        const std::uint64_t rem_i = sp.max_d2 - static_cast<std::uint64_t>(di * di);
        const std::ptrdiff_t r_j = static_cast<std::ptrdiff_t>(
            kUseLut ? static_cast<std::uint64_t>(isqrt_lut[rem_i]) : isqrt_exact(rem_i));

        std::ptrdiff_t j_min = sj - r_j;
        if (j_min < 0) j_min = 0;
        std::ptrdiff_t j_max = sj + r_j;
        if (j_max >= snj) j_max = snj - 1;

        std::int64_t* diff_row =
            diff_mult + ((i_roi - slab_lo) * nj + static_cast<std::size_t>(j_min)) * diff_stride;

        for (std::ptrdiff_t j_roi = j_min; j_roi <= j_max; ++j_roi) {
            const std::ptrdiff_t dj = j_roi - sj;
            const std::uint64_t rem_ij = rem_i - static_cast<std::uint64_t>(dj * dj);
            const std::ptrdiff_t r_k = static_cast<std::ptrdiff_t>(
                kUseLut ? static_cast<std::uint64_t>(isqrt_lut[rem_ij]) : isqrt_exact(rem_ij));

            std::ptrdiff_t k_min = sk - r_k;
            if (k_min < 0) k_min = 0;
            std::ptrdiff_t k_max = sk + r_k;
            if (k_max >= snk) k_max = snk - 1;

            diff_row[k_min] += 1;
            diff_row[k_max + 1] -= 1;
            diff_row += diff_stride;
        }
    }
}

void scatter_groups_slab(
        std::size_t slab_lo,
        std::size_t slab_hi,
        std::size_t nj,
        std::size_t nk,
        const std::vector<ValueGroup>& groups,
        const std::vector<SphereRecord>& spheres,
        const std::uint32_t* isqrt_lut,
        std::size_t isqrt_lut_size,
        double* interp_values_ptr) {
    const std::size_t slab_ni = slab_hi - slab_lo + 1;
    const std::size_t diff_stride = nk + 1;
    std::vector<std::int64_t> diff_mult(slab_ni * nj * diff_stride, 0);
    std::vector<std::uint64_t> counts(slab_ni * nj * nk, 0);

    auto fast_isqrt = [&](std::uint64_t rem) -> std::size_t {
        if (rem < isqrt_lut_size) {
            return static_cast<std::size_t>(isqrt_lut[rem]);
        }
        return static_cast<std::size_t>(isqrt_exact(rem));
    };

    for (const ValueGroup& grp : groups) {
        if (grp.reach_i_max < slab_lo || grp.reach_i_min > slab_hi) {
            continue;
        }
        const double val = grp.value;
        const std::size_t grp_len = grp.end - grp.begin;

        // Direct span scatter for tiny groups avoids sweeping a bounding box.
        if (grp_len <= 2) {
            for (std::size_t s = grp.begin; s < grp.end; ++s) {
                const SphereRecord& sp = spheres[s];
                if (sp.max_d2 == 0) {
                    if (sp.i >= slab_lo && sp.i <= slab_hi) {
                        const std::size_t local_off = ((sp.i - slab_lo) * nj + sp.j) * nk + sp.k;
                        interp_values_ptr[(sp.i * nj + sp.j) * nk + sp.k] += val;
                        counts[local_off] += 1;
                    }
                    continue;
                }
                const std::size_t i_min =
                    (sp.i > sp.r_i) ? std::max(slab_lo, sp.i - sp.r_i) : slab_lo;
                const std::size_t i_max = std::min(slab_hi, sp.i + sp.r_i);
                if (i_min > i_max) {
                    continue;
                }
                for (std::size_t i_roi = i_min; i_roi <= i_max; ++i_roi) {
                    const std::uint64_t di = (sp.i >= i_roi) ? (sp.i - i_roi) : (i_roi - sp.i);
                    const std::uint64_t rem_i = sp.max_d2 - di * di;
                    const std::size_t r_j = fast_isqrt(rem_i);
                    const std::size_t j_min = (sp.j > r_j) ? (sp.j - r_j) : 0;
                    const std::size_t j_max = std::min(nj - 1, sp.j + r_j);
                    const std::size_t val_i_off = i_roi * nj * nk;
                    const std::size_t cnt_i_off = (i_roi - slab_lo) * nj * nk;
                    for (std::size_t j_roi = j_min; j_roi <= j_max; ++j_roi) {
                        const std::uint64_t dj = (sp.j >= j_roi) ? (sp.j - j_roi) : (j_roi - sp.j);
                        const std::uint64_t rem_ij = rem_i - dj * dj;
                        const std::size_t r_k = fast_isqrt(rem_ij);
                        const std::size_t k_min = (sp.k > r_k) ? (sp.k - r_k) : 0;
                        const std::size_t k_max = std::min(nk - 1, sp.k + r_k);
                        double* val_row = interp_values_ptr + val_i_off + j_roi * nk;
                        std::uint64_t* cnt_row = &counts[cnt_i_off + j_roi * nk];
                        for (std::size_t k_roi = k_min; k_roi <= k_max; ++k_roi) {
                            val_row[k_roi] += val;
                            cnt_row[k_roi] += 1;
                        }
                    }
                }
            }
            continue;
        }

        // Batched exact integer multiplicity difference array for multi-sphere groups:
        // accumulates exact non-negative multiplicities along k in O(R^2) per sphere,
        // then applies one val_row[k] += mult * val sweep over the active box.
        std::size_t act_i0 = slab_hi + 1;
        std::size_t act_i1 = slab_lo;
        std::size_t act_j0 = nj;
        std::size_t act_j1 = 0;
        std::size_t act_k0 = nk;
        std::size_t act_k1 = 0;
        bool touched = false;

        for (std::size_t s = grp.begin; s < grp.end; ++s) {
            const SphereRecord& sp = spheres[s];
            if (sp.max_d2 == 0) {
                if (sp.i >= slab_lo && sp.i <= slab_hi) {
                    const std::size_t local_off = ((sp.i - slab_lo) * nj + sp.j) * nk + sp.k;
                    interp_values_ptr[(sp.i * nj + sp.j) * nk + sp.k] += val;
                    counts[local_off] += 1;
                }
                continue;
            }
            const std::size_t i_min =
                (sp.i > sp.r_i) ? std::max(slab_lo, sp.i - sp.r_i) : slab_lo;
            const std::size_t i_max = std::min(slab_hi, sp.i + sp.r_i);
            if (i_min > i_max) {
                continue;
            }

            touched = true;
            if (i_min < act_i0) act_i0 = i_min;
            if (i_max > act_i1) act_i1 = i_max;

            const std::size_t sp_j0 = (sp.j > sp.r_i) ? (sp.j - sp.r_i) : 0;
            const std::size_t sp_j1 = std::min(nj - 1, sp.j + sp.r_i);
            if (sp_j0 < act_j0) act_j0 = sp_j0;
            if (sp_j1 > act_j1) act_j1 = sp_j1;

            const std::size_t sp_k0 = (sp.k > sp.r_i) ? (sp.k - sp.r_i) : 0;
            const std::size_t sp_k1 = std::min(nk - 1, sp.k + sp.r_i);
            if (sp_k0 < act_k0) act_k0 = sp_k0;
            if (sp_k1 > act_k1) act_k1 = sp_k1;

            if (sp.max_d2 < isqrt_lut_size) {
                accumulate_sphere_diff<true>(
                    sp, slab_lo, i_min, i_max, nj, nk, diff_stride, isqrt_lut, diff_mult.data());
            } else {
                accumulate_sphere_diff<false>(
                    sp, slab_lo, i_min, i_max, nj, nk, diff_stride, isqrt_lut, diff_mult.data());
            }
        }

        if (!touched) {
            continue;
        }

        for (std::size_t i_roi = act_i0; i_roi <= act_i1; ++i_roi) {
            const std::size_t val_i_off = i_roi * nj * nk;
            const std::size_t cnt_i_off = (i_roi - slab_lo) * nj * nk;
            const std::size_t diff_i_off = (i_roi - slab_lo) * nj * diff_stride;
            for (std::size_t j_roi = act_j0; j_roi <= act_j1; ++j_roi) {
                double* val_row = interp_values_ptr + val_i_off + j_roi * nk;
                std::uint64_t* cnt_row = &counts[cnt_i_off + j_roi * nk];
                std::int64_t* diff_row = &diff_mult[diff_i_off + j_roi * diff_stride];
                std::int64_t mult = 0;
                for (std::size_t k_roi = act_k0; k_roi <= act_k1; ++k_roi) {
                    mult += diff_row[k_roi];
                    diff_row[k_roi] = 0;
                    if (mult != 0) {
                        val_row[k_roi] += static_cast<double>(mult) * val;
                        cnt_row[k_roi] += static_cast<std::uint64_t>(mult);
                    }
                }
                diff_row[act_k1 + 1] = 0;
            }
        }
    }

    for (std::size_t i_roi = slab_lo; i_roi <= slab_hi; ++i_roi) {
        const std::size_t val_i_off = i_roi * nj * nk;
        const std::size_t cnt_i_off = (i_roi - slab_lo) * nj * nk;
        for (std::size_t j_roi = 0; j_roi < nj; ++j_roi) {
            double* val_row = interp_values_ptr + val_i_off + j_roi * nk;
            const std::uint64_t* cnt_row = &counts[cnt_i_off + j_roi * nk];
            for (std::size_t k_roi = 0; k_roi < nk; ++k_roi) {
                if (cnt_row[k_roi] != 0) {
                    val_row[k_roi] /= static_cast<double>(cnt_row[k_roi]);
                }
            }
        }
    }
}

}  // namespace


static PyObject* cnaturalneighbor_griddata(PyObject* self, PyObject* args) {
    PyArrayObject *known_points_ijk, *known_values, *interp_values;

    if (!PyArg_ParseTuple(args, "O!O!O!",
                &PyArray_Type, &known_points_ijk,
                &PyArray_Type, &known_values,
                &PyArray_Type, &interp_values)) {
        return NULL;
    }

    npy_intp* known_points_ijk_dims = PyArray_DIMS(known_points_ijk);
    std::size_t num_known_points = known_points_ijk_dims[0];

    npy_intp* interp_values_shape = PyArray_DIMS(interp_values);
    std::size_t ni = interp_values_shape[0];
    std::size_t nj = interp_values_shape[1];
    std::size_t nk = interp_values_shape[2];

    if (ni == 0 || nj == 0 || nk == 0) {
        Py_RETURN_NONE;
    }

    double* interp_values_ptr = (double*)PyArray_GETPTR1(interp_values, 0);

    kdtree::kdtree<double> tree;
    for (std::size_t i = 0; i < num_known_points; i++) {
        Point p {
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 0),
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 1),
            *(double*)PyArray_GETPTR2(known_points_ijk, i, 2)
        };
        double v {*(double*)PyArray_GETPTR1(known_values, i)};
        tree.add(p, v);
    }
    tree.build();

    const std::size_t total_voxels = ni * nj * nk;
    const std::uint64_t di_max = static_cast<std::uint64_t>(ni - 1);
    const std::uint64_t dj_max = static_cast<std::uint64_t>(nj - 1);
    const std::uint64_t dk_max = static_cast<std::uint64_t>(nk - 1);
    const std::uint64_t max_grid_d2 = di_max * di_max + dj_max * dj_max + dk_max * dk_max;

    std::vector<double> nearest_values(total_voxels);
    std::vector<std::uint64_t> nearest_max_d2(total_voxels);

    const std::size_t max_threads = 8;
    const std::size_t num_threads = (total_voxels < 8192) ? 1 : std::min(max_threads, ni);
    std::vector<std::uint64_t> slab_max_d2(num_threads, 0);

    if (num_threads == 1) {
        query_slab(0, ni, nj, nk, max_grid_d2, &tree,
                   nearest_values.data(), nearest_max_d2.data(), &slab_max_d2[0]);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t i_begin = (t * ni) / num_threads;
            const std::size_t i_end = ((t + 1) * ni) / num_threads;
            threads.emplace_back(
                &query_slab, i_begin, i_end, nj, nk, max_grid_d2, &tree,
                nearest_values.data(), nearest_max_d2.data(), &slab_max_d2[t]);
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    std::uint64_t global_max_d2 = 0;
    for (std::uint64_t m : slab_max_d2) {
        if (m > global_max_d2) {
            global_max_d2 = m;
        }
    }

    // Precompute exact integer sqrt LUT up to min(global_max_d2 + 1, 65536).
    const std::size_t kMaxLutCap = 65536;
    const std::size_t lut_size = (global_max_d2 < kMaxLutCap)
        ? static_cast<std::size_t>(global_max_d2 + 1)
        : kMaxLutCap;
    std::vector<std::uint32_t> isqrt_lut(lut_size, 0);
    std::uint32_t cur_r = 0;
    for (std::size_t x = 0; x < lut_size; ++x) {
        while (static_cast<std::size_t>(cur_r + 1) * static_cast<std::size_t>(cur_r + 1) <= x) {
            ++cur_r;
        }
        isqrt_lut[x] = cur_r;
    }

    // Group voxels by exact bit pattern of nearest_values into contiguous CSR buckets.
    // Caching the previous bit pattern avoids repeated hash lookups across k-runs.
    std::unordered_map<std::uint64_t, std::size_t> val_to_group;
    val_to_group.reserve(std::min<std::size_t>(total_voxels, num_known_points * 2 + 16));
    std::vector<std::size_t> voxel_group(total_voxels);
    std::vector<std::size_t> group_counts;
    std::vector<double> group_vals;

    std::uint64_t prev_bits = 0;
    std::size_t prev_gid = 0;
    for (std::size_t idx = 0; idx < total_voxels; ++idx) {
        const double v = nearest_values[idx];
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(double));
        std::size_t gid;
        if (idx > 0 && bits == prev_bits) {
            gid = prev_gid;
            ++group_counts[gid];
        } else {
            auto it = val_to_group.find(bits);
            if (it == val_to_group.end()) {
                gid = group_counts.size();
                val_to_group.emplace(bits, gid);
                group_counts.push_back(1);
                group_vals.push_back(v);
            } else {
                gid = it->second;
                ++group_counts[gid];
            }
            prev_bits = bits;
            prev_gid = gid;
        }
        voxel_group[idx] = gid;
    }

    const std::size_t num_groups = group_counts.size();
    std::vector<ValueGroup> groups(num_groups);
    std::vector<std::size_t> write_pos(num_groups);
    std::size_t offset = 0;
    for (std::size_t g = 0; g < num_groups; ++g) {
        groups[g] = ValueGroup{group_vals[g], offset, offset + group_counts[g], ni, 0};
        write_pos[g] = offset;
        offset += group_counts[g];
    }

    std::vector<SphereRecord> spheres(total_voxels);
    for (std::size_t i = 0; i < ni; ++i) {
        const std::size_t i_offset = i * nj * nk;
        for (std::size_t j = 0; j < nj; ++j) {
            const std::size_t ij_offset = i_offset + j * nk;
            for (std::size_t k = 0; k < nk; ++k) {
                const std::size_t idx = ij_offset + k;
                const std::size_t gid = voxel_group[idx];
                const std::uint64_t max_d2 = nearest_max_d2[idx];
                const std::size_t r_i = (max_d2 < lut_size)
                    ? static_cast<std::size_t>(isqrt_lut[max_d2])
                    : static_cast<std::size_t>(isqrt_exact(max_d2));
                const std::size_t r_lo = (i > r_i) ? (i - r_i) : 0;
                const std::size_t r_hi = std::min(ni - 1, i + r_i);
                if (r_lo < groups[gid].reach_i_min) groups[gid].reach_i_min = r_lo;
                if (r_hi > groups[gid].reach_i_max) groups[gid].reach_i_max = r_hi;
                spheres[write_pos[gid]++] = SphereRecord{i, j, k, max_d2, r_i};
            }
        }
    }

    if (num_threads == 1) {
        scatter_groups_slab(0, ni - 1, nj, nk, groups, spheres,
                            isqrt_lut.data(), lut_size, interp_values_ptr);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t i_begin = (t * ni) / num_threads;
            const std::size_t i_end = ((t + 1) * ni) / num_threads;
            threads.emplace_back(
                &scatter_groups_slab, i_begin, i_end - 1, nj, nk,
                std::cref(groups), std::cref(spheres),
                isqrt_lut.data(), lut_size, interp_values_ptr);
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    Py_RETURN_NONE;
}
