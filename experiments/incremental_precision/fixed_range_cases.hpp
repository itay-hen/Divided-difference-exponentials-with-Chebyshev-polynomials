#ifndef DDEF_FIXED_RANGE_CASES_HPP
#define DDEF_FIXED_RANGE_CASES_HPP

#include "chebyshev_stack.hpp"

#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fixed_range {

inline constexpr int max_order = 80;

struct Sequence {
    std::vector<double> nodes;
    int refused_order = 0;
};

inline std::vector<Sequence> sequences(double c, const std::string& workload) {
    const bool endpoints = workload == "endpoints";
    const bool cluster = workload == "lower_5_percent";
    const int trials = endpoints ? 1 : 200;
    std::vector<Sequence> result;
    result.reserve(trials);
    std::mt19937_64 rng(20261209);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int trial = 0; trial < trials; ++trial) {
        chebyshev::IncrementalStack<double> baseline(-c, c, max_order);
        baseline.initialize({c, -c});
        // Retain the original draws through its first refusal. Complete
        // each such sequence with an independent stream.
        std::mt19937_64 continuation(60261209ULL + trial);
        Sequence path{{c, -c}, 0};
        path.nodes.reserve(max_order + 1);
        for (int q = 2; q <= max_order; ++q) {
            auto& stream = path.refused_order ? continuation : rng;
            const double x = endpoints ? -c : -c + (cluster ? 0.1 : 2.0) * c * uniform(stream);
            path.nodes.push_back(x);
            if (path.refused_order) continue;
            try {
                baseline.push(x);
            } catch (const std::runtime_error&) {
                path.refused_order = q;
            }
        }
        result.push_back(std::move(path));
    }
    return result;
}

} // namespace fixed_range

#endif
