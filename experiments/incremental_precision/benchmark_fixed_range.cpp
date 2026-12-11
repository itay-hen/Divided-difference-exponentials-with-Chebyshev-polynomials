#ifdef DDEF_BENCHMARK_POSITIVE
#include "positive_divdiff_stack.hpp"
#else
#include "chebyshev_adaptive_stack.hpp"
#endif
#include "fixed_range_cases.hpp"
// Read the GBH scaled result as in the existing gbh_vs_stack benchmark.
#define private public
#include "experiments/gbh_compare/divdiff_gbh.hpp"
#undef private

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#ifdef DDEF_BENCHMARK_POSITIVE
using Stack = chebyshev::PositiveDivDiffStack;
#else
using Stack = chebyshev::AdaptiveIncrementalStack;
#endif
using Batch = chebyshev::ExpDivDiff<double>;
using Value = Stack::ScaledReal;
using fixed_range::max_order;
using Clock = std::chrono::steady_clock;
using Duration = Clock::duration;

enum class Method { stack, gbh, batch };
constexpr std::array<Method, 3> methods{Method::stack, Method::gbh, Method::batch};

const char* name(Method method) {
    switch (method) {
        case Method::stack:
#ifdef DDEF_BENCHMARK_POSITIVE
            return "positive_stack";
#else
            return "adaptive_stack";
#endif
        case Method::gbh: return "gbh";
        case Method::batch: return "fixed_batch";
    }
    throw std::logic_error("unknown method");
}

double us(Duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

struct Stats {
    Duration allocation{}, setup{}, appends{}, pops{}, teardown{}, promotion{}, depth_rebuild{}, ordinary_mpfr{};
    long promoted_pushes = 0, depth_pushes = 0, mpfr_pushes = 0, mpfr_pops = 0;
    long invalid = 0, refused = 0, reads = 0, completed = 0;
    int peak_bits = 53;
};

struct Reads {
    std::array<Value, max_order + 1> on_append, on_pop;
    Reads() {
        const Value missing{std::numeric_limits<double>::quiet_NaN(), 0};
        on_append.fill(missing);
        on_pop.fill(missing);
    }
};

bool valid(Value v) {
    return std::isfinite(v.mantissa) && v.mantissa > 0;
}

std::array<Value, max_order + 1> reciprocal_factorials() {
    std::array<Value, max_order + 1> result;
    result[0] = {0.5, 1};
    for (int q = 1; q <= max_order; ++q) {
        Value divisor{static_cast<double>(q), 0};
        divisor.normalize();
        result[q] = result[q - 1] / divisor;
    }
    return result;
}

// GBH stores q! times the divided difference in an ExExFloat. Translate
// the mantissa and exponent, and remove q! in scaled arithmetic.
Value read_gbh(int q, const std::array<Value, max_order + 1>& inv_fact) {
    const auto& value = gbh::divdiff[q];
    return Value{value.mantissa, value.exponent} * inv_fact[q];
}

// Batch recomputation uses the same expansion interval for every prefix.
// The double-precision object retains its interval coefficients across calls.
// If necessary, increase the significand of that same series on [-c,c].
Value read_batch(Batch& batch, const std::vector<double>& nodes, double c, int& bits) {
    bits = 53;
    if (nodes.size() == 1) return batch.evaluate_scaled(nodes);
    try {
        const Value value = batch.evaluate_scaled_fixed(nodes);
        if (valid(value)) return value;
    } catch (const std::runtime_error&) {}
    for (bits = 128; bits <= 4096; bits *= 2) {
        try {
            const Value value = batch.evaluate_extended_scaled(nodes, -c, c, bits);
            if (valid(value) && batch.last_error_estimate() <= 1e-10L) return value;
        } catch (const std::runtime_error&) {}
    }
    throw std::runtime_error("fixed-interval batch arithmetic did not meet the target");
}

int precision_of(const Stack& stack) {
#ifdef DDEF_BENCHMARK_POSITIVE
    (void)stack;
    return 53;
#else
    return stack.precision_bits();
#endif
}

int depth_events(const Stack& stack) {
#ifdef DDEF_BENCHMARK_POSITIVE
    (void)stack;
    return 0;
#elif defined(DDEF_BENCHMARK_V33)
    return stack.precision_cache_builds();
#else
    return stack.depth_extensions();
#endif
}

std::vector<Reads> run_stack(double c, const std::vector<fixed_range::Sequence>& paths, Stats& stats) {
    std::vector<Reads> results(paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
        auto& values = results[i];
        const auto& nodes = paths[i].nodes;
        auto start = Clock::now();
        auto stack = std::make_unique<Stack>(-c, c, max_order);
        stack->initialize({nodes[0], nodes[1]});
        values.on_append[1] = stack->value_scaled();
        stats.setup += Clock::now() - start;
        int previous_bits = precision_of(*stack), previous_builds = depth_events(*stack);
        int q = 2;
        for (; q <= max_order; ++q) {
            start = Clock::now();
            try {
                stack->push(nodes[q]);
                values.on_append[q] = stack->value_scaled();
            } catch (const std::runtime_error&) {
                stats.appends += Clock::now() - start;
                ++stats.refused;
                break;
            }
            const int bits = precision_of(*stack), builds = depth_events(*stack);
            const Duration elapsed = Clock::now() - start;
            stats.appends += elapsed;
            stats.mpfr_pushes += bits > 53;
            stats.peak_bits = std::max(stats.peak_bits, bits);
            if (bits > previous_bits) {
                stats.promotion += elapsed;
                ++stats.promoted_pushes;
            } else if (builds > previous_builds) {
                stats.depth_rebuild += elapsed;
                ++stats.depth_pushes;
            } else if (bits > 53) {
                stats.ordinary_mpfr += elapsed;
            }
            previous_bits = bits;
            previous_builds = builds;
        }
        if (q > max_order) {
            start = Clock::now();
            for (q = max_order - 1; q >= 0; --q) {
                stack->pop();
                values.on_pop[q] = stack->value_scaled();
                stats.mpfr_pops += precision_of(*stack) > 53;
            }
            stack->pop();
            stats.pops += Clock::now() - start;
            ++stats.completed;
        }
        start = Clock::now();
        stack.reset();
        stats.teardown += Clock::now() - start;
    }
    return results;
}

std::vector<Reads> run_gbh(double c, const std::vector<fixed_range::Sequence>& paths, Stats& stats) {
    std::vector<Reads> results(paths.size());
    auto start = Clock::now();
    gbh::maxlen = max_order + 16;
    gbh::smax = static_cast<int>(std::ceil(2 * c / 3.5));
    const auto inv_fact = reciprocal_factorials();
    gbh::init();
    stats.allocation += Clock::now() - start;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        auto& values = results[i];
        const auto& nodes = paths[i].nodes;
        start = Clock::now();
        gbh::z[0] = nodes[0];
        gbh::z[1] = nodes[1];
        gbh::AddAll(2);
        values.on_append[1] = read_gbh(1, inv_fact);
        stats.setup += Clock::now() - start;
        const int scaling = gbh::s;
        for (int q = 2; q <= max_order; ++q) {
            start = Clock::now();
            gbh::AddElement(nodes[q]);
            values.on_append[q] = read_gbh(q, inv_fact);
            stats.appends += Clock::now() - start;
            if (gbh::s != scaling) throw std::logic_error("GBH scaling changed during a fixed-range path");
        }
        start = Clock::now();
        for (int q = max_order - 1; q >= 0; --q) {
            gbh::RemoveElement();
            values.on_pop[q] = read_gbh(q, inv_fact);
        }
        gbh::RemoveElement();
        stats.pops += Clock::now() - start;
        ++stats.completed;
    }
    start = Clock::now();
    gbh::clear_up();
    stats.teardown += Clock::now() - start;
    return results;
}

std::vector<Reads> run_batch(double c, const std::vector<fixed_range::Sequence>& paths, Stats& stats) {
    std::vector<Reads> results(paths.size());
    auto start = Clock::now();
    Batch batch(-c, c);
    std::vector<double> nodes;
    nodes.reserve(max_order + 1);
    stats.allocation += Clock::now() - start;
    for (std::size_t i = 0; i < paths.size(); ++i) {
        auto& values = results[i];
        const auto& path = paths[i].nodes;
        start = Clock::now();
        nodes.assign(path.begin(), path.begin() + 2);
        int bits = 53;
        bool completed = true;
        auto evaluate = [&](Value& output) {
            try {
                output = read_batch(batch, nodes, c, bits);
                stats.peak_bits = std::max(stats.peak_bits, bits);
            } catch (const std::runtime_error&) {
                ++stats.refused;
                completed = false;
            }
        };
        evaluate(values.on_append[1]);
        stats.setup += Clock::now() - start;
        for (int q = 2; q <= max_order; ++q) {
            start = Clock::now();
            nodes.push_back(path[q]);
            evaluate(values.on_append[q]);
            stats.mpfr_pushes += bits > 53 && valid(values.on_append[q]);
            stats.appends += Clock::now() - start;
        }
        start = Clock::now();
        for (int q = max_order - 1; q >= 0; --q) {
            nodes.pop_back();
            evaluate(values.on_pop[q]);
            stats.mpfr_pops += bits > 53 && valid(values.on_pop[q]);
        }
        nodes.pop_back();
        stats.pops += Clock::now() - start;
        stats.completed += completed;
    }
    return results;
}

void report(std::ostream& timing, int repetition, double c, const std::string& workload,
            Method method, const std::vector<Reads>& values, Stats& stats) {
    for (const auto& path : values) {
        for (int q = 1; q <= max_order; ++q) stats.invalid += !valid(path.on_append[q]);
        for (int q = 0; q < max_order; ++q) stats.invalid += !valid(path.on_pop[q]);
    }
    stats.reads = static_cast<long>(values.size()) * 2L * max_order;
    const auto total = stats.allocation + stats.setup + stats.appends + stats.pops + stats.teardown;
    timing << repetition << ',' << c << ',' << workload << ',' << name(method) << ','
           << values.size() << ',' << stats.completed << ',' << stats.reads << ',' << stats.refused << ','
           << stats.invalid << ',' << us(stats.allocation) << ',' << us(stats.setup) << ','
           << us(stats.appends) << ',' << us(stats.pops) << ',' << us(stats.teardown) << ','
           << us(total) << ',' << stats.promoted_pushes << ',' << us(stats.promotion) << ','
           << stats.depth_pushes << ',' << us(stats.depth_rebuild) << ',' << stats.mpfr_pushes << ','
           << stats.mpfr_pops << ',' << stats.peak_bits << ',' << us(stats.ordinary_mpfr) << std::endl;
}

void write_samples(std::ostream& out, double c, const std::string& workload, Method method,
                   const std::vector<fixed_range::Sequence>& paths, const std::vector<Reads>& values) {
    const bool endpoints = workload == "endpoints";
    for (std::size_t i = 0; i < paths.size(); i += 20) {
        for (int q = 2; q <= max_order; ++q) {
            if (!endpoints && q != 4 && q != 16 && q != 40 && q != 80) continue;
            const auto& a = values[i].on_append[q];
            const auto& p = values[i].on_pop[q];
            out << c << ' ' << workload << ' ' << i << ' ' << name(method) << ' '
                << a.mantissa << ' ' << a.exponent << ' ' << p.mantissa << ' ' << p.exponent;
            for (int k = 0; k <= q; ++k) out << ' ' << paths[i].nodes[k];
            out << '\n';
        }
    }
    out.flush();
}
} // namespace

int main(int argc, char** argv) {
    if ((argc != 4 && argc != 5) ||
        (argc == 5 && std::string(argv[4]) != "stack-gbh")) {
        throw std::invalid_argument("usage: benchmark REPETITIONS TIMINGS.csv SAMPLES.txt [stack-gbh]");
    }
    const std::size_t method_count = argc == 5 ? 2 : methods.size();
    const int repetitions = std::stoi(argv[1]);
    if (repetitions < 1) throw std::invalid_argument("repetitions must be positive");
    std::ofstream timing(argv[2]), samples(argv[3]);
    if (!timing || !samples) throw std::runtime_error("cannot open benchmark outputs");
    timing << std::setprecision(12);
    samples << std::setprecision(17);
    timing << "repetition,half_width,workload,method,trajectories,completed,reads,refused,invalid,"
              "allocation_us,setup_us,append_us,pop_us,teardown_us,total_us,promoted_pushes,"
              "promotion_push_us,depth_only_pushes,depth_only_push_us,mpfr_appends,mpfr_pops,peak_bits,ordinary_mpfr_push_us\n";
    for (double c : {5., 20., 30., 50., 100.}) {
        for (const std::string workload : {"endpoints", "uniform", "lower_5_percent"}) {
            const auto paths = fixed_range::sequences(c, workload);
            for (int repetition = 0; repetition < repetitions; ++repetition) {
                for (std::size_t i = 0; i < method_count; ++i) {
                    const Method method = methods[(i + repetition) % method_count];
                    Stats stats;
                    std::vector<Reads> values;
                    switch (method) {
                        case Method::stack: values = run_stack(c, paths, stats); break;
                        case Method::gbh: values = run_gbh(c, paths, stats); break;
                        case Method::batch: values = run_batch(c, paths, stats); break;
                    }
                    report(timing, repetition, c, workload, method, values, stats);
                    if (repetition == 0) write_samples(samples, c, workload, method, paths, values);
                }
            }
        }
    }
}
