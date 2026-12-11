#include "positive_divdiff_stack.hpp"

// Use the same published GBH source as the earlier fixed-range comparison.
#define private public
#include "experiments/gbh_compare/divdiff_gbh.hpp"
#undef private

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
using Stack = chebyshev::PositiveDivDiffStack;
using Value = Stack::ScaledReal;
using Clock = std::chrono::steady_clock;

struct Case {
    int grid;
    double width;
};

struct Reads {
    explicit Reads(int end)
        : append(end + 1, missing()), pop(end + 1, missing()) {}
    static Value missing() { return {std::numeric_limits<double>::quiet_NaN(), 0}; }
    std::vector<Value> append, pop;
    double setup_us = 0, append_us = 0, pop_us = 0, teardown_us = 0;
    int depth = 0, first_invalid_append = -1, first_invalid_pop = -1;
    int invalid = 0;
    std::size_t coefficient_bytes = 0;
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// The first two nodes are the full interval endpoints. Subsequently fill
// [a,b] (grid) or [a,a+w/32] (cluster) by dyadic refinement. All dyadic
// checkpoints are exact in binary for the integer widths in this benchmark.
std::vector<double> path(Case test, bool cluster) {
    const double a = -test.width / 2;
    const double band = cluster ? test.width / 32 : test.width;
    std::vector<double> nodes{a, -a};
    nodes.reserve(test.grid + 1 + cluster);
    if (cluster) nodes.push_back(a + band);
    for (int divisions = 2; divisions <= test.grid; divisions *= 2) {
        for (int j = 1; j < divisions; j += 2) {
            nodes.push_back(a + band * j / divisions);
        }
    }
    return nodes;
}

Reads positive(Case test, const std::vector<double>& nodes) {
    const int end = static_cast<int>(nodes.size()) - 1;
    Reads result(end);
    auto start = Clock::now();
    auto stack = std::make_unique<Stack>(-test.width / 2, test.width / 2, end);
    stack->initialize({nodes[0], nodes[1]});
    result.append[1] = stack->value_scaled();
    result.setup_us = elapsed(start);
    result.depth = stack->depth();
    result.coefficient_bytes = std::size_t(end + 1) * (result.depth + 1) * sizeof(Value);

    start = Clock::now();
    for (int q = 2; q <= end; ++q) {
        stack->push(nodes[q]);
        result.append[q] = stack->value_scaled();
    }
    result.append_us = elapsed(start);

    start = Clock::now();
    for (int q = end - 1; q >= 0; --q) {
        stack->pop();
        result.pop[q] = stack->value_scaled();
    }
    stack->pop();
    result.pop_us = elapsed(start);

    start = Clock::now();
    stack.reset();
    result.teardown_us = elapsed(start);
    return result;
}

std::vector<Value> reciprocal_factorials(int end) {
    std::vector<Value> factors(end + 1, {0.5, 1});
    for (int q = 1; q <= end; ++q) {
        Value divisor{static_cast<double>(q), 0};
        divisor.normalize();
        factors[q] = factors[q - 1] / divisor;
    }
    return factors;
}

Value read_gbh(int q, const std::vector<Value>& factors) {
    const auto& v = gbh::divdiff[q];
    return Value{v.mantissa, v.exponent} * factors[q];
}

Reads published_gbh(Case test, const std::vector<double>& nodes) {
    const int end = static_cast<int>(nodes.size()) - 1;
    Reads result(end);
    auto start = Clock::now();
    gbh::maxlen = end + 16;
    gbh::smax = static_cast<int>(std::ceil(test.width / 3.5));
    gbh::init();
    const auto factors = reciprocal_factorials(end);
    gbh::z[0] = nodes[0];
    gbh::z[1] = nodes[1];
    gbh::AddAll(2);
    result.append[1] = read_gbh(1, factors);
    result.setup_us = elapsed(start);
    const int scale = gbh::s;
    result.depth = scale;
    result.coefficient_bytes = std::size_t(gbh::maxlen) * gbh::smax * sizeof(gbh::ExExFloat);

    start = Clock::now();
    for (int q = 2; q <= end; ++q) {
        gbh::AddElement(nodes[q]);
        result.append[q] = read_gbh(q, factors);
        if (gbh::s != scale) throw std::logic_error("GBH scale changed");
    }
    result.append_us = elapsed(start);

    start = Clock::now();
    for (int q = end - 1; q >= 0; --q) {
        gbh::RemoveElement();
        result.pop[q] = read_gbh(q, factors);
    }
    gbh::RemoveElement();
    result.pop_us = elapsed(start);

    start = Clock::now();
    gbh::clear_up();
    result.teardown_us = elapsed(start);
    return result;
}

void count_invalid(Reads& r) {
    const auto invalid = [](Value v) { return !std::isfinite(v.mantissa) || v.mantissa <= 0; };
    int end = static_cast<int>(r.append.size()) - 1;
    for (int q = 1; q <= end; ++q) {
        if (invalid(r.append[q])) {
            if (r.first_invalid_append < 0) r.first_invalid_append = q;
            ++r.invalid;
        }
    }
    for (int q = end - 1; q >= 0; --q) {
        if (invalid(r.pop[q])) {
            if (r.first_invalid_pop < 0) r.first_invalid_pop = q;
            ++r.invalid;
        }
    }
}

void write_samples(std::ostream& out, Case test, bool cluster, const std::string& method, const Reads& r) {
    const auto write = [&](int q, const char* phase, Value v) {
        out << test.grid << ',' << test.width << ',' << (cluster ? "cluster" : "grid") << ','
            << method << ',' << phase << ',' << q << ',' << v.mantissa << ',' << v.exponent << '\n';
    };
    write(0, "pop", r.pop[0]);
    if (cluster) {
        write(1, "append", r.append[1]);
        write(1, "pop", r.pop[1]);
    }
    for (int grid = 1; grid <= test.grid; grid *= 2) {
        const int q = grid + cluster;
        write(q, "append", r.append[q]);
        if (grid != test.grid) write(q, "pop", r.pop[q]);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 6) {
        throw std::invalid_argument("usage: benchmark REPEATS TIMINGS.csv SAMPLES.csv [GRID WIDTH]");
    }
    const int repeats = std::stoi(argv[1]);
    if (repeats < 1) throw std::invalid_argument("repeats must be positive");
    std::vector<Case> cases{{128,200}, {512,200}, {2048,200}, {4096,200},
                            {256,200}, {256,800}, {256,2000}, {256,4000}, {256,8000}, {1024,2000}};
    if (argc == 6) {
        const int grid = std::stoi(argv[4]);
        const double width = std::stod(argv[5]);
        if (grid < 2 || (grid & (grid - 1)) || !(width > 0)) {
            throw std::invalid_argument("grid must be a power of two; width must be positive");
        }
        cases = {{grid, width}};
    }
    std::ofstream timing(argv[2]), samples(argv[3]);
    if (!timing || !samples) throw std::runtime_error("could not open output files");
    timing << std::setprecision(12);
    samples << std::setprecision(17);
    timing << "grid_order,width,shape,method,repeat,max_order,depth_or_scale,coefficient_bytes,"
              "reads,invalid,first_invalid_append,first_invalid_pop,setup_us,append_us,pop_us,teardown_us,total_us\n";
    samples << "grid_order,width,shape,method,phase,order,mantissa,exponent\n";
    for (Case test : cases) {
        for (bool cluster : {false, true}) {
            const auto nodes = path(test, cluster);
            for (int i = 0; i < repeats; ++i) {
                for (int j = 0; j < 2; ++j) {
                    const bool is_gbh = (i + j) % 2;
                    const std::string method = is_gbh ? "gbh" : "positive";
                    Reads r = is_gbh ? published_gbh(test, nodes) : positive(test, nodes);
                    count_invalid(r);
                    const auto total = r.setup_us + r.append_us + r.pop_us + r.teardown_us;
                    const int end = static_cast<int>(nodes.size()) - 1;
                    timing << test.grid << ',' << test.width << ',' << (cluster ? "cluster" : "grid") << ','
                           << method << ',' << i << ',' << end << ',' << r.depth << ',' << r.coefficient_bytes
                           << ',' << 2 * end << ',' << r.invalid << ',' << r.first_invalid_append << ','
                           << r.first_invalid_pop << ',' << r.setup_us << ',' << r.append_us << ','
                           << r.pop_us << ',' << r.teardown_us << ',' << total << std::endl;
                    if (i == 0) {
                        write_samples(samples, test, cluster, method, r);
                        samples.flush();
                    }
                }
            }
        }
    }
}
