#include "chebyshev_adaptive_stack.hpp"
#include "fixed_range_cases.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using Stack = chebyshev::AdaptiveIncrementalStack;
using fixed_range::max_order;

void verify_pop(Stack& stack, const std::vector<double>& nodes,
                const std::vector<Stack::ScaledReal>& seen, long double& worst_pop) {
    for (std::size_t count = nodes.size(); count > 1; --count) {
        stack.pop();
        if (stack.order() != static_cast<int>(count) - 2) {
            throw std::logic_error("wrong order after pop");
        }
        const double relative = std::abs((stack.value_scaled() / seen[count - 2]).to_real() - 1.0);
        worst_pop = std::max(worst_pop, static_cast<long double>(relative));
        if (!(relative <= 1e-10)) throw std::logic_error("pop did not restore an accurate value");
    }
    if (stack.precision_bits() != 53) throw std::logic_error("easy prefix did not return to double");
    stack.pop();
    if (stack.order() != -1) throw std::logic_error("stack failed to empty");
}

void write_value(std::ofstream& values, double c, bool endpoints, const Stack& stack,
                 const std::vector<double>& nodes) {
    const auto value = stack.value_scaled();
    values << c << ' ' << endpoints << ' ' << stack.precision_bits() << ' '
           << value.mantissa << ' ' << value.exponent << ' ' << stack.error_estimate();
    for (double x : nodes) values << ' ' << x;
    values << '\n';
}

void run(double c, const std::string& workload, std::ofstream& values) {
    const bool endpoints = workload == "endpoints";
    const auto paths = fixed_range::sequences(c, workload);
    const int trials = static_cast<int>(paths.size());
    int double_refused = 0, rejected = 0, promoted_trajectories = 0, rebuilt_caches = 0, extensions = 0, max_bits = 53;
    long under_double = 0, under_mpfr = 0;
    long double worst_pop = 0;
    for (int trial = 0; trial < trials; ++trial) {
        const auto& path = paths[trial];
        double_refused += path.refused_order != 0;
        Stack stack(-c, c, max_order);
        stack.initialize({c, -c});
        std::vector<double> nodes{c, -c};
        std::vector<Stack::ScaledReal> seen{stack.value_scaled()};
        stack.pop();
        seen.insert(seen.begin(), stack.value_scaled());
        stack.push(-c);
        bool promoted = false;
        for (int q = 2; q <= max_order; ++q) {
            const double x = path.nodes[q];
            try {
                stack.push(x);
            } catch (const std::runtime_error& e) {
                ++rejected;
                std::cerr << c << ' ' << workload << ' ' << trial << ' ' << q << ' ' << e.what() << '\n';
                break;
            }
            nodes.push_back(x);
            seen.push_back(stack.value_scaled());
            if (stack.precision_bits() > 53) {
                promoted = true;
                ++under_mpfr;
                max_bits = std::max(max_bits, stack.precision_bits());
            } else {
                ++under_double;
            }
            if (endpoints || (trial % 20 == 0 && (q == 4 || q == 16 || q == 40 || q == 80))) {
                write_value(values, c, endpoints, stack, nodes);
            }
        }
        promoted_trajectories += promoted;
        rebuilt_caches += stack.precision_cache_builds();
        extensions += stack.depth_extensions();
        verify_pop(stack, nodes, seen, worst_pop);
    }
    std::cout << c << ',' << workload << ',' << trials << ',' << double_refused << ',' << rejected << ','
              << promoted_trajectories << ',' << under_double << ',' << under_mpfr << ','
              << max_bits << ',' << rebuilt_caches << ',' << extensions << ',' << worst_pop << std::endl;
    if (rejected) throw std::runtime_error("at least one fixed-range trajectory was refused");
}

void check_precision_cap() {
    Stack limited(-100, 100, max_order, 1e-14, 128);
    limited.initialize({100, -100});
    for (int q = 2; q <= max_order; ++q) {
        const auto before = limited.value_scaled();
        try {
            limited.push(-100);
        } catch (const std::runtime_error&) {
            const auto after = limited.value_scaled();
            if (limited.order() != q - 1 || before.mantissa != after.mantissa ||
                before.exponent != after.exponent || limited.precision_bits() != 128) {
                throw std::logic_error("a precision-limit refusal corrupted the active stack");
            }
            limited.pop();
            if (limited.order() != q - 2) throw std::logic_error("pop failed after a refused push");
            return;
        }
    }
    throw std::logic_error("precision-limit check failed to exercise a refusal");
}

void check_reuse_after_pop() {
    Stack stack(-50, 50, max_order);
    stack.initialize({50, -50});
    for (int k = 0; k < 6; ++k) stack.push(-50);
    while (stack.order() > 2) stack.pop();
    const auto before = stack.value_scaled();
    if (stack.precision_bits() != 53) throw std::logic_error("pop failed to return to double");
    stack.push(25);
    const auto alternative = stack.value_scaled();
    stack.push(-49);
    stack.pop();
    const auto restored = stack.value_scaled();
    if (restored.mantissa != alternative.mantissa || restored.exponent != alternative.exponent) {
        throw std::logic_error("pop returned a value cached on the wrong branch");
    }
    stack.pop();
    const auto again = stack.value_scaled();
    if (before.mantissa != again.mantissa || before.exponent != again.exponent) {
        throw std::logic_error("pop failed to restore the double prefix");
    }
}

void check_depth_extension() {
    Stack stack(-5, 5, max_order);
    stack.initialize({5, -5});
    for (int k = 2; k <= max_order; ++k) {
        const auto previous = stack.value_scaled();
        const int before = stack.depth_extensions();
        const int bits = stack.precision_bits();
        stack.push(-5);
        if (stack.depth_extensions() == before || stack.precision_bits() != bits) continue;
        stack.pop();
        const auto restored = stack.value_scaled();
        if (restored.mantissa != previous.mantissa || restored.exponent != previous.exponent) {
            throw std::logic_error("depth extension changed an already accepted value");
        }
        const int extended = stack.depth_extensions();
        stack.push(-5);
        if (stack.depth_extensions() != extended) {
            throw std::logic_error("depth extension was lost after popping");
        }
        return;
    }
    throw std::logic_error("depth-extension check failed to exercise a same-precision extension");
}

void check_common_shift() {
    Stack base(-50, 50, max_order);
    base.initialize({50, -50});
    for (int q = 2; q <= 12; ++q) base.push(-50);
    for (double shift : {-1e12, 1e12}) {
        Stack shifted(shift - 50, shift + 50, max_order);
        shifted.initialize({shift + 50, shift - 50});
        for (int q = 2; q <= 12; ++q) shifted.push(shift - 50);
        if (shifted.precision_bits() <= 53) throw std::logic_error("expected an MPFR prefix");
        long double mantissa, error;
        long exponent;
        chebyshev::detail::exp_split(shift, &mantissa, &exponent, &error);
        Stack::ScaledReal scale{static_cast<double>(mantissa), exponent};
        const auto reference = scale * base.value_scaled();
        const double relative = std::abs((shifted.value_scaled() / reference).to_real() - 1.0);
        if (!(relative < 1e-12)) throw std::logic_error("large common shift lost accuracy");
    }
}

int main(int argc, char** argv) {
    if (argc != 2) throw std::invalid_argument("expected a file for reference samples");
    check_precision_cap();
    check_reuse_after_pop();
    check_depth_extension();
    check_common_shift();
    std::ofstream values(argv[1]);
    if (!values) throw std::runtime_error("could not open reference-sample output");
    values << std::setprecision(17);
    std::cout << "half_width,workload,trajectories,double_only_refused,adaptive_refused,promoted,double_pushes,mpfr_pushes,peak_bits,cache_builds,depth_extensions,max_pop_relative_change\n";
    for (double c : {5., 20., 30., 50., 100.}) {
        run(c, "endpoints", values);
        run(c, "uniform", values);
        run(c, "lower_5_percent", values);
    }
}
