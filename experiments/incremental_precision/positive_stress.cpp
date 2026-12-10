#include "positive_divdiff_stack.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Stack = chebyshev::PositiveDivDiffStack;
using Value = Stack::ScaledReal;

void write(const std::string& name, const std::vector<double>& x, const Stack& stack) {
    const auto v = stack.value_scaled();
    std::cout << name << ' ' << stack.depth() << ' ' << v.mantissa << ' ' << v.exponent;
    for (double node : x) std::cout << ' ' << node;
    std::cout << '\n';
}

void test(const std::string& name, double lower, double upper, std::vector<double> x) {
    Stack stack(lower, upper, static_cast<int>(x.size()));
    std::vector<Value> seen;
    for (double node : x) {
        stack.push(node);
        seen.push_back(stack.value_scaled());
    }
    write(name, x, stack);
    for (std::size_t n = x.size(); n > 1; --n) {
        stack.pop();
        const auto value = stack.value_scaled();
        if (value.mantissa != seen[n - 2].mantissa || value.exponent != seen[n - 2].exponent) {
            throw std::logic_error("pop changed an accepted value");
        }
    }
    stack.pop();
    std::reverse(x.begin(), x.end());
    stack.initialize(x);
    write(name + "_reversed", x, stack);

    stack.pop();
    x.back() = lower;
    stack.push(lower);
    write(name + "_alternate", x, stack);
}

int main() {
    std::cout << std::setprecision(17);
    std::vector<double> lower(81, -4000.);
    lower.front() = 4000.;
    test("wide_cluster", -4000., 4000., lower);
    test("wide_upper", -4000., 4000., std::vector<double>(81, 4000.));
    test("coincident", 3., 3., std::vector<double>(201, 3.));
    test("nearly_coincident", -1e-161, 1e-161, {-1e-161, 0., 1e-161});
    for (double shift : {-1e12, 1e12}) {
        std::vector<double> x(65, shift - 50.);
        x.front() = shift + 50.;
        test(shift < 0 ? "negative_shift" : "positive_shift", shift - 50., shift + 50., x);
    }
    std::vector<double> high_order(501, -25.);
    high_order.front() = 25.;
    test("high_order", -25., 25., high_order);
}
