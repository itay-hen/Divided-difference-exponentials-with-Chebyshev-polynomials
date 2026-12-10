#ifndef POSITIVE_DIVDIFF_STACK_HPP
#define POSITIVE_DIVDIFF_STACK_HPP

#include "chebyshev_exp_divdiff.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace chebyshev {

// For t_i = x_i-a >= 0, cache C[k,m] = k! h_m(t_0,...,t_k)/(k+m)!.
// Each prefix uses the same depth, from a uniform relative Poisson tail
// bound. The recurrence and the evaluation of the sum are nonnegative.
class PositiveDivDiffStack {
public:
    using ScaledReal = ExpDivDiff<double>::ScaledReal;

    PositiveDivDiffStack(double a, double b, int max_order, double tolerance = 1e-14)
        : lower_(a), upper_(b), max_order_(max_order),
          depth_(fixed_depth_(a, b, max_order, tolerance)), base_(scaled_exp_(a)) {
        columns_.reserve(static_cast<std::size_t>(max_order) + 1);
        inverses_.resize(static_cast<std::size_t>(max_order) + depth_ + 1);
        for (std::size_t d = 1; d < inverses_.size(); ++d) {
            inverses_[d] = 1 / static_cast<double>(d);
        }
    }

    void initialize(const std::vector<double>& nodes) {
        if (nodes.size() > static_cast<std::size_t>(max_order_) + 1) {
            throw std::length_error("PositiveDivDiffStack: order limit");
        }
        for (double x : nodes) validate_(x);
        clear();
        for (double x : nodes) push(x);
    }

    void clear() { size_ = 0; }

    void push(double x) {
        validate_(x);
        const int k = size_;
        if (k > max_order_) throw std::length_error("PositiveDivDiffStack: order limit");
        if (static_cast<std::size_t>(k) == columns_.size()) {
            columns_.emplace_back(static_cast<std::size_t>(depth_) + 1);
        }

        auto& column = columns_[k];
        auto& coefficients = column.coefficients;
        const Term shift = reduce_(x - lower_, 0);
        coefficients[0] = {1, 0};
        Term sum = coefficients[0];
        Term preceding = coefficients[0];
        for (int m = 1; m <= depth_; ++m) {
            const Term parent = k ? columns_[k - 1].coefficients[m] : Term{};
            const double inv = inverses_[k + m];
            const long preceding_exponent = preceding.exponent + shift.exponent;
            if (parent.exponent == preceding_exponent) {
                preceding = reduce_(std::fma(parent.mantissa, static_cast<double>(k),
                                             preceding.mantissa * shift.mantissa) * inv,
                                    preceding_exponent);
            } else {
                preceding = add_(parent.mantissa * (k * inv), parent.exponent,
                                 preceding.mantissa * (shift.mantissa * inv), preceding_exponent);
            }
            coefficients[m] = preceding;
            sum = add_(sum.mantissa, sum.exponent, preceding.mantissa, preceding.exponent);
        }
        column.factor = base_;
        if (k) {
            ScaledReal divisor{static_cast<double>(k), 0};
            divisor.normalize();
            column.factor = columns_[k - 1].factor / divisor;
        }
        column.value = column.factor * ScaledReal{sum.mantissa, sum.exponent};
        ++size_;
    }

    void pop() {
        require_value_();
        --size_;
    }

    int order() const { return size_ - 1; }
    int depth() const { return depth_; }

    ScaledReal value_scaled() const {
        require_value_();
        return columns_[size_ - 1].value;
    }

private:
    // A loose binary scale keeps the inner loop in ordinary double arithmetic
    // while a component lies in a wide safe range. Renormalization is exact.
    struct Term { double mantissa = 0; long exponent = 0; };

    struct Column {
        explicit Column(std::size_t n) : coefficients(n) {}
        std::vector<Term> coefficients;
        ScaledReal factor, value;
    };

    double lower_, upper_;
    int max_order_, depth_, size_ = 0;
    ScaledReal base_;
    std::vector<double> inverses_;
    std::vector<Column> columns_;

    void validate_(double x) const {
        if (!std::isfinite(x) || x < lower_ || x > upper_) {
            throw std::out_of_range("PositiveDivDiffStack: node outside fixed interval");
        }
    }

    void require_value_() const {
        if (!size_) throw std::logic_error("PositiveDivDiffStack: empty stack");
    }

    static Term reduce_(double m, long exponent) {
        if (m >= 0x1p-450 && m < 0x1p450) return {m, exponent};
        if (m == 0) return {};
        int shift = 0;
        m = std::frexp(m, &shift);
        return {m, exponent + shift};
    }

    static Term add_(double left, long left_exp, double right, long right_exp) {
        if (left_exp == right_exp) return reduce_(left + right, left_exp);
        if (left == 0) return reduce_(right, right_exp);
        if (right == 0) return reduce_(left, left_exp);
        if (left_exp < right_exp) {
            std::swap(left, right);
            std::swap(left_exp, right_exp);
        }
        const long difference = left_exp - right_exp;
        if (difference > 1024) return reduce_(left, left_exp);
        return reduce_(left + std::ldexp(right, -static_cast<int>(difference)), left_exp);
    }

    static ScaledReal scaled_exp_(double x) {
        long double mantissa, err;
        long exponent;
        detail::exp_split(x, &mantissa, &exponent, &err);
        return {static_cast<double>(mantissa), exponent};
    }

    static int fixed_depth_(double a, double b, int max_order, double tolerance) {
        if (!std::isfinite(a) || !std::isfinite(b) || b < a || max_order < 0 ||
            !(tolerance > 0 && tolerance < 1)) {
            throw std::invalid_argument("PositiveDivDiffStack: invalid configuration");
        }
        const long double width = static_cast<long double>(b) - a;
        if (width == 0) return 0;
        const int limit = std::numeric_limits<int>::max() - max_order - 1;
        if (!(width < limit)) throw std::length_error("PositiveDivDiffStack: interval too wide");
        const long double target = std::log(4.0L) - std::log(static_cast<long double>(tolerance));
        const auto rate = [width](int n) {
            const long double excess = n - width;
            const long double log_ratio = excess < width ? std::log1p(excess / width)
                : std::log(static_cast<long double>(n)) - std::log(width);
            return n * log_ratio - excess;
        };
        int lo = std::max(1, static_cast<int>(std::ceil(width))), hi = limit;
        if (rate(hi) < target) throw std::length_error("PositiveDivDiffStack: depth limit");
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (rate(mid) >= target) hi = mid;
            else lo = mid + 1;
        }
        return lo - 1;
    }
};

} // namespace chebyshev

#endif
