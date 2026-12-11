#ifndef CHEBYSHEV_ADAPTIVE_STACK_HPP
#define CHEBYSHEV_ADAPTIVE_STACK_HPP

#include "chebyshev_stack.hpp"

#include <memory>

namespace chebyshev {

// The fixed-interval Chebyshev stack, starting in double precision. A
// numerical refusal promotes the recurrence and its retained columns to MPFR.
// The old columns are recomputed from the original nodes, since converting
// rounded columns to MPFR would retain their double-precision errors.
class AdaptiveIncrementalStack {
public:
    using ScaledReal = IncrementalStack<double>::ScaledReal;

    AdaptiveIncrementalStack(double a, double b, int q_max,
                             double tolerance = 1e-14, int max_bits = 4096)
        : a_(a), b_(b), c_(b / 2 - a / 2), d_(b / 2 + a / 2),
          tolerance_(tolerance), q_max_(q_max), max_bits_(max_bits) {
        if (!std::isfinite(a) || !std::isfinite(b) || !(b > a) ||
            q_max < 0 || !(tolerance > 0 && tolerance < 1) ||
            max_bits < first_mpfr_bits_ || max_bits > 65536) {
            throw std::invalid_argument("AdaptiveIncrementalStack: invalid configuration");
        }
        c_ = detail::fit_halfwidth(a, b, d_, c_);
        if (2 * c_ + 24.0 * q_max + 2048 > std::numeric_limits<int>::max()) {
            throw std::length_error("AdaptiveIncrementalStack: maximum order or interval too large");
        }
        nodes_.reserve(static_cast<std::size_t>(q_max) + 1);
        try {
            fast_ = std::make_unique<IncrementalStack<double>>(a, b, q_max, tolerance);
            initial_depth_ = fast_->nmax();
        } catch (const std::runtime_error&) {
            // Some narrow intervals have Bessel ratios outside double's normal range.
            initial_depth_ = q_max + 64;
        }
        depth_ceiling_ = static_cast<int>(std::min<long>(std::numeric_limits<int>::max() - 2L,
                                 std::max(20L * initial_depth_, 4L * q_max + 2000)));
    }

    void initialize(std::vector<double> nodes) {
        if (nodes.size() > static_cast<std::size_t>(q_max_) + 1) {
            throw std::length_error("AdaptiveIncrementalStack: maximum order exceeded");
        }
        for (double x : nodes) validate_node_(x);
        clear();
        std::sort(nodes.begin(), nodes.end(), std::greater<double>());
        for (double x : nodes) push(x);
    }

    void clear() {
        nodes_.clear();
        if (fast_) fast_->clear();
        if (wide_) wide_->clear();
    }

    void push(double x) {
        validate_node_(x);
        if (order() >= q_max_) {
            throw std::length_error("AdaptiveIncrementalStack: maximum order exceeded");
        }
        if (fast_ && fast_size_() == nodes_.size()) {
            if (try_fast_(x)) {
                nodes_.push_back(x);
                return;
            }
        }
        append_wide_(x);
        nodes_.push_back(x);
    }

    // Shrink the logical MPFR stack. Its column allocations are retained for
    // reuse so that a pop at any precision does constant work.
    void pop() {
        require_value_();
        if (wide_ && wide_->size() == nodes_.size()) wide_->pop();
        if (fast_ && fast_size_() == nodes_.size()) fast_->pop();
        nodes_.pop_back();
    }

    int order() const { return static_cast<int>(nodes_.size()) - 1; }
    double c() const { return c_; }
    double d() const { return d_; }

    int precision_bits() const {
        require_value_();
        return on_wide_() ? wide_->bits() : std::numeric_limits<double>::digits;
    }

    int precision_cache_builds() const { return precision_cache_builds_; }
    int depth_extensions() const { return depth_extensions_; }

    ScaledReal value_scaled() const {
        require_value_();
        return on_wide_() ? wide_->top().value : fast_->value_scaled();
    }

    double value() const { return value_scaled().to_real(); }

    ScaledReal normalized_scaled() const {
        require_value_();
        return on_wide_() ? wide_->top().normalized : fast_->normalized_scaled();
    }

    long double error_estimate() const {
        require_value_();
        return on_wide_() ? wide_->top().indicator : fast_->error_estimate();
    }

private:
    static constexpr int first_mpfr_bits_ = 128;
    static constexpr long double max_error_ = 1e-10L;
    static constexpr long double ln2_ = 0.693147180559945309417232121458176568L;
    static constexpr mpfr_rnd_t round_ = MPFR_RNDN;

    enum class Status { accepted, more_bits, more_terms };

    struct Result {
        ScaledReal value, normalized;
        long double indicator = 0;
    };

    class PrecisionCache {
    public:
        PrecisionCache(double c, double d, int q_max, double tolerance, int bits, int depth)
            : c_(c), d_(d), bits_(bits), depth_(depth), weights_(depth + 2, bits),
              powers_(q_max + 1, bits), normalization_(1, bits), work_(6, bits),
              tail_(q_max + 1, std::numeric_limits<long double>::quiet_NaN()),
              log_tolerance_(std::log2(static_cast<long double>(tolerance) / 4)) {
            columns_.reserve(static_cast<std::size_t>(q_max) + 1);
            values_.reserve(static_cast<std::size_t>(q_max) + 1);
            extend_weights_(depth_);
            compute_normalization_();
        }

        Status push(double x) {
            const int k = static_cast<int>(active_);
            if (active_ == columns_.size()) {
                columns_.push_back(std::make_unique<Column>(bits_));
                values_.emplace_back();
            }
            auto& column = *columns_[k];
            mpfr_ptr sum = work_[1], absolute_sum = work_[2], value = work_[5];

            // A refused candidate can be resumed at the old depth after
            // extending the accepted ancestors. Other candidates restart.
            if (!pending_ || pending_node_ != x) {
                pending_ = false;
                seed_column_(column, k, x);
                mpfr_set_zero(sum, 1);
                mpfr_set_zero(absolute_sum, 1);
                last_significant_ = std::max(k, 1);
                summed_depth_ = k - 1;
                pending_node_ = x;
                pending_ = true;
            }
            extend_column_(column, k, depth_);
            sum_suffix_(column, k);
            if (!mpfr_number_p(sum) || mpfr_sgn(sum) <= 0) return Status::more_bits;
            const long double log_sum = detail::mp_log2_abs(sum);
            const long double log_roundoff = 1.0L - bits_;
            const long double log_kappa = detail::mp_log2_abs(absolute_sum) - log_sum;
            const long double scale = std::abs(static_cast<long double>(d_)) + c_ + k + 8;
            const long double indicator =
                std::exp2(log_kappa + log_roundoff + std::log2(last_significant_)) +
                std::exp2(log_roundoff + std::log2(scale)) +
                2 * std::numeric_limits<double>::epsilon();
            if (!(indicator <= max_error_)) return Status::more_bits;
            if (!(tail_bound_(k) <= log_sum + log_tolerance_)) return Status::more_terms;

            if (k == 0) mpfr_set_ui(powers_[0], 1, round_);
            else mpfr_mul_d(powers_[k], powers_[k - 1], c_, round_);
            mpfr_mul(value, sum, normalization_[0], round_);
            mpfr_div(value, value, powers_[k], round_);
            if (!mpfr_number_p(value) || mpfr_sgn(value) <= 0) {
                throw std::overflow_error("AdaptiveIncrementalStack: MPFR exponent range exceeded");
            }
            ScaledReal full = scaled_(value);
            if ((normalization_exponent_ > 0 &&
                 full.exponent > std::numeric_limits<long>::max() - normalization_exponent_) ||
                (normalization_exponent_ < 0 &&
                 full.exponent < std::numeric_limits<long>::min() - normalization_exponent_)) {
                throw std::overflow_error("AdaptiveIncrementalStack: scaled result exponent exceeds long");
            }
            full.exponent += normalization_exponent_;
            values_[k] = {full, scaled_(sum), indicator};
            ++active_;
            pending_ = false;
            return Status::accepted;
        }

        int depth_for_pending(int ceiling) {
            // Estimate how many degrees the rejected tail needs using the
            // candidate sum already available. Leave a small margin for
            // later prefixes; push() checks the bound again after growing.
            const int k = static_cast<int>(active_);
            const long grown = std::max(depth_ + 64L, depth_ + depth_ / 2L);
            const int limit = static_cast<int>(std::min<long>(grown, ceiling));
            extend_weights_(limit);
            const long double goal = detail::mp_log2_abs(work_[1]) + log_tolerance_;
            for (int depth = depth_ + 1; depth < limit; ++depth) {
                if (log_tail_(depth, k) <= goal) return depth + std::min(16, limit - depth);
            }
            return limit;
        }

        void extend(int depth) {
            extend_weights_(depth);
            // Parents must reach the new degree before their children need it.
            // Values already accepted retain their original certified tail.
            for (std::size_t k = 0; k < active_; ++k) {
                extend_column_(*columns_[k], static_cast<int>(k), depth);
            }
            depth_ = depth;
            std::fill(tail_.begin(), tail_.end(), std::numeric_limits<long double>::quiet_NaN());
        }

        void clear() { active_ = 0; pending_ = false; }
        void pop() { --active_; pending_ = false; }
        std::size_t size() const { return active_; }
        int bits() const { return bits_; }
        int depth() const { return depth_; }
        const Result& top() const { return values_[active_ - 1]; }

    private:
        struct Column {
            explicit Column(int bits) : entries(0, bits), coordinate(1, bits) {}
            detail::MpVec entries, coordinate;
            int degree = -1;
        };

        double c_, d_;
        int bits_, depth_;
        detail::MpVec weights_, powers_, normalization_, work_;
        std::unique_ptr<detail::MpVec> rho_;
        long ratio_limit_ = 0;
        int weights_degree_ = 0;
        std::vector<long double> tail_;
        long double log_tolerance_;
        std::vector<std::unique_ptr<Column>> columns_;
        std::vector<Result> values_;
        std::size_t active_ = 0;
        bool pending_ = false;
        double pending_node_ = 0;
        int summed_depth_ = -1, last_significant_ = 1;
        long normalization_exponent_ = 0;

        void seed_column_(Column& col, int k, double x) const {
            col.entries.grow(depth_ - k + 1);
            const auto y = col.coordinate[0];
            mpfr_set_d(y, x, round_);
            mpfr_sub_d(y, y, d_, round_);
            mpfr_div_d(y, y, c_, round_);
            if (k == 0) {
                mpfr_set_ui(col.entries[0], 1, round_);
                mpfr_set(col.entries[1], y, round_);
                col.degree = 1;
            } else {
                mpfr_set_ui_2exp(col.entries[0], 1, k - 1, round_);
                col.degree = k;
            }
        }

        void extend_column_(Column& col, int k, int depth) {
            col.entries.grow(depth - k + 1);
            mpfr_ptr term = work_[3];
            const auto y = col.coordinate[0];
            const auto* parent = k ? &columns_[k - 1]->entries : nullptr;
            for (int n = col.degree; n < depth; ++n) {
                const int i = n - k;
                mpfr_mul(term, y, col.entries[i], round_);
                if (parent) mpfr_add(term, term, (*parent)[i + 1], round_);
                mpfr_mul_2ui(term, term, 1, round_);
                if (i > 0) mpfr_sub(term, term, col.entries[i - 1], round_);
                mpfr_set(col.entries[i + 1], term, round_);
            }
            col.degree = depth;
        }

        void sum_suffix_(const Column& col, int k) {
            mpfr_ptr sum = work_[1], absolute_sum = work_[2];
            mpfr_ptr term = work_[3], threshold = work_[4];
            for (int n = summed_depth_ + 1; n <= depth_; ++n) {
                mpfr_mul(term, weights_[n], col.entries[n - k], round_);
                if (n > 0) mpfr_mul_2ui(term, term, 1, round_);
                mpfr_add(sum, sum, term, round_);
                mpfr_abs(term, term, round_);
                mpfr_add(absolute_sum, absolute_sum, term, round_);
                mpfr_abs(threshold, sum, round_);
                mpfr_mul_2si(threshold, threshold, 1L - bits_, round_);
                if (mpfr_greater_p(term, threshold)) last_significant_ = n;
            }
            summed_depth_ = depth_;
        }

        void ensure_ratios_(long last) {
            if (last <= ratio_limit_) return;
            const long margin = bits_ / 3 + 64;
            const long limit = std::max({last, ratio_limit_ * 2,
                                         static_cast<long>(std::ceil(2 * c_))}) + 64;
            auto ratios = std::make_unique<detail::MpVec>(limit + margin + 1, bits_);
            detail::mp_bessel_ratios(*ratios, c_, bits_);
            rho_ = std::move(ratios);
            ratio_limit_ = limit;
        }

        void extend_weights_(int depth) {
            ensure_ratios_(depth + 1L);
            weights_.grow(depth + 2);
            mpfr_set_ui(weights_[0], 1, round_);
            for (int n = weights_degree_ + 1; n <= depth + 1; ++n) {
                mpfr_mul(weights_[n], weights_[n - 1], (*rho_)[n], round_);
            }
            weights_degree_ = std::max(weights_degree_, depth + 1);
        }

        void compute_normalization_() {
            mpfr_ptr product = work_[0], z = work_[1], tmp = work_[2];
            mpfr_set_ui(product, 1, round_);
            mpfr_set_ui(z, 1, round_);
            for (long n = 1;; ++n) {
                ensure_ratios_(n);
                mpfr_mul(product, product, (*rho_)[n], round_);
                mpfr_mul_2ui(tmp, product, 1, round_);
                mpfr_add(z, z, tmp, round_);
                mpfr_mul_2si(tmp, z, -bits_ - 8L, round_);
                if (mpfr_less_p(product, tmp)) break;
            }
            set_normalization_(z);
        }

        // Split e^(d+c) before exponentiation. A large common node shift
        // can exceed MPFR's exponent range even when ScaledReal can hold it.
        void set_normalization_(mpfr_srcptr z) {
            mpfr_ptr argument = work_[2], ln2 = work_[3], exponent = work_[4];
            mpfr_set_d(argument, d_, round_);
            mpfr_add_d(argument, argument, c_, round_);
            mpfr_const_log2(ln2, round_);
            mpfr_div(exponent, argument, ln2, round_);
            if (!mpfr_fits_slong_p(exponent, round_)) {
                throw std::overflow_error("AdaptiveIncrementalStack: normalization exponent exceeds long");
            }
            normalization_exponent_ = mpfr_get_si(exponent, round_);
            mpfr_mul_si(ln2, ln2, normalization_exponent_, round_);
            mpfr_sub(argument, argument, ln2, round_);
            mpfr_exp(argument, argument, round_);
            mpfr_div(normalization_[0], argument, z, round_);
        }

        long double log_tail_(int depth, int k) const {
            const int next = depth + 1;
            const long double ratio = detail::tail_ratio_bound(
                next, k, mpfr_get_ld((*rho_)[next], MPFR_RNDU));
            if (!(ratio < 1)) return std::numeric_limits<long double>::infinity();
            return 1 + detail::mp_log2_abs(weights_[next]) +
                   (detail::log_B(next, k) - std::log1p(-ratio)) / ln2_;
        }

        long double tail_bound_(int k) {
            long double& cached = tail_[k];
            if (std::isnan(cached)) cached = log_tail_(depth_, k);
            return cached;
        }

        static ScaledReal scaled_(mpfr_srcptr v) {
            ScaledReal result;
            result.mantissa = mpfr_get_d_2exp(&result.exponent, v, round_);
            result.normalize();
            return result;
        }
    };

    double a_, b_, c_, d_, tolerance_;
    int q_max_, max_bits_, initial_depth_ = 0, depth_ceiling_ = 0;
    int precision_cache_builds_ = 0, depth_extensions_ = 0;
    std::vector<double> nodes_;
    std::unique_ptr<IncrementalStack<double>> fast_;
    std::unique_ptr<PrecisionCache> wide_;

    std::size_t fast_size_() const {
        return fast_ ? static_cast<std::size_t>(fast_->order() + 1) : 0;
    }

    bool on_wide_() const { return nodes_.size() > fast_size_(); }

    void require_value_() const {
        if (nodes_.empty()) throw std::logic_error("AdaptiveIncrementalStack: empty stack");
    }

    void validate_node_(double x) const {
        if (!std::isfinite(x) || x < a_ || x > b_) {
            throw std::out_of_range("AdaptiveIncrementalStack: node outside fixed interval");
        }
    }

    bool try_fast_(double x) {
        try {
            fast_->push(x);
        } catch (const std::runtime_error&) {
            return false;
        }
        if (fast_->error_estimate() <= max_error_ && fast_->normalized_scaled().mantissa > 0) {
            return true;
        }
        fast_->pop();
        return false;
    }

    Status append_from_(PrecisionCache& cache, double x) const {
        for (std::size_t k = cache.size(); k < nodes_.size(); ++k) {
            const Status status = cache.push(nodes_[k]);
            if (status != Status::accepted) return status;
        }
        return cache.push(x);
    }

    void append_wide_(double x) {
        // Keep the live cache until a higher-precision trial has passed all
        // prefix checks. Growing at the same precision retains the live values.
        std::unique_ptr<PrecisionCache> trial;
        if (!wide_) {
            const int depth = fast_ ? std::max(initial_depth_, fast_->nmax()) : initial_depth_;
            trial = std::make_unique<PrecisionCache>(c_, d_, q_max_, tolerance_,
                                                     first_mpfr_bits_, depth);
        }
        for (;;) {
            PrecisionCache& cache = trial ? *trial : *wide_;
            const Status status = append_from_(cache, x);
            if (status == Status::accepted) {
                if (trial) {
                    wide_ = std::move(trial);
                    ++precision_cache_builds_;
                }
                return;
            }
            if (status == Status::more_terms && cache.depth() < depth_ceiling_) {
                cache.extend(cache.depth_for_pending(depth_ceiling_));
                ++depth_extensions_;
            } else if (status == Status::more_bits && cache.bits() < max_bits_) {
                const int bits = std::min(cache.bits() * 2, max_bits_);
                trial = std::make_unique<PrecisionCache>(c_, d_, q_max_, tolerance_, bits, cache.depth());
            } else {
                throw std::runtime_error("AdaptiveIncrementalStack: precision or cache-depth limit reached");
            }
        }
    }
};

} // namespace chebyshev

#endif // CHEBYSHEV_ADAPTIVE_STACK_HPP
