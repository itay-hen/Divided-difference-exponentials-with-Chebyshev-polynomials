// Replay two Chebyshev evaluation modes independently on recorded operations.
// An unsupported read is recorded as missing. No other evaluator answers it.
// Batch uses the library's adaptive interval and precision selection. Stack
// preserves its current insertion order and sorts on rebuild. A rebuild
// reuses the same incremental recurrence to construct a fresh stack.
#include "chebyshev_exp_divdiff.hpp"
#include "chebyshev_stack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Stack = chebyshev::IncrementalStack<double>;
using Batch = chebyshev::ExpDivDiff<double>;

struct Op { char t; double x; int i; };

double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Trace {
    std::string name;
    double beta = 0;
    std::vector<Op> ops;
    double zmin = 1e300, zmax = -1e300, csum = 0;
    int qmax = 0; long nQ = 0, nA = 0, nR = 0, nV = 0, nC = 0;
    double qsum = 0;
};

void erase_last(std::vector<double>& v, double x) {
    for (int k = static_cast<int>(v.size()) - 1; k >= 0; --k)
        if (v[k] == x) { v.erase(v.begin() + k); return; }
    throw std::runtime_error("value not found");
}

Trace load(const char* fn) {
    Trace T; T.name = fn;
    FILE* f = std::fopen(fn, "r");
    if (!f) throw std::runtime_error(std::string("cannot open ") + fn);
    char line[256];
    std::vector<double> sh;
    while (std::fgets(line, sizeof line, f)) {
        Op o{line[0], 0.0, 0};
        switch (line[0]) {
        case '#': { const char* p = std::strstr(line, "beta"); if (p) T.beta = std::atof(p + 4); continue; }
        case 'A': o.x = std::strtod(line + 2, nullptr); sh.push_back(o.x); ++T.nA;
                  T.zmin = std::min(T.zmin, o.x); T.zmax = std::max(T.zmax, o.x);
                  T.qmax = std::max<int>(T.qmax, static_cast<int>(sh.size()) - 1); break;
        case 'R': sh.pop_back(); ++T.nR; break;
        case 'V': o.x = std::strtod(line + 2, nullptr); ++T.nV; erase_last(sh, o.x); break;
        case 'C': sh.clear(); ++T.nC; break;
        case 'Q': { o.i = std::atoi(line + 2); ++T.nQ; T.qsum += static_cast<double>(sh.size()) - 1;
                    const auto mm = std::minmax_element(sh.begin(), sh.end());
                    T.csum += (*mm.second - *mm.first) / 2; break; }
        default: continue;
        }
        T.ops.push_back(o);
    }
    std::fclose(f);
    return T;
}

struct Stats { long refused = 0, rebuilds = 0, pushes = 0, extended = 0; };

// ---------------------------------------------------------------- batch
double replay_batch(const Trace& T, std::vector<long double>& out,
                    Stats& S) {
    out.clear(); S = Stats();
    std::map<std::pair<double, double>, std::unique_ptr<Batch>> cache;
    std::vector<double> sh; sh.reserve(T.qmax + 2);
    const double t0 = now_ms();
    for (const Op& o : T.ops) {
        switch (o.t) {
        case 'A': sh.push_back(o.x); break;
        case 'R': sh.pop_back(); break;
        case 'V': erase_last(sh, o.x); break;
        case 'C': sh.clear(); break;
        case 'Q': {
            const auto mm = std::minmax_element(sh.begin(), sh.end());
            const double lo = *mm.first, hi = *mm.second;
            if (lo == hi) {                       // closed form, no interval needed
                Batch E(lo - 1.0, lo + 1.0);
                out.push_back(E.evaluate_scaled(sh).log_abs()); break;
            }
            bool done = false;
            // same order as ExpDivDiff::evaluate(): tight, then lowered, or,
            // with the interval prediction, lowered first and tight last
            static const int plain[3] = {0, 1, 2}, pred[3] = {1, 2, 0};
            const int* order = Batch::predict_lowered(sh) ? pred : plain;
            for (int i = 0; i < 3 && !done; ++i) {
                const double a = lo - order[i] * (hi - lo);
                auto& E = cache[{a, hi}];
                if (!E) E.reset(new Batch(a, hi));
                try { out.push_back(E->evaluate_scaled_fixed(sh).log_abs()); done = true; }
                catch (const std::runtime_error&) {}
            }
            if (!done) {   // full chain of the library: retries, then extended precision
                try {
                    Batch E(lo, hi);
                    out.push_back(E.evaluate_scaled(sh).log_abs());
                    S.extended += E.last_precision_bits() > std::numeric_limits<double>::digits;
                    done = true;
                }
                catch (const std::runtime_error&) {}
            }
            if (!done) {
                out.push_back(std::numeric_limits<long double>::quiet_NaN());
                ++S.refused;
            }
            break; }
        }
    }
    return now_ms() - t0;
}

// ------------------------------------------------- stack (multiset order)
double replay_stack(const Trace& T, std::vector<long double>& out,
                    Stats& S) {
    out.clear(); S = Stats();
    std::vector<double> sh;                 // PMR's sequence (for R)
    std::vector<double> ms;                 // the stack's order of the multiset
    std::map<std::pair<double, double>, std::unique_ptr<Stack>> cache;  // per interval
    Stack* st = nullptr;
    double a = 0, b = 0;
    int valid = 0;                          // ms[0..valid) are in the stack
    bool failed = false;                    // last rebuild of this set refused
    auto push_rest = [&]() {
        while (st && valid == st->order() + 1 && valid < static_cast<int>(ms.size())) {
            const double x = ms[valid];
            if (x < a || x > b) return;
            try { st->push(x); ++valid; ++S.pushes; } catch (const std::runtime_error&) { return; }
        }
    };
    auto remove_value = [&](double x) {
        int k = static_cast<int>(ms.size()) - 1;
        for (; k >= 0; --k) if (ms[k] == x) break;
        if (k < 0) throw std::runtime_error("stack: value not found");
        ms.erase(ms.begin() + k);
        if (k < valid) {
            while (valid > k) { st->pop(); --valid; }
            push_rest();
        }
        failed = false;
    };
    auto rebuild = [&]() {
        ++S.rebuilds;
        const auto mm = std::minmax_element(ms.begin(), ms.end());
        const double w = *mm.second - *mm.first;
        a = *mm.first - (w > 0 ? w : 1.0);
        b = *mm.second + 1e-9 * std::max(1.0, std::fabs(*mm.second));
        std::sort(ms.begin(), ms.end(), std::greater<double>());
        auto& slot = cache[{a, b}];
        if (!slot) slot.reset(new Stack(a, b, T.qmax + 8));
        st = slot.get(); st->clear();
        valid = 0;
        push_rest();
        failed = valid < static_cast<int>(ms.size());
    };
    const double t0 = now_ms();
    for (const Op& o : T.ops) {
        switch (o.t) {
        case 'A':
            sh.push_back(o.x); ms.push_back(o.x); failed = false;
            if (st && valid == static_cast<int>(ms.size()) - 1) push_rest();
            break;
        case 'R': { const double x = sh.back(); sh.pop_back(); remove_value(x); break; }
        case 'V': erase_last(sh, o.x); remove_value(o.x); break;
        case 'C': sh.clear(); ms.clear(); if (st) st->clear(); valid = 0; failed = false; break;
        case 'Q':
            if (valid < static_cast<int>(ms.size()) && !failed) rebuild();
            if (valid == static_cast<int>(ms.size())) {
                out.push_back(st->value_scaled().log_abs());
            } else {
                out.push_back(std::numeric_limits<long double>::quiet_NaN());
                ++S.refused;
            }
            break;
        }
    }
    const double t = now_ms() - t0;
    if (std::getenv("REPLAY_DEBUG")) std::fprintf(stderr, "stack pushes %ld rebuilds %ld appends %ld\n", S.pushes, S.rebuilds, T.nA);
    return t;
}

long double max_dlog(const std::vector<long double>& u,
                     const std::vector<long double>& v) {
    long double largest = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        if (std::isfinite(u[i]) && std::isfinite(v[i])) {
            largest = std::max(largest, std::fabs(u[i] - v[i]));
        }
    }
    return largest;
}

} // namespace

int main(int argc, char** argv) {
    int arg = 1;
    if (arg < argc && std::strcmp(argv[arg], "--header") == 0) {
        std::puts("trace,beta,ops,queries,mean_q,mean_c,t_batch_ms,t_stack_ms,"
                  "batch_refused,stack_refused,batch_extended,stack_rebuilds,dlog_stack");
        ++arg;
    }
    for (; arg < argc; ++arg) {
        const Trace trace = load(argv[arg]);
        std::vector<long double> batch, stack;
        Stats batch_stats, stack_stats;
        const double batch_ms = replay_batch(trace, batch, batch_stats);
        const double stack_ms = replay_stack(trace, stack, stack_stats);
        const char* base = std::strrchr(trace.name.c_str(), '/');
        const double reads = static_cast<double>(std::max(1L, trace.nQ));
        std::printf("%s,%g,%zu,%ld,%.1f,%.1f,%.1f,%.1f,%ld,%ld,%ld,%ld,%.1Le\n",
                    base ? base + 1 : trace.name.c_str(), trace.beta, trace.ops.size(), trace.nQ,
                    trace.qsum / reads, trace.csum / reads, batch_ms, stack_ms,
                    batch_stats.refused, stack_stats.refused, batch_stats.extended,
                    stack_stats.rebuilds, max_dlog(batch, stack));
        std::fflush(stdout);
    }
    return 0;
}
