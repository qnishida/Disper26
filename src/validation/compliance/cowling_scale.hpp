#pragma once

#include "../psv/solid/cowling_field.hpp"

namespace disper26::compliance::solid_cowling {

enum class Range { Finite, Subnormal, Underflow, Overflow };

struct Projection {
    double value;
    Range range;
};

// A signed kernel component and its uncertainty can both be smaller than
// a physical double. Only project after all comparisons and conversions.
struct Scaled {
    double fraction=0;
    int exponent=0;

    Scaled()=default;
    Scaled(double x,long long power=0) {
        if (!std::isfinite(x)) throw std::runtime_error("Nonfinite Cowling kernel");
        if (x==0) return;
        int shift;
        fraction=std::frexp(x,&shift);
        power+=shift;
        if (std::abs(power)>std::numeric_limits<int>::max()/2)
            throw std::runtime_error("Cowling kernel exponent out of range");
        exponent=int(power);
    }

    Projection project() const {
        const double x=std::scalbn(fraction,exponent);
        return {x,!std::isfinite(x) ? Range::Overflow :
                  x==0 && fraction!=0 ? Range::Underflow :
                  std::fpclassify(x)==FP_SUBNORMAL ? Range::Subnormal : Range::Finite};
    }

    friend Scaled operator+(Scaled a,Scaled b) {
        if (!a.fraction) return b;
        if (!b.fraction) return a;
        const int e=std::max(a.exponent,b.exponent);
        return {std::scalbn(a.fraction,a.exponent-e)+std::scalbn(b.fraction,b.exponent-e),e};
    }
    friend Scaled operator-(Scaled a,Scaled b) {
        b.fraction=-b.fraction;
        return a+b;
    }
    friend Scaled operator*(Scaled a,Scaled b) {
        return {a.fraction*b.fraction,a.exponent+b.exponent};
    }
    friend Scaled operator/(Scaled a,Scaled b) {
        if (!b.fraction) throw std::domain_error("Singular Cowling kernel normalization");
        return {a.fraction/b.fraction,a.exponent-b.exponent};
    }
    friend Scaled magnitude(Scaled a) {
        a.fraction=std::abs(a.fraction);
        return a;
    }
    friend bool operator<(Scaled a,Scaled b) noexcept {
        if (!a.fraction || !b.fraction || (a.fraction<0)!=(b.fraction<0) || a.exponent==b.exponent)
            return a.fraction<b.fraction;
        return a.fraction>0 ? a.exponent<b.exponent : a.exponent>b.exponent;
    }
};

} // namespace disper26::compliance::solid_cowling
