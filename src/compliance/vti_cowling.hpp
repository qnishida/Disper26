#pragma once

#include "vti_cowling_moments.hpp"

namespace disper26::compliance::solid_cowling::vti {

// The original solid layer index is the key, with -1 for the halfspace.
// An entry records the supplied velocity-basis eta, even when A=2L.
using SuppliedEta=std::map<int,double>;

struct Row {
    BasicRow<6> stiffness,velocity;
    // Ordinary derivative along dA=dC=dF. Evaluate before squaring to
    // retain compression even when the three columns cancel.
    BasicRow<1> compression;
};

struct Result : BasicResult<Row> {
    SuppliedEta supplied;

    explicit Result(const Stack& m,const SuppliedEta& input) : supplied(input) {
        for (auto [i,e] : supplied) {
            if (i!=-1 && (i<m.first || i>=int(m.layers.size())))
                throw std::invalid_argument("Unknown solid VTI layer");
            const auto& p=i==-1 ? m.hs : m.layers[i];
            if (!std::isfinite(e) || p.c13!=e*(p.c11-2*p.c44))
                throw std::invalid_argument("Inconsistent supplied VTI eta");
        }
    }

    template<class Fill>
    Row make_row(int i,double z,const Material& p,Fill fill) const {
        Row row{};
        row.stiffness={i,z,{p.c11,p.c33,p.c13,p.c44,p.c66,p.rho}};
        fill(row.stiffness,[](const Gradient& g,size_t j) { return g[j]; });
        row.compression={i,z,{1.}};
        fill(row.compression,[](const Gradient& g,size_t) { return g[vti::compression]; });
        const auto it=supplied.find(i);
        const double delta=p.c11-2*p.c44;
        const double e=it!=supplied.end() ? it->second :
                       delta!=0 ? p.c13/delta : std::numeric_limits<double>::quiet_NaN();
        auto speed=[&](double stiffness) {
            const double square=stiffness/p.rho;
            return std::isnormal(square) ? std::sqrt(square) :
                   std::sqrt(stiffness)/std::sqrt(p.rho);
        };
        auto& v=row.velocity;
        v={i,z,{p.rho,speed(p.c11),speed(p.c33),speed(p.c66),speed(p.c44),e}};
        const bool valid=std::all_of(v.material.begin()+1,v.material.begin()+5,
                                     [](double x) { return x>0 && std::isfinite(x); });
        if (!valid || !std::isfinite(e) || (e==0 && p.c13!=0) || !std::isfinite(delta)) {
            const auto status=delta==0 ? Status::UndefinedCoordinate : Status::Numerical;
            for (size_t j=0;j<6;++j) {
                if (mode) v.c[j].status=status;
                if (mode && mode->log_t) v.x[j].status=status;
                v.ratio[j].status=v.eta[j].status=status;
            }
            return row;
        }
        fill(v,[&](const Gradient& g,size_t j)->detail::Sum {
            const auto factor=Scaled(2)*p.rho*v.material[j];
            switch (j) {
            case Density: return g[density_at_speed];
            case Vph: return (g[A]+g[F].times(e)).times(factor);
            case Vpv: return g[C].times(factor);
            case Vsh: return {};
            case Vsv: return (g[L]+g[F].times(Scaled(-2)*e)).times(factor);
            case Eta: return g[F].times(delta);
            default: throw std::logic_error("Invalid VTI velocity axis");
            }
        });
        return row;
    }
};

inline Result forced(const Stack& m,double w,double k,VtiCowlingSolid solid,
                     const std::vector<double>& depths={},const SuppliedEta& eta={}) {
    detail::check_forced<VtiCowlingSolid>(m,w,k);
    return detail::prescribed<integration::Accumulator>(m,w,k,solid,detail::locations(m,depths),
                                                       Result(m,eta));
}

inline Result local(const Stack& m,double w,VtiCowlingSolid solid,double lo,double hi,
                    const std::vector<double>& depths={},
                    sc::Coordinate coordinate=sc::Coordinate::Velocity,int limit=4096,
                    const SuppliedEta& eta={}) {
    sc::VtiSolver solver(m,w,solid,limit);
    const auto points=detail::locations(m,depths);
    Result out(m,eta);
    return detail::coupled<integration::Accumulator>(m,solid,points,
        solver.local(lo,hi,coordinate),limit,std::move(out));
}

inline Result external_gravity(const Stack& m,double w,VtiCowlingSolid solid,
                               const std::vector<double>& depths={},int limit=4096,
                               const SuppliedEta& eta={}) {
    sc::VtiSolver solver(m,w,solid,limit);
    const auto points=detail::locations(m,depths);
    Result out(m,eta);
    return detail::coupled<integration::Accumulator>(m,solid,points,
        solver.external_gravity(),limit,std::move(out));
}

} // namespace disper26::compliance::solid_cowling::vti
