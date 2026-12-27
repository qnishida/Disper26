#pragma once

#include "cowling_material.hpp"

// Internal only. All derivatives are at fixed frequency, layer geometry,
// water properties and prescribed solid gravity. Column order is Vs,Vp,rho.
namespace disper26::compliance::solid_cowling {
namespace sc=psv::coupled::solid_cowling;

enum class Status {
    Ready, NotApplicable, PressureNode, DisplacementNode, Mesh, UncertainRoot,
    Degenerate, Untrapped, Budget, Numerical, UndefinedCoordinate, ZeroInput
};

struct Estimate {
    Status status=Status::NotApplicable;
    Scaled value, scale, mesh_error, root_error;
    bool ready() const { return status==Status::Ready; }
};

using Column=std::array<Estimate,3>;

template<size_t N>
struct BasicRow {
    int layer; // original layer index, -1 for the halfspace
    double depth; // requested distance below bed, or layer top
    std::array<double,N> material;
    std::array<Estimate,N> c,ratio,eta,x;
};

using Row=BasicRow<3>;

// Absolute changes in the denominator of a logarithmic sensitivity.
struct Spread {
    Scaled mesh,root;
};

inline Status accuracy(Scaled scale,Scaled mesh,Scaled root) {
    const auto limit=scale*1.e-9;
    return limit<mesh ? Status::Mesh :
           limit<mesh+root ? Status::UncertainRoot : Status::Ready;
}

struct Diagnostics {
    Status status=Status::Ready; // common failures only; inspect individual estimates too
    int evaluations=0;
    double root_error=0; // in the solver coordinate
    Spread c,ratio,eta;
    Scaled flux,flux_scale,flux_mesh_error,flux_root_error;
};

template<class RowType>
struct BasicResult {
    std::optional<sc::Result> mode; // empty for a prescribed k
    double k=0;
    std::optional<Scaled> ratio;
    bool displacement_resolved=false;
    Diagnostics diagnostics;
    std::vector<RowType> layers,points;

    // d log|observable| / d log(material). x=log(t) already is a
    // logarithmic coordinate and is never used as a denominator.
    template<size_t N>
    BasicRow<N> logarithmic(BasicRow<N> row) const {
        static_assert(N==3 || N==6,"Log derivatives require material coordinates");
        auto convert=[](Estimate& e,double input,Scaled y,Spread dy) {
            if (!e.ready()) return;
            const Scaled m=input;
            if (!m.fraction) { e.status=Status::ZeroInput; return; }
            if (!(dy.mesh+dy.root<magnitude(y))) {
                e.status=dy.mesh<magnitude(y) ? Status::UncertainRoot : Status::Mesh;
                return;
            }
            const auto a=m/y;
            e.value=e.value*a;
            e.scale=e.scale*magnitude(a);
            // Bound the change of m*K/y using the observed changes in
            // both K and y. A resolved sign alone cannot certify log|y|.
            auto bound=[&](Scaled dk,Scaled change) {
                return (magnitude(m)*dk+magnitude(e.value)*change)/(magnitude(y)-change);
            };
            e.mesh_error=bound(e.mesh_error,dy.mesh);
            e.root_error=bound(e.root_error,dy.root);
            e.status=accuracy(e.scale,e.mesh_error,e.root_error);
        };
        for (size_t j=0;j<N;++j) {
            const double m=row.material[j];
            if (mode) convert(row.c[j],m,mode->c,diagnostics.c);
            if (displacement_resolved) {
                convert(row.ratio[j],m,*ratio,diagnostics.ratio);
                convert(row.eta[j],m,Scaled(-k)*(*ratio),diagnostics.eta);
            } else {
                for (auto* e : {&row.ratio[j],&row.eta[j]})
                    if (e->ready()) e->status=Status::DisplacementNode;
            }
            convert(row.x[j],m,1.,{});
        }
        return row;
    }
};

using Result=BasicResult<Row>;

namespace detail {

// All four observables are scalar multiples of the same stationary
// variation. Keep the two terms in eta separate in the error scale.
struct Factors {
    Scaled c,ratio,eta_r,eta_c,x;

    template<class Sample>
    Factors(const Sample& s,bool pressure,const sc::Wave* wave) {
        if (pressure) ratio=Scaled(1)/(s.load*s.load);
        if (wave) {
            const double v=wave->c;
            const Scaled w=s.sums.w;
            c=Scaled(v)*v*v/(2*w*w*s.flux());
            if (wave->log_t) {
                const auto a=cowling::Amplitude::exponential(-*wave->log_t);
                x=c*(1+Scaled(a.value,a.exponent))*(-2/v);
            }
            if (pressure) {
                ratio=ratio*s.water_flux/s.flux();
                eta_c=c*s.ratio()*(s.sums.k/v);
            }
        }
        eta_r=ratio*(-s.sums.k);
    }

    std::array<Sum,4> apply(const Sum& g) const {
        return {g.times(c),g.times(ratio),g.times(eta_r)+g.times(eta_c),g.times(x)};
    }
};

inline Estimate estimate(const Sum& fine,const Sum& coarse,const Sum& lo,const Sum& hi) {
    if (!fine.resolved || !coarse.resolved || !lo.resolved || !hi.resolved)
        return {Status::Numerical};
    const auto mesh=magnitude(fine.value-coarse.value);
    const auto root=std::max(magnitude(fine.value-lo.value),magnitude(fine.value-hi.value));
    return {accuracy(fine.scale,mesh,root),fine.value,fine.scale,mesh,root};
}

template<class Sample>
inline Status check_flux(Diagnostics& d,const Sample& f,const Sample& b,
                         const Sample& lo,const Sample& hi) {
    d.flux=f.flux();
    d.flux_scale=f.sums.flux_scale+magnitude(f.water_flux);
    d.flux_mesh_error=magnitude(d.flux-b.flux());
    d.flux_root_error=std::max(magnitude(d.flux-lo.flux()),magnitude(d.flux-hi.flux()));
    const auto noise=128*eps*d.flux_scale;
    if (!(noise<magnitude(d.flux))) return Status::Degenerate;
    if (!(noise+d.flux_mesh_error<magnitude(d.flux))) return Status::Mesh;
    if (!(noise+d.flux_mesh_error+d.flux_root_error<magnitude(d.flux))) return Status::UncertainRoot;
    return Status::Ready;
}

// Use both mesh levels at the accepted root. The two additional fine
// evaluations measure sensitivity to its uncertainty without re-solving.
template<class Sample>
inline double uncertainty(const sc::Result& mode,double z,const Sample& f,const Sample& b) {
    if (!std::isfinite(f.residual) || !std::isfinite(b.residual))
        return std::numeric_limits<double>::infinity();
    const double noise=std::max({eps,std::abs(f.residual),std::abs(b.residual),
                                 std::abs(f.residual-b.residual)});
    if (!(mode.residual_slope>0 && std::isfinite(mode.residual_slope)))
        return std::numeric_limits<double>::infinity();
    const double ulp=std::nextafter(std::abs(z),std::numeric_limits<double>::infinity())-std::abs(z);
    return std::max(ulp,noise/mode.residual_slope);
}

template<class Output,class Sample>
inline void assemble(Output& out,const Stack& m,const std::vector<Location>& points,
                     const Sample& f,const Sample& b,const Sample& lo,const Sample& hi,
                     const sc::Wave* wave=nullptr,const sc::Wave* left=nullptr,
                     const sc::Wave* right=nullptr) {
    Status pressure=Status::Ready;
    if (std::max(std::abs(f.pressure),std::abs(b.pressure))<=128*eps)
        pressure=Status::PressureNode;
    else if (!cowling::resolved_pressure(f.pressure,b.pressure) ||
             !cowling::resolved_pressure(b.pressure,f.pressure)) pressure=Status::Mesh;
    else if (out.mode && !out.mode->field.response) {
        auto finite_response=[](const Sample& a) {
            const Scaled k=a.sums.k, w=a.sums.w;
            const auto slope=2*k*k*k*a.solid_flux/(w*a.load*a.load);
            const auto scale=2*w*k*a.solid_inertia/(a.load*a.load);
            return scale.project().range!=Range::Overflow &&
                   a.ratio().project().range!=Range::Overflow &&
                   (k*a.ratio()).project().range!=Range::Overflow &&
                   slope.project().range!=Range::Overflow;
        };
        pressure=finite_response(f) && finite_response(b) ? Status::Mesh : Status::Numerical;
    } else if (!cowling::resolved_pressure(f.pressure,lo.pressure) ||
             !cowling::resolved_pressure(f.pressure,hi.pressure)) pressure=Status::UncertainRoot;
    auto spread=[](Scaled center,Scaled coarse,Scaled a,Scaled b) {
        return Spread{magnitude(center-coarse),
                      std::max(magnitude(center-a),magnitude(center-b))};
    };
    auto& d=out.diagnostics;
    if (wave) d.c=spread(wave->c,wave->c,left->c,right->c);
    const bool ok=pressure==Status::Ready;
    if (ok) {
        const auto r=f.ratio();
        out.ratio=r;
        const auto& bed=m.first<int(m.layers.size()) ? m.layers[m.first] : m.hs;
        const auto scale=std::max(magnitude(r),Scaled(1)/(Scaled(bed.c44)*out.k));
        d.ratio=spread(r,b.ratio(),lo.ratio(),hi.ratio());
        d.eta=spread(r*out.k,b.ratio()*out.k,lo.ratio()*lo.sums.k,hi.ratio()*hi.sums.k);
        // The meshes may share the same rounding near a displacement node.
        d.ratio.mesh=d.ratio.mesh+128*eps*scale;
        d.eta.mesh=d.eta.mesh+128*eps*scale*out.k;
        out.displacement_resolved=d.ratio.mesh+d.ratio.root<magnitude(r) &&
                                  d.eta.mesh+d.eta.root<magnitude(r*out.k);
    }
    const Factors fine(f,ok,wave), base(b,ok,wave), minus(lo,ok,left), plus(hi,ok,right);
    auto append=[&](int i,double z,bool integrated) {
        const auto& p=i<0 ? m.hs : m.layers[i];
        auto& rows=integrated ? out.layers : out.points;
        using G=typename std::decay_t<decltype(f.sums.layers)>::value_type;
        auto gradient=[&](const Sample& a)->const G* {
            if (integrated) return &a.sums.layers.at(rows.size());
            const auto& g=a.sums.points.at(rows.size());
            return g ? &*g : nullptr;
        };
        const auto gf=gradient(f), gb=gradient(b), gl=gradient(lo), gh=gradient(hi);
        auto fill=[&](auto& row,auto get) {
            for (size_t j=0;j<row.material.size();++j) {
                if (!gf || !gb || !gl || !gh) {
                    row.ratio[j].status=row.eta[j].status=Status::Numerical;
                    if (wave) row.c[j].status=Status::Numerical;
                    if (wave && wave->log_t) row.x[j].status=Status::Numerical;
                    continue;
                }
                const auto a=fine.apply(get(*gf,j)), b0=base.apply(get(*gb,j));
                const auto l=minus.apply(get(*gl,j)), h=plus.apply(get(*gh,j));
                auto component=[&](int n) { return estimate(a[n],b0[n],l[n],h[n]); };
                if (wave) row.c[j]=component(0);
                if (wave && wave->log_t) row.x[j]=component(3);
                if (ok) {
                    row.ratio[j]=component(1);
                    row.eta[j]=component(2);
                } else row.ratio[j].status=row.eta[j].status=pressure;
            }
        };
        if constexpr (std::is_same_v<Output,Result>) {
            Row row{i,z,{p.vs(),p.vp(),p.rho},{},{},{},{}};
            fill(row,[](const Gradient& g,size_t j) { return g[j]; });
            rows.push_back(row);
        } else {
            rows.push_back(out.make_row(i,z,p,fill));
        }
    };
    double top=0;
    for (int i=m.first;i<int(m.layers.size());++i) {
        append(i,top,true);
        top+=m.h[i];
    }
    append(-1,top,true);
    for (const auto& p : points) append(p.layer,p.label,false);
}

template<class Acc=Accumulator,class Output=Result,class Solid>
inline Output coupled(const Stack& m,Solid solid,const std::vector<Location>& points,
                      sc::Result mode,int limit,Output out={}) {
    out.mode=std::move(mode);
    const auto& root=*out.mode;
    auto& d=out.diagnostics;
    d.evaluations=root.evaluations;
    out.k=root.omega/root.c;
    const bool log=root.log_t.has_value();
    const double z=root.log_t.value_or(root.c);
    const sc::Ocean ocean(m,root.omega);
    auto evaluate=[&](const sc::Wave& v,int mesh) {
        return sample<Acc>(m,points,solid,root.omega,v.k,mesh,&ocean,&v);
    };
    try {
        const sc::Wave v(ocean,z,log);
        const auto f=evaluate(v,2), b=evaluate(v,1);
        const double dz=uncertainty(root,z,f,b);
        d.root_error=dz;
        if (!(dz<root.probe_radius) || !(z-dz<z && z<z+dz)) {
            d.status=Status::UncertainRoot;
            return out;
        }
        if (d.evaluations+2>limit) {
            d.status=Status::Budget;
            return out;
        }
        ++d.evaluations;
        const sc::Wave left(ocean,z-dz,log);
        const auto lo=evaluate(left,2);
        ++d.evaluations;
        const sc::Wave right(ocean,z+dz,log);
        const auto hi=evaluate(right,2);
        d.status=check_flux(d,f,b,lo,hi);
        if (d.status==Status::Ready) assemble(out,m,points,f,b,lo,hi,&v,&left,&right);
    } catch (const Untrapped&) {
        d.status=d.evaluations>root.evaluations ? Status::UncertainRoot : Status::Untrapped;
    } catch (const std::invalid_argument&) {
        d.status=Status::Numerical;
    } catch (const std::domain_error&) {
        d.status=Status::Numerical;
    } catch (const std::runtime_error&) {
        d.status=Status::Numerical;
    }
    if (out.diagnostics.status!=Status::Ready) {
        out.layers.clear();
        out.points.clear();
    }
    return out;
}

template<class Solid=CowlingSolid>
inline void check_forced(const Stack& m,double w,double k) {
    if (!(w>0 && k>0 && std::isfinite(w) && std::isfinite(k)))
        throw std::invalid_argument("Expected positive finite frequency and wavenumber");
    if (m.first) {
        sc::checked_ocean<Solid>(m,w);
        return;
    }
    auto check=[](const Material& p) {
        if constexpr (std::is_same_v<Solid,VtiCowlingSolid>) {
            vti_cowling::validate(p);
        } else if (!isotropic(p) || isLiquidLayer(p) || p.gravity!=0 || !std::isfinite(p.c33) ||
            !std::isfinite(p.rho) || !std::isfinite(p.gravity_internal_scale) ||
            !std::isfinite(p.gravity_surface_scale))
            throw std::invalid_argument("Expected isotropic solids and explicit solid gravity");
    };
    check(m.hs);
    for (size_t i=0;i<m.h.size();++i) {
        check(m.layers[i]);
        if (!(m.h[i]>0 && std::isfinite(m.h[i])))
            throw std::invalid_argument("Expected positive finite thicknesses");
    }
}

template<class Acc,class Solid,class Output>
inline Output prescribed(const Stack& m,double w,double k,Solid solid,
                         const std::vector<Location>& points,Output out) {
    out.k=k;
    out.diagnostics.evaluations=1;
    try {
        const auto f=sample<Acc>(m,points,solid,w,k,2);
        const auto b=sample<Acc>(m,points,solid,w,k,1);
        assemble(out,m,points,f,b,f,f);
    } catch (const Untrapped&) {
        out.diagnostics.status=Status::Untrapped;
    } catch (const std::invalid_argument&) {
        out.diagnostics.status=Status::Numerical;
    } catch (const std::domain_error&) {
        out.diagnostics.status=Status::Numerical;
    } catch (const std::runtime_error&) {
        out.diagnostics.status=Status::Numerical;
    }
    if (out.diagnostics.status!=Status::Ready) {
        out.layers.clear();
        out.points.clear();
    }
    return out;
}

} // namespace detail

// Fixed k: ratio holds H = dR/dm|k. The ocean, if present, only locates
// the bed. There is no phase or log(t) sensitivity for a prescribed k.
inline Result forced(const psv::Stack& m,double w,double k,psv::CowlingSolid solid,
                     const std::vector<double>& depths={}) {
    detail::check_forced(m,w,k);
    const auto points=detail::locations(m,depths);
    return detail::prescribed<detail::Accumulator>(m,w,k,solid,points,Result{});
}

inline Result local(const psv::Stack& m,double w,psv::CowlingSolid solid,double lo,double hi,
                    const std::vector<double>& depths={},
                    sc::Coordinate coordinate=sc::Coordinate::Velocity,int limit=4096) {
    sc::Solver solver(m,w,solid,limit);
    const auto points=detail::locations(m,depths);
    return detail::coupled(m,solid,points,solver.local(lo,hi,coordinate),limit);
}

inline Result external_gravity(const psv::Stack& m,double w,psv::CowlingSolid solid,
                               const std::vector<double>& depths={},int limit=4096) {
    sc::Solver solver(m,w,solid,limit);
    const auto points=detail::locations(m,depths);
    return detail::coupled(m,solid,points,solver.external_gravity(),limit);
}

} // namespace disper26::compliance::solid_cowling
