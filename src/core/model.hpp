#pragma once

#include "solution.hpp"
#include "../dispersion_interface.hpp"
#include <numeric>

namespace disper26::api {

namespace detail {

inline bool is_layer_cake_kind(const std::string& kind) {
    return kind == "layer_cake" || kind == "pancake"; // Legacy metadata spelling.
}

inline void check_q_period(const ModelData& model, double period) {
    if (model.q_period)
        require(period == *model.q_period,
            "Q-corrected models can only be evaluated at their correction period");
}

inline void check_geometry(const Geometry& g) {
    require(g.kind=="flat" || g.kind=="spherical_ba97" || g.kind=="spherical_cps" ||
            g.kind=="spherical_ba97_legacy" || g.kind=="spherical_experimental_density",
            "Unknown geometry kind: "+g.kind);
    positive(g.planet_radius,"planet_radius");
    require(std::isnan(g.flattening_exponent) || std::isfinite(g.flattening_exponent),
        "flattening_exponent must be finite or unspecified");
}
inline std::string wave_name(const std::string& wave) {
    if (wave == "Rayleigh" || wave == "rayleigh") return "Rayleigh";
    if (wave == "Love" || wave == "love") return "Love";
    throw Error("invalid_argument", "wave must be Rayleigh or Love");
}

inline PhysicalParameters<double> unpack(const Material& m) {
    PhysicalParameters<double> p;
    p.rho=m.rho; p.c11=m.A; p.c33=m.C; p.c13=m.F; p.c44=m.L; p.c66=m.N;
    p.gravity=m.gravity; p.gravity_internal_scale=m.gravity_internal_scale;
    p.gravity_surface_scale=m.gravity_surface_scale;
    return p;
}
inline Material pack(const PhysicalParameters<double>& p) {
    Material m; m.rho=p.rho; m.A=p.c11; m.C=p.c33; m.F=p.c13; m.L=p.c44; m.N=p.c66;
    m.gravity=p.gravity; m.gravity_internal_scale=p.gravity_internal_scale;
    m.gravity_surface_scale=p.gravity_surface_scale;
    return m;
}
inline std::vector<PhysicalParameters<double>> unpack(const std::vector<Material>& ms) {
    std::vector<PhysicalParameters<double>> ps; for (const auto& m:ms) ps.push_back(unpack(m)); return ps;
}
inline bool fluid(const Material& p) { return isLiquidLayer(unpack(p)); }
inline bool has_fluid(const Model& m) {
    const auto& d=m.data();
    return std::any_of(d.materials.begin(),d.materials.end(),fluid) || fluid(d.halfspace);
}
inline void check_material(const Material& p) {
    for (double x:{p.rho,p.A,p.C,p.F,p.L,p.N,p.gravity,p.gravity_internal_scale,p.gravity_surface_scale})
        require(std::isfinite(x), "Material fields must be finite");
    positive(p.rho,"density"); positive(p.A,"A"); positive(p.C,"C");
    require(p.L >= 0 && p.N >= 0, "Shear moduli must be nonnegative");
    require((p.L == 0) == (p.N == 0), "Fluid requires both shear moduli to be zero");
}
inline ::GridModel grid(const Model& m) {
    const auto& d=m.data(); ::GridModel g;
    g.depths=d.depths; g.params=unpack(d.materials); g.is_discontinuity=d.discontinuities;
    g.refinement_policy=make_grid_refinement_policy(d.geometry.kind,d.geometry.planet_radius,d.geometry.flattening_exponent);
    return g;
}
struct VelocityFields {
    std::vector<double> rho,ph,pv,sh,sv,eta;
    std::optional<PhysicalParameters<double>> ocean;

    // Velocity interpolation reconstructs stiffnesses only. Preserve
    // the prescribed gravity on every sublayer of a uniform ocean.
    void apply_ocean_gravity(VelocityGridRefinement& stack) const {
        if (!ocean) return;
        for (auto& p : stack.layers) {
            if (!isLiquidLayer(p)) break;
            p.gravity=ocean->gravity;
            p.gravity_internal_scale=ocean->gravity_internal_scale;
            p.gravity_surface_scale=ocean->gravity_surface_scale;
        }
    }
};
inline double node_eta(const Model& m, size_t i, const Material& p) {
    require(p.A!=2*p.L || p.F==0, "No finite VTI eta represents stiffness with A=2L and nonzero F");
    const auto& eta=m.data().velocity_eta;
    if(!eta.empty() && std::isfinite(eta.at(i))) return eta[i];
    require(p.A!=2*p.L, "VTI eta is undefined at A=2L for stiffness input; supply velocity arrays with eta");
    return p.F/(p.A-2*p.L);
}
inline VelocityFields velocities(const Model& m) {
    VelocityFields f;
    const auto& d=m.data();
    if (d.geometry.kind=="flat" && !d.materials.empty() && d.materials.front().gravity!=0 &&
        disper26::psv::coupled::cowling_ocean(unpack(d.materials),unpack(d.halfspace)))
        f.ocean=unpack(d.materials.front());
    for (const auto& p:m.data().materials) {
        const double eta=node_eta(m,f.eta.size(),p);
        f.rho.push_back(p.rho); f.ph.push_back(std::sqrt(p.A/p.rho)); f.pv.push_back(std::sqrt(p.C/p.rho));
        f.sh.push_back(std::sqrt(p.N/p.rho)); f.sv.push_back(std::sqrt(p.L/p.rho)); f.eta.push_back(eta);
    }
    return f;
}
inline VelocityGridRefinement mesh(const Model& model, int level) {
    const auto& d=model.data();
    if (detail::is_layer_cake_kind(d.kind)) {
        if (d.geometry.kind != "flat") unsupported("Expected a prepared flat Layer-cake solver model");
        VelocityGridRefinement out; out.layers=unpack(d.materials); out.thicknesses=d.thicknesses; out.halfspace=unpack(d.halfspace); return out;
    }
    if (d.interpolation == "stiffness") {
        Mesher mesher(grid(model)); VelocityGridRefinement out;
        std::tie(out.layers,out.thicknesses)=mesher.get_refined_layers(level);
        out.halfspace=mesher.get_halfspace(); return out;
    }
    const auto v=velocities(model);
    auto out=refine_velocity_grid_vti(d.depths,v.rho,v.ph,v.pv,v.sh,v.sv,v.eta,d.discontinuities,level,
        make_grid_refinement_policy(d.geometry.kind,d.geometry.planet_radius,d.geometry.flattening_exponent));
    v.apply_ocean_gravity(out);
    return out;
}

// A curve and its saved solutions share the same immutable, wave-specific
// solver input. The caller's model remains the basis for parameter derivatives.
struct PreparedModel {
    Model input, solver;
    EftInfo eft;

    PreparedModel(const Model& source, const std::string& wave)
        : input(source), solver(source), eft(source.data().eft) {
        const auto& d = input.data();
        const auto w = wave_name(wave);
        require(eft.wave.empty() || eft.wave == w,
                "The earth-flattened model is bound to a different wave");
        eft.wave = w;
        if (d.geometry.kind == "flat") return;
        if (is_layer_cake_kind(d.kind)) {
            solver = earth_flattening_transformation(input, w);
            eft = solver.data().eft;
            eft.flattened = false;  // The input still uses spherical coordinates.
            return;
        }
        eft = resolve_eft(d.geometry, w);
        if (!eft.explicit_exponent) {
            ModelData resolved = d;
            resolved.geometry.flattening_exponent = eft.flattening_exponent;
            resolved.eft = eft;
            solver = Access::model(std::move(resolved));
        }
    }
};

} // namespace detail

Model::Model(ModelData data):data_(std::make_shared<const ModelData>(std::move(data))) {}
const ModelData& Model::data() const {detail::require(bool(data_),"Empty model"); return *data_;}

EftInfo resolve_eft(const Geometry& g, const std::string& wave) {
    detail::check_geometry(g);
    EftInfo info;
    info.policy = g.kind;
    info.planet_radius = g.planet_radius;
    if (!wave.empty()) info.wave = detail::wave_name(wave);
    if (g.kind == "flat") return info;
    info.explicit_exponent = std::isfinite(g.flattening_exponent);
    if (info.wave.empty() && !info.explicit_exponent && wave_dependent_eft(g.kind)) return info;
    const auto policy = make_grid_refinement_policy(g.kind, g.planet_radius,
        g.flattening_exponent, info.wave);
    info.flattening_exponent = policy.flattening_exponent;
    info.p = policy.modulus_exponent();
    info.q = policy.density_exponent();
    return info;
}

Material create_isotropic_parameters(double vs,double vp,double rho) {
    detail::positive(vp,"vp"); detail::positive(rho,"rho"); detail::require(std::isfinite(vs)&&vs>=0,"vs must be finite and nonnegative");
    return detail::pack(::createIsotropicParameters<double>(vs,vp,rho));
}
Material create_fluid_parameters(double vp,double rho) {return create_isotropic_parameters(0,vp,rho);}
Material create_velocity_vti_parameters(double rho,double ph,double pv,double sh,double sv,double eta) {
    detail::positive(rho,"rho"); detail::positive(ph,"vph"); detail::positive(pv,"vpv");
    detail::require(std::isfinite(sh)&&sh>=0&&std::isfinite(sv)&&sv>=0&&std::isfinite(eta),"Invalid VTI coordinates");
    Material p; p.rho=rho;p.A=rho*ph*ph;p.C=rho*pv*pv;p.L=rho*sv*sv;p.N=rho*sh*sh;p.F=eta*(p.A-2*p.L);
    detail::check_material(p); return p;
}
static Model create_layer_cake_model_impl(const std::vector<Material>& layers,const std::vector<double>& h,const Material& hs,const Geometry& geo,const std::string& name,const std::string& kind,std::vector<double> eta={}) {
    const auto eft=resolve_eft(geo);
    detail::require(layers.size()==h.size(),"layers and thicknesses differ in length");
    detail::check_material(hs); for(const auto& p:layers) detail::check_material(p);
    for(double v:h) detail::positive(v,"thickness");
    if(geo.kind!="flat") detail::require(std::accumulate(h.begin(),h.end(),0.0)<geo.planet_radius,
        "Layer-cake extends to planet centre");
    ModelData d;d.kind=kind;d.interpolation="constant";d.materials=layers;d.thicknesses=h;d.halfspace=hs;d.geometry=geo;d.name=name;
    d.eft=eft;
    d.velocity_eta=std::move(eta);
    return Access::model(std::move(d));
}
Model create_layer_cake_model(const std::vector<Material>& layers,const std::vector<double>& h,const Material& hs,const Geometry& geo,const std::string& name) {
    return create_layer_cake_model_impl(layers,h,hs,geo,name,"layer_cake");
}
// Deprecated alias. Retain the legacy model kind for existing callers.
Model create_pancake_model(const std::vector<Material>& layers,const std::vector<double>& h,const Material& hs,const Geometry& geo,const std::string& name) {
    return create_layer_cake_model_impl(layers,h,hs,geo,name,"pancake");
}
static Model create_grid_model_impl(const std::vector<double>& z,const std::vector<Material>& ps,const std::string& interpolation,const Geometry& geo,const std::string& name,std::vector<double> eta) {
    const auto eft=resolve_eft(geo);
    detail::require(z.size()==ps.size() && z.size()>=2,"Grid needs equally sized depth/material arrays with at least two nodes");
    detail::require(interpolation=="stiffness" || interpolation=="velocity","Specify interpolation='stiffness' or 'velocity'");
    std::vector<bool> flags(z.size(),false);
    for(size_t i=0;i<z.size();++i) {
        detail::require(std::isfinite(z[i])&&z[i]>=0,"Depths must be finite and nonnegative"); detail::check_material(ps[i]);
        if (i && z[i] > z[i-1])
            detail::require(z[i] - z[i-1] >= minimum_grid_spacing_km,
                "Positive GRID depth intervals must be at least 1e-12 km");
        if(i) {detail::require(z[i]>=z[i-1],"Depths must be nondecreasing"); if(z[i]==z[i-1]) {
            detail::require(i<2 || z[i-2]!=z[i],"An interface must have exactly two nodes: node "+std::to_string(i)+", depth "+std::to_string(z[i])+" km"); flags[i-1]=true;
        }}
    }
    detail::require(z.front()==0,"Grid surface depth must be zero");
    if(geo.kind!="flat") detail::require(z.back()<geo.planet_radius,"Grid extends to planet centre");
    ModelData d;d.kind="grid";d.interpolation=interpolation;d.materials=ps;d.depths=z;d.discontinuities=flags;d.halfspace=ps.back();d.geometry=geo;d.name=name;
    d.eft=eft;
    d.velocity_eta=std::move(eta);
    auto model=Access::model(std::move(d));
    if(interpolation=="velocity") (void)detail::velocities(model);
    return model;
}

Model create_grid_model(const std::vector<double>& z,const std::vector<Material>& ps,const std::string& interpolation,const Geometry& geo,const std::string& name) {
    return create_grid_model_impl(z,ps,interpolation,geo,name,{});
}

Model create_model(const std::vector<double>& depths,const std::string& kind,
    const MaterialArrays& p,const std::optional<std::string>& interpolation,
    const Geometry& geometry,const std::string& name) {
    detail::require(detail::is_layer_cake_kind(kind) || kind=="grid","kind must be layer_cake or grid");
    detail::require(!depths.empty(),"depths must not be empty");
    detail::require(depths.front()==0,"depths must start at zero");
    for(size_t i=0;i<depths.size();++i) {
        detail::require(std::isfinite(depths[i]) && depths[i]>=0,"depths must be finite and nonnegative");
        if(i) detail::require(detail::is_layer_cake_kind(kind)?depths[i]>depths[i-1]:depths[i]>=depths[i-1],
            detail::is_layer_cake_kind(kind)?"Layer-cake depths must strictly increase; duplicate knots are forbidden":"GRID depths must be nondecreasing");
    }
    if(detail::is_layer_cake_kind(kind)) detail::require(!interpolation,"Layer-cake does not accept interpolation");
    else detail::require(interpolation && (*interpolation=="stiffness" || *interpolation=="velocity"),
        "GRID requires interpolation=stiffness or velocity");
    const bool iso=p.vs || p.vp;
    const bool velocity=p.vph || p.vpv || p.vsh || p.vsv || p.eta;
    const bool stiffness=p.A || p.C || p.F || p.L || p.N;
    detail::require(int(iso)+int(velocity)+int(stiffness)==1,
        "Supply exactly one material representation: isotropic, velocity_vti or stiffness");
    auto check=[&](const std::optional<std::vector<double>>& values,const char* field) {
        detail::require(values.has_value(),std::string("Missing material array: ")+field);
        detail::require(values->size()==depths.size(),std::string(field)+" must match depths length");
        for(double x:*values) detail::require(std::isfinite(x),std::string(field)+" must contain finite values");
    };
    check(p.rho,"rho");
    if(iso) {check(p.vs,"vs");check(p.vp,"vp");}
    if(velocity) {check(p.vph,"vph");check(p.vpv,"vpv");check(p.vsh,"vsh");check(p.vsv,"vsv");check(p.eta,"eta");}
    if(stiffness) {check(p.A,"A");check(p.C,"C");check(p.F,"F");check(p.L,"L");check(p.N,"N");}
    std::vector<Material> materials;
    for(size_t i=0;i<depths.size();++i) {
        Material m;
        if(iso) m=create_isotropic_parameters((*p.vs)[i],(*p.vp)[i],(*p.rho)[i]);
        else if(velocity) m=create_velocity_vti_parameters((*p.rho)[i],(*p.vph)[i],(*p.vpv)[i],(*p.vsh)[i],(*p.vsv)[i],(*p.eta)[i]);
        else m={(*p.rho)[i],(*p.A)[i],(*p.C)[i],(*p.F)[i],(*p.L)[i],(*p.N)[i]};
        detail::check_material(m);materials.push_back(m);
    }
    std::vector<double> eta;
    if(iso) eta.assign(depths.size(),1.0);
    else if(velocity) eta=*p.eta;
    if(kind=="grid") return create_grid_model_impl(depths,materials,*interpolation,geometry,name,std::move(eta));
    std::vector<double> thicknesses;
    for(size_t i=1;i<depths.size();++i) thicknesses.push_back(depths[i]-depths[i-1]);
    const auto halfspace=materials.back(); materials.pop_back();
    return create_layer_cake_model_impl(materials,thicknesses,halfspace,geometry,name,kind,std::move(eta));
}

} // namespace disper26::api
