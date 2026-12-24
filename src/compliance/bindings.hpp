#pragma once

#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "kernels.hpp"

namespace disper26::compliance::python {
namespace py = pybind11;

inline py::dict compute_kernels_variational_layer_cake(const std::vector<PhysicalParameters<double>>& layers,
        const std::vector<double>& thicknesses, const PhysicalParameters<double>& hs,
        double omega, const std::string& branch, std::optional<double> phase_velocity,
        const std::vector<double>& depths) {
    if (branch!="rayleigh" && branch!="external_gravity")
        throw py::value_error("branch must be 'rayleigh' or 'external_gravity'");
    auto r=compute({layers,thicknesses,hs},omega,
        branch=="external_gravity" ? Branch::ExternalGravity : Branch::Rayleigh,
        phase_velocity,depths);
    const auto& root=r.solution.root;
    auto fields=[&](KernelSet& set) {
        py::dict kernels;
        kernels["phase_velocity"]=std::move(set.c);
        kernels["dp_ratio"]=std::move(set.ratio);
        kernels["normalized_compliance"]=std::move(set.eta);
        if (root.log_t) kernels["log_t"]=std::move(set.x);
        return kernels;
    };
    py::dict d,diag;
    d["phase_velocity"]=root.c;
    d["wavenumber"]=r.k;
    d["dp_ratio"]=r.ratio;
    d["normalized_compliance"]=r.eta;
    d["depth"]=r.depth;
    d["layer_index"]=r.index;
    d["point_kernels"]=fields(r.points);
    d["layer_kernels"]=fields(r.layers);
    diag["branch"]=root.branch==Branch::ExternalGravity ? "external_gravity" : "rayleigh";
    diag["mode"]=r.solution.mode;
    diag["residual"]=root.residual;
    diag["root_evaluations"]=root.evaluations;
    diag["condition_number"]=r.condition;
    diag["solid_slope"]=r.solid_slope;
    if (root.log_t) diag["log_t"]=*root.log_t;
    d["diagnostics"]=diag;
    return d;
}

inline void register_compliance(py::module_& parent) {
    auto module=parent.def_submodule("compliance",
        "Seabed compliance of a fixed ocean above flat isotropic solids.");
    auto bind=[](py::module_& target,const char* name,const char* doc) {
        target.def(name,&compute_kernels_variational_layer_cake,
            py::arg("layers"),py::arg("thicknesses"),py::arg("half_space"),py::arg("omega"),
            py::kw_only(),py::arg("branch"),py::arg("phase_velocity")=py::none(),
            py::arg("depths")=std::vector<double>{},doc);
    };
    bind(module,"compute_kernels_variational_layer_cake",
        "Compute signed seabed D/P (km/GPa), -k D/P (1/GPa) and variational kernels. "
        "Displacement is positive upward and pressure is Lagrangian. "
        "Pass omega in rad/s. Use branch='rayleigh' with a coupled zero-gravity "
        "phase_velocity or 'external_gravity' with positive fluid Cowling gravity. "
        "Both branches use zero solid gravity. For external waves, diagnostics "
        "and kernels include log_t = log((g/(omega*c))**2 - 1). "
        "Depths are in km below the bed. Point kernels include both sides of "
        "each requested solid interface. Layer kernels include the halfspace. "
        "Columns are Vs, Vp, Rho.");
    bind(parent,"compute_compliance_kernels_variational_layer_cake",
        "Deprecated alias. Use compliance.compute_kernels_variational_layer_cake.");
}

} // namespace disper26::compliance::python
