#pragma once

#include "api.hpp"
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace disper26 { namespace api { namespace python {
namespace py = pybind11;

// Each returned array owns its storage: model snapshots and cached solutions
// cannot be changed by writing to a NumPy view.
template <class T> py::array_t<T> array_copy(const std::vector<T>& values) {
    py::array_t<T> result(values.size());
    auto out = result.template mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < out.shape(0); ++i) out(i) = values[i];
    return result;
}
inline py::dict gradients_copy(const DerivativeResult& value) {
    py::dict result;
    for (const auto& entry : value.gradients)
        result[py::str(entry.first)] = array_copy(entry.second);
    return result;
}
inline py::object hessian_copy(const DerivativeResult& value) {
    if (value.hessian.empty()) return py::none();
    py::array_t<double> result({value.rows, value.cols});
    auto out = result.mutable_unchecked<2>();
    for (int j = 0; j < value.cols; ++j)
        for (int i = 0; i < value.rows; ++i)
            out(i, j) = value.hessian[i + value.rows * j];
    return std::move(result);
}
template<class T>
void read_option(T& field, py::handle value, const std::string& key, const char* expected) {
    try {
        field = py::cast<T>(value);
    } catch (const py::cast_error&) {
        throw py::type_error("Options." + key + " expects " + expected);
    }
}

inline Options options_from_kwargs(const py::kwargs& values) {
    Options o;
    for (auto entry : values) {
        const auto key = py::cast<std::string>(entry.first);
#define DISPER26_OPTION(field, expected) \
        if (key == #field) { read_option(o.field, entry.second, key, expected); continue; }
        DISPER26_OPTION(max_steps, "an integer")
        DISPER26_OPTION(max_levels, "an integer")
        DISPER26_OPTION(num_sub_layers, "an integer")
        DISPER26_OPTION(tolerance, "a real number")
        DISPER26_OPTION(root_tolerance, "a real number")
        DISPER26_OPTION(derivative_tolerance, "a real number")
        DISPER26_OPTION(c_guess, "a real number or None")
        DISPER26_OPTION(method, "a string")
        DISPER26_OPTION(predictor, "a string")
        DISPER26_OPTION(verify_mode, "a bool or None")
        DISPER26_OPTION(start, "a string")
        DISPER26_OPTION(c_range, "a pair of real numbers or None")
        DISPER26_OPTION(verify, "a string or None")
        DISPER26_OPTION(on_violation, "a string or None")
        DISPER26_OPTION(backend, "a string")
        DISPER26_OPTION(integration, "a string")
        DISPER26_OPTION(strict, "a bool")
#undef DISPER26_OPTION
        throw py::type_error("Unknown Options keyword: " + key);
    }
    return o;
}

inline void register_api(py::module_& parent) {
    auto m = parent.def_submodule("_api", "Shared C++ public API; use the disper26 package.");
    py::register_exception<Error>(m, "Error", PyExc_RuntimeError);
    py::register_exception_translator([](std::exception_ptr failure) {
        try {
            if (failure) std::rethrow_exception(failure);
        } catch (const Error& error) {
            auto type = py::module_::import("disper26py").attr("_api").attr("Error");
            auto instance = type(error.what());
            instance.attr("code") = error.code;
            PyErr_SetObject(type.ptr(), instance.ptr());
        }
    });
    py::class_<Material>(m, "Material", "VTI stiffnesses in GPa, density in g/cm³ and gravity in km/s².")
        .def("__repr__", [](const Material& x) {
            return py::str("Material(rho={}, A={}, L={})").format(
                x.rho, x.A, x.L);
        })
        .def(py::init([](double rho, double A, double C, double F, double L, double N,
                double gravity, double internal, double surface) {
            return Material{rho, A, C, F, L, N, gravity, internal, surface};
        }), py::arg("rho"), py::arg("A"), py::arg("C"), py::arg("F"),
            py::arg("L"), py::arg("N"), py::arg("gravity") = 0.,
            py::arg("gravity_internal_scale") = 1., py::arg("gravity_surface_scale") = 0.)
        .def_readonly("rho", &Material::rho).def_readonly("A", &Material::A)
        .def_readonly("C", &Material::C).def_readonly("F", &Material::F)
        .def_readonly("L", &Material::L).def_readonly("N", &Material::N)
        .def_readonly("gravity", &Material::gravity)
        .def_readonly("gravity_internal_scale", &Material::gravity_internal_scale)
        .def_readonly("gravity_surface_scale", &Material::gravity_surface_scale);
    py::class_<Geometry>(m, "Geometry",
        "Flat by default. For spherical_ba97, spherical_cps and spherical_ba97_legacy, "
        "solid density exponents (Rayleigh, Love) are (2, 5), (2.275, 5) and (4, 4). "
        "A finite flattening_exponent e overrides the preset with p=-e, q=2-e. "
        "spherical_experimental_density takes q directly. Radius is in km.")
        .def("__repr__", [](const Geometry& x) {
            return py::str("Geometry(kind={!r}, planet_radius={})").format(
                x.kind, x.planet_radius);
        })
        .def(py::init([](const std::string& kind, double radius, double exponent) {
            return Geometry{kind, radius, exponent};
        }), py::arg("kind") = "flat", py::arg("planet_radius") = 6371.,
            py::arg("flattening_exponent") = missing_value)
        .def_readonly("kind", &Geometry::kind)
        .def_readonly("planet_radius", &Geometry::planet_radius)
        .def_readonly("flattening_exponent", &Geometry::flattening_exponent);
    py::class_<EftInfo>(m, "EftInfo", "EFT provenance and solid exponents. Unresolved exponents are NaN.")
#define DISPER26_EFT_FIELD(field) .def_readonly(#field, &EftInfo::field)
        DISPER26_EFT_FIELD(policy) DISPER26_EFT_FIELD(wave) DISPER26_EFT_FIELD(planet_radius)
        DISPER26_EFT_FIELD(flattening_exponent) DISPER26_EFT_FIELD(p) DISPER26_EFT_FIELD(q)
        DISPER26_EFT_FIELD(explicit_exponent) DISPER26_EFT_FIELD(flattened)
        DISPER26_EFT_FIELD(cps_corrected) DISPER26_EFT_FIELD(correction_factor)
#undef DISPER26_EFT_FIELD
        ;
    m.def("_resolve_eft", &resolve_eft, py::arg("geometry"), py::arg("wave") = "");
    py::class_<Options>(m, "Options", "Keyword-only numerical, mode tracking and accuracy options.")
        .def("__repr__", [](const Options& x) {
            return py::str("Options(method={!r}, tolerance={}, strict={})").format(
                x.method, x.tolerance, x.strict);
        })
        .def(py::init(&options_from_kwargs), R"doc(Create options using keyword arguments.

Refinement: max_steps=5, max_levels=5, num_sub_layers=10, tolerance=1e-10,
root_tolerance=1e-12, derivative_tolerance=1e-6.
Mode selection: method='standard', predictor='auto', start='long', c_guess=None
and c_range=None (km/s), verify_mode=None, verify=None, on_violation=None.
Derivatives: backend='dual', integration='auto'.
For curves, start='long' or 'short' selects the longest or shortest period.
Use verify='every' to check the mode index at every period.

The default is strict=False. With strict=True, missing solutions, final
residual failures and convergence states other than 'converged' raise an
error. Extra seabed checks can trigger a new search. A layer-cake phase
speed can pass without an independent error estimate. Requesting group
velocity or Rayleigh H/V in a dispersion solve fails in strict mode on
both layer-cake and GRID models.
)doc")
#define DISPER26_OPTION(field) .def_readwrite(#field, &Options::field)
        DISPER26_OPTION(max_steps) DISPER26_OPTION(max_levels)
        DISPER26_OPTION(num_sub_layers) DISPER26_OPTION(tolerance)
        DISPER26_OPTION(root_tolerance) DISPER26_OPTION(derivative_tolerance)
        DISPER26_OPTION(c_guess) DISPER26_OPTION(method)
        DISPER26_OPTION(predictor) DISPER26_OPTION(verify_mode)
        DISPER26_OPTION(start) DISPER26_OPTION(c_range)
        DISPER26_OPTION(verify) DISPER26_OPTION(on_violation)
        DISPER26_OPTION(backend) DISPER26_OPTION(integration) DISPER26_OPTION(strict)
#undef DISPER26_OPTION
        ;
    py::class_<Model>(m, "Model", "Owned material and depth snapshot returned by a model factory.")
        .def("__repr__", [](const Model& x) {
            return py::str("Model(kind={!r}, name={!r}, materials={})").format(
                x.data().kind, x.data().name, x.data().materials.size());
        })
        .def_property_readonly("kind", [](const Model& x) { return x.data().kind; })
        .def_property_readonly("interpolation", [](const Model& x) { return x.data().interpolation; })
        .def_property_readonly("name", [](const Model& x) { return x.data().name; })
        .def_property_readonly("materials", [](const Model& x) { return py::tuple(py::cast(x.data().materials)); })
        .def_property_readonly("depths", [](const Model& x) { return array_copy(x.data().depths); })
        .def_property_readonly("thicknesses", [](const Model& x) { return array_copy(x.data().thicknesses); })
        .def_property_readonly("discontinuities", [](const Model& x) { return array_copy(x.data().discontinuities); })
        .def_property_readonly("halfspace", [](const Model& x) { return x.data().halfspace; })
        .def_property_readonly("eft", [](const Model& x) { return x.data().eft; })
        .def_property_readonly("geometry", [](const Model& x) { return x.data().geometry; })
        .def_property_readonly("flattened", [](const Model& x) { return x.data().flattened; })
        .def_property_readonly("flattening_policy", [](const Model& x) { return x.data().flattening_policy; })
        .def_property_readonly("q_period", [](const Model& x) { return x.data().q_period; })
        .def_property_readonly("q_reference_period", [](const Model& x) { return x.data().q_reference_period; });
    py::class_<Diagnostics>(m, "Diagnostics", "Solver status, per-quantity convergence and mode verification.")
        .def("__repr__", [](const Diagnostics& x) {
            return py::str("Diagnostics(status={!r}, convergence={!r})").format(
                x.status, x.convergence);
        })
#define DISPER26_FIELD(field) .def_readonly(#field, &Diagnostics::field)
        DISPER26_FIELD(status) DISPER26_FIELD(convergence)
        DISPER26_FIELD(missing_reason)
        DISPER26_FIELD(method) DISPER26_FIELD(backend) DISPER26_FIELD(messages)
        DISPER26_FIELD(availability) DISPER26_FIELD(convergence_by_quantity) DISPER26_FIELD(accepted_level)
        DISPER26_FIELD(generated_level) DISPER26_FIELD(fallback_count)
        DISPER26_FIELD(relative_error) DISPER26_FIELD(mode_verified)
        DISPER26_FIELD(level_mode_verified) DISPER26_FIELD(predictors)
        DISPER26_FIELD(fallback_reasons) DISPER26_FIELD(mode_count_evaluations)
        DISPER26_FIELD(predictor_ad_evaluations)
#undef DISPER26_FIELD
        ;
    py::class_<ModeSolution>(m, "ModeSolution", "Saved mode and computed observables for one period in seconds.")
        .def("__repr__", [](const ModeSolution& x) {
            return py::str("ModeSolution(wave={!r}, mode={}, period={}, phase_velocity={}, convergence={!r})").format(
                x.wave(), x.mode(), x.period(), x.phase_velocity(), x.diagnostics().convergence);
        })
        .def_property_readonly("phase_velocity", &ModeSolution::phase_velocity)
        .def_property_readonly("group_velocity", &ModeSolution::group_velocity)
        .def_property_readonly("hv_ratio", &ModeSolution::hv_ratio)
        .def_property_readonly("warning_reason", &ModeSolution::warning_reason,
            "bed_residual_exceeded for a verified mode with uncertain velocity accuracy, otherwise empty.")
        .def_property_readonly("bed_residual_ppm", &ModeSolution::bed_residual_ppm,
            "Absolute weighted seabed mismatch in ppm at the saved lower endpoint, NaN without a bed warning. "
            "It neither estimates nor bounds the speed error.")
        .def_property_readonly("root_bracket_width", &ModeSolution::root_bracket_width,
            "Width of the mode-count interval in flat-model km/s before any spherical correction, "
            "NaN without a bed warning. It neither estimates nor bounds the speed error.")
        .def_property_readonly("period", &ModeSolution::period)
        .def_property_readonly("wave", &ModeSolution::wave)
        .def_property_readonly("mode", &ModeSolution::mode)
        .def_property_readonly("eft", &ModeSolution::eft, py::return_value_policy::copy)
        .def_property_readonly("model", &ModeSolution::model, py::return_value_policy::copy)
        .def_property_readonly("options", &ModeSolution::options, py::return_value_policy::copy)
        .def_property_readonly("diagnostics", &ModeSolution::diagnostics, py::return_value_policy::copy);
    m.def("compute_mode_count", &compute_mode_count, py::arg("solution"), py::arg("level") = -1);
    py::class_<CowlingRayleighResult>(m, "CowlingRayleighResult",
            "Direct phase and signed group speeds in km/s. Only the gravity-free reference has a mode index.")
        .def("__repr__", [](const CowlingRayleighResult& x) {
            return py::str("CowlingRayleighResult(period={}, reference_mode={}, region={!r}, status={!r})").format(
                x.period, x.reference_mode, x.region, x.diagnostics.status);
        })
        .def_readonly("period", &CowlingRayleighResult::period)
        .def_readonly("reference_mode", &CowlingRayleighResult::reference_mode)
        .def_readonly("gravity", &CowlingRayleighResult::gravity)
        .def_readonly("region", &CowlingRayleighResult::region)
        .def_readonly("reference_phase_velocity", &CowlingRayleighResult::reference_phase_velocity)
        .def_readonly("reference_mode_verified", &CowlingRayleighResult::reference_mode_verified)
        .def_readonly("phase_velocity", &CowlingRayleighResult::phase_velocity)
        .def_readonly("group_velocity", &CowlingRayleighResult::group_velocity)
        .def_readonly("residual", &CowlingRayleighResult::residual)
        .def_readonly("local_evaluations", &CowlingRayleighResult::local_evaluations)
        .def_readonly("diagnostics", &CowlingRayleighResult::diagnostics);
    py::class_<LoveNormalizationDiagnostics>(m, "LoveNormalizationDiagnostics",
            "Conditioning of a saved Love mesh and default propagation paths.")
#define DISPER26_FIELD(field) .def_readonly(#field, &LoveNormalizationDiagnostics::field)
        DISPER26_FIELD(level) DISPER26_FIELD(max_exponent) DISPER26_FIELD(max_phase_exponent)
        DISPER26_FIELD(phase_risk) DISPER26_FIELD(energy_risk) DISPER26_FIELD(derivative_risk)
        DISPER26_FIELD(phase_path) DISPER26_FIELD(energy_path) DISPER26_FIELD(derivative_path)
#undef DISPER26_FIELD
        ;
    m.def("compute_love_normalization_diagnostics", &compute_love_normalization_diagnostics,
          py::arg("solution"), py::arg("level") = -1);
    py::class_<DispersionCurve>(m, "DispersionCurve", "Mode solutions in requested period order.")
        .def("__repr__", [](const DispersionCurve& x) {
            return py::str("DispersionCurve(periods={})").format(
                x.periods.size());
        })
        .def_property_readonly("periods", [](const DispersionCurve& x) { return array_copy(x.periods); })
        .def_property_readonly("solutions", [](const DispersionCurve& x) { return py::tuple(py::cast(x.solutions)); })
        .def_property_readonly("phase_velocity", [](const DispersionCurve& x) {
            std::vector<double> values;
            for (const auto& s : x.solutions) values.push_back(s.phase_velocity());
            return array_copy(values);
        })
        .def_property_readonly("group_velocity", [](const DispersionCurve& x) -> py::object {
            if (x.solutions.empty() || !x.solutions.front().group_velocity()) return py::none();
            std::vector<double> values;
            for (const auto& s : x.solutions) values.push_back(s.group_velocity().value_or(missing_value));
            return array_copy(values);
        })
        .def_property_readonly("hv_ratio", [](const DispersionCurve& x) -> py::object {
            if (x.solutions.empty() || !x.solutions.front().hv_ratio()) return py::none();
            std::vector<double> values;
            for (const auto& s : x.solutions) values.push_back(s.hv_ratio().value_or(missing_value));
            return array_copy(values);
        });
    py::class_<Parameter>(m, "Parameter", "One derivative coordinate and its physical unit.")
        .def("__repr__", [](const Parameter& x) {
            return py::str("Parameter(entity={!r}, index={}, name={!r}, unit={!r})").format(
                x.entity, x.index, x.name, x.unit);
        })
        .def_readonly("name", &Parameter::name).def_readonly("entity", &Parameter::entity)
        .def_readonly("unit", &Parameter::unit).def_readonly("index", &Parameter::index)
        .def_readonly("active", &Parameter::active);
    py::class_<DerivativeResult>(m, "DerivativeResult", "Gradients and optional Hessian with a labelled parameter axis.")
        .def("__repr__", [](const DerivativeResult& x) {
            return py::str("DerivativeResult(basis={!r}, parameters={}, hessian_shape=({}, {}))").format(
                x.basis, x.parameters.size(), x.rows, x.cols);
        })
        .def_readonly("basis", &DerivativeResult::basis)
        .def_property_readonly("parameters", [](const DerivativeResult& x) { return py::tuple(py::cast(x.parameters)); })
        .def_property_readonly("gradients", &gradients_copy)
        .def_property_readonly("gradient", [](const DerivativeResult& x) -> py::object {
            auto it = x.gradients.find("phase_velocity");
            return it == x.gradients.end() ? py::object(py::none()) : py::object(array_copy(it->second));
        })
        .def_property_readonly("hessian", &hessian_copy)
        .def_readonly("diagnostics", &DerivativeResult::diagnostics);
    py::class_<Eigenfunctions>(m, "Eigenfunctions", "Sampled eigenfunction components and depths in km.")
        .def("__repr__", [](const Eigenfunctions& x) {
            return py::str("Eigenfunctions(samples={}, components={})").format(
                x.depth.size(), x.components.size());
        })
        .def_property_readonly("depth", [](const Eigenfunctions& x) { return array_copy(x.depth); })
        .def_property_readonly("is_fluid", [](const Eigenfunctions& x) { return array_copy(x.is_fluid); })
        .def_property_readonly("components", [](const Eigenfunctions& x) {
            py::dict result;
            for (const auto& entry : x.components) result[py::str(entry.first)] = array_copy(entry.second);
            return result;
        })
        .def_readonly("diagnostics", &Eigenfunctions::diagnostics);
    py::class_<EnergyIntegrals>(m, "EnergyIntegrals", "Mode energy integrals and velocities in km/s.")
        .def("__repr__", [](const EnergyIntegrals& x) {
            return py::str("EnergyIntegrals(phase_velocity={}, group_velocity={})").format(
                x.phase_velocity, x.group_velocity);
        })
        .def_readonly("I1", &EnergyIntegrals::I1).def_readonly("I2", &EnergyIntegrals::I2)
        .def_readonly("I3", &EnergyIntegrals::I3)
        .def_readonly("phase_velocity", &EnergyIntegrals::phase_velocity)
        .def_readonly("group_velocity", &EnergyIntegrals::group_velocity)
        .def_readonly("diagnostics", &EnergyIntegrals::diagnostics);
    py::class_<FrequencyCurvature>(m, "FrequencyCurvature", "Group velocity and angular-frequency derivatives.")
        .def("__repr__", [](const FrequencyCurvature& x) {
            return py::str("FrequencyCurvature(phase_velocity={}, group_velocity={})").format(
                x.phase_velocity, x.group_velocity);
        })
        .def_readonly("phase_velocity", &FrequencyCurvature::phase_velocity)
        .def_readonly("group_velocity", &FrequencyCurvature::group_velocity)
        .def_readonly("group_velocity_omega_derivative", &FrequencyCurvature::group_velocity_omega_derivative)
        .def_readonly("wavenumber_omega_second_derivative", &FrequencyCurvature::wavenumber_omega_second_derivative)
        .def_readonly("diagnostics", &FrequencyCurvature::diagnostics);
    py::class_<Capability>(m, "Capability", "Supported operation, derivative basis and numerical method.")
        .def("__repr__", [](const Capability& x) {
            return py::str("Capability(operation={!r}, basis={!r}, method={!r}, supported={})").format(
                x.operation, x.basis, x.method, x.supported);
        })
        .def_readonly("operation", &Capability::operation)
        .def_readonly("basis", &Capability::basis).def_readonly("method", &Capability::method)
        .def_readonly("reason", &Capability::reason).def_readonly("supported", &Capability::supported);
    py::class_<GravityCorrection>(m, "GravityCorrection", "First-order velocity corrections in km/s for the selected region.")
        .def("__repr__", [](const GravityCorrection& x) {
            return py::str("GravityCorrection(region={!r}, delta_c={}, delta_u={})").format(
                x.region, x.delta_c, x.delta_u);
        })
        .def_readonly("phase_velocity", &GravityCorrection::phase_velocity)
        .def_readonly("group_velocity", &GravityCorrection::group_velocity)
        .def_readonly("delta_c", &GravityCorrection::delta_c)
        .def_readonly("delta_u", &GravityCorrection::delta_u)
        .def_readonly("omega_delta_c_omega_derivative", &GravityCorrection::omega_delta_c_omega_derivative)
        .def_readonly("region", &GravityCorrection::region)
        .def_readonly("diagnostics", &GravityCorrection::diagnostics);
    py::class_<GravityPhaseCorrection>(m, "GravityPhaseCorrection",
            "First-order phase shift in km/s and integrated gravity coefficients in seconds.")
        .def("__repr__", [](const GravityPhaseCorrection& x) {
            return py::str("GravityPhaseCorrection(region={!r}, delta_c={}, layers={})").format(
                x.region, x.delta_c, x.layer_coefficients.size());
        })
        .def_readonly("phase_velocity", &GravityPhaseCorrection::phase_velocity)
        .def_readonly("group_velocity", &GravityPhaseCorrection::group_velocity)
        .def_property_readonly("layer_coefficients", [](const GravityPhaseCorrection& x) {
            return array_copy(x.layer_coefficients);
        }, "Integrated coefficients in seconds, one per finite input layer from the surface down.")
        .def_readonly("fluid_coefficient", &GravityPhaseCorrection::fluid_coefficient)
        .def_readonly("solid_layers_coefficient", &GravityPhaseCorrection::solid_layers_coefficient)
        .def_readonly("halfspace_coefficient", &GravityPhaseCorrection::halfspace_coefficient)
        .def_readonly("solid_coefficient", &GravityPhaseCorrection::solid_coefficient)
        .def_readonly("total_coefficient", &GravityPhaseCorrection::total_coefficient)
        .def_readonly("gravity", &GravityPhaseCorrection::gravity)
        .def_readonly("region", &GravityPhaseCorrection::region)
        .def_readonly("delta_c", &GravityPhaseCorrection::delta_c)
        .def_readonly("diagnostics", &GravityPhaseCorrection::diagnostics);
    m.def("create_isotropic_parameters", &create_isotropic_parameters, py::arg("vs"), py::arg("vp"), py::arg("rho"),
        "Create an isotropic material from Vs, Vp (km/s) and density (g/cm³).");
    m.def("create_model", [](const std::vector<double>& depths,const std::string& kind,
        const py::dict& fields,const std::optional<std::string>& interpolation,
        const Geometry& geometry,const std::string& name) {
        MaterialArrays p;
        for(auto entry:fields) {
            const auto key=py::cast<std::string>(entry.first);
#define D26_ARRAY(field) if(key==#field) {p.field=py::cast<std::vector<double>>(entry.second);continue;}
            D26_ARRAY(vs) D26_ARRAY(vp) D26_ARRAY(rho)
            D26_ARRAY(vph) D26_ARRAY(vpv) D26_ARRAY(vsh) D26_ARRAY(vsv) D26_ARRAY(eta)
            D26_ARRAY(A) D26_ARRAY(C) D26_ARRAY(F) D26_ARRAY(L) D26_ARRAY(N)
#undef D26_ARRAY
            throw py::type_error("Unknown material array: "+key);
        }
        return create_model(depths,kind,p,interpolation,geometry,name);
    },py::arg("depths"),py::arg("kind"),py::arg("fields"),py::arg("interpolation"),
        py::arg("geometry"),py::arg("name"));
    m.def("create_fluid_parameters", &create_fluid_parameters, py::arg("vp"), py::arg("rho"),
        "Create a fluid material from Vp (km/s) and density (g/cm³).");
    m.def("create_velocity_vti_parameters", &create_velocity_vti_parameters,
        py::arg("rho"), py::arg("vph"), py::arg("vpv"), py::arg("vsh"), py::arg("vsv"), py::arg("eta"),
        "Create a VTI material from density (g/cm³), Vph, Vpv, Vsh, Vsv (km/s) and dimensionless eta.");
    m.def("create_layer_cake_model", &create_layer_cake_model, py::arg("layers"), py::arg("thicknesses"),
        py::arg("halfspace"), py::arg("geometry") = Geometry{}, py::arg("name") = "");
    m.def("create_pancake_model", &create_pancake_model, py::arg("layers"), py::arg("thicknesses"),
        py::arg("halfspace"), py::arg("geometry") = Geometry{}, py::arg("name") = "", "Deprecated alias. Use create_layer_cake_model; preserves kind=pancake.");
    m.def("create_grid_model", &create_grid_model, py::arg("depths"), py::arg("materials"),
        py::arg("interpolation"), py::arg("geometry") = Geometry{}, py::arg("name") = "");
    py::class_<DispersionContext>(m, "DispersionContext", "Reusable scratch space for dispersion calculations.")
        .def("__repr__", [](const DispersionContext&) { return "DispersionContext()"; });
    m.def("create_dispersion_context",&create_dispersion_context, "Allocate reusable scratch space for one worker.");
    // Keep the existing conversion path when no context is supplied.
    m.def("compute_dispersion", py::overload_cast<const Model&,double,const std::string&,
        int,const std::vector<std::string>&,const Options&>(&compute_dispersion),
        py::arg("model"),py::arg("period"),py::arg("wave")="Rayleigh",py::arg("mode")=0,
        py::arg("outputs")=std::vector<std::string>{"phase_velocity"},py::arg("options")=Options{},
        py::call_guard<py::gil_scoped_release>());
    m.def("compute_dispersion_curve", py::overload_cast<const Model&,const std::vector<double>&,
        const std::string&,int,const std::vector<std::string>&,const Options&>(&compute_dispersion_curve),
        py::arg("model"),py::arg("periods"),py::arg("wave")="Rayleigh",py::arg("mode")=0,
        py::arg("outputs")=std::vector<std::string>{"phase_velocity"},py::arg("options")=Options{},
        py::call_guard<py::gil_scoped_release>());
    m.def("compute_dispersion", [](const Model& model,double period,const std::string& wave,
        int mode,const std::vector<std::string>& outputs,const Options& options,DispersionContext* context) {
        return context ? compute_dispersion(model,period,wave,mode,outputs,options,*context)
                       : compute_dispersion(model,period,wave,mode,outputs,options);
    },py::arg("model"),py::arg("period"),py::arg("wave")="Rayleigh",py::arg("mode")=0,
        py::arg("outputs")=std::vector<std::string>{"phase_velocity"},py::arg("options")=Options{},
        py::arg("context")=nullptr,py::call_guard<py::gil_scoped_release>());
    m.def("compute_dispersion_curve", [](const Model& model,const std::vector<double>& periods,
        const std::string& wave,int mode,const std::vector<std::string>& outputs,
        const Options& options,DispersionContext* context) {
        return context ? compute_dispersion_curve(model,periods,wave,mode,outputs,options,*context)
                       : compute_dispersion_curve(model,periods,wave,mode,outputs,options);
    },py::arg("model"),py::arg("periods"),py::arg("wave")="Rayleigh",py::arg("mode")=0,
        py::arg("outputs")=std::vector<std::string>{"phase_velocity"},py::arg("options")=Options{},
        py::arg("context")=nullptr,py::call_guard<py::gil_scoped_release>());
    m.def("compute_kernels", &compute_kernels, py::arg("solution"), py::arg("basis"),
        py::arg("outputs") = std::vector<std::string>{"phase_velocity"}, py::arg("options") = Options{},
        py::call_guard<py::gil_scoped_release>());
    m.def("compute_hessian", &compute_hessian, py::arg("solution"), py::arg("basis"),
        py::arg("options") = Options{}, py::call_guard<py::gil_scoped_release>());
    m.def("compute_hessian_reduced", [](const ModeSolution& s,
            py::array_t<double, py::array::forcecast> projection, const Options& options) {
        if (projection.ndim() != 2) throw py::value_error("projection must be a 2D stiffness-axis by reduced-axis matrix");
        auto p = projection.unchecked<2>();
        std::vector<double> values(p.shape(0) * p.shape(1));
        for (py::ssize_t j = 0; j < p.shape(1); ++j)
            for (py::ssize_t i = 0; i < p.shape(0); ++i) values[i + p.shape(0) * j] = p(i, j);
        py::gil_scoped_release release;
        return compute_hessian_reduced(s, values, static_cast<int>(p.shape(1)), options);
    }, py::arg("solution"), py::arg("projection"), py::arg("options") = Options{});
    m.def("compute_interface_kernels", &compute_interface_kernels, py::arg("solution"),
        py::arg("options") = Options{}, py::call_guard<py::gil_scoped_release>());
    m.def("compute_interface_hessian_row", &compute_interface_hessian_row, py::arg("solution"),
        py::arg("interface_index"), py::arg("basis"), py::arg("options") = Options{},
        py::call_guard<py::gil_scoped_release>());
    m.def("compute_eigenfunctions", &compute_eigenfunctions, py::arg("solution"),
        py::arg("num_sub_layers") = 10, py::call_guard<py::gil_scoped_release>());
    m.def("compute_energy_integrals", &compute_energy_integrals, py::arg("solution"),
        py::arg("options") = Options{}, py::call_guard<py::gil_scoped_release>());
    m.def("compute_frequency_curvature", &compute_frequency_curvature, py::arg("solution"),
        py::arg("options") = Options{}, py::call_guard<py::gil_scoped_release>());
    m.def("earth_flattening_transformation", [](const Model& model, const std::optional<std::string>& wave) {
        return wave ? earth_flattening_transformation(model, detail::wave_name(*wave))
                    : earth_flattening_transformation(model);
    }, py::arg("model"), py::arg("wave") = std::nullopt);
    m.def("apply_cps_spherical_correction", py::overload_cast<const ModeSolution&>(&apply_cps_spherical_correction));
    m.def("apply_cps_spherical_correction", py::overload_cast<const DispersionCurve&>(&apply_cps_spherical_correction));
    m.def("compute_gravity_correction", &compute_gravity_correction, py::arg("solution"),
        py::arg("gravity") = 9.80665e-3, py::arg("region") = "solid", py::arg("num_sub_layers") = 40,
        py::arg("domega_relative") = 5e-3, py::call_guard<py::gil_scoped_release>());
    m.def("compute_gravity_phase_correction", &compute_gravity_phase_correction,
        py::arg("solution"), py::arg("gravity") = 9.80665e-3, py::arg("region") = "solid",
        py::call_guard<py::gil_scoped_release>());
    m.def("compute_dispersion_cowling_rayleigh", &compute_dispersion_cowling_rayleigh,
        py::arg("model"), py::arg("period"), py::arg("reference_mode") = 0,
        py::arg("gravity") = 9.80665e-3, py::arg("region") = "solid",
        py::call_guard<py::gil_scoped_release>());
    m.def("apply_mineos_physical_dispersion", &apply_mineos_physical_dispersion,
        py::arg("reference_model"), py::arg("qkappa"), py::arg("qmu"),
        py::arg("reference_period"), py::arg("period"));
    m.def("get_capabilities", &get_capabilities, py::arg("model"), py::arg("wave") = "Rayleigh");
}
}}} // namespace disper26::api::python
