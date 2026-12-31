#include "../src/api_impl.hpp"
#include <iostream>

static void check_local_bed_tracking() {
    namespace api = disper26::api;
    const auto model = api::create_layer_cake_model(
        {api::create_fluid_parameters(1.5,1.03),
         api::create_isotropic_parameters(.65,2.,1.9),
         api::create_isotropic_parameters(3.2,5.8,2.7)},
        {3.,.8,12.}, api::create_isotropic_parameters(4.5,8.,3.3));
    const auto bed = api::detail::mesh(model,0);
    // Four acoustic transit times for the whole ocean, including when
    // that same water is represented by multiple identical layers.
    // Use exactly representable water properties for the one-ulp test.
    auto single = bed;
    single.layers.front() = createIsotropicParameters(0.,1.5,1.);
    auto split = single;
    split.layers.insert(split.layers.begin(),single.layers.front());
    split.thicknesses[0] = 2.;
    split.thicknesses.insert(split.thicknesses.begin(),1.);
    for (int n : {1,2}) {
        const auto& mesh = n == 1 ? single : split;
        if (api::detail::use_fixed_bed_scale(mesh,n,std::nextafter(8.,0.)) ||
            !api::detail::use_fixed_bed_scale(mesh,n,8.))
            throw std::runtime_error("Acoustic interpolation used the wrong depth or period");
    }
    // The first interval misses the root. Only the widened interval's
    // endpoints may set the interpolation scale. Neither needs a second sweep.
    std::vector<double> trials;
    auto scaled = [&](double x) {
        trials.push_back(x);
        const double scale = x == 1. ? 4. : 2.;
        return BedBrentSample{(x - 1.875)/scale, {scale}};
    };
    double bed_residual = api::missing_value;
    const auto expanded = try_phase_velocity_root_bracket(
        scaled,1.5,.5,2.5,.125,.5,1.e-12,0.,&bed_residual,kAdaptiveResidualLimit);
    if (!expanded || *expanded != 1.875 || bed_residual != 0. ||
        trials != std::vector<double>{1.375,1.625,1.,2.,1.875})
        throw std::runtime_error("Widened seabed bracket lost its endpoint samples");

    // Replay fixed predictions independently of rounding at earlier periods.
    // Both reference speeds come from a 95-digit boundary determinant.
    const api::Options options;
    auto checked = [&](double period, double predicted, double reference) {
        api::detail::DispersionTracking tracking;
        tracking.initial_period = false;
        tracking.histories[0].periods = {period + .25};
        tracking.histories[0].roots = {predicted};
        api::Diagnostics diagnostics;
        const auto before = disper26_stats::dispersion_evals_double;
        const auto c = tracking.root(bed,period,WaveType::Rayleigh,0,options,predicted,{},diagnostics);
        const auto calls = disper26_stats::dispersion_evals_double - before;
        if (!(std::abs(c-reference) <= options.root_tolerance) ||
            diagnostics.mode_count_evaluations != 2 || diagnostics.fallback_count ||
            !diagnostics.level_mode_verified.at(0))
            throw std::runtime_error("Seabed refinement lost its verified local root");
        return calls;
    };
    checked(8.25, 2.357635601487189, 2.3578709661875383);

    // Compare against direct R interpolation with the same probe and bracket.
    // A majority over nearby predictions avoids fixing a compiler-specific
    // iteration count. The verified search also evaluates two certificate ends.
    constexpr double period = 50., reference = 4.012577660298476;
    const double upper = api::detail::tracking_speed_cap(bed,WaveType::Rayleigh);
    const double tol = 4.*std::numeric_limits<double>::epsilon()*upper;
    auto secular = [&](double c) {
        return calculateDispersionPhaseValueDouble(bed.layers,bed.thicknesses,
            bed.halfspace,2*M_PI/period,c,WaveType::Rayleigh);
    };
    constexpr int offsets = 6;
    int savings = 0;
    for (int i = -offsets; i <= offsets; ++i) {
        const double predicted = reference*(1. + i*.0003);
        const auto before = disper26_stats::dispersion_evals_double;
        const auto raw = try_phase_velocity_root_bracket(secular,predicted,
            .05,upper,.01,.04,tol,0.,nullptr,kAdaptiveResidualLimit);
        const auto calls = disper26_stats::dispersion_evals_double - before;
        if (!raw || !(std::abs(*raw-reference) <= options.root_tolerance))
            throw std::runtime_error("Scalar seabed comparison lost its local root");
        if (checked(period,predicted,reference) < calls + 2) ++savings;
    }
    if (savings <= offsets)
        throw std::runtime_error("Fixed seabed scale did not reduce propagation work");
}

static void check_strict_history(const VelocityGridRefinement& bed, double previous) {
    namespace api=disper26::api;
    api::detail::DispersionTracking seed;
    seed.initial_period=false;
    seed.histories[0].periods={2.98};
    seed.histories[0].roots={previous};
    seed.histories[0].previous_prediction_error=0.;
    // Select a rejected local candidate without fixing Brent's last bit.
    for(int i=2997500;i<=2998700;i+=5) {
        const double t=i*1.e-6, omega=2*M_PI/t;
        api::Options o;
        o.predictor="history";
        o.method="continuation";
        o.verify_mode=false;
        api::Diagnostics d;
        auto q=seed;
        const auto solve=[&] {return q.root(bed,t,WaveType::Rayleigh,0,o,previous,{},d);};
        if(!api::detail::strict_bed_error(bed,omega,solve())) continue;
        q=seed;
        d={};
        o.strict=true;
        try {
            solve();
            throw std::runtime_error("Unchecked continuation kept a rejected strict root");
        } catch(const api::Error& e) {
            if(e.code!="not_converged" || d.mode_count_evaluations || d.fallback_count ||
               q.histories[0].roots!=seed.histories[0].roots ||
               q.histories[0].periods!=seed.histories[0].periods)
                throw std::runtime_error("Strict rejection changed history or counted modes");
        }
        q=seed;
        d={};
        o.method="continuation_recover";
        try {
            const auto root=solve();
            if(api::detail::strict_bed_error(bed,omega,root) ||
               d.fallback_count!=1 || d.fallback_reasons.at(0)!="local_bracket_or_residual" ||
               !d.mode_count_evaluations || !d.level_mode_verified.at(0) ||
               q.histories[0].roots!=std::vector<double>{previous,root})
                throw std::runtime_error("Strict recovery saved an unchecked root");
            return;
        } catch(const api::Error& e) {
            if(e.code!="not_converged" || q.histories[0].roots!=seed.histories[0].roots)
                throw;
        }
    }
    throw std::runtime_error("No strict history recovery near the displacement node");
}

int main() {
    check_local_bed_tracking();
    // A good continuation prediction should not scan the whole old window.
    // A wider bracket must still reject two observable neighbouring roots.
    int evaluations=0;
    auto linear=[&](double c){++evaluations;return c-3.;};
    const auto local=try_predicted_phase_velocity_root(linear,3.,0.,
        2.,4.,.03,1.e-12);
    if(!local || std::abs(*local-3.)>1.e-12 || evaluations>=8)
        throw std::runtime_error("Accurate prediction did not use direct Brent bracket");
    auto pair=[](double c){return (c-2.997)*(c-3.003);};
    if(try_predicted_phase_velocity_root(pair,3.,.001,2.,4.,.03,1.e-12))
        throw std::runtime_error("Wide predicted bracket hid neighbouring roots");
    // Residual metadata must preserve roots/evaluation counts for direct
    // Brent, scanned roots, exact endpoints, and rejected poles/multiple roots.
    for(double previous_error : {0.0,0.001}) {
        evaluations=0;
        const auto before=try_predicted_phase_velocity_root(linear,2.9995,previous_error,
            2.,4.,.03,1.e-12);
        const int calls=evaluations;
        double residual=123.;evaluations=0;
        const auto after=try_predicted_phase_velocity_root(linear,2.9995,previous_error,
            2.,4.,.03,1.e-12,&residual);
        if(before!=after || !after || evaluations!=calls || residual!=*after-3.)
            throw std::runtime_error("Cached local residual changed roots or evaluation count");
    }
    double rejected_residual=123.;
    if(try_predicted_phase_velocity_root(pair,3.,.001,2.,4.,.03,1.e-12,&rejected_residual) ||
       !std::isnan(rejected_residual))
        throw std::runtime_error("Multiple-root rejection retained a stale residual");
    auto pole=[](double c){return 1.0/(c-3.001);};
    if(try_phase_velocity_root_bracket(pole,3.,2.,4.,.01,.03,1.e-12,0.,&rejected_residual) ||
       !std::isnan(rejected_residual))
        throw std::runtime_error("Pole accepted as a cached root");
    std::vector<double> residuals={123.};
    auto quadratic=[](double x){return (x-1.1)*(x-2.0);};
    const auto roots=searchRoots(quadratic,0.5,2.0,0.25,1.e-12,&residuals);
    if(roots.size()!=2 || residuals.size()!=roots.size() || roots.back()!=2.)
        throw std::runtime_error("Scan residuals lost the exact endpoint");
    for(size_t i=0;i<roots.size();++i)
        if(residuals[i]!=quadratic(roots[i]))
            throw std::runtime_error("Scan residual does not belong to its root");
    namespace api=disper26::api;
    {
        // Exercise the failure-only certificate without relying on a specific
        // compiler's rounding of a nearly trapped physical mode.
        const ModeOrderResidualFailure bracket("test", 1., 2., -1., 1.);
        const auto f=[](double c){return c<1.4 ? -1. : 1.;};
        const auto n=[](double c){return c<1.4 ? 2 : 3;};
        auto check=[&](auto secular, auto count, double tol=1.e-12) {
            return api::detail::refine_bed_interval(bracket,2,3.,tol,secular,count);
        };
        const auto result=check(f,n);
        if(!result || n(result->lo)!=2 || n(result->hi)!=3 ||
           result->hi-result->lo>1.e-12)
            throw std::runtime_error("Lost the jointly isolated velocity interval");
        const auto above=[](double c){return c>1.5 ? 3 : 2;};
        const auto offset=check([](double c){return c<1.5 ? -1. : 1.;},above);
        if(!offset || !(offset->lo<1.5 && 1.5<offset->hi) ||
           !check([](double c){return c-1.5;},above))
            throw std::runtime_error("Lost a crossing at a rounded midpoint");
        if(check(f,[](double c){return c<1.6 ? 2 : 3;}) ||
           check(f,[](double c){return c<1.4 ? 2 : 4;}) ||
           check(f,[](double){return -1;}) ||
           check([](double){return 0.;},above) ||
           check([](double){return api::missing_value;},n) ||
           check(f,n,1.e-20) ||
           api::detail::refine_bed_interval(bracket,2,1.5,1.e-12,f,n))
            throw std::runtime_error("Accepted an unresolved velocity interval");
        if(!api::detail::stable_bed_group(-1.,-1.-1.e-12) ||
           api::detail::stable_bed_group(1.,1.1) ||
           api::detail::stable_bed_group(api::missing_value,1.))
            throw std::runtime_error("Wrong signed group velocity stability decision");
    }
    const auto low=api::create_isotropic_parameters(3.,5.2,2.5);
    const auto high=api::create_isotropic_parameters(4.5,8.,3.3);
    const auto model=api::create_layer_cake_model({low},{60.},high);
    const auto first=api::compute_dispersion(model,8.,"Rayleigh",1);
    auto data=api::Access::solution(first);
    {
        // A small, fixed offset from the reference root near the node
        // separates the two limits without depending on Brent's last ulp.
        const auto water=api::create_fluid_parameters(1.5,1.03);
        const auto silt=api::create_isotropic_parameters(1.,2.,1.9);
        const auto crust=api::create_isotropic_parameters(3.2,5.8,2.7);
        const auto wet=api::create_layer_cake_model({water,silt,crust},{.1,1.,12.},high);
        const auto bed=api::detail::mesh(wet,0);
        const double w=2*M_PI/2.998151, c=2.294738736848585+5.e-14;
        const double value=calculateDispersionPhaseValueDouble(
            bed.layers,bed.thicknesses,bed.halfspace,w,c,WaveType::Rayleigh);
        if(!(std::abs(value)<=kAdaptiveResidualLimit))
            throw std::runtime_error("Expected a small weighted bed mismatch");
        const char* error=api::detail::strict_bed_error(bed,w,c);
        if(!error || std::string(error).find("Normal-only")==std::string::npos)
            throw std::runtime_error("Strict check accepted a large normal mismatch");
        // In the local bracket around a near-node root, both normal
        // components reverse and the solid norm collapses in the interior.
        auto sample = [&](double speed) {
            BedBrentSample point;
            point.residual = calculateRayleighDispersion<double,api::detail::real_rayleigh_layers>(
                bed.layers,bed.thicknesses,bed.halfspace,w,speed,NormalizationMode::None,
                nullptr,nullptr,nullptr,1,&point.scale)(I24);
            return point;
        };
        const auto left = sample(c-.0025*c), centre = sample(c), right = sample(c+.0025*c);
        if (!(left.residual*right.residual < 0. && centre.scale.solid > 0. &&
              centre.scale.solid < std::min(left.scale.solid,right.scale.solid)) ||
            left.scale.negative_w == right.scale.negative_w ||
            left.scale.negative_traction == right.scale.negative_traction)
            throw std::runtime_error("Lost the normal sign reversals near the seabed node");
        check_strict_history(bed,api::compute_dispersion(wet,2.98,"Rayleigh",0).phase_velocity());

        // Constants may have empty derivative vectors. Testing the tangent
        // must not resize them or ignore an independent stiffness seed.
        using AD=Eigen::AutoDiffScalar<Eigen::VectorXd>;
        PhysicalParameters<AD> p;
        p.c13.derivatives()=Eigen::VectorXd::Unit(3,1);
        if(disper26::psv::isotropic_tangent(p) || p.c44.derivatives().size() ||
           p.c11.derivatives().size() || p.c33.derivatives().size())
            throw std::runtime_error("Incorrect partial F seed");
        p.c33.derivatives()=p.c13.derivatives();
        if(disper26::psv::isotropic_tangent(p) || p.c11.derivatives().size())
            throw std::runtime_error("Incorrect partial C seed");
        p.c11.derivatives()=p.c33.derivatives();
        if(!disper26::psv::isotropic_tangent(p) || p.c44.derivatives().size())
            throw std::runtime_error("Isotropic tangent with constant L was lost");

        using Nested=Eigen::AutoDiffScalar<Eigen::Matrix<AD,Eigen::Dynamic,1>>;
        PhysicalParameters<Nested> nested;
        nested.c13.derivatives().resize(1);
        nested.c13.derivatives()[0].value()=0.;
        nested.c13.derivatives()[0].derivatives()=Eigen::VectorXd::Ones(1);
        if(disper26::psv::isotropic_tangent(nested))
            throw std::runtime_error("First-order test ignored a second F derivative");

        // An independent L perturbation breaks isotropy. The reference
        // differentiates exp(z*G) at L +/- 1e-20 GPa with 75 digits.
        auto rock=to_dual(bed.layers[2]);
        rock.c44.grad=1.;
        WaveVariables<autodiff::dual> wave;
        wave.omega=2*M_PI/10.;
        wave.k=wave.omega/.14;
        wave.z=-.2;
        const auto state=disper26::psv::SolidPropagation::state(rock,wave,true);
        const double slope=state(1,0).real().grad;
        if(!(std::abs(slope-(-.18164866487817677))<=1.e-12))
            throw std::runtime_error("Lost the crustal L derivative of the state propagator");
    }
    {
        auto stack=api::detail::mesh(model,0);
        auto eligible=[&] {return api::detail::can_check_bed_interval(data,stack);};
        if(eligible()) throw std::runtime_error("Bed check on a dry model");
        const auto water=api::detail::unpack(api::create_fluid_parameters(1.5,1.03));
        stack.layers.insert(stack.layers.begin(),water);
        stack.thicknesses.insert(stack.thicknesses.begin(),1.);
        if(!eligible()) throw std::runtime_error("Uniform acoustic ocean not recognized");
        using disper26::psv::fluid::acoustic_secular;
        if(std::isfinite(acoustic_secular(stack.layers,stack.thicknesses,1,2.,1.,0.,0.,1.)))
            throw std::runtime_error("Horizontal motion alone certified a vanished normal state");
        std::vector<double> scales;
        size_t index=0;
        const double recorded=acoustic_secular(stack.layers,stack.thicknesses,1,
                                               2.,1.,.2,1.,1.,&scales);
        const double replayed=acoustic_secular(stack.layers,stack.thicknesses,1,
                                               2.,1.,.2,1.,2.,&scales,&index);
        if(!std::isfinite(recorded) || recorded!=replayed || index!=1 || scales.size()!=1)
            throw std::runtime_error("Bed scale was not held fixed on replay");
        for(double horizontal : {1.e180,std::numeric_limits<double>::quiet_NaN()}) {
            const auto bad=acoustic_secular(stack.layers,stack.thicknesses,1,
                                           2.,1.,.2,1.,horizontal,&scales);
            if(std::isfinite(bad) || scales.size()!=1)
                throw std::runtime_error("Invalid bed scale entered the saved factors");
        }
        stack.layers.front().gravity=.0098;
        if(eligible()) throw std::runtime_error("Bed check on a gravity model");
        stack.layers.front()=water;
        stack.layers.insert(stack.layers.begin(),water);
        stack.thicknesses.insert(stack.thicknesses.begin(),1.);
        stack.layers.front().rho=1.;
        if(eligible()) throw std::runtime_error("Bed check on a stratified ocean");
        stack.layers.front()=water;
        data.options.verify="none";
        if(eligible()) throw std::runtime_error("Bed check without mode verification");
        data.options.verify.reset();
    }
    data.mode=0; // Deliberately label an adjacent-mode root with the wrong index.
    data.diagnostics.mode_verified=false;
    data.trace_cache=std::make_shared<api::RootTraceCache>();
    const auto mislabeled=api::Access::solution(data);
    bool rejected=false;
    try { api::compute_kernels(mislabeled,"isotropic"); }
    catch(const api::Error& e) { rejected=e.code=="mode_mismatch"; }
    if(!rejected || mislabeled.phase_velocity()!=first.phase_velocity())
        throw std::runtime_error("Wrong-mode derivative was accepted or stored root was changed");
    if(data.trace_cache->mode_verified)
        throw std::runtime_error("Failed verification was cached as success");
    std::cout << "Wrong branch rejected before derivatives; saved root unchanged\n";

    // Seed a checked predictor with the *wrong* branch. A converged secular
    // root is not sufficient: the local integer certificate must reject it.
    const auto mesh=api::detail::mesh(model,0);
    const auto fundamental=api::compute_dispersion(model,8.,"Rayleigh",0);
    api::Options options;
    options.predictor="history";
    for (bool wrong : {false,true}) {
        api::detail::DispersionTracking tracking;
        const double seed=wrong?first.phase_velocity():fundamental.phase_velocity();
        tracking.histories[0].periods.push_back(7.99);
        tracking.histories[0].roots.push_back(seed);
        api::Diagnostics diagnostics;
        const double root=tracking.root(mesh,8.,WaveType::Rayleigh,0,
                                        options,seed,{},diagnostics);
        if(std::abs(root-fundamental.phase_velocity()) >
           1.e-11+1.e-9*std::abs(fundamental.phase_velocity()))
            throw std::runtime_error("Checked predictor selected the wrong mode");
        if(diagnostics.level_mode_verified != std::vector<bool>{true})
            throw std::runtime_error("Recovered root lost its mode certificate");
        if(wrong) {
            if(diagnostics.fallback_count!=1 || diagnostics.mode_count_evaluations<=2 ||
               diagnostics.fallback_reasons!=std::vector<std::string>{"local_mode_certificate"})
                throw std::runtime_error("Wrong-mode candidate did not fall back to count search");
        } else if(diagnostics.fallback_count!=0 || diagnostics.mode_count_evaluations!=2) {
            throw std::runtime_error("Correct candidate did not use two endpoint counts");
        }
    }
    std::cout << "Correct predictor certified; wrong-mode predictor recovered through count search\n";
    // Unchecked initial selection follows c_guess even with a wrong mode label.
    api::Options fast_options;
    fast_options.method="continuation";
    fast_options.c_guess=first.phase_velocity();
    const auto fast=api::compute_dispersion(model,8.,"Rayleigh",0,
                                            {"phase_velocity"},fast_options);
    if(fast.diagnostics().mode_count_evaluations!=0 || fast.diagnostics().mode_verified ||
       api::compute_mode_count(fast)!=1 || fast.mode()!=0)
        throw std::runtime_error("Explicit counting altered unchecked selection or diagnostics");
    // Metadata requested through adaptive/legacy scans must agree with a
    // fresh residual, including the legacy no-root return of the initial guess.
    for(const auto& history : std::vector<std::vector<double>>{{},
            {fundamental.phase_velocity()},
            {fundamental.phase_velocity(),fundamental.phase_velocity()}}) {
        for(double window : {0.0,0.01}) {
            double residual=123.;
            const auto before=disper26_stats::dispersion_evals_double;
            const double a=find_dispersion_root_adaptive(mesh.layers,mesh.thicknesses,
                mesh.halfspace,2*M_PI/8.,fundamental.phase_velocity(),WaveType::Rayleigh,
                1.e-12,history,window);
            const auto calls=disper26_stats::dispersion_evals_double-before;
            const auto start=disper26_stats::dispersion_evals_double;
            const double b=find_dispersion_root_adaptive(mesh.layers,mesh.thicknesses,
                mesh.halfspace,2*M_PI/8.,fundamental.phase_velocity(),WaveType::Rayleigh,
                1.e-12,history,window,api::missing_value,&residual);
            if(a!=b || disper26_stats::dispersion_evals_double-start!=calls ||
               residual!=calculateDispersionPhaseValueDouble(mesh.layers,mesh.thicknesses,
                   mesh.halfspace,2*M_PI/8.,b,WaveType::Rayleigh))
                throw std::runtime_error("Adaptive residual reuse changed root or evaluation count");
        }
    }
    double fallback_residual=123.;
    const double fallback=find_dispersion_root_near_by_scan(mesh.layers,mesh.thicknesses,
        mesh.halfspace,2*M_PI/8.,2.0,WaveType::Rayleigh,1.e-12,&fallback_residual);
    if(fallback!=2.0 || fallback_residual!=calculateDispersionPhaseValueDouble(
            mesh.layers,mesh.thicknesses,mesh.halfspace,2*M_PI/8.,fallback,WaveType::Rayleigh))
        throw std::runtime_error("No-root fallback lost its residual check");
    std::cout << "Unchecked initial root retained; explicit single count returns actual label\n";
    // Inject a jump after a genuinely certified first point. Endpoint recovery
    // must repair the intervening wrong value, not merely the last root.
    const std::vector<double> segment={7.98,7.99,8.};
    std::map<double,api::ModeSolution> corrupted;
    for(size_t i=0;i<segment.size();++i) {
        auto entry=api::Access::solution(api::compute_dispersion(model,segment[i],"Rayleigh",i?1:0));
        entry.mode=0;
        if(i) {
            entry.diagnostics.mode_verified=false;
            entry.diagnostics.level_mode_verified={false};
            entry.trace_cache=std::make_shared<api::RootTraceCache>();
        }
        corrupted.emplace(segment[i],api::Access::solution(std::move(entry)));
    }
    auto refiner=[&](int)->const VelocityGridRefinement& {return mesh;};
    for(const std::string response:{"fallback","error","missing"}) {
        auto repaired=corrupted;
        api::Options endpoint_options;
        endpoint_options.verify="endpoints";endpoint_options.on_violation=response;
        bool failed=false;
        try {
            api::detail::finish_tracking_segment(api::detail::PreparedModel(model,"Rayleigh"),
                "Rayleigh",0,{"phase_velocity"},
                endpoint_options,refiner,nullptr,repaired,segment);
        } catch(const api::Error& e) {
            failed=e.code=="tracking_violation";
        }
        if(failed!=(response=="error")) throw std::runtime_error("Endpoint error policy differs");
        if(response=="error") continue;
        if(repaired.at(segment[0]).phase_velocity()!=corrupted.at(segment[0]).phase_velocity())
            throw std::runtime_error("Endpoint repair changed its certified anchor");
        for(size_t i=1;i<segment.size();++i) {
            const auto& solution=repaired.at(segment[i]);
            if(response=="missing") {
                if(!std::isnan(solution.phase_velocity()) || solution.diagnostics().mode_verified)
                    throw std::runtime_error("Endpoint missing policy retained a suspect value");
            } else {
                const double expected=api::compute_dispersion(model,segment[i]).phase_velocity();
                if(std::abs(solution.phase_velocity()-expected)>1e-9 || !solution.diagnostics().mode_verified)
                    throw std::runtime_error("Endpoint repair did not restore the whole segment");
            }
        }
        if(corrupted.at(segment[1]).phase_velocity()==repaired.at(segment[1]).phase_velocity())
            throw std::runtime_error("Injected wrong intermediate root was not replaced");
    }

    // Verify early Brent + narrow certificate handoff inside
    // find_dispersion_root_by_mode_order from a deliberately coarse guess:
    // the returned root must agree to < 1e-12 relative while using far fewer
    // mode-count evaluations than full bisection to count_bracket_tolerance
    // (5% offset needs ~11 expansion counts + 2 certificate counts = ~13,
    // compared to ~22 with full mode-count bisection).
    for (WaveType wave : {WaveType::Rayleigh, WaveType::Love}) {
        const std::string wave_name = (wave == WaveType::Rayleigh) ? "Rayleigh" : "Love";
        for (int branch : {0, 1}) {
            const double ref_c = api::compute_dispersion(model, 8.0, wave_name, branch).phase_velocity();
            int count_evals = 0;
            const double coarse_guess = std::min(4.4, ref_c * 1.05);
            const double got_c = find_dispersion_root_by_mode_order(
                mesh, 2.0 * M_PI / 8.0, wave, branch, 1.0e-9, coarse_guess, {}, &count_evals);
            if (!std::isfinite(got_c) || std::abs(got_c - ref_c) > 1.0e-12 * std::abs(ref_c)) {
                throw std::runtime_error("Early Brent handoff in mode-order search lost root accuracy");
            }
            if (count_evals < 3 || count_evals > 15) {
                throw std::runtime_error(
                    "Early Brent handoff did not certify with expected reduced mode counts (" +
                    std::to_string(count_evals) + ")");
            }
        }
    }
    std::cout << "Early Brent mode-order handoff certified within reduced mode counts\n";

    // Verify the ordinary input to the isolated analytical gravity test
    // here, where the mode search and group AD are available. A uniform
    // dry VTI halfspace is nondispersive. The reference is an independent
    // 85-digit root of the traction determinant.
    {
        auto hs = createIsotropicParameters(4.5, 8., 3.3);
        hs.c11 *= 1.08;
        hs.c13 *= .96;
        hs.c66 *= 1.06;
        const VelocityGridRefinement dry{{}, {}, hs};
        const double omega = 2.0 * M_PI / 100.0;
        constexpr double reference = 4.194347173061898;
        const double c = find_dispersion_root_by_mode_order(dry, omega, WaveType::Rayleigh,
            0, disper26::psv::coupled::brent_residual, 4., {});
        const double u = forward_group_velocity(dry.layers, dry.thicknesses, hs, omega, c, WaveType::Rayleigh);
        if (!(std::abs(c - reference) <= 1.e-12 * reference &&
              std::abs(u - reference) <= 1.e-9 * reference))
            throw std::runtime_error("Incorrect ordinary dry VTI halfspace reference");
    }

    // Regression for dense-overtone Level-1 refinement: a 60 km homogeneous
    // Love layer over a faster halfspace at T = 0.5 s places modes 12, 13, and
    // 14 ~0.0038 km/s apart.  Splitting the homogeneous layer at Level 1..4
    // must keep every raw level root and the final Romberg estimate on mode 13
    // (2.525043914349323 km/s) within relative 1e-12 rather than jumping to
    // mode 14 via two-root sign cancellation.
    {
        constexpr double kMode13Analytical = 2.525043914349323;
        const auto homog_layer = api::create_isotropic_parameters(2.5, 4.5, 2.5);
        const auto homog_grid = api::create_grid_model(
            {0.0, 60.0, 60.0},
            {homog_layer, homog_layer, high},
            "stiffness");
        for (double cg : {2.52635, 2.5264439}) {
            const auto rom = compute_dispersion_romberg_result_from_refiner(
                [&](int level) { return api::detail::mesh(homog_grid, level); },
                0.5, "Love", cg, 5, 1.0e-12, true, true);
            const auto& level_roots = rom.root_trace.phase_velocity_roots;
            if (level_roots.size() < 5) {
                throw std::runtime_error("Homogeneous Love Romberg trace generated fewer than 5 levels");
            }
            for (size_t lvl = 0; lvl <= 4; ++lvl) {
                if (!std::isfinite(level_roots[lvl]) ||
                    std::abs(level_roots[lvl] - kMode13Analytical) >
                        1.0e-12 * kMode13Analytical) {
                    throw std::runtime_error(
                        "Homogeneous Love Level-" + std::to_string(lvl) +
                        " root switched away from mode 13");
                }
            }
            if (!std::isfinite(rom.phase_velocity) ||
                std::abs(rom.phase_velocity - kMode13Analytical) >
                    1.0e-12 * kMode13Analytical) {
                throw std::runtime_error(
                    "Homogeneous Love final Romberg estimate diverged from mode 13");
            }
        }
    }

    // Regression for recounting saved Rayleigh roots on a fast surface cap
    // over an LVZ, solving steep trapped roots under a 3 km fast cap, and
    // preserving off-root exterior counts on a 20 m thin surface cap.
    {
        const auto cap_lvz = api::create_layer_cake_model(
            {api::create_isotropic_parameters(5.0, 9.0, 3.5),
             api::create_isotropic_parameters(2.0, 3.8, 2.3),
             api::create_isotropic_parameters(3.5, 6.2, 2.7)},
            {5.0, 15.0, 20.0},
            high);
        const auto cap_mesh = api::detail::mesh(cap_lvz, 0);
        for (auto [period_cap, target_mode] :
             std::vector<std::pair<double, int>>{{0.8, 16}, {0.8, 17}, {1.0, 7}}) {
            const double omega_cap = 2.0 * M_PI / period_cap;
            const auto sol = api::compute_dispersion(
                cap_lvz, period_cap, "Rayleigh", target_mode);
            if (!sol.diagnostics().mode_verified ||
                api::compute_mode_count(sol) != target_mode) {
                throw std::runtime_error(
                    "Saved cap-over-LVZ Rayleigh root failed exact-root mode recount");
            }
            const double c0 = sol.phase_velocity();
            const int below = calculateAdModeCount(
                cap_mesh.layers, cap_mesh.thicknesses, cap_mesh.halfspace,
                omega_cap, c0 - 1.0e-5, WaveType::Rayleigh);
            const int above = calculateAdModeCount(
                cap_mesh.layers, cap_mesh.thicknesses, cap_mesh.halfspace,
                omega_cap, c0 + 1.0e-5, WaveType::Rayleigh);
            if (below != target_mode || above != target_mode + 1) {
                throw std::runtime_error(
                    "Cap-over-LVZ Rayleigh surrounding counts do not bracket mode");
            }
        }

        // Subdividing the homogeneous 5 km fast cap into 0.0001 + 4.9999 km
        // must preserve saved-root recounting and surrounding +/-1e-5 counts,
        // and any 1-step secular sweeps during exact-root recounting must be
        // recorded in disper26_stats::dispersion_evals_*.
        const auto cap_split = api::create_layer_cake_model(
            {api::create_isotropic_parameters(5.0, 9.0, 3.5),
             api::create_isotropic_parameters(5.0, 9.0, 3.5),
             api::create_isotropic_parameters(2.0, 3.8, 2.3),
             api::create_isotropic_parameters(3.5, 6.2, 2.7)},
            {0.0001, 4.9999, 15.0, 20.0},
            high);
        const auto cap_split_mesh = api::detail::mesh(cap_split, 0);
        const auto sol_split = api::compute_dispersion(cap_split, 1.0, "Rayleigh", 7);
        if (!sol_split.diagnostics().mode_verified ||
            api::compute_mode_count(sol_split) != 7 ||
            calculateAdModeCount(cap_split_mesh.layers, cap_split_mesh.thicknesses,
                cap_split_mesh.halfspace, 2.0 * M_PI / 1.0,
                sol_split.phase_velocity() - 1.0e-5, WaveType::Rayleigh) != 7 ||
            calculateAdModeCount(cap_split_mesh.layers, cap_split_mesh.thicknesses,
                cap_split_mesh.halfspace, 2.0 * M_PI / 1.0,
                sol_split.phase_velocity() + 1.0e-5, WaveType::Rayleigh) != 8) {
            throw std::runtime_error(
                "Split homogeneous 5 km fast-cap Rayleigh mode 7 failed saved-root recount");
        }
        disper26_stats::reset_dispersion_evals();
        const int cnt_55 = calculateAdModeCount(
            cap_mesh.layers, cap_mesh.thicknesses, cap_mesh.halfspace,
            2.0 * M_PI / 1.0, 2.3884403887598555, WaveType::Rayleigh);
        if (cnt_55 != 7 ||
            disper26_stats::dispersion_evals_total != 2 ||
            disper26_stats::dispersion_evals_double != 2) {
            throw std::runtime_error(
                "Cap-over-LVZ surface secular check failed or omitted evaluation counts");
        }

        // Steep trapped mode 6 under a 3 km fast cap at T = 0.7 s must keep
        // its fixed-velocity residual within the 0.1 acceptance threshold, and
        // mode 2 at T = 1.5 s must report count 3 at a resolved +1e-10 speed.
        const auto cap3_lvz = api::create_layer_cake_model(
            {api::create_isotropic_parameters(5.0, 9.0, 3.5),
             api::create_isotropic_parameters(2.0, 3.8, 2.3),
             api::create_isotropic_parameters(3.5, 6.2, 2.7)},
            {3.0, 15.0, 20.0},
            high);
        const auto cap3_mesh = api::detail::mesh(cap3_lvz, 0);
        const double f_cap3 = calculateDispersionPhaseValueDouble(
            cap3_mesh.layers, cap3_mesh.thicknesses, cap3_mesh.halfspace,
            2.0 * M_PI / 0.7, 2.12099756553777, WaveType::Rayleigh);
        const auto sol_cap3 = api::compute_dispersion(cap3_lvz, 0.7, "Rayleigh", 6);
        if (!std::isfinite(f_cap3) || std::abs(f_cap3) >= 0.1 ||
            !sol_cap3.diagnostics().mode_verified ||
            std::abs(sol_cap3.phase_velocity() - 2.12099756553777) >
                1.0e-12 * 2.12099756553777 ||
            api::compute_mode_count(sol_cap3) != 6) {
            throw std::runtime_error(
                "3 km fast-cap Rayleigh mode 6 lost residual acceptance or accuracy");
        }
        const auto sol_cap3_m2 = api::compute_dispersion(cap3_lvz, 1.5, "Rayleigh", 2);
        if (!sol_cap3_m2.diagnostics().mode_verified ||
            api::compute_mode_count(sol_cap3_m2) != 2 ||
            calculateAdModeCount(cap3_mesh.layers, cap3_mesh.thicknesses,
                cap3_mesh.halfspace, 2.0 * M_PI / 1.5,
                2.105550853677587, WaveType::Rayleigh) != 3) {
            throw std::runtime_error(
                "3 km fast-cap Rayleigh mode 2 miscounted resolved +1e-10 off-root velocity");
        }

        // Thin 20 m / 60 m layer stack at T = 0.02 s: exterior zero 4.4e-7 km
        // outside the surface at c_root + 1e-5 must not be miscounted as an
        // exact-root roundoff excursion.
        const auto thin_cap = api::create_layer_cake_model(
            {api::create_isotropic_parameters(4.0, 6.8, 2.9),
             api::create_isotropic_parameters(2.0, 3.6, 2.3)},
            {0.02, 0.06},
            api::create_isotropic_parameters(4.5, 7.8, 3.2));
        const auto thin_mesh = api::detail::mesh(thin_cap, 0);
        const double omega_thin = 2.0 * M_PI / 0.02;
        const auto sol_thin = api::compute_dispersion(thin_cap, 0.02, "Rayleigh", 1);
        const double c_thin = sol_thin.phase_velocity();
        if (!sol_thin.diagnostics().mode_verified ||
            std::abs(c_thin - 2.684710317123274) > 1.0e-12 * 2.684710317123274 ||
            api::compute_mode_count(sol_thin) != 1 ||
            calculateAdModeCount(thin_mesh.layers, thin_mesh.thicknesses,
                thin_mesh.halfspace, omega_thin, c_thin - 1.0e-5, WaveType::Rayleigh) != 1 ||
            calculateAdModeCount(thin_mesh.layers, thin_mesh.thicknesses,
                thin_mesh.halfspace, omega_thin, c_thin + 1.0e-5, WaveType::Rayleigh) != 2) {
            throw std::runtime_error(
                "Thin-layer 20 m fast-cap Rayleigh mode 1 solve or off-root count failed");
        }

        // Steep fast-cap-over-LVZ Love roots, tight root_tolerance=1e-14 Love
        // c_range polishing, and saved-root Love recounts with +/-1e-5 controls.
        auto make_fast_cap = [&](double cap_km) {
            // Match the public depth input, including the rounding of the LVZ thickness.
            const double lvz_bottom = cap_km + 15.0;
            return api::create_layer_cake_model(
                {api::create_isotropic_parameters(5.0, 9.0, 3.5),
                 api::create_isotropic_parameters(2.0, 3.8, 2.3),
                 api::create_isotropic_parameters(3.5, 6.2, 2.7)},
                {cap_km, lvz_bottom - cap_km, (cap_km + 35.0) - lvz_bottom},
                high);
        };
        for (auto [cap_km, period, target_mode, c_ref] :
             std::vector<std::tuple<double, double, int, double>>{
                 {4.0, 0.45, 4, 2.0226834964309375},
                 {4.0, 0.50, 1, 2.004416424103033},
                 {4.5, 0.45, 9, 2.095619039999313},
                 {5.5, 0.55, 6, 2.0685203108210155},
                 {6.0, 0.50, 15, 2.358655723617073},
                 {6.0, 0.55, 10, 2.183150800905541},
                 {6.0, 0.60, 7, 2.109519871397879},
                 // Near the residual limit, keep the roots accepted by the
                 // SH matrix-vector product for the current target.
#ifdef FP_FAST_FMA
                 {6.0, 0.99, 11, 3.1613765007389887},
                 {6.1, 0.50, 11, 2.179943728068079},
                 {6.6, 0.65, 18, 3.3872405800645553},
#else
                 {4.0, 0.34, 19, 2.241593441169247},
#endif
             }) {
            const auto m_cap = make_fast_cap(cap_km);
            const auto mesh_cap = api::detail::mesh(m_cap, 0);
            const double w_cap = 2.0 * M_PI / period;
            const auto sol_love = api::compute_dispersion(m_cap, period, "Love", target_mode);
            const double c_love = sol_love.phase_velocity();
            if (!sol_love.diagnostics().mode_verified ||
                std::abs(c_love - c_ref) > 1.0e-12 * c_ref ||
                calculateAdModeCount(mesh_cap.layers, mesh_cap.thicknesses,
                    mesh_cap.halfspace, w_cap, c_love - 1.0e-5, WaveType::Love) != target_mode ||
                calculateAdModeCount(mesh_cap.layers, mesh_cap.thicknesses,
                    mesh_cap.halfspace, w_cap, c_love + 1.0e-5, WaveType::Love) != target_mode + 1) {
                throw std::runtime_error(
                    "Steep fast-cap Love mode-order solve lost verification or accuracy");
            }
        }

        // First Love Brent call must honor root_tolerance = 1e-14 inside a
        // narrow supplied c_range of width 3.20e-14 rather than stopping at the
        // upper endpoint without interior evaluations.
        api::Options love_tight_range;
        love_tight_range.root_tolerance = 1.0e-14;
        love_tight_range.c_range = std::make_pair(2.6221179249931885, 2.6221179249932205);
        disper26_stats::reset_dispersion_evals();
        const auto sol_love_range = api::compute_dispersion(
             cap3_lvz, 0.7, "Love", 13, {"phase_velocity"}, love_tight_range);
        if (!sol_love_range.diagnostics().mode_verified ||
            disper26_stats::dispersion_evals_double <= 2 ||
            std::abs(sol_love_range.phase_velocity() - 2.6221179249932064) > 1.0e-14 ||
            api::compute_mode_count(sol_love_range) != 13) {
            throw std::runtime_error(
                "Love tight root_tolerance=1e-14 c_range solve skipped interior refinement");
        }
        api::Options love_tight_auto;
        love_tight_auto.root_tolerance = 1.0e-14;
        const auto sol_love_auto = api::compute_dispersion(
            cap3_lvz, 0.7, "Love", 13, {"phase_velocity"}, love_tight_auto);
        if (!sol_love_auto.diagnostics().mode_verified ||
            std::abs(sol_love_auto.phase_velocity() - 2.6221179249932064) > 1.0e-14 ||
            api::compute_mode_count(sol_love_auto) != 13) {
            throw std::runtime_error(
                "Love tight root_tolerance=1e-14 mode-order solve failed saved-root recount");
        }

        // Saved Love root recount under default options must match the verified
        // mode while preserving independent upper-ULP and +/-1e-5 counts.
        const auto cap2_lvz = make_fast_cap(2.0);
        const auto cap2_mesh = api::detail::mesh(cap2_lvz, 0);
        const auto sol_love_m8 = api::compute_dispersion(cap2_lvz, 0.5, "Love", 8);
        if (!sol_love_m8.diagnostics().mode_verified ||
            api::compute_mode_count(sol_love_m8) != 8 ||
            calculateAdModeCount(cap2_mesh.layers, cap2_mesh.thicknesses,
                cap2_mesh.halfspace, 2.0 * M_PI / 0.5,
                sol_love_m8.phase_velocity() - 1.0e-5, WaveType::Love) != 8 ||
            calculateAdModeCount(cap2_mesh.layers, cap2_mesh.thicknesses,
                cap2_mesh.halfspace, 2.0 * M_PI / 0.5,
                sol_love_m8.phase_velocity() + 1.0e-5, WaveType::Love) != 9 ||
            calculateAdModeCount(cap2_mesh.layers, cap2_mesh.thicknesses,
                cap2_mesh.halfspace, 2.0 * M_PI / 0.5,
                2.095514374741189, WaveType::Love) != 9) {
            throw std::runtime_error(
                "Saved fast-cap Love mode 8 recount or independent off-root count failed");
        }
    }
    std::cout << "Dense-overtone Level-1 tracking and cap-over-LVZ saved-root recount verified\n";
}
