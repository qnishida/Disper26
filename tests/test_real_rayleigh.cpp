#include <chrono>
#include <cstdlib>
#include <iostream>
#include "../src/disper26.cpp"

namespace {
std::string context;
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(1); }
}
void compare(const Eigen::Matrix<double,5,5>& a,
             const Eigen::Matrix<double,5,5>& b, double rtol=1e-10) {
    // Existing high-precision regular-layer Frobenius criterion. Phase roots
    // have the separate, stricter relative 1e-12 equivalence requirement.
    require(a.allFinite() && b.allFinite(), "nonfinite matrix");
    const double error=(a-b).norm();
    if (error>1e-12+rtol*b.norm()) {
        std::cerr<<context<<" matrix difference "<<error<<" / "<<b.norm()<<'\n';
        require(false,"matrix mismatch");
    }
}
void verify() {
    int real=0, fallback=0, positive=0, negative=0, mixed=0;
    int critical_probes=0;
    auto iso=createIsotropicParameters(3.5,6.,2.7);
    for (int model=0; model<4; ++model) {
        auto p=iso;
        if(model==1) {p.c11*=1.1;p.c13*=.9;p.c66*=1.05;}
        if(model==2) {p.rho=2.;p.c11=30.;p.c33=20.;p.c44=12.;p.c66=10.;p.c13=0.;}
        if(model==3) {p.rho=3.1;p.c11=34.;p.c13=26.;p.c33=28.;p.c44=5.;p.c66=6.5;}
        const double vs=std::sqrt(p.c44/p.rho),vp=std::sqrt(p.c11/p.rho);
        for(double c : {.5,1.,2.8,vs*(1.-1e-12),vs,vs*(1.+1e-12),
                        vp*(1.-1e-12),vp,vp*(1.+1e-12),7.}) {
            for(double h : {0.,1e-10,.02,.2,2.}) {
                context="model="+std::to_string(model)+" c="+std::to_string(c)+" h="+std::to_string(h);
                WaveVariables<double> w;w.omega=.7;w.k=w.omega/c;w.z=h;
                Eigen::Matrix<double,5,5> matrix;
                bool used=tryRayleighReducedPropagatorReal(p,w,matrix);
                used ? ++real : ++fallback;
                RayleighEntireValues<double,double> values;
                if(used && computeRayleighEntireValues(p,w,values)) {
                    if(values.n1>0 && values.n3>0) ++positive;
                    else if(values.n1<0 && values.n3<0) ++negative;
                    else ++mixed;
                }
                const auto result=computeRayleighReducedPropagatorRealOrComplex(p,w);
                compare(result,computeLayerMatrix(p,w));
                if(h<=.2) compare(result,computeRayleighReducedPropagatorRegular(p,w),1e-10);
            }
        }
        // Sweep both sides of finite-layer critical speeds, including the
        // immediately adjacent binary64 values. The independent regular
        // matrix exponential avoids sharing the removable-singularity formula.
        for(double critical : {vs,vp}) {
            std::vector<double> speeds={critical,
                std::nextafter(critical,0.),
                std::nextafter(critical,std::numeric_limits<double>::infinity())};
            for(int exponent=2;exponent<=15;++exponent)
                for(double sign : {-1.,1.})
                    speeds.push_back(critical*(1.+sign*std::pow(10.,-exponent)));
            for(double c : speeds) for(double omega : {.001,.7,10.})
                for(double h : {0.,1e-10,.02}) {
                    context="critical sweep model="+std::to_string(model);
                    WaveVariables<double> wave;wave.omega=omega;wave.k=omega/c;wave.z=h;
                    const auto result=computeRayleighReducedPropagatorRealOrComplex(p,wave);
                    compare(result,computeLayerMatrix(p,wave));
                    compare(result,computeRayleighReducedPropagatorRegular(p,wave));
                    ++critical_probes;
                }
        }
    }
    require(real>0 && fallback>0 && positive>0 && negative>0 && mixed>0,"missing regimes");
    auto uncoupled=iso;uncoupled.c13=-uncoupled.c44;
    WaveVariables<double> w;w.omega=.7;w.k=.2;w.z=.2;
    Eigen::Matrix<double,5,5> matrix;
    require(!tryRayleighReducedPropagatorReal(uncoupled,w,matrix),"uncoupled fallback missing");
    // Coalescing roots: identical uncoupled vertical equations, then approach
    // the discriminant floor through c13+c44.
    auto degenerate=iso;
    degenerate.c11=degenerate.c33=degenerate.c44=10.;
    for(double coupling : {0.,1e-8,1e-5}) {
        degenerate.c13=-10.+coupling;
        const auto result=computeRayleighReducedPropagatorRealOrComplex(degenerate,w);
        compare(result,computeLayerMatrix(degenerate,w));
    }
    auto strong=iso;
    strong.rho=3.;strong.c11=strong.c33=30.;strong.c44=strong.c66=6.;strong.c13=24.;
    auto discriminant=[&](double c) {
        double k=.7/c,x=strong.rho*.7*.7-strong.c44*k*k;
        double y=strong.rho*.7*.7-strong.c11*k*k;
        double coupling=(strong.c13+strong.c44)*k;
        double m1=strong.c44*x+strong.c33*y+coupling*coupling;
        return m1*m1-4*strong.c33*strong.c44*x*y;
    };
    double lo=.5,hi=3.;
    require(discriminant(lo)<0 && discriminant(hi)>0,"boundary not bracketed");
    for(int j=0;j<60;++j) {
        double middle=.5*(lo+hi);
        if(discriminant(middle)<0)lo=middle;else hi=middle;
    }
    for(double c : {lo*(1.-1e-10),lo,hi,hi*(1.+1e-10)}) {
        w.k=.7/c;w.z=.02;context="discriminant boundary";
        compare(computeRayleighReducedPropagatorRealOrComplex(strong,w),
                computeRayleighReducedPropagatorRegular(strong,w),1e-10);
    }
    for(double q : {-25.,-.25000000000001,-.25,-1e-30,0.,1e-30,.25,.25000000000001,25.}) {
        auto a=disper26_math::compute_entire_cs_real(q);
        auto b=disper26_math::compute_entire_cs(std::complex<double>(q));
        require(std::abs(a.c-b.c.real())<=1e-12*(1+std::abs(b.c.real())),"C mismatch");
        require(std::abs(a.s-b.s.real())<=1e-12*(1+std::abs(b.s.real())),"S mismatch");
        require(std::abs(a.cm1-b.cm1.real())<=1e-12*(1+std::abs(b.cm1.real())),"Cm1 mismatch");
    }
    // Tight binary64 accuracy check across the degree-8 Estrin polynomial domain |q| <= 0.25.
    const double eps8 = 8.0 * std::numeric_limits<double>::epsilon();
    for(int iq = -500; iq <= 500; ++iq) {
        const double q = 0.25 * static_cast<double>(iq) / 500.0;
        const auto a = disper26_math::compute_entire_cs_real(q);
        const auto b = disper26_math::compute_entire_cs(std::complex<double>(q));
        require(std::abs(a.c - b.c.real()) <= eps8 * std::max(1.0, std::abs(b.c.real())),
                "small-q real C accuracy");
        require(std::abs(a.s - b.s.real()) <= eps8 * std::max(1.0, std::abs(b.s.real())),
                "small-q real S accuracy");
        require(std::abs(a.cm1 - b.cm1.real()) <= eps8 * std::max(1e-300, std::abs(b.cm1.real())),
                "small-q real Cm1 accuracy");
    }
    // Exercise extreme-scale modulus fallback (outside combined-reciprocal safe range
    // |CL| in (1e-150, 1e150), while keeping m1^2 ~ scale^4 finite in binary64).
    for (double scale : {1.0e-77, 1.0e74}) {
        auto scaled = iso;
        scaled.rho *= scale; scaled.c11 *= scale; scaled.c33 *= scale;
        scaled.c13 *= scale; scaled.c44 *= scale; scaled.c66 *= scale;
        WaveVariables<double> ws; ws.omega = 0.7; ws.k = 0.7 / 2.8; ws.z = 0.2;
        context = "extreme scale";
        compare(computeRayleighReducedPropagatorRealOrComplex(scaled, ws),
                computeLayerMatrix(scaled, ws), 1e-10);
    }
    w.k=.2;w.z=1e6;
    require(!tryRayleighReducedPropagatorReal(iso,w,matrix),"nonfinite fallback missing");

    // Verify closed-form solid (5x5) and liquid (2x2) generators against AD1 B'(0)
    // across isotropic, VTI, strong VTI (disc < 0), uncoupled (c13 = -c44),
    // coalescing roots, critical speeds, and zero/Cowling-gravity fluids.
    using AD1 = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    auto make_ad = [](double value, double deriv = 0.0) {
        AD1 out;
        out.value() = value;
        out.derivatives()(0) = deriv;
        return out;
    };
    auto make_ad_params = [&](const PhysicalParameters<double>& p) {
        PhysicalParameters<AD1> out;
        out.rho = make_ad(p.rho);
        out.c11 = make_ad(p.c11);
        out.c13 = make_ad(p.c13);
        out.c33 = make_ad(p.c33);
        out.c44 = make_ad(p.c44);
        out.c66 = make_ad(p.c66);
        out.gravity = make_ad(p.gravity);
        out.gravity_internal_scale = make_ad(p.gravity_internal_scale);
        out.gravity_surface_scale = make_ad(p.gravity_surface_scale);
        return out;
    };
    const double eps16 = 16.0 * std::numeric_limits<double>::epsilon();
    int solid_gen_checks = 0;
    auto check_solid_generator = [&](const PhysicalParameters<double>& p,
                                     double omega, double k, const char* label) {
        const Eigen::Matrix<double, 5, 5> A_closed =
            computeRayleighReducedGeneratorSolid(p, omega, k);
        PhysicalParameters<AD1> p_ad = make_ad_params(p);
        WaveVariables<AD1> w_ad;
        w_ad.omega = make_ad(omega);
        w_ad.k = make_ad(k);
        w_ad.z = make_ad(0.0, 1.0);
        const Eigen::Matrix<AD1, 5, 5> B_reg_ad =
            computeRayleighReducedPropagatorRegular(p_ad, w_ad);
        const Eigen::Matrix<AD1, 5, 5> B_modal_ad = computeLayerMatrix(p_ad, w_ad);
        const double mat_scale = std::max(1.0, A_closed.cwiseAbs().maxCoeff());
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) {
                const double ref_reg = B_reg_ad(r, c).derivatives()(0);
                const double ref_modal = B_modal_ad(r, c).derivatives()(0);
                const double got = A_closed(r, c);
                const double diff_reg = std::abs(got - ref_reg);
                const double tol_reg = eps16 * std::max(std::abs(ref_reg), mat_scale);
                if (!std::isfinite(got) || !std::isfinite(ref_reg) || diff_reg > tol_reg) {
                    std::cerr << "solid generator regular AD mismatch [" << label << "] ("
                              << r << "," << c << ") got=" << got
                              << " ref=" << ref_reg << " diff=" << diff_reg
                              << " tol=" << tol_reg << '\n';
                    require(false, "solid generator regular AD mismatch");
                }
                const double diff_modal = std::abs(got - ref_modal);
                const double tol_modal = 1.0e-10 * std::max(std::abs(ref_modal), mat_scale);
                if (!std::isfinite(ref_modal) || diff_modal > tol_modal) {
                    std::cerr << "solid generator modal AD mismatch [" << label << "] ("
                              << r << "," << c << ") got=" << got
                              << " ref=" << ref_modal << " diff=" << diff_modal
                              << " tol=" << tol_modal << '\n';
                    require(false, "solid generator modal AD mismatch");
                }
            }
        }
        ++solid_gen_checks;
    };
    for (int model = 0; model < 4; ++model) {
        auto p = iso;
        if (model == 1) { p.c11 *= 1.1; p.c13 *= 0.9; p.c66 *= 1.05; }
        if (model == 2) { p.rho = 2.0; p.c11 = 30.0; p.c33 = 20.0; p.c44 = 12.0; p.c66 = 10.0; p.c13 = 0.0; }
        if (model == 3) { p.rho = 3.1; p.c11 = 34.0; p.c13 = 26.0; p.c33 = 28.0; p.c44 = 5.0; p.c66 = 6.5; }
        const double vs = std::sqrt(p.c44 / p.rho);
        const double vp = std::sqrt(p.c11 / p.rho);
        for (double c : {0.5, 2.8, std::nextafter(vs, 0.0), vs, std::nextafter(vs, 1e9),
                         std::nextafter(vp, 0.0), vp, std::nextafter(vp, 1e9), 7.0}) {
            check_solid_generator(p, 0.7, 0.7 / c, "solid_model");
        }
    }
    // Strong VTI across disc < 0 and disc > 0, uncoupled c13 = -c44, and coalescing roots.
    for (double c : {0.5, lo * (1.0 - 1.0e-10), lo, hi, hi * (1.0 + 1.0e-10), 4.0}) {
        check_solid_generator(strong, 0.7, 0.7 / c, "strong_vti");
    }
    check_solid_generator(uncoupled, 0.7, 0.2, "uncoupled");
    for (double coupling : {0.0, 1.0e-8, 1.0e-5}) {
        degenerate.c13 = -10.0 + coupling;
        check_solid_generator(degenerate, 0.7, 0.2, "coalescing");
    }

    int liquid_gen_checks = 0;
    auto check_liquid_generator = [&](const PhysicalParameters<double>& p,
                                      double omega, double k, const char* label) {
        const Eigen::Matrix<double, 2, 2> A_closed =
            computeRayleighLiquidGenerator(p, omega, k);
        PhysicalParameters<AD1> p_ad = make_ad_params(p);
        WaveVariables<AD1> w_ad;
        w_ad.omega = make_ad(omega);
        w_ad.k = make_ad(k);
        w_ad.z = make_ad(0.0, 1.0);
        const Eigen::Matrix<AD1, 2, 2> B_ad = computeLayerMatrixLiquid(p_ad, w_ad);
        const double mat_scale = std::max(1.0, A_closed.cwiseAbs().maxCoeff());
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 2; ++c) {
                const double ref = B_ad(r, c).derivatives()(0);
                const double got = A_closed(r, c);
                const double diff = std::abs(got - ref);
                const double tol = eps16 * std::max(std::abs(ref), mat_scale);
                if (!std::isfinite(got) || !std::isfinite(ref) || diff > tol) {
                    std::cerr << "liquid generator mismatch [" << label << "] ("
                              << r << "," << c << ") got=" << got
                              << " ref=" << ref << " diff=" << diff
                              << " tol=" << tol << '\n';
                    require(false, "liquid generator mismatch");
                }
            }
        }
        ++liquid_gen_checks;
    };
    PhysicalParameters<double> fluid;
    fluid.rho = 1.02;
    fluid.c11 = 2.295;
    fluid.c13 = 2.295;
    fluid.c33 = 2.295;
    fluid.c44 = 0.0;
    fluid.c66 = 0.0;
    const double alpha_f = std::sqrt(fluid.c33 / fluid.rho);
    for (double grav : {0.0, 9.8}) {
        for (double gscale : {0.0, 1.0e-3, 1.0}) {
            if (grav == 0.0 && gscale != 0.0) continue;
            if (grav != 0.0 && gscale == 0.0) continue;
            fluid.gravity = grav;
            fluid.gravity_internal_scale = gscale;
            for (double c : {0.8, std::nextafter(alpha_f, 0.0), alpha_f,
                             std::nextafter(alpha_f, 1e9), 3.5}) {
                check_liquid_generator(fluid, 0.5, 0.5 / c, "liquid");
            }
        }
    }

    // Verify Bezier convex-hull early exit and lazy conjugate callback semantics.
    {
        // Same-sign endpoints with interior double crossing: p1 = 0.2 - 3/3 = -0.8 < 0.
        int conj_calls = 0;
        double last_depth = -std::numeric_limits<double>::infinity();
        std::vector<BranCrossingInfo> crossings;
        int sc = countBranHermiteCrossingsLazy(
            0.2, 0.2, -3.0, 3.0,
            [&](double& c1, double& c2, double& dc1, double& dc2) {
                ++conj_calls;
                c1 = 1.0; c2 = 1.0; dc1 = 0.0; dc2 = 0.0;
            },
            1.0, 0, 0.0, &last_depth, &crossings);
        require(crossings.size() == 2 && sc == 0 && conj_calls == 1,
                "interior double crossing missed or conjugate evaluated more than once");

        // Strictly positive Bezier control points: conjugate provider must not run.
        conj_calls = 0;
        crossings.clear();
        last_depth = -std::numeric_limits<double>::infinity();
        sc = countBranHermiteCrossingsLazy(
            1.0, 2.0, 0.5, 0.5,
            [&](double&, double&, double&, double&) { ++conj_calls; },
            1.0, 0, 0.0, &last_depth, &crossings);
        require(sc == 0 && crossings.empty() && conj_calls == 0,
                "convex-hull early exit failed to skip conjugate");

        // Tiny sub-1e-150 positive values must not bypass the v_left*v_right underflow guard.
        require(!hermiteCubicGuaranteedSameSign(1.0e-200, 1.0e-200, 0.0, 0.0, 1.0),
                "underflow guard failed in Bezier early exit");
        require(!hermiteCubicGuaranteedSameSign(
                    std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0, 0.0, 1.0),
                "NaN guard failed in Bezier early exit");
        require(!hermiteCubicGuaranteedSameSign(
                    std::numeric_limits<double>::infinity(), 1.0, 0.0, 0.0, 1.0),
                "Inf guard failed in Bezier early exit");
    }

    // Exercise solid-layer rescaling (> 1e10) followed by crossings on step > 0
    // and ocean-layer counting to validate prev_Y / prev_scale lazy derivatives.
    {
        std::vector<PhysicalParameters<double>> layers = {
            createIsotropicParameters(3.2, 5.8, 2.7),
            createIsotropicParameters(3.8, 6.6, 2.9),
            createIsotropicParameters(4.2, 7.4, 3.1)
        };
        std::vector<double> thick = {15.0, 25.0, 40.0};
        auto hs = createIsotropicParameters(4.7, 8.1, 3.4);
        const auto res = calculateBranModeCountRayleighSolid(
            layers, thick, hs, 2.0 * M_PI / 5.0, 4.4);
        require(!res.nan_or_radiative && res.n_integer > 0 && !res.crossings.empty(),
                "multi-layer Rayleigh mode count failed");
        // Thick evanescent layer at high frequency forces multiple > 1e10 rescalings.
        std::vector<PhysicalParameters<double>> thick_layers = {
            createIsotropicParameters(3.0, 5.4, 2.6),
            createIsotropicParameters(4.3, 7.6, 3.2)
        };
        std::vector<double> thick_h = {10.0, 80.0};
        const auto res_scale = calculateBranModeCountRayleighSolid(
            thick_layers, thick_h, hs, 2.0 * M_PI / 4.0, 3.6);
        require(!res_scale.nan_or_radiative && res_scale.n_integer > 0,
                "rescaled Rayleigh mode count failed");
    }

    // Verify dimensionless scaling of estimateRayleighBranSubsteps and
    // estimateLiquidBranSubsteps across thin sublayers, thick oscillatory/evanescent
    // layers, strong VTI (disc < 0), and Cowling-gravity fluids.
    {
        const double base_omega = 2.0 * M_PI / 50.0;
        const double base_k = base_omega / 4.0;
        // Thin Romberg sublayer at T = 50 s must take 1 substep (not ~86).
        require(estimateRayleighBranSubsteps(iso, base_omega, base_k, 0.4) == 1,
                "thin long-period solid sublayer used excessive substeps");
        require(estimateRayleighBranSubsteps(iso, base_omega, base_k, 0.0) == 1,
                "zero-thickness solid sublayer failed");

        // Exact dimensionless scaling invariance: (omega*s, k*s, h/s) keeps num_steps fixed.
        for (const auto& mat : {iso, strong}) {
            const double w0 = 0.7;
            const double k0 = w0 / 2.2;
            const double h0 = 5.0;
            const int ref_steps = estimateRayleighBranSubsteps(mat, w0, k0, h0);
            require(ref_steps > 1, "expected multi-step thick layer");
            for (double s : {0.01, 10.0, 100.0}) {
                const int got_steps = estimateRayleighBranSubsteps(mat, w0 * s, k0 * s, h0 / s);
                require(got_steps == ref_steps, "solid substep count not dimensionless");
            }
        }
        // Strong VTI with disc < 0 (c = 0.5) must produce finite dimensionless steps.
        const int strong_cplx_steps = estimateRayleighBranSubsteps(strong, 0.7, 0.7 / 0.5, 2.0);
        require(strong_cplx_steps >= 20, "strong VTI disc<0 substep resolution too coarse");
        require(estimateRayleighBranSubsteps(strong, 7.0, 7.0 / 0.5, 0.2) == strong_cplx_steps,
                "strong VTI disc<0 substep count not dimensionless");

        // Fluid substep estimator: zero gravity and Cowling gravity.
        PhysicalParameters<double> fl = fluid;
        fl.gravity = 0.0;
        fl.gravity_internal_scale = 0.0;
        require(estimateLiquidBranSubsteps(fl, base_omega, base_k, 0.2) == 1,
                "thin long-period fluid sublayer used excessive substeps");
        const int fl_ref = estimateLiquidBranSubsteps(fl, 1.0, 1.0 / 2.5, 4.0);
        require(fl_ref > 1 && estimateLiquidBranSubsteps(fl, 10.0, 10.0 / 2.5, 0.4) == fl_ref,
                "fluid substep count not dimensionless");
        fl.gravity = 9.8;
        fl.gravity_internal_scale = 1.0e-3;
        require(estimateLiquidBranSubsteps(fl, 1.0, 1.0 / 2.5, 4.0) >= 1,
                "Cowling fluid substep estimate failed");
    }

    std::cout<<"PASS real="<<real<<" fallback="<<fallback
             <<" positive="<<positive<<" negative="<<negative<<" mixed="<<mixed
             <<" critical_probes="<<critical_probes
             <<" solid_gen_checks="<<solid_gen_checks
             <<" liquid_gen_checks="<<liquid_gen_checks<<'\n';
}
}

int main(int argc,char** argv) {
    if(argc==1) { verify();return 0; }
    if(argc==2 && std::string(argv[1])=="--probe") {
        PhysicalParameters<double> p;WaveVariables<double> w;
        while(std::cin>>p.rho>>p.c11>>p.c13>>p.c33>>p.c44>>p.c66>>w.omega>>w.k>>w.z) {
            Eigen::Matrix<double,5,5> m;
            bool used=tryRayleighReducedPropagatorReal(p,w,m);
            if(!used)m=computeLayerMatrix(p,w);
            std::cout<<std::setprecision(17)<<"{\"real\":"<<(used?"true":"false")<<",\"matrix\":[";
            for(int i=0;i<5;++i)for(int j=0;j<5;++j) {
                if(i||j)std::cout<<',';
                if(std::isfinite(m(i,j)))std::cout<<m(i,j);else std::cout<<"null";
            }
            std::cout<<"]}"<<std::endl;
        }
        return 0;
    }
    if(argc!=4)return 2;
    const std::string operation(argv[1]);
    const int n=std::stoi(argv[2]),iterations=std::stoi(argv[3]);
    if(n<1 || iterations<1)return 2;
    std::vector<PhysicalParameters<double>> layers;
    for(int i=0;i<n;++i) {
        double t=double(i)/n;
        layers.push_back(createIsotropicParameters(3.+.5*t,5.2+.8*t,2.5+.3*t));
    }
    std::vector<double> h(n,100./n);
    auto hs=createIsotropicParameters(4.6,8.,3.3);
    auto evaluate=[&](int j) {
        double omega=2*M_PI/20.,c=3.9+1e-9*(j%31);
        if(operation=="phase")return calculateDispersionPhaseValueDouble(layers,h,hs,omega,c,WaveType::Rayleigh);
        if(operation=="count")return double(calculateBranModeCountRayleighSolid(layers,h,hs,omega,c).n_integer);
        if(operation=="layer") {
            WaveVariables<double> w;w.omega=omega;w.k=omega/c;w.z=h[j%n];
#if defined(DISPER26_EXPERIMENTAL_REAL_RAYLEIGH) && DISPER26_EXPERIMENTAL_REAL_RAYLEIGH
            return computeRayleighReducedPropagatorRealOrComplex(layers[j%n],w).sum();
#else
            return computeLayerMatrix(layers[j%n],w).sum();
#endif
        }
        std::exit(2);
    };
    volatile double checksum=0.;
    for(int j=0;j<10;++j)checksum+=evaluate(j);
    auto start=std::chrono::steady_clock::now();
    for(int j=0;j<iterations;++j)checksum+=evaluate(j);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/iterations;
    std::cout<<std::setprecision(17)<<seconds<<' '<<checksum<<'\n';
}
