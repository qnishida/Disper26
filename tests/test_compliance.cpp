// Exercise the standalone C++ interface without the dispersion or Python adapters.
#include "../src/compliance/kernels.hpp"
#include <stdexcept>

using namespace disper26::compliance;

static void close(double actual,double expected,double absolute,double relative) {
    if (!(std::abs(actual-expected)<=absolute+relative*std::abs(expected)))
        throw std::runtime_error("Compliance check failed: "+std::to_string(actual)+
                                 " versus "+std::to_string(expected));
}

int main() {
    auto f=createIsotropicParameters(0.,1.5,1.03);
    Layers layers{f,createIsotropicParameters(3.2,5.8,2.7)};
    std::vector<double> h{3.,20.};
    auto hs=createIsotropicParameters(4.5,8.,3.3);
    const Stack model(layers,h,hs);
    const double w=2*M_PI/100;
    auto load=[&](double c) {
        const Vec bed=propagate(model,w,c).bed();
        return -bed[0]/bed[1];
    };
    for (double c : {.0312,.137,1.5,3.2,3.7}) {
        const auto s=forced(model,w,c,propagate(model,w,c,true),{0.,20.,50.});
        close(s.bed[1],-1,1.e-13,0);
        close(s.bed[3],0,1.e-13,0);
        if (s.indices!=std::vector<int>{1,1,-1,-1})
            throw std::runtime_error("Incorrect interface traces");
        // Central differences lose precision for exponentially weak layers.
        // Scale their absolute error by the largest sensitivity of that type.
        const double step=c*1.e-5;
        close(s.slope,(load(c-step)-load(c+step))/(2*step),1.e-10,1.e-6);
        for (int layer=0;layer<2;++layer) {
            Material& m=layer==0 ? layers[1] : hs;
            const auto original=m;
            const Gradient v{m.vs(),m.vp(),m.rho};
            for (int j=0;j<3;++j) {
                const double delta=v[j]*2.5e-5;
                auto perturb=[&](double sign) {
                    Gradient p=v;
                    p[j]+=sign*delta;
                    m=createIsotropicParameters(p[0],p[1],p[2]);
                    return load(c);
                };
                const double upper=perturb(1);
                const double lower=perturb(-1);
                m=original;
                const double norm=std::max(std::abs(s.layers[0][j]),std::abs(s.layers[1][j]));
                close(s.layers[layer][j],(upper-lower)/(2*delta),norm*1.e-6,0);
            }
        }
    }
    const double vp=f.vp();
    for (double c : {vp,std::nextafter(vp,0.),std::nextafter(vp,2.)}) {
        const auto fluid=acoustic(f,h[0],w,c);
        close(fluid.slope,2*h[0]/(3*f.rho*vp*vp*vp),0,1.e-13);
        close(fluid.ratio,-1/(w*w*f.rho*h[0]),0,1.e-13);
    }
    // Pressure vanishes at the first full vertical half-wavelength.
    try {
        acoustic(f,h[0],M_PI/(h[0]*std::sqrt(1/(vp*vp)-.25)),2.);
        throw std::runtime_error("Pressure node accepted");
    } catch (const std::domain_error&) {}
    // A singular solid pole is rejected before pressure normalization.
    Plane pole;
    pole.basis.setZero();
    pole.basis(1,0)=pole.basis(3,0)=1.;
    try {
        pole.require_pressure();
        throw std::runtime_error("Singular solid response accepted");
    } catch (const std::domain_error&) {}

    // Both solutions have order zero. Only the external branch carries log(t).
    const double supplied=4.050581190363335;
    const auto rayleigh=compute(model,w,Branch::Rayleigh,supplied,{}).solution;
    if (rayleigh.mode!=0 || rayleigh.root.branch!=Branch::Rayleigh ||
        rayleigh.root.c!=supplied || rayleigh.root.omega!=w ||
        rayleigh.root.log_t || rayleigh.root.evaluations!=0)
        throw std::runtime_error("Supplied Rayleigh root was not preserved");

    // With a deep ocean, t is smaller than the smallest positive double.
    // Recovering it from c would give zero and lose the finite log coordinate.
    f.gravity=0.00980665;
    const double omega=2*M_PI/5;
    const auto external=compute({{f},{3.},hs},omega,Branch::ExternalGravity,
                                std::nullopt,{}).solution;
    const auto& root=external.root;
    if (external.mode!=0 || root.branch!=Branch::ExternalGravity ||
        root.c!=f.gravity/omega || root.omega!=omega || root.evaluations<=0 ||
        !root.log_t || !std::isfinite(*root.log_t) ||
        !(*root.log_t < std::log(std::numeric_limits<double>::denorm_min())))
        throw std::runtime_error("Lost the external gravity root coordinate");
    return 0;
}
