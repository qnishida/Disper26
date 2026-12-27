#include "../src/validation/compliance/vti_cowling.hpp"
#include "fixtures/vti_cowling_coupled.hpp"
#include "fixtures/vti_cowling_propagation.hpp"
#include "fixtures/vti_cowling_kernels.hpp"

using namespace disper26::psv;
namespace ck=disper26::compliance::solid_cowling;
namespace v=ck::vti;
using ck::Status;
using ck::Scaled;

constexpr double g=.00980665;
static double worst=0;

static void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static Scaled ready(const ck::Estimate& e) {
    if (!e.ready()) {
        std::cerr<<"Status "<<int(e.status)<<" mesh "<<e.mesh_error.project().value
                 <<" root "<<e.root_error.project().value<<" value "<<e.value.project().value<<'\n';
        throw std::runtime_error("Missing VTI derivative");
    }
    return e.value;
}

static void check(Scaled value,Scaled ref,const char* what) {
    const double error=ref.fraction ? magnitude((value-ref)/ref).project().value :
                       (value.fraction ? 1 : 0);
    if (!(error<=1.e-9)) {
        std::cerr<<std::setprecision(17)<<what<<" got "<<value.project().value
                 <<" expected "<<ref.project().value<<'\n';
        throw std::runtime_error(what);
    }
    worst=std::max(worst,error);
}

static Material rock(const double* a) {
    Material p{};
    p.c11=a[0]; p.c33=a[1]; p.c13=a[2]; p.c44=a[3]; p.c66=a[4]; p.rho=a[5];
    return p;
}

static Material water(double gw) {
    auto p=createIsotropicParameters(0.,1.5,1.03);
    p.gravity=gw;
    return p;
}

static void references() {
    for (const auto& r : kernels) {
        const auto& b=beds[r.index];
        const auto& a=modes[r.index];
        std::cout<<a.name<<std::endl;
        Layers layers{water(a.gw)};
        std::vector<double> heights{a.depth},depths{0};
        for (int j=0;j<b.layers;++j) {
            layers.push_back(rock(b.stack[j]));
            const double h=b.stack[j][6], top=depths.back();
            heights.push_back(h);
            depths.insert(depths.end(),{top+h/2,top+h});
        }
        depths.push_back(depths.back()+1);
        const auto hs=rock(b.stack[b.layers]);
        const Stack m(layers,heights,hs);
        const VtiCowlingSolid solid(b.g);
        const auto fixed=v::forced(m,b.omega,b.k,solid,depths);
        const auto local=v::local(m,b.omega,solid,a.lo,a.hi,depths);
        auto compare=[&](const v::Result& result) {
            require(result.diagnostics.status==Status::Ready && result.mode &&
                    result.mode->jump()==(a.u>0 ? 1 : -1),"Unresolved VTI root");
            require(result.layers.size()==size_t(b.layers+1) &&
                    result.points.size()==size_t(2+3*b.layers),"Missing VTI rows");
            int n=0;
            auto row=[&](const v::Row& f,const v::Row& y) {
                const auto& ref=r.rows[n++];
                for (int j=0;j<12;++j) {
                    const auto& s=j<6 ? f.stiffness : f.velocity;
                    const auto& t=j<6 ? y.stiffness : y.velocity;
                    const auto logs=result.logarithmic(t);
                    const int i=j%6;
                    require(s.c[i].status==Status::NotApplicable &&
                            s.x[i].status==Status::NotApplicable,"Forced phase");
                    check(ready(s.ratio[i]),ref[j],"Fixed-k response");
                    check(ready(s.eta[i]),-b.k*ref[j],"Fixed-k compliance");
                    const ck::Estimate* derivatives[]={&t.c[i],&t.ratio[i],&t.eta[i],&t.x[i]};
                    const ck::Estimate* logarithms[]={&logs.c[i],&logs.ratio[i],&logs.eta[i],&logs.x[i]};
                    const double values[]={a.c,a.ratio,-b.k*a.ratio,1.};
                    for (int o=0;o<4;++o) {
                        if (o==3 && !r.factors[o]) {
                            require(derivatives[o]->status==Status::NotApplicable,"Unexpected log t");
                            continue;
                        }
                        const double target=ref[j]*r.factors[o];
                        check(ready(*derivatives[o]),target,"Root derivative");
                        check(ready(*logarithms[o]),target*t.material[i]/values[o],"Log derivative");
                    }
                }
                const double strain=ref[0]+ref[1]+ref[2];
                check(ready(f.compression.ratio[0]),strain,"Projected strain");
                check(ready(y.compression.c[0]),strain*r.factors[0],"Projected phase");
            };
            size_t next=0;
            for (int i=0;i<=b.layers;++i) {
                row(fixed.layers.at(i),result.layers.at(i));
                for (int j=0;j<(i==b.layers ? 2 : 3);++j,++next)
                    row(fixed.points.at(next),result.points.at(next));
            }
        };
        compare(local);
        if (r.index==5 || r.index==6 || r.index==9) compare(v::external_gravity(m,b.omega,solid,depths));
    }
}

static void decay() {
    const VtiCowlingSolid zero(0);
    for (const auto& ref : tails) {
        const double values[]={7,4,ref.f,4,1,3};
        const auto p=rock(values);
        const VtiCowlingSolid solid(ref.gs);
        const auto bare=v::forced({{},{},p},1,1,solid,{4});
        const auto split=v::forced({{p},{4},p},1,1,solid,{4});
        for (int j=0;j<6;++j) {
            check(ready(bare.points.at(0).stiffness.ratio[j]),ref.point[j],"Tail density");
            for (const auto& pt : split.points)
                check(ready(pt.stiffness.ratio[j]),ref.point[j],"Welded tail");
            check(ready(split.layers.at(1).stiffness.ratio[j]),ref.integral[j],"Infinite tail");
            check(ready(split.layers[0].stiffness.ratio[j])+ready(split.layers[1].stiffness.ratio[j]),
                  ready(bare.layers.at(0).stiffness.ratio[j]),"Split tail");
        }
        const auto& row=bare.layers[0];
        for (const auto* basis : {&row.stiffness,&row.velocity}) {
            const int j=basis==&row.stiffness ? int(v::F) : int(v::Eta);
            const auto log=bare.logarithmic(*basis);
            const auto e=ready(basis->ratio[j]);
            if (ref.f==0) require(log.ratio[j].status==Status::ZeroInput,"Log of zero");
            else {
                check(ready(log.ratio[j]),e*basis->material[j]/bare.ratio.value(),"Signed log");
                require(!(log.ratio[j].mesh_error<Scaled{}),"Negative log bound");
            }
        }
    }
    // F=-L gives D=diag(1/2,1). The radial component is fast only.
    const double diagonal[]={7,4,-4,4,1,3};
    const auto p=rock(diagonal);
    const auto deep=v::forced({{},{},p},1,1,zero,{0,600,1.e12});
    const auto a=cowling::Amplitude::exponential(-1200);
    check(ready(deep.points.at(1).stiffness.ratio[v::A]),
          ready(deep.points[0].stiffness.ratio[v::A])*Scaled(a.value,a.exponent),"Fast VTI radial");
    require(deep.points[2].stiffness.ratio[0].status==Status::Numerical,"Remote sample");
}

static void coordinates() {
    double values[]={8,4,0,4,1,3};
    const VtiCowlingSolid solid(0);
    const auto layer=rock(values);
    const auto hs_vti=rock(beds[5].stack[0]);
    const Layers layers{water(g),layer};
    const std::vector<double> h{3.,.5};
    const Stack m(layers,h,hs_vti);
    const auto supplied=v::forced(m,.5,1,solid,{.2},{{1,-.5}});
    require(supplied.layers.at(0).velocity.material[v::Eta]==-.5 &&
            supplied.points.at(0).velocity.layer==1 &&
            supplied.points[0].velocity.ratio[v::Vph].ready(),"Supplied finite-layer eta");
    for (int index : {-2,0,2}) {
        try {v::forced(m,.5,1,solid,{},{{index,0.}});}
        catch (const std::invalid_argument&) {continue;}
        throw std::runtime_error("Invalid eta index");
    }
    for (double f : {0.,1.}) {
        values[2]=f;
        const auto hs=rock(values);
        const auto fixed=v::forced({{},{},hs},.5,1,solid);
        const auto& row=fixed.layers.at(0);
        require(row.stiffness.ratio[0].ready() &&
                fixed.logarithmic(row.velocity).ratio[0].status==Status::UndefinedCoordinate,
                "Undefined inverse at A=2L");
        try {
            auto supplied=v::forced({{},{},hs},.5,1,solid,{},{{-1,-.5}});
            require(f==0,"Accepted inconsistent eta");
            const auto& speed=supplied.layers.at(0).velocity;
            check(ready(speed.ratio[v::Eta]),0,"Singular forward eta derivative");
            check(ready(speed.ratio[v::Vph]),(ready(row.stiffness.ratio[v::A])-
                  ready(row.stiffness.ratio[v::F])*.5)*(6*speed.material[v::Vph]),"Supplied eta");
        } catch (const std::invalid_argument&) {
            require(f!=0,"Rejected supplied eta");
        }
    }
    for (double a : {std::nextafter(8.,0.),std::nextafter(8.,9.)}) {
        values[0]=a;
        const auto hs=rock(values);
        const auto r=v::forced({{},{},hs},.5,1,solid);
        const auto& row=r.layers.at(0);
        check(ready(row.velocity.ratio[v::Eta]),ready(row.stiffness.ratio[v::F])*(a-8),
              "Adjacent stiffness");
        require(row.velocity.material[v::Eta]==1/(a-8),"Incorrect adjacent eta");
    }
}

static void isotropic() {
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const auto crust=createIsotropicParameters(3.2,5.8,2.7);
    const Layers layers{water(g),crust};
    const std::vector<double> h{3.,20.}, depths{0.,10.,20.,25.};
    const Stack m(layers,h,hs);
    const double w=2*M_PI/100;
    const auto iso=ck::local(m,w,CowlingSolid(g),3.8,4.25,depths);
    const auto vti=v::local(m,w,VtiCowlingSolid(g),3.8,4.25,depths);
    auto compare=[](const auto& left,const auto& right) {
        for (size_t i=0;i<left.size();++i) {
            const auto& a=left[i];
            const auto& b=right.at(i).velocity;
            auto axes=[](const auto& x,const auto& y) {
                check(ready(x[0]),ready(y[v::Vsv])+ready(y[v::Vsh]),"Isotropic Vs");
                check(ready(x[1]),ready(y[v::Vph])+ready(y[v::Vpv]),"Isotropic Vp");
                check(ready(x[2]),ready(y[v::Density]),"Isotropic density");
            };
            axes(a.c,b.c);
            axes(a.ratio,b.ratio);
            axes(a.eta,b.eta);
        }
    };
    compare(iso.layers,vti.layers);
    compare(iso.points,vti.points);
    for (const auto& test : weak) {
        auto p=hs;
        p.c11=test.a;
        const double frequency=2*M_PI/10;
        const auto near=v::forced({{},{},p},frequency,frequency/4,VtiCowlingSolid(test.gs),{600});
        check(ready(near.points.at(0).compression.ratio[0]),test.point,"Nearly isotropic strain");
    }
    // Unit-pressure modal products from test_fast_decay_reference.
    const double refs[][4]={{0.,9.077007415188255e-73,7.946979800940677e-73,2.54157966787337e-72},
        {1.e-15,1.6300633946006877e-69,1.5159990396838235e-69,9.64615336608912e-69},
        {g,1.4954337295694256e-43,1.3928031648267986e-43,8.997808380865662e-43}};
    for (const auto& [gs,point,finite,tail] : refs) {
        const auto split=v::forced({{hs,hs},{600,1},hs},10*w,10*w/4,VtiCowlingSolid(gs),{600});
        auto vp=[](const v::Row& r) { return ready(r.compression.ratio[0])*(2*3.3*8); };
        for (const auto& r : split.points) check(vp(r),point,"Weak compression");
        check(vp(split.layers.at(1)),finite,"Weak compression interval");
        check(vp(split.layers.at(2)),tail,"Weak compression tail");
    }
}

static void diagnostics() {
    const auto hs=rock(beds[5].stack[0]);
    const double w=2*M_PI/100;
    const VtiCowlingSolid solid(g);
    const auto node=v::local({{water(0)},{node_depth},hs},w,solid,4.19,4.2);
    const auto& s=node.layers.at(0).stiffness;
    require(s.c[0].ready() && s.ratio[0].status==Status::PressureNode,"Pressure node");
    const Layers layers{water(g)};
    const std::vector<double> h{3};
    const Stack m(layers,h,hs);
    const auto deep=v::external_gravity(m,20*w,solid);
    require(ready(deep.layers.at(0).stiffness.c[0]).project().range==ck::Range::Underflow &&
            ready(deep.layers[0].stiffness.x[0]).fraction!=0,"Deep scaled phase");
    const int n=deep.mode->evaluations;
    const auto exact=v::external_gravity(m,20*w,solid,{},n+2);
    const auto shortfall=v::external_gravity(m,20*w,solid,{},n+1);
    require(exact.diagnostics.status==Status::Ready && exact.diagnostics.evaluations==n+2 &&
            shortfall.diagnostics.status==Status::Budget && shortfall.mode && shortfall.layers.empty(),
            "Kernel evaluation budget");
    auto bad=hs;
    bad.c13=std::numeric_limits<double>::quiet_NaN();
    try {v::forced({{},{},bad},w,.1,solid);}
    catch (const std::invalid_argument&) {return;}
    throw std::runtime_error("Nonfinite stiffness accepted");
}

// Integrate the point kernels independently of the slab moment series.
static void quadrature() {
    const auto& b=beds[1];
    const auto crust=rock(b.stack[0]), hs=rock(b.stack[1]);
    const VtiCowlingSolid solid(g);
    const Layers layers{crust};
    const std::vector<double> heights{20.};
    const Stack m(layers,heights,hs);
    // Nodes and weights for the eight-point Gauss-Legendre rule.
    const double nodes[]={.1834346424956498,.525532409916329,.7966664774136267,.9602898564975363};
    const double weights[]={.362683783378362,.3137066458778873,.2223810344533745,.1012285362903763};
    std::vector<double> depths;
    for (int i=3;i>=0;--i) depths.push_back(10*(1-nodes[i]));
    for (double x : nodes) depths.push_back(10*(1+x));
    const auto r=v::forced(m,b.omega,b.k,solid,depths);
    const auto split=v::forced({{crust,crust},{7.,13.},hs},b.omega,b.k,solid);
    for (size_t j=0;j<6;++j) {
        for (auto key : {&v::Row::stiffness,&v::Row::velocity}) {
            auto get=[&](const v::Row& row) { return ready((row.*key).ratio[j]); };
            Scaled sum;
            for (size_t i=0;i<4;++i)
                sum=sum+(get(r.points.at(3-i))+get(r.points.at(4+i)))*(10*weights[i]);
            check(sum,get(r.layers.at(0)),"Integrated point kernels");
            check(get(split.layers.at(0))+get(split.layers.at(1)),sum,"Split finite layer");
        }
    }
}

static void conditioning() {
    // Independent high-precision Gram determinants at a zero of the
    // completed-square term, for a finite interval and for the tail.
    using v::integration::remainder_weight;
    check(remainder_weight(1,1.e-8,.25,-std::expm1(-.5)/2),1.0119774542003133e-19,
          "Finite Gram remainder");
    check(remainder_weight(1,1.e-8,std::numeric_limits<double>::infinity(),.5),
          1.2499999750000003e-17,"Infinite Gram remainder");
    const auto hs=createIsotropicParameters(4.5,8.,3.3);
    const VtiCowlingSolid zero(0);
    for (const auto& r : sediments) {
        const auto p=createIsotropicParameters(r.vs,r.vs==.05 ? 1.5 : 1.,1.9);
        const auto f=v::forced({{p},{.5},hs},r.w,1,zero);
        const auto& layer=f.layers.at(0);
        check(ready(layer.stiffness.ratio[v::C]),r.c,"Soft C");
        check(ready(layer.stiffness.ratio[v::F]),r.f,"Soft F");
        check(ready(layer.compression.ratio[0]),r.projection,"Soft projected strain");
        const auto tail=v::forced({{},{},p},r.w,1,zero,{120});
        check(ready(tail.points.at(0).compression.ratio[0]),r.deep,"Rounded isotropic stiffness");
    }
    const auto r=v::forced({{},{},hs},4.5*(1-1.e-13),1,zero,{3.e6});
    const auto& remote=r.points.at(0);
    require(ready(remote.stiffness.ratio[v::A]).fraction!=0 &&
            remote.compression.ratio[0].status==Status::Numerical,
            "Fast attenuation must not erase resolved slow derivatives");
    require(v::forced({{},{},hs},5.,1,zero).diagnostics.status==Status::Untrapped,
            "Untrapped forcing");

    // Isolate the diagnostic rules independently of the root solver.
    const Layers layers;
    const std::vector<double> h;
    const Stack m(layers,h,hs);
    auto sample=ck::detail::sample<v::integration::Accumulator>(m,{},zero,1,1,1);
    sample.displacement={};
    v::Result out(m,{});
    out.k=1;
    ck::detail::assemble(out,m,{},sample,sample,sample,sample);
    const auto& row=out.layers.at(0).stiffness;
    require(row.ratio[0].ready() && out.logarithmic(row).ratio[0].status==Status::DisplacementNode,
            "Displacement node");
    sample.water_flux=sample.solid_flux*(-1.);
    require(ck::detail::check_flux(out.diagnostics,sample,sample,sample,sample)==Status::Degenerate,
            "Unresolved flux");
}

int main() {
    conditioning();
    quadrature();
    references();
    decay();
    coordinates();
    isotropic();
    diagnostics();
    std::cout<<"Maximum relative kernel error "<<worst<<'\n';
}
