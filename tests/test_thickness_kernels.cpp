
#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <iomanip>
#include <Eigen/Dense>
#include <unsupported/Eigen/AutoDiff>
#include <algorithm> // for find_if

// Include source directly to access internal helpers if needed, or just headers if properly separated.
// Since disper26 is header-only style:
#include "../src/disper26.cpp"
#include "../src/sensitivity_utils.hpp"

using namespace std;

// --- Helper to find kernel ---
double get_kernel_val(const vector<SensitivityKernel>& kernels, string param, int layer_idx, string type="c") {
    auto it = find_if(kernels.begin(), kernels.end(), [&](const SensitivityKernel& k){
        return k.parameterName == param && k.layerIndex == layer_idx;
    });
    if (it != kernels.end()) {
        if (type == "c") return it->d_PhaseVelocity;
        if (type == "U") return it->d_GroupVelocity;
        if (type == "HV") return it->d_HVRatio;
    }
    throw std::runtime_error("Missing kernel " + param + " for " + type);
}

bool has_kernel(const vector<SensitivityKernel>& kernels, string param) {
    auto it = find_if(kernels.begin(), kernels.end(), [&](const SensitivityKernel& k){
        return k.parameterName == param;
    });
    return (it != kernels.end());
}

template<class Function>
double bisect_near_root(Function f, double guess, int iterations) {
    double lo = guess - 0.05, hi = guess + 0.05;
    double flo = f(lo);
    const double fhi = f(hi);
    if (!std::isfinite(flo) || !std::isfinite(fhi))
        throw std::runtime_error("Nonfinite dispersion at bracket endpoint");
    if (flo == 0.0) return lo;
    if (fhi == 0.0) return hi;
    if (std::signbit(flo) == std::signbit(fhi))
        throw std::runtime_error("Perturbed dispersion root is not bracketed");
    for (int i = 0; i < iterations; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fm = f(mid);
        if (!std::isfinite(fm)) throw std::runtime_error("Nonfinite dispersion inside bracket");
        if (fm == 0.0) return mid;
        if (std::signbit(flo) == std::signbit(fm)) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// --- Main Test ---
int main() {
    cout << "=== Test: Optional Thickness Sensitivity Kernels ===" << endl;
    
    // Model Setup (Isotropic 1 Layer + HS)
    PhysicalParameters<double> L1, HS;
    L1 = createIsotropicParameters(1.5, 3.0, 2.0); // Vs, Vp, Rho
    HS = createIsotropicParameters(2.5, 4.5, 2.5);

    double H0 = 10.0;
    
    vector<PhysicalParameters<double>> layers = {L1};
    vector<double> thicknesses = {H0};
    
    double freq = 0.3;
    
    // Find Root
    auto func = [&](double c) {
        double w = 2.0*M_PI*freq;
        return calculateDispersionFunction(layers, thicknesses, HS, w, c, WaveType::Rayleigh)(4);
    };
    vector<double> roots = searchRoots(func, 1.5, 2.5, 0.01);
    if (roots.empty()) {
        cerr << "Error: No roots found." << endl;
        return 1;
    }
    double root_c = roots[0];
    cout << "Root c: " << root_c << endl;
    
    // 1. Test Default Behavior (No Thickness)
    {
        cout << "\n--- Test 1: Default Behavior (computeThickness=false) ---" << endl;
        auto kernels = computeSensitivityKernelsFullAD(layers, thicknesses, HS, freq, root_c, WaveType::Rayleigh, SensitivityMode::Isotropic, false);
        
        bool found = has_kernel(kernels, "Thickness");
        cout << "Has 'Thickness' kernel? " << (found ? "YES" : "NO") << endl;
        
        if (found) {
            cerr << "FAILURE: Thickness kernel present when disabled." << endl;
            return 1;
        } else {
            cout << "SUCCESS: Thickness kernel absent as expected." << endl;
        }
    }
    
    // 2. Test Enabled Behavior (With Thickness)
    {
        cout << "\n--- Test 2: Enabled Behavior (computeThickness=true) ---" << endl;
        auto kernels = computeSensitivityKernelsFullAD(layers, thicknesses, HS, freq, root_c, WaveType::Rayleigh, SensitivityMode::Isotropic, true);
        
        bool found = has_kernel(kernels, "Thickness");
        cout << "Has 'Thickness' kernel? " << (found ? "YES" : "NO") << endl;
        
        if (!found) {
             cerr << "FAILURE: Thickness kernel missing when enabled." << endl;
             return 1;
        }
        
        double dc_dH = get_kernel_val(kernels, "Thickness", 0, "c");
        double dU_dH = get_kernel_val(kernels, "Thickness", 0, "U");
        double dHV_dH = get_kernel_val(kernels, "Thickness", 0, "HV");
        
        cout << "dc/dH: " << dc_dH << endl;
        cout << "dU/dH: " << dU_dH << endl;
        cout << "dHV/dH: " << dHV_dH << endl;
        
        // Validate against known reliable FD value from previous experiments
        // Or run a quick self-contained FD checking (sanity check)
        
        cout << "Running quick FD sanity check..." << endl;
        double dh = 1e-4;
        auto f_c = [&](double h, double c_guess) {
             // quick search
             auto func_h = [&](double c) {
                 double w = 2.0*M_PI*freq;
                 return calculateRayleighDispersion(layers, {h}, HS, w, c, NormalizationMode::VectorNorm)(4);
             };
             return bisect_near_root(func_h, c_guess, 50);
        };
        
        double c_p = f_c(H0+dh, root_c);
        double c_m = f_c(H0-dh, root_c);
        double dc_dH_FD = (c_p - c_m)/(2.0*dh);
        
        cout << "FD dc/dH: " << dc_dH_FD << endl;
        if (!std::isfinite(dc_dH) || !std::isfinite(dc_dH_FD) || abs(dc_dH - dc_dH_FD) > 1e-4) {
             cerr << "FAILURE: AD dc/dH mismatch." << endl;
             return 1;
        } else {
             cout << "SUCCESS: AD dc/dH matches FD." << endl;
        }

        // Verify dU/dH (Section 6.3 Eq. 27) against central finite differences
        // for both Rayleigh and Love waves.
        auto check_dU_dH = [&](WaveType wave_type, const char* label) -> bool {
            auto root_for = [&](double h, double f_hz, double c_hint) {
                auto fn = [&](double c) {
                    double w = 2.0 * M_PI * f_hz;
                    return calculateDispersionFunction(layers, {h}, HS, w, c, wave_type)(4);
                };
                return bisect_near_root(fn, c_hint, 60);
            };
            auto group_vel_for = [&](double h, double c_hint) {
                double c0 = root_for(h, freq, c_hint);
                return calculateGroupVelocityFullAD(layers, {h}, HS, 2.0 * M_PI * freq, c0, wave_type);
            };
            auto f_wave = [&](double c) {
                return calculateDispersionFunction(layers, thicknesses, HS, 2.0 * M_PI * freq, c, wave_type)(4);
            };
            auto wroots = searchRoots(f_wave, 1.5, 2.5, 0.01);
            if (wroots.empty()) {
                cerr << "FAILURE: no " << label << " root found." << endl;
                return false;
            }
            double cw = wroots[0];
            auto kw = computeSensitivityKernelsFullAD(layers, thicknesses, HS, freq, cw, wave_type, SensitivityMode::Isotropic, true);
            double dU_ad = get_kernel_val(kw, "Thickness", 0, "U");
            double dh_u = 1e-4;
            double U_p = group_vel_for(H0 + dh_u, cw);
            double U_m = group_vel_for(H0 - dh_u, cw);
            double dU_fd = (U_p - U_m) / (2.0 * dh_u);
            double rel_err = std::abs(dU_ad - dU_fd) / std::max(1.0, std::abs(dU_fd));
            cout << label << " dU/dH AD=" << setprecision(12) << dU_ad
                 << " FD=" << dU_fd << " rel_err=" << rel_err << endl;
            if (!std::isfinite(dU_ad) || !std::isfinite(dU_fd) || rel_err > 1e-6) {
                cerr << "FAILURE: " << label << " AD dU/dH mismatch." << endl;
                return false;
            }
            return true;
        };
        if (!check_dU_dH(WaveType::Rayleigh, "Rayleigh")) return 1;
        if (!check_dU_dH(WaveType::Love, "Love")) return 1;
    }

    return 0;
}
