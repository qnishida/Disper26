#include <disper26/api_c.h>
#include <stdio.h>

int main(void) {
    const double depths[] = {0., 10.};
    /* Each point supplies Vs, Vp (km/s) and density (g/cm^3). */
    const double material[] = {3., 5.2, 2.5, 4.5, 8., 3.3};
    d26_api_model *model = NULL;
    d26_api_solution *solution = NULL;
    d26_api_result *info = NULL;
    char message[512];
    size_t rows, cols;
    double velocity;
    int status = d26_api_create_model(2, depths, "layer_cake", "isotropic", material, 3,
                                      NULL, NULL, NULL, &model, message, sizeof message);
    if (status == D26_API_OK)
        status = d26_api_compute_dispersion(model, 5., "Rayleigh", 0, NULL, NULL,
                                            &solution, message, sizeof message);
    if (status == D26_API_OK)
        status = d26_api_solution_info(solution, &info, message, sizeof message);
    if (status == D26_API_OK)
        status = d26_api_result_numeric(info, "phase_velocity", &velocity, 1,
                                        &rows, &cols, message, sizeof message);
    if (status == D26_API_OK)
        printf("%.3f km/s\n", velocity);
    else
        fprintf(stderr, "%s\n", message);
    d26_api_result_release(info);
    d26_api_solution_release(solution);
    d26_api_model_release(model);
    return status == D26_API_OK ? 0 : 1;
}
