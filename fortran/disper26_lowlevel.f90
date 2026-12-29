! Re-export the flat-model interface so both import paths share one type
! and the same procedures, including their optional arguments and status codes.
! Keep both lists and test_fortran_lowlevel.f90 in sync with disper26.f90.
module disper26_lowlevel
  use disper26, only: c_double, physical_parameters, create_isotropic_parameters, create_vti_layer_from_depth, &
      search_roots, compute_group_velocity_ad, compute_hv_ratio, &
      compute_dispersion_romberg_velocity_iso, compute_dispersion_romberg_velocity_vti, &
      DISPER26_OK, DISPER26_INVALID_ARGUMENT, DISPER26_BUFFER_TOO_SMALL, DISPER26_CALCULATION_FAILED
  implicit none
  private
  public :: c_double, physical_parameters, create_isotropic_parameters, create_vti_layer_from_depth
  public :: search_roots, compute_group_velocity_ad, compute_hv_ratio
  public :: compute_dispersion_romberg_velocity_iso, compute_dispersion_romberg_velocity_vti
  public :: DISPER26_OK, DISPER26_INVALID_ARGUMENT, DISPER26_BUFFER_TOO_SMALL, DISPER26_CALCULATION_FAILED
end module disper26_lowlevel
