program test_fortran_lowlevel
  use disper26_api, only: material, api_status, API_OK, create_isotropic_parameters
  use disper26, only: legacy_layer => physical_parameters, legacy_search => search_roots
  ! Import every name explicitly to check that the aggregate exposes the full interface.
  use disper26_lowlevel, only: c_double, physical_parameters, make_layer => create_isotropic_parameters, &
      create_vti_layer_from_depth, search_roots, compute_group_velocity_ad, compute_hv_ratio, &
      compute_dispersion_romberg_velocity_iso, compute_dispersion_romberg_velocity_vti, &
      DISPER26_OK, DISPER26_INVALID_ARGUMENT, DISPER26_BUFFER_TOO_SMALL, DISPER26_CALCULATION_FAILED
  implicit none
  type(legacy_layer) :: layer
  type(physical_parameters) :: halfspace
  type(material) :: solid
  type(api_status) :: result
  real(c_double), allocatable :: roots(:), reference(:)
  real(c_double), parameter :: omega=2.0_c_double*acos(-1.0_c_double)/5.0_c_double
  integer :: status
  character(512) :: message

  layer=make_layer(3.2_c_double,5.8_c_double,2.6_c_double)
  halfspace=make_layer(4.5_c_double,8.0_c_double,3.3_c_double)
  call create_isotropic_parameters(3.2_c_double,5.8_c_double,2.6_c_double,solid,result)
  if (result%code/=API_OK .or. solid%rho/=layer%rho) error stop 'Mixed constructor imports failed'

  call legacy_search([layer],[15.0_c_double],halfspace,omega,2.0_c_double,4.4_c_double,200,'Rayleigh', &
                     reference,status,message)
  if (status/=DISPER26_OK .or. size(reference)==0) error stop 'Legacy search failed'
  call search_roots([layer],[15.0_c_double],halfspace,omega,2.0_c_double,4.4_c_double,200,'Rayleigh', &
                    roots,status,message)
  if (status/=DISPER26_OK .or. size(roots)/=size(reference)) error stop 'Low-level root count changed'
  if (any(roots/=reference)) error stop 'The same search returned different roots'

  call search_roots([layer],[15.0_c_double],halfspace,omega,2.0_c_double,4.4_c_double,0,'Rayleigh', &
                    roots,status,message)
  if (status/=DISPER26_INVALID_ARGUMENT .or. size(roots)/=0 .or. len_trim(message)==0) &
      error stop 'Low-level argument error was lost'
end program test_fortran_lowlevel
