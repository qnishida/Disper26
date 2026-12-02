program dispersion
  use disper26_api
  implicit none
  type(model) :: earth
  type(mode_solution) :: solution
  type(api_status) :: status
  real(c_double) :: velocity

  call create_model([0._c_double, 10._c_double], "layer_cake", earth, status, &
       vs=[3._c_double, 4.5_c_double], vp=[5.2_c_double, 8._c_double], rho=[2.5_c_double, 3.3_c_double])
  call check_status()
  call compute_dispersion(earth, 5._c_double, solution, status)
  call check_status()
  call solution%phase_velocity(velocity, status)
  call check_status()
  print '(f5.3,a)', velocity, " km/s"
contains
  subroutine check_status()
    if (.not. status%ok()) then
      print '(a)', status%message
      error stop 1
    end if
  end subroutine check_status
end program dispersion
