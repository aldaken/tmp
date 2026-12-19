! M4 with 2DECOMP&FFT (see m4.h): its pencil transposes, callable from C.
! 2DECOMP keeps one decomposition per process (module state), so one 2decomp plan at a time.
! Arrays are Fortran (x, y, z), x fastest: the same memory layout as the C boxes.
module m4_decomp
  use iso_c_binding
  use decomp_2d
  use decomp_2d_constants
  implicit none
contains

  ! The p_row x p_col grid on communicator fcomm (Fortran handle). On return, this rank's x-, y- and
  ! z-pencil: 0-based starts lo(1:3), lo(4:6), lo(7:9) and sizes n(...).
  subroutine m4d_init(nx, ny, nz, prow, pcol, fcomm, lo, n) bind(C, name="m4d_init")
    integer(c_long), value :: nx, ny, nz
    integer(c_int), value :: prow, pcol, fcomm
    integer(c_long), intent(out) :: lo(9), n(9)
    integer :: p_row, p_col
    p_row = prow   ! copies: decomp_2d_init may change its grid arguments
    p_col = pcol
    decomp_log = D2D_LOG_QUIET   ! otherwise every run appends to decomp_2d_setup.log
    call decomp_2d_init(int(nx), int(ny), int(nz), p_row, p_col, comm=int(fcomm), complex_pool=.true.)
    lo(1:3) = xstart - 1
    n(1:3) = xsize
    lo(4:6) = ystart - 1
    n(4:6) = ysize
    lo(7:9) = zstart - 1
    n(7:9) = zsize
  end subroutine m4d_init

  subroutine m4d_x_to_y(a, b) bind(C, name="m4d_x_to_y")
    complex(c_double_complex), intent(in) :: a(xsize(1), xsize(2), xsize(3))
    complex(c_double_complex), intent(out) :: b(ysize(1), ysize(2), ysize(3))
    call transpose_x_to_y(a, b)
  end subroutine m4d_x_to_y

  subroutine m4d_y_to_z(a, b) bind(C, name="m4d_y_to_z")
    complex(c_double_complex), intent(in) :: a(ysize(1), ysize(2), ysize(3))
    complex(c_double_complex), intent(out) :: b(zsize(1), zsize(2), zsize(3))
    call transpose_y_to_z(a, b)
  end subroutine m4d_y_to_z

  subroutine m4d_finalize() bind(C, name="m4d_finalize")
    call decomp_2d_finalize()
  end subroutine m4d_finalize

end module m4_decomp
