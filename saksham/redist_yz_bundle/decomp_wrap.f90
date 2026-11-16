! decomp_wrap.f90 - C-callable layer over 2DECOMP&FFT for redist_yz.c (method "library", rows P17-P18)
!
! The library is Fortran; these bind(C) routines expose only what the benchmark needs:
!   yz_init      set up the p_row x p_col pencil grid for an nx x ny x nz tensor
!   yz_boxes     this rank's y-pencil and z-pencil (1-based start, size per dimension)
!   yz_transpose y-pencils -> z-pencils (complex double), the timed call
!   yz_finalize  release the library's communicators (does not call MPI_Finalize)
!
! Arrays are Fortran (x, y, z) with x fastest, the same memory layout as the C boxes.
! Written for 2decomp-fft v2.x (github.com/2decomp-fft/2decomp-fft). For the old 1.x
! release, remove the "use decomp_2d_constants" line (mytype lives in decomp_2d there).
module decomp_wrap
  use iso_c_binding
  use decomp_2d
  use decomp_2d_constants, only: mytype
  implicit none
contains

  subroutine yz_init(nx, ny, nz, prow, pcol) bind(C, name="yz_init")
    integer(c_int), value :: nx, ny, nz, prow, pcol
    integer :: p_row, p_col
    if (mytype /= c_double) then
      print *, "decomp_wrap: 2DECOMP&FFT must be built in double precision"
      stop 1
    end if
    p_row = prow     ! copies: decomp_2d_init may modify its grid arguments
    p_col = pcol
    ! complex_pool: v2.1+ keeps transpose buffers in a memory pool that only holds real
    ! arrays by default; a complex transpose then aborts with "No shape available".
    call decomp_2d_init(int(nx), int(ny), int(nz), p_row, p_col, complex_pool=.true.)
  end subroutine yz_init

  subroutine yz_boxes(ys, ysz, zs, zsz) bind(C, name="yz_boxes")
    integer(c_int), intent(out) :: ys(3), ysz(3), zs(3), zsz(3)
    ys = ystart
    ysz = ysize
    zs = zstart
    zsz = zsize
  end subroutine yz_boxes

  subroutine yz_transpose(ain, aout) bind(C, name="yz_transpose")
    complex(c_double_complex), intent(in)  :: ain(ysize(1), ysize(2), ysize(3))
    complex(c_double_complex), intent(out) :: aout(zsize(1), zsize(2), zsize(3))
    call transpose_y_to_z(ain, aout)
  end subroutine yz_transpose

  subroutine yz_finalize() bind(C, name="yz_finalize")
    call decomp_2d_finalize()
  end subroutine yz_finalize

end module decomp_wrap
