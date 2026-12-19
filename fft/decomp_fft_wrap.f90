! C-callable wrapper over 2DECOMP&FFT's 3D complex FFT, for fft/decomp_fft.c.
! Input in x-pencils, output in z-pencils, on a p_row x p_col grid (p_row = 1: z-slabs -> y-slabs).
module decomp_fft_wrap
  use iso_c_binding
  use decomp_2d
  use decomp_2d_constants
  use decomp_2d_fft
  use decomp_2d_mpi, only: dims
  implicit none
contains

  ! prow, pcol: the grid; on return, the grid 2DECOMP uses
  subroutine d2d_fft_init(nx, ny, nz, prow, pcol) bind(C, name="d2d_fft_init")
    integer(c_long), value :: nx, ny, nz
    integer(c_int), intent(inout) :: prow, pcol
    integer :: p_row, p_col
    p_row = prow
    p_col = pcol
    decomp_log = D2D_LOG_QUIET   ! otherwise every run appends to decomp_2d_setup.log in the current folder
    call decomp_2d_init(int(nx), int(ny), int(nz), p_row, p_col, complex_pool=.true.)
    call decomp_2d_fft_init(PHYSICAL_IN_X)
    prow = dims(1)
    pcol = dims(2)
  end subroutine d2d_fft_init

  ! This rank's input (x-pencil) and output (z-pencil) boxes, 0-based starts, x fastest in memory
  subroutine d2d_fft_boxes(in_lo, in_n, out_lo, out_n) bind(C, name="d2d_fft_boxes")
    integer(c_long), intent(out) :: in_lo(3), in_n(3), out_lo(3), out_n(3)
    in_lo = xstart - 1
    in_n = xsize
    out_lo = zstart - 1
    out_n = zsize
  end subroutine d2d_fft_boxes

  subroutine d2d_fft_forward(in, out) bind(C, name="d2d_fft_forward")
    complex(c_double_complex), intent(in) :: in(xsize(1), xsize(2), xsize(3))
    complex(c_double_complex), intent(out) :: out(zsize(1), zsize(2), zsize(3))
    call decomp_2d_fft_3d(in, out, DECOMP_2D_FFT_FORWARD)
  end subroutine d2d_fft_forward

  subroutine d2d_fft_backward(out, back) bind(C, name="d2d_fft_backward")
    complex(c_double_complex), intent(in) :: out(zsize(1), zsize(2), zsize(3))
    complex(c_double_complex), intent(out) :: back(xsize(1), xsize(2), xsize(3))
    call decomp_2d_fft_3d(out, back, DECOMP_2D_FFT_BACKWARD)
  end subroutine d2d_fft_backward

  subroutine d2d_fft_finalize() bind(C, name="d2d_fft_finalize")
    call decomp_2d_fft_finalize
    call decomp_2d_finalize
  end subroutine d2d_fft_finalize

end module decomp_fft_wrap
