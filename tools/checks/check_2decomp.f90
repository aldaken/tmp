! tools/install.sh check: 2DECOMP&FFT pencil transposes x -> y -> z and back.
! Every element must arrive at its global position, and the round trip must return the input exactly.
program check_2decomp
  use mpi
  use decomp_2d
  use decomp_2d_constants
  use decomp_2d_mpi
  implicit none
  integer, parameter :: n = 24
  integer :: ierr, i, j, k, p_row = 0, p_col = 0, nbad, nbad_all
  complex(mytype), allocatable :: x(:, :, :), y(:, :, :), z(:, :, :), x2(:, :, :)

  call MPI_Init(ierr)
  decomp_log = D2D_LOG_QUIET   ! otherwise each run appends to decomp_2d_setup.log in the current folder
  call decomp_2d_init(n, n, n, p_row, p_col, complex_pool=.true.)   ! complex data needs the complex pool
  ! opt_global: arrays are indexed by global positions (xstart..xend), as the loops below use
  call alloc_x(x, opt_global=.true.); call alloc_y(y, opt_global=.true.)
  call alloc_z(z, opt_global=.true.); call alloc_x(x2, opt_global=.true.)

  do k = xstart(3), xend(3); do j = xstart(2), xend(2); do i = xstart(1), xend(1)
    x(i, j, k) = val(i, j, k)
  end do; end do; end do

  call transpose_x_to_y(x, y)
  call transpose_y_to_z(y, z)
  nbad = 0
  do k = zstart(3), zend(3); do j = zstart(2), zend(2); do i = zstart(1), zend(1)
    if (z(i, j, k) /= val(i, j, k)) nbad = nbad + 1
  end do; end do; end do
  call transpose_z_to_y(z, y)
  call transpose_y_to_x(y, x2)
  nbad = nbad + count(x2 /= x)

  call MPI_Allreduce(nbad, nbad_all, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierr)
  if (nrank == 0) then
    if (nbad_all == 0) then
      print '(a,i0,a,i0,a,i0,a)', '2DECOMP&FFT transposes, ', n, '^3 on a ', dims(1), ' x ', dims(2), ' grid: ok'
    else
      print '(a,i0,a)', '2DECOMP&FFT transposes: ', nbad_all, ' elements WRONG'
    end if
  end if
  call decomp_2d_finalize
  call MPI_Finalize(ierr)
  if (nbad_all /= 0) error stop 1

contains
  complex(mytype) function val(i, j, k)
    integer, intent(in) :: i, j, k
    val = cmplx(i + 100 * j, 10000 * k, kind=mytype)
  end function val
end program check_2decomp
