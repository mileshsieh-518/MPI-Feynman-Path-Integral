from mpi4py import MPI
import numpy as np 

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# ======All Parameter =====
hbar = 1.0
m    = 1.0

# ====== Space Grid ======
Nx = 400
x_min, x_max = -15.0,300.0
x = np.linspace(x_min,x_max,Nx)
dx = x[1]-x[0]

# ====== Time Grid =====
Nt = 100
t_max = 100.0
t_grid = np.linspace(0.0, t_max, Nt)
dt = t_grid[1] - t_grid[0]

# =====Initial Wavefunction =====


p0 = 1.0
delta = 2.0 # the width of the wavepocket

norm = (1/(np.pi*delta**2))**0.25
psi_init = norm * np.exp(-(x**2)/(2*delta**2)+1j*p0*x/hbar)

# ======== Free Particle Propagator
def K(xb,xa,t):
    F=0.05
    return np.sqrt(m/(2j*np.pi*hbar*t)) * np.exp((1j/hbar)*((m*(xb-xa)**2/(2*t))+(F*t*(xa+xb)/2)-(F**2*t**3/(24*m))))

# ======= Split x ======
local_N = Nx // size
start = rank * local_N
end  = (rank+1)* local_N
x_local = x[start:end]

# ===== Debug-->rank=0 store all time of psi_t, other ranks do not =====
if rank ==0:
    psi_t = np.zeros((Nt,Nx),dtype=complex)
    psi_t[0, :] = psi_init
else:
    psi_t = None

psi_local = psi_init[start:end].copy()   

# ===== Integral =======
for n in range(1,Nt):
    tb = t_grid[n]
    psi_local = np.zeros(local_N, dtype=complex)

    for i_local,xb in enumerate(x_local):
        s = 0.0 + 0.0j
        for j,xa in enumerate(x):
            s += K(xa,xb,tb)*psi_init[j]*dx
        psi_local[i_local]=s
    
    if rank == 0:
        recvbuf = psi_t[n, :]
    else:
        recvbuf = None

    comm.Gather(psi_local, recvbuf, root=0)

if rank == 0:
    np.save("psi_t_constant_force.npy", psi_t)
    np.save("x_grid_constant_force.npy", x)
    np.save("t_grid_constant_force.npy", t_grid)





