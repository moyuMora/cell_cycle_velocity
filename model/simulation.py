import cupy as cp
import cupy_general as cg
import sio as sio

sio.setchdir('./model')

# global parameters: Simulation Index, Simulation Size, Time Step,
# nutrient parameters: Grid Number, Concentration, Diffusion, Consumption,
# particle parameters: Max Particle Number, Max Particle Length, Radius, Elastic Modulus, Friction, Noise of xy, Noise of orientation, Growth Rate, noise of orientation while deviding,
# particle parameters: trasmission velocity, transmission time,
# info parameters: Info Step, Save Step, Total Step, Seed

# PHI <- phi/k in the paper
SI, L, DT,\
N, C0, D, K,\
MAX_PNUM, MAX_L, R, E, MU, EP, ET, PHI, EA,\
V_TRANS, T_TRANS,\
INFO_STEP, SAVE_STEP, TOTAL_STEP, SEED\
= sio.read_param()

cp.random.seed(SEED)

DX = L/N
BOX_DEPTH = 100

# nutrient grid
nu = cp.zeros((N, N), cp.float64)

# differential 
kx, ky = cg.getKxy(N, DX)
d2_k = -(kx**2 + ky**2)
lin_factor = cp.exp(D*d2_k*DT)

# particle pos
x = cp.zeros(MAX_PNUM, cp.float64)
y = cp.zeros(MAX_PNUM, cp.float64)

# particle orientation
th = cp.zeros(MAX_PNUM, cp.float64)
nx = cp.zeros(MAX_PNUM, cp.float64)
ny = cp.zeros(MAX_PNUM, cp.float64)

# particle length
l = cp.zeros(MAX_PNUM, cp.float64)

# particle force
fx = cp.zeros(MAX_PNUM, cp.float64)
fy = cp.zeros(MAX_PNUM, cp.float64)

# particle torque
tau = cp.zeros(MAX_PNUM, cp.float64)

# division count down, after 3*T_TRANS of division we no longer consider transmission
dct = cp.zeros(MAX_PNUM, cp.float64)

# particle box
bn = int(L//MAX_L + 1)

# particle number
pn: int = 1

def init():
    # set nutrient concentration
    nu.fill(C0)

    # set the initial particles
    i = 0
    x[i] = L/2 
    y[i] = L/2 
    th[i] = (cp.random.rand()*2-1)*cp.pi
    nx[i] = cp.cos(th[i])
    ny[i] = cp.sin(th[i])
    l[i] = MAX_L/2

    
_interaction = cp.RawKernel(
    r'''
    extern "C" __device__ __forceinline__ double distance2(
        double x1, double y1, double nx1, double ny1, double s1,
        double x2, double y2, double nx2, double ny2, double s2
    ){
        double p1x = x1 + s1*nx1;
        double p1y = y1 + s1*ny1;
        double p2x = x2 + s2*nx2;
        double p2y = y2 + s2*ny2;
        return (p1x-p2x)*(p1x-p2x) + (p1y-p2y)*(p1y-p2y);
    }

    extern "C" __global__ void interaction(
        const int pn, const double *x, const double *y, const double *l, const double *nx, const double *ny,
        const double E, const double R,
        const int *box, const double bs, const int bn, const int *bd, const int box_depth, 
        double *fx, double *fy, double *tau
    ){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= pn) return;

        int bx = (int)(x[i]/bs);
        int by = (int)(y[i]/bs);
        for (int bi = bx-1; bi <= bx+1; bi++){
            if (bi < 0 || bi >= bn) continue;

            for (int bj = by-1; bj <= by+1; bj++){ 
                if (bj < 0 || bj >= bn) continue;

                int box_index = bi*bn + bj;

                for (int ii = 0; ii < bd[box_index]; ii++){
                    int pi = box[box_index * box_depth + ii];

                    if (pi <= i) continue;

    // shit for minimal distance calculation

                    double xi = x[i];
                    double yi = y[i];
                    double nxi = nx[i];
                    double nyi = ny[i];
                    double li = l[i];
                    double xpi = x[pi];
                    double ypi = y[pi];
                    double nxpi = nx[pi];
                    double nypi = ny[pi];
                    double lpi = l[pi];

                    double min_si = li/2.0;
                    double min_spi = lpi/2.0;
                    double min_d2 = distance2(
                        xi, yi, nxi, nyi, min_si, 
                        xpi, ypi, nxpi, nypi, min_spi
                    );
                    double cmp_d2 = 0.0;
                    double cmp_si = 0.0;
                    double cmp_spi = 0.0;

                    cmp_d2 = distance2(
                        xi, yi, nxi, nyi, li/2.0, 
                        xpi, ypi, nxpi, nypi, -lpi/2.0
                    );
                    if (cmp_d2 < min_d2){
                        min_si = li/2.0;
                        min_spi = -lpi/2.0;
                        min_d2 = cmp_d2;
                    }
                    cmp_d2 = distance2(
                        xi, yi, nxi, nyi, -li/2.0, 
                        xpi, ypi, nxpi, nypi, lpi/2.0
                    );
                    if (cmp_d2 < min_d2){
                        min_si = -li/2.0;
                        min_spi = lpi/2.0;
                        min_d2 = cmp_d2;
                    }
                    cmp_d2 = distance2(
                        xi, yi, nxi, nyi, -li/2.0, 
                        xpi, ypi, nxpi, nypi, -lpi/2.0
                    );
                    if (cmp_d2 < min_d2){
                        min_si = -li/2.0;
                        min_spi = -lpi/2.0;
                        min_d2 = cmp_d2;
                    }

                    cmp_spi = (xi+li/2.0*nxi-xpi)*nxpi + (yi+li/2.0*nyi-ypi)*nypi;
                    if (fabs(cmp_spi) < lpi/2.0){
                        cmp_d2 = distance2(
                            xi, yi, nxi, nyi, li/2.0,
                            xpi, ypi, nxpi, nypi, cmp_spi
                        );
                        if (cmp_d2 < min_d2){
                            min_si = li/2.0;
                            min_spi = cmp_spi;
                            min_d2 = cmp_d2;
                        }
                    }
                    cmp_spi = (xi-li/2.0*nxi-xpi)*nxpi + (yi-li/2.0*nyi-ypi)*nypi;                   
                    if (fabs(cmp_spi) < lpi/2.0){
                        cmp_d2 = distance2(
                            xi, yi, nxi, nyi, -li/2.0,
                            xpi, ypi, nxpi, nypi, cmp_spi
                        );
                        if (cmp_d2 < min_d2){
                            min_si = -li/2.0;
                            min_spi = cmp_spi;
                            min_d2 = cmp_d2;
                        }
                    }
                    cmp_si = (xpi+lpi/2.0*nxpi-xi)*nxi + (ypi+lpi/2.0*nypi-yi)*nyi;
                    if (fabs(cmp_si) < li/2.0){
                        cmp_d2 = distance2(
                            xi, yi, nxi, nyi, cmp_si,
                            xpi, ypi, nxpi, nypi, lpi/2.0
                        );
                        if (cmp_d2 < min_d2){
                            min_si = cmp_si;
                            min_spi = lpi/2.0;
                            min_d2 = cmp_d2;
                        }
                    }
                    cmp_si = (xpi-lpi/2.0*nxpi-xi)*nxi + (ypi-lpi/2.0*nypi-yi)*nyi;
                    if (fabs(cmp_si) < li/2.0){
                        cmp_d2 = distance2(
                            xi, yi, nxi, nyi, cmp_si,
                            xpi, ypi, nxpi, nypi, -lpi/2.0
                        );
                        if (cmp_d2 < min_d2){
                            min_si = cmp_si;
                            min_spi = -lpi/2.0;
                            min_d2 = cmp_d2;
                        }
                    }


    // here comes the force and torque calculation

                    if (min_d2 <= 1e-12 || min_d2 >= 4*R*R) continue;
                    double min_d = sqrt(min_d2);

                    double h = 2*R - min_d;
                    double f = E*sqrt(2*R)*pow(h, 1.5);

                    double f_x = f * (xi+min_si*nxi-xpi-min_spi*nxpi) / min_d;
                    double f_y = f * (yi+min_si*nyi-ypi-min_spi*nypi) / min_d;

                    atomicAdd((double*)&fx[i], f_x);
                    atomicAdd((double*)&fy[i], f_y);
                    atomicAdd((double*)&fx[pi], -f_x);
                    atomicAdd((double*)&fy[pi], -f_y);
                    atomicAdd((double*)&tau[i], f_y*min_si*nxi - f_x*min_si*nyi);
                    atomicAdd((double*)&tau[pi], -f_y*min_spi*nxpi + f_x*min_spi*nypi);
                }
            }
        }
    }

''', 'interaction')
def interaction():
    fx.fill(0)
    fy.fill(0)
    tau.fill(0)

    box, bd = cg.particle2Box(
        x, y, bn, MAX_L, BOX_DEPTH
    )

    block = (16, 1, 1)
    grid = ((pn+15)//16, 1)
    _interaction(
        grid, block,
        (
            pn, x, y, l, nx, ny, 
            E, R,
            box, MAX_L, bn, bd, BOX_DEPTH,
            fx, fy, tau
        )
    )

_move = cp.RawKernel(
    r'''
    extern "C" __global__ void move(
    const int pn, const double DT, const double MU, const double L,
    const double EP, const double ET, const double V_TRANS, const double T_TRANS,
    const double *l,
    const double *rnd1, const double *rnd2,
    const double *fx, const double *fy, const double *tau,
    double *x, double *y, double *th, double *nx, double *ny, double *dct
    ){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= pn) return;

        const double pi = 3.141592653589793;
        double dx = fx[i]/MU/l[i]*DT;
        double dy = fy[i]/MU/l[i]*DT;

        if (dct[i] > 0.0 && T_TRANS > 0.0){
            double dl = V_TRANS * exp(-(3.0*T_TRANS - dct[i])/T_TRANS) * DT;
            dx += dl * nx[i];
            dy += dl * ny[i];
            dct[i] -= DT;
            if (dct[i] <= 0.0) dct[i] = 0.0;
        }

        if (dx*dx+dy*dy > 1.0){
            printf("particle %d move too fast: (%f, %f)\n", i, dx, dy);
        }

        x[i] += dx + EP*rnd1[i]*nx[i];
        y[i] += dy + EP*rnd1[i]*ny[i];

        x[i] = fmod(x[i], L);
        y[i] = fmod(y[i], L);

        if (x[i] < 0) x[i] += L;
        if (y[i] < 0) y[i] += L;

        double dth = 12.0/MU/l[i]/l[i]/l[i] * tau[i]*DT;
        if (dth < -pi) dth += 2*pi;
        else if (dth > pi) dth -= 2*pi;

        th[i] += dth + ET*rnd2[i];
        if (th[i] < -pi) th[i] += 2*pi;
        else if (th[i] > pi) th[i] -= 2*pi;

        nx[i] = cos(th[i]);
        ny[i] = sin(th[i]);
    }

''', "move")

def move():
    block = (16, 1, 1)
    grid = ((pn+15)//16, 1)

    rnd1 = cp.random.uniform(-1, 1, pn, cp.float64)
    rnd2 = cp.random.uniform(-1, 1, pn, cp.float64)

    _move(
        grid, block,
        (
            pn, DT, MU, L,
            EP, ET, V_TRANS, T_TRANS,
            l,
            rnd1, rnd2,
            fx, fy, tau,
            x, y, th, nx, ny, dct
        )
    )

_grow = cp.RawKernel(
    r'''
    extern "C" __global__ void grow(
        const int pn, const double C0, const double K, const double DX, const int N, const double DT,
        const double R, const double MAX_L, const double PHI,
        const double *x, const double *y, const double *th, const double *nx, const double *ny, 
        double *l, double *nu
    ){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= pn) return;

        int grid_x = (int)(x[i]/DX);
        int grid_y = (int)(y[i]/DX);

        int grid_i = grid_x*N + grid_y;

        const double pi = 3.141592653589793;
        const double c_half = C0 / 2.0;
        double area = l[i]*2.0*R + pi*R*R;
        double dnu = area * nu[grid_i]/(c_half+nu[grid_i]) * K*DT;

        if (nu[grid_i]<dnu) dnu = nu[grid_i];
        atomicAdd((double*)&nu[grid_i], -dnu);

        l[i] += PHI*dnu;
    }
''', "grow")

_division = cp.RawKernel(
    r'''
    extern "C" __global__ void division(
        const int division_list_len, const int *division_list, const int *division_target_list, const double EA, 
        const double *rnd1, const double *rnd2,
        const double R, const double T_TRANS,
        double *x, double *y, double *th, double *nx, double *ny, double *l, double *dct
    ){
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= division_list_len) return;

        int particle_i = division_list[i];
        int devide_i = division_target_list[i];

        const double pi = 3.141592653589793;

        x[devide_i] = x[particle_i] + (l[particle_i]/4.0+R/2.0)*nx[particle_i];
        y[devide_i] = y[particle_i] + (l[particle_i]/4.0+R/2.0)*ny[particle_i];

        th[devide_i] = th[particle_i] + EA*rnd1[i];
        if (th[devide_i] < -pi) th[devide_i] += 2.0*pi;
        else if (th[devide_i] > pi) th[devide_i] -= 2.0*pi;

        nx[devide_i] = cos(th[devide_i]);
        ny[devide_i] = sin(th[devide_i]);
        l[devide_i] = l[particle_i]/2.0 - R;

        x[particle_i] = x[particle_i] - (l[particle_i]/4.0+R/2.0)*nx[particle_i];
        y[particle_i] = y[particle_i] - (l[particle_i]/4.0+R/2.0)*ny[particle_i];

        th[particle_i] = th[particle_i] - pi + EA*rnd2[i];
        if (th[particle_i] < -pi) th[particle_i] += 2.0*pi;
        else if (th[particle_i] > pi) th[particle_i] -= 2.0*pi;

        nx[particle_i] = cos(th[particle_i]);
        ny[particle_i] = sin(th[particle_i]);
        l[particle_i] = l[particle_i]/2.0 - R;

        dct[particle_i] = 3.0 * T_TRANS;
        dct[devide_i] = 3.0 * T_TRANS;
    }

''', "division")


def grow_division() -> bool:
    global pn
    block = (16, 1, 1)
    grid1 = ((pn+15)//16, 1)
    division_list = cp.zeros(pn, dtype=cp.int32)
    division_target_list = cp.zeros(pn, dtype=cp.int32)
    division_list_len = 0

    _grow(
        grid1, block, 
        (
            pn, C0, K, DX, N, DT,
            R, MAX_L, PHI,
            x, y, th, nx, ny, 
            l, nu,
        )
    )
    
    division_list = cp.nonzero(l[:pn] >= MAX_L)[0].astype(cp.int32)
    division_list_len = division_list.shape[0]
    division_target_list = cp.arange(pn, pn + division_list_len, dtype=cp.int32)
        
    pn += division_list_len

    if pn > MAX_PNUM:
        return False
    
    if division_list_len > 0:
        grid2 = ((division_list_len+15)//16, 1)
        rnd1 = cp.random.uniform(-1, 1, division_list_len, cp.float64)
        rnd2 = cp.random.uniform(-1, 1, division_list_len, cp.float64)

        _division(
            grid2, block,
            (
                division_list_len, division_list, division_target_list, EA, 
                rnd1, rnd2,
                R, T_TRANS,
                x, y, th, nx, ny, l, dct
            )
        )
    
    return True

def nutrient_diffusion():
    nu_k = cp.fft.fft2(nu)
    nu_k *= lin_factor
    nu[:] = cp.fft.ifft2(nu_k).real

    nu[0, :] = C0
    nu[N-1, :] = C0
    nu[:, 0] = C0
    nu[:, N-1] = C0

def main():

    init()
    flag = True

    for i in range(TOTAL_STEP+1):
        interaction()
        move()
        flag = grow_division()
        nutrient_diffusion()

        if not flag:
            print("particle number is beyond limit.")
            break

        if i % INFO_STEP == 0:
            sio.info(i, TOTAL_STEP)
        if i % SAVE_STEP == 0:
            sio.save(SI, i, 'p', (x,y,th,l), format='txt')
            sio.save(SI, i, 'nu', nu, format='npy')

if __name__ == '__main__':
    main()