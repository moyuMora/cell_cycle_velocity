import cupy as cp
       
# get wavenumber
def getKxy(
        size: int = 1024,
        dx: float = 1.0
) -> tuple[cp.ndarray, cp.ndarray]:
    kx = cp.fft.fftfreq(size, d=dx) * 2 * cp.pi
    ky = cp.fft.fftfreq(size, d=dx) * 2 * cp.pi
    kx, ky = cp.meshgrid(kx, ky)
    return kx.astype(cp.float64), ky.astype(cp.float64)

# put the particles into boxes to accelerate collision detection
_p2b = cp.RawKernel(
    r'''
    extern "C" __global__ void p2b(
        const double *x, const double *y,
        const double bs, const int bn, const int pn, const int depth,
        int *box, int *bd
    ){
        int i = blockIdx.x * blockDim.x + threadIdx.x; 
        if (i>=pn) return;

        int bx = (int)floor(x[i] / bs);
        int by = (int)floor(y[i] / bs);
        int bi = bx * bn + by;

        int bd_i = atomicAdd(&bd[bi], 1);
        if (bd_i >= depth) return;

        box[bi*depth+bd_i] = i;
    }

''', "p2b")

def particle2Box(
        x: cp.ndarray, y: cp.ndarray, 
        bn: int, box_size: float, box_depth: int,
        debug: bool = False
        ) -> tuple[cp.ndarray, cp.ndarray]:
    
    pn = x.shape[0]
    box = - cp.ones((bn, bn, box_depth), dtype=cp.int32)
    bd = cp.zeros((bn, bn), dtype=cp.int32)

    block = (16,1,1)
    grid = (int((pn+15)/16), 1)
    _p2b(
        grid, block,
        (
            x, y,
            box_size, bn, pn, box_depth,
            box, bd
        )
    )

    if debug:
        bd_max = cp.max(bd)
        if bd_max >= box_depth:
            raise ValueError(f"box_depth is too small. {bd_max} >= {box_depth}")

    return box, bd

def synchronize(err_str:str='') -> bool:
    try:
        cp.cuda.Device().synchronize()
        return True
    except cp.cuda.runtime.CUDARuntimeError as e:
        if err_str:
            print(f"\n-------\nerror: {err_str}")
            print(e)
            print("-------\n")
        # raise e
        return False
