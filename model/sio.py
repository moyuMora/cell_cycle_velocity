import os
from pathlib import Path
import cupy as cp
import time

TIME_START = time.time()

def setchdir(path: str):
    pt = Path(path)
    os.chdir(pt)


parameters = {
    'SI': '1',
    'L': 1.0,
    'DT': 1.0,
    'N': 1024,
    'C0': 0.01,
    'D': 0.01,
    'K': 0.01,
    'MAX_PNUM': 10,
    'MAX_L': 10.0,
    'R': 0.01,
    'E': 0.01,
    'MU': 0.01,
    'EP': 0.01,
    'ET': 0.01,
    'PHI': 0.01,
    'EA': 0.01,
    'V_TRANS': 0.5,
    'T_TRANS': 0.05,
    'INFO_STEP': 100,
    'SAVE_STEP': 1000,
    'TOTAL_STEP': 100000,
    'SEED': 0
}

def read_param(filename: str|None = None) -> tuple:

    if filename is None:
        filename = "parameter.txt"
    
    with open(filename, 'r') as f:
        for line in f:
            name, num = line.split('=')
            num = num.strip()
            try:
                dtype = type(parameters[name])
                parameters[name] = dtype(num)
            except Exception:
                raise KeyError(f'{name} is not a valid parameter')
            
    # #文件是否存在
    # if os.path.exists(f'new_simulation{si}\\{filename}'):
    #     print(f'Simulation{si} already exists, do you want to give up the simulation results? [y/n]')
    #     if input() == 'n':
    #         print('simulation stopped.')
    #         sys.exit()

    #复制文件
    si = parameters['SI']
    if not os.path.exists(f'new_simulation{si}'):
        os.mkdir(f'new_simulation{si}')
    os.system(f'copy {filename} new_simulation{si}\\parameter.txt')

    return parameters.values()


def info(i: int, total_time) -> None:
    t = time.time() - TIME_START
    hh = int(t//3600)
    mm = int((t-hh*3600)//60)
    ss = int(t-hh*3600-mm*60)
    print(f"{i}/{total_time} time={hh:02d}:{mm:02d}:{ss:02d}")


def save(
        si: str,
        step: int,
        name: str = 's',
        data: tuple[cp.ndarray, ...]|cp.ndarray = None,
        format: str = 'npy',
        need_save_cache: bool = False,
        save_cache_num: int = 10,
        total_step: int = 100000
) -> None:
    """
    保存文件, 位于 new_simulation{si}/{field_str}{i}.npy\n
    :param si: 模拟编号
    :param step: 步长
    :param name: 文件名
    :param data: 保存的数据
    :param format: 保存格式，支持 'npy' 和 'txt'
    :param need_save_cache: 是否需要保存缓存
    :param save_cache_num: 缓存的大小
    :param total_step: 总步数，启用保存缓存时使用
    """
    def saveFmt(step, data):
        if format == 'npy':
            cp.save(f'new_simulation{si}\\{name}{step}.npy', cp.stack(data).T)
        elif format == 'txt':
            cp.savetxt(f'new_simulation{si}\\{name}{step}.txt', cp.stack(data).T, fmt='%f', delimiter=',')

    if not need_save_cache:
        saveFmt(step, data)
        print('saved file.')
        return
    else:
        if not hasattr(save, '_scn'):
            save._scn = save_cache_num
        if not hasattr(save, '_scc'):  # counter 
            save._scc = 0
        if not hasattr(save, '_scl'):  # cache list
            save._scl = []
        
        if save._scc < save._scn and step < total_step:
            save._scl.append((step, data))
            save._scc += 1

        elif step == total_step:
            save._scl.append((step, data))
            save._scc += 1
            for i in range(save._scc):
                saveFmt(save._scl[i][0], save._scl[i][1])
            print('saved file.')

        else:
            for i in range(save._scc):
                saveFmt(save._scl[i][0], save._scl[i][1])
            print('saved file.')
            save._scc = 0
            save._scl = []




if __name__ == '__main__':
   pass