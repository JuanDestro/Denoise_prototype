import sys
import numpy as np
from loader import Loader
import yaml
import os
import time
from pathlib import Path




config = yaml.safe_load(open('pipelines/export/config.yaml'))

EXPORT_FOLDER = config['export']['folder']

MARKERS = sys.argv[1]
LABELS = sys.argv[2]
STARTING_FRAME = config['export']['start']
ENDING_FRAME = config['export']['end']

if not os.path.isdir(Path.cwd() / EXPORT_FOLDER):
    os.mkdir(Path.cwd() / EXPORT_FOLDER)

timestr = time.strftime("%Y_%m_%d_%H_%M_%S")

#labels = np.load(Path.cwd() / LABELS,allow_pickle=True)['var_name']
labels=['LFHD', 'RFHD', 'LBHD', 'RBHD', 'C7', 'T10', 'CLAV', 'STRN', 'RBAC', 'LSHO', 'LUPA', 'LELB', 'LFRM', 'LWRA', 'LWRB', 'LFIN', 'RSHO', 'RUPA', 'RELB', 'RFRM', 'RWRA', 'RWRB', 'RFIN', 'LFWT', 'RFWT', 'LBWT', 'RBWT', 'LTHI', 'LKNE', 'LSHN', 'LANK', 'LHEE', 'LTOE', 'LMT5', 'RTHI', 'RKNE', 'RSHN', 'RANK', 'RHEE', 'RTOE', 'RMT5']
labels=np.asarray(labels)
markers = np.load('F:/Python_projects/denoise/denoise/database_CMU/lbs_Z_motive.npz',allow_pickle=True)['var_name']
#markers = np.vstack(markers)

export_markers = Loader()
export_markers.export_cloud(markers[0], 'F:/Python_projects/denoise/denoise/database_CMU/test_lbs_motive.c3d', [10, 10, 10], 120, labels)

'''for start, end in zip(STARTING_FRAME, ENDING_FRAME):
    end = markers.shape[0] if end == -1 else end
    exporting_markers = markers[start:end]

    filename = f'{timestr}_{os.path.splitext(os.path.basename(MARKERS))[0]}_{start}_{end}.c3d'

    export_markers = Loader()
    export_markers.export_cloud(exporting_markers, str(Path.cwd() / EXPORT_FOLDER / filename), [10, 10, 10], 119.88011932373047, labels)'''

