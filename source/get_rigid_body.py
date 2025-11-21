import numpy as np
import transform as tr
from loader import Loader
from pathlib import Path
import yaml
import logging
import sys
import os

config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']

TPOSE_C3D = sys.argv[2]

#T-pose in C3D
t_pose = Loader()
t_pose.import_cloud(TPOSE_C3D, [0.1, 0.1, 0.1])
markers_T = t_pose.markers

RIGID_BODY = config['get_rigid_body']['rigid_body']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY)
if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER)

rigid_body = tr.get_rigid_body(markers_T)

np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGID_BODY, var_name=rigid_body)

