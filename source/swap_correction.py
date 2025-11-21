import numpy as np
import transform as tr
from pathlib import Path
import logging
from tqdm import tqdm
import yaml
import os
import sys


def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]


def get_cum_gaps(current_gaps):
    # get time frames
    cum_gaps = np.zeros_like(current_gaps)
    cumulative = np.zeros(current_gaps.shape[1])
    for frame in range(current_gaps.shape[0]):
        cumulative = cumulative * current_gaps[frame] + current_gaps[frame]
        cum_gaps[frame] = cumulative
    cum_gaps[cum_gaps == 0] = 1
    return cum_gaps


def get_velocities(current_markers, frame_rates, current_gaps):
    current_vel = np.diff(current_markers, axis=0) * (1 - current_gaps[1:, :, np.newaxis])
    current_vel = np.sqrt(current_vel[:, :, 0] ** 2 + current_vel[:, :, 1] ** 2 + current_vel[:, :, 2] ** 2) * \
                  frame_rates
    return current_vel


def organize_static(current_markers, mask):
    for frame in range(1, current_markers.shape[0]):
        current_markers[frame,mask[frame,:]] =current_markers[frame-1,mask[frame]]

    return current_markers


config = yaml.safe_load(open('params.yaml'))

logging.basicConfig(format='%(asctime)s - %(message)s', level=logging.INFO)

# Folders
VERSION = config['version']
OUTPUTFOLDER = config['general']['output_folder']
SUBDIRECTORY = sys.argv[1]
DATAFOLDER = config['general']['data_folder']
DS_FOLDER = config['generate_data']['ds_folder']
SWAP_FOLDER = config['correct_swap']['folder']
GAPS_NAME = config['generate_data']['gaps']


# Inputs
CHARACTERS = sys.argv[2]
MARKERS_TOTAL = sys.argv[3]
GAPS = sys.argv[4]
D_REFERENCE_FOLDER = sys.argv[5]
WEIGHTS = config['generate_data']['marker_weights']
MGROUPS = config['generate_data']['marker_groups']
RIGIDS = config['generate_data']['rigid_bodies']
M_LABELS = config['generate_data']['marker_labels']
FR = config['generate_data']['frame_rate']

# Outputs
CORRECTED = config['correct_swap']['markers']

if not os.path.isdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SWAP_FOLDER):
    os.mkdir(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SWAP_FOLDER)

d_reference_list = make_list_files(Path.cwd() / OUTPUTFOLDER / VERSION / 'train' / DATAFOLDER / DS_FOLDER / D_REFERENCE_FOLDER, '.npz')
d_reference_list.sort()

marker_weights = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / WEIGHTS, allow_pickle=True)['var_name']
markers_groups = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / MGROUPS, allow_pickle=True)['var_name']
rigid_bodies = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / RIGIDS, allow_pickle=True)['var_name']
gaps = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / GAPS, allow_pickle=True)['var_name']
characters = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / CHARACTERS, allow_pickle=True)['var_name']

labels = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / M_LABELS, allow_pickle=True)['var_name']
frame_rates = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / DATAFOLDER / FR, allow_pickle=True)['var_name']

markers_file = np.load(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / MARKERS_TOTAL, allow_pickle=True)
markers = markers_file['data']
files = markers_file['files_names']
sizes = markers_file['sizes']

markers_connections = ((np.dot(rigid_bodies, rigid_bodies.T) +
                        np.dot(marker_weights, marker_weights.T) +
                        markers_groups) != 0).astype(int)


start = 0
for i in tqdm(range(sizes.shape[0])):
    logging.info(f'checking swaps -> {files[i]}')
    end = start + sizes[i]
    current_markers = markers[start:end, :, :-1]
    current_gaps = np.clip(gaps[start:end] + (np.mean(current_markers, axis=2) == 1), 0, 1)

    cum_gaps = get_cum_gaps(current_gaps)
    current_vel = np.zeros_like(current_gaps)

    mask = current_markers == 1
    organize_static(current_markers, mask)

    current_vel[1:] = get_velocities(current_markers, frame_rates[i], current_gaps)
    vel_threshold = 1000

    irregular = current_vel > vel_threshold
    warning = current_vel > vel_threshold/2

    for frame in tqdm(range(irregular.shape[0]), position=0, leave=False):
        ci = irregular[frame]

        while np.count_nonzero(ci) > 0:
            bad = np.argmax(ci)

            group = marker_weights[:, marker_weights[bad] == 1].T
            isgap = current_gaps[frame] * group
            isirr = warning[frame] * group
            isgap[0, bad], isirr[0, bad] = 0,0

            swaping_idx = None
            if np.count_nonzero(isgap):
                swaping_idx = np.argmax(isgap)
            elif np.count_nonzero(isirr):
                swaping_idx = np.argmax(isirr)

            if swaping_idx:
                original = np.copy(current_markers)
                current_markers[frame:, bad], current_markers[frame:, swaping_idx] = np.copy(current_markers[frame:, swaping_idx]), np.copy(current_markers[frame:, bad])

                # review this swaping makes sense
                cv1 = np.linalg.norm(current_markers[frame, bad] - current_markers[frame - 1, bad])/cum_gaps[i, bad]
                cv2 = np.linalg.norm(current_markers[frame, swaping_idx] - current_markers[frame - 1, swaping_idx])/cum_gaps[i, swaping_idx]

                gaps_threshold = 0.5 * frame_rates[i]
                soft_threshold = 0.1 * frame_rates[i]

                if (cv1 < vel_threshold and cv2 < vel_threshold and cum_gaps[frame-1, bad] < soft_threshold and cum_gaps[frame-1, bad] < soft_threshold):

                    # correct swaping
                    current_gaps[frame:, bad], current_gaps[frame:, swaping_idx] = np.copy(current_gaps[frame:,
                                                                                   swaping_idx]), np.copy(current_gaps[frame:,
                                                                                                 bad])

                    cum_gaps[frame:, [bad,swaping_idx]] = get_cum_gaps(current_gaps[frame:, [bad, swaping_idx]])

                    mask[frame:, bad], mask[frame:, swaping_idx] = np.copy(mask[frame:, swaping_idx]), np.copy(mask[frame:, bad])
                    current_markers = organize_static(current_markers, mask)

                    current_vel[frame:] = get_velocities(current_markers[frame-1:], frame_rates[i], current_gaps[frame-1:])

                    irregular[frame:] = current_vel[frame:] > vel_threshold
                    warning[frame:] = current_vel[frame:] > vel_threshold / 2

                    ci[swaping_idx] = 0
                else:
                    current_markers = original


            ci[bad] = 0

    current_markers[current_gaps == 1] = 1

    markers[start:end, :, :-1] = current_markers
    gaps[start:end] = current_gaps
    start = end


np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SWAP_FOLDER / CORRECTED,
                    data=markers, sizes=sizes, files_names=files)
np.savez_compressed(Path.cwd() / OUTPUTFOLDER / VERSION / SUBDIRECTORY / SWAP_FOLDER / GAPS_NAME, var_name=gaps)
