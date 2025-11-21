import ViconShogunPostSDK
import ViconShogunPost
import os
import numpy as np
import pickle
from datetime import datetime
import array as ar


def validate_file(directory, createdList):
    directory = directory + '\\npz' + '\\Rates_of_files_of_' + \
        directory.split("\\")[-1]+'.npz'
    my_arrays = np.load(myDirectory)
    assert np.array_equal(my_arrays['arr_0'], createdList)


def make_list_files(folder, fmt):
    return [os.path.join(folder, f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]


def saveListToNpzFile(List, directory, file_name):
    # file_name is either cordinate or gap or framerate
    # saves a list into the npz file.
    # create the directory:
    directory = directory + '\\npz'
    # Check whether the specified path exists or not
    isExist = os.path.exists(directory)
    if not isExist:
        # Create a new directory because it does not exist
        os.makedirs(directory)
    # create the name of the file:
    directory = directory + '\\'+file_name + \
        '_of_' + directory.split("\\")[-2] + '.npz'
    # We'll save it into a file:
    with open(directory, "wb") as f:
        pickle.dump(List, f)


def change_1_and_0_for_true_false(boolean):
    if boolean == False:
        return 1
    return 0


# GLOBAL VARIABLES:
# List of numbers that display the number of framerates of the file. it's 1xnumber of files.
FrameRateList = []
# Matrix -> number of files X number of subjects/characters X number of frames X number of markers > x X y X Z X 1
MarkersCordinates = []
# Matrix that tells if there's a gap on the previous matrix ->
# number of files X number of subjects/characters X number of frames X number of markers X 0 (no gap) or 1 (gap)
Gaps = []
# Directory/folder where files are taken from.
myDirectory = "E:\Flor"  # Blade_Clean_march7th\Results_030723"


# START OF PROCEDURE/MAIN
# connect remotedly
shogun = ViconShogunPost.ViconShogunPost("186.4.199.235", 804)
# Matrix -> animations X subjects X frames X markers X (-x,z,y,1)
animations = make_list_files(myDirectory, '.vdf')
animations.sort()
vdf_Array = make_list_files(myDirectory, '.vdf')
vdf_Array.sort()
# files X subjects X frames X markers X (0 or 1)
vdf_Array_for_gap = make_list_files(myDirectory, '.vdf')
vdf_Array_for_gap.sort()

index_animation = 0
for animation in animations:
    # printing the time for each file:
    now = datetime.now()
    current_time = now.strftime("%H:%M:%S")
    print("Time for starting file ", animation, " is :", current_time)
    # we create a new scene so that the file is closed
    shogun.NewScene()
    # 1)open the file and get frames
    shogun.LoadFile(animation)
    frameRate = shogun._Client.TimelineGetFrameRate().Value
    frames = shogun.GetFrameCount()
    # Here I create and save the framerates of each animation on a list.
    FrameRateList.append(frameRate)
    # frames = 3
    # 2)get the subject names:
    subjects = []
    subjects = shogun.GetSubjectNames()
    subjects.sort()
    vdf_Array[index_animation] = []
    vdf_Array[index_animation] = subjects.copy()
    vdf_Array_for_gap[index_animation] = []
    vdf_Array_for_gap[index_animation] = subjects.copy()
    # 3) get markers name:
    index_subjects = 0
    for subject in subjects:
        markers = shogun.GetMarkerNames(subject)
        markers.sort()
        vdf_Array[index_animation][index_subjects] = []
        vdf_Array[index_animation][index_subjects] = np.ones(
            (int(frames), len(markers), 4))
        # [[[(0, 0, 0, 1)] for j in range(len(markers))] for z in range(int(frames))]
        vdf_Array_for_gap[index_animation][index_subjects] = []
        vdf_Array_for_gap[index_animation][index_subjects] = np.zeros(
            (int(frames), len(markers), 1))
        # [[0 for j in range(len(markers))] for z in range(int(frames))]
        index_markers = 0
        for marker in markers:
            result = shogun.GetTrajectory(subject, marker)
            for frame in range(frames):
                #print("File: ", animation, ". subject: ", subject,                  ". frame: ", frame, ". Marker: ", marker)
                vdf_Array[index_animation][index_subjects][frame][index_markers] = [
                    -result[0][frame], result[1][frame], result[2][frame], 1]
                vdf_Array_for_gap[index_animation][index_subjects][frame][index_markers] = change_1_and_0_for_true_false(
                    result[3][frame])
                frame = frame+1
            index_markers = index_markers + 1
            # save the information on the matrix
        index_subjects = index_subjects + 1
        #vdf_Array[index_animation[index_subjects]] = np.array(vdf_Array[index_animation[index_subjects]])
    index_animation = index_animation + 1
    #vdf_Array[index_animation] = np.array(vdf_Array[index_animation])

now = datetime.now()
current_time = now.strftime("%H:%M:%S")
print("End Time is:", current_time)
saveListToNpzFile(FrameRateList, myDirectory, "FrameRate")
saveListToNpzFile(vdf_Array_for_gap, myDirectory, "Gaps")
saveListToNpzFile(vdf_Array, myDirectory, "Coordinates")
