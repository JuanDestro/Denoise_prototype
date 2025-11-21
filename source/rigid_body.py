import numpy as np


def get_rigid_body(markers, selected_markers, reference_bone):

    if markers.shape[0] != reference_bone.shape[0]:
        print('Bones and markers has different  number of frames')
        return

    multi_reference = []
    for i in range(reference_bone.shape[0]):
        multi_reference.append(np.tile(reference_bone[i], [6, 1]))
    multi_reference = np.array(multi_reference)

    selected_markers_transforms = markers[:, selected_markers, :]
    relative_markers = selected_markers_transforms - multi_reference
    relative_markers[:, :, -1] = 1
    return np.expand_dims(np.average(relative_markers, axis=0), axis=0)

# Cargar todos los frames de markers
# Cargar todos los frames de joints
# Seleccionar solamente las locaciones de la pelvis
# Ejecutar rigid_body(markers, rango_markers_referencia, pelvis)

