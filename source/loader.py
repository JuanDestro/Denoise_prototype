import numpy as np
import time
import yaml
from ezc3d import c3d
from fairmotion.data import bvh

config = yaml.safe_load(open('params.yaml'))

class Loader:

    def __init__(self):
        self.timestr = time.strftime("%Y_%m_%d_")
        self.has_actors = Trueclass
        self.scales = dict(zip(['mm', 'cm', 'm'], [0.1, 1, 100]))



    def import_cloud(self, file_name, scale, char_labeles=[]):
        data = c3d(file_name)
        point_data = data['data']['points']
        self.rate = data["parameters"]["POINT"]["RATE"]["value"]
        marker_num = data["parameters"]["POINT"]["USED"]["value"]
        num_label_sets = int(np.ceil(marker_num / 255))  # 255 because each label set only have 255 values

        self.labels = data["parameters"]["POINT"]["LABELS"]["value"]
        for i in range(1, num_label_sets):
            label_id = 'LABELS' + str(i + 1)
            self.labels += data["parameters"]["POINT"][label_id]["value"]

        if "SUBJECTS" in data["parameters"]:
            self.has_actors = True
            self.actors = data["parameters"]["SUBJECTS"]["NAMES"]["value"]
            self.prefix_list = data["parameters"]["SUBJECTS"]["LABEL_PREFIXES"]["value"] if \
                "LABEL_PREFIXES" in data["parameters"]["SUBJECTS"] else []
        elif len(char_labeles) > 0:
            founds = []
            for char_lab in char_labeles:
                current_found = [i.replace('_', '') for i in self.labels if i.find(char_lab) > -1]
                current_found = [i.replace(':', '') for i in current_found]
                current_found = [i.replace(char_lab, '') for i in current_found]
                founds += current_found
            self.actors = list(set(founds))
            self.prefix_list = [actor + ':' for actor in self.actors]

        self.gaps = np.squeeze(np.abs(data['data']['meta_points']['residuals']).T)

        # checks units for scale
        if 'UNITS' in data["parameters"]["POINT"]:
            scale = [self.scales[data["parameters"]["POINT"]['UNITS']["value"][0].lower()] for i in range(3)]
        scale.append(1)
        identity_m = np.eye(4) * scale
        # Transform according to coordinate system
        self.markers = point_data.T.dot(identity_m)
        #self.markers[:, :, [0, 1]] = self.markers[:, :, [1, 0]]  # NxMX(x,y,z,1)
        self.markers[:, :, [1, 2]] = self.markers[:, :, [2, 1]]
        self.markers[:, :, 0] *= -1

    def import_npz(self, markers_name, scale, char_labeles=[]):
        data = c3d(file_name)
        point_data = data['data']['points']
        self.rate = data["parameters"]["POINT"]["RATE"]["value"]
        marker_num = data["parameters"]["POINT"]["USED"]["value"]
        num_label_sets = int(np.ceil(marker_num / 255))  # 255 because each label set only have 255 values

        self.labels = data["parameters"]["POINT"]["LABELS"]["value"]
        for i in range(1, num_label_sets):
            label_id = 'LABELS' + str(i + 1)
            self.labels += data["parameters"]["POINT"][label_id]["value"]

        if "SUBJECTS" in data["parameters"]:
            self.has_actors = True
            self.actors = data["parameters"]["SUBJECTS"]["NAMES"]["value"]
            self.prefix_list = data["parameters"]["SUBJECTS"]["LABEL_PREFIXES"]["value"] if \
                "LABEL_PREFIXES" in data["parameters"]["SUBJECTS"] else []
        elif len(char_labeles) > 0:
            founds = []
            for char_lab in char_labeles:
                current_found = [i.replace('_', '') for i in self.labels if i.find(char_lab) > -1]
                current_found = [i.replace(':', '') for i in current_found]
                current_found = [i.replace(char_lab, '') for i in current_found]
                founds += current_found
            self.actors = list(set(founds))
            self.prefix_list = [actor + ':' for actor in self.actors]

        self.gaps = np.squeeze(np.abs(data['data']['meta_points']['residuals']).T)

        # checks units for scale
        if 'UNITS' in data["parameters"]["POINT"]:
            scale = [self.scales[data["parameters"]["POINT"]['UNITS']["value"][0].lower()] for i in range(3)]
        scale.append(1)
        identity_m = np.eye(4) * scale
        # Transform according to coordinate system
        self.markers = point_data.T.dot(identity_m)
        # self.markers[:, :, [0, 1]] = self.markers[:, :, [1, 0]]  # NxMX(x,y,z,1)
        self.markers[:, :, [1, 2]] = self.markers[:, :, [2, 1]]
        self.markers[:, :, 0] *= -1

    def import_skeleton(self, file_name, scale):
        motion = bvh.load(file_name, scale=scale)

        self.topology = [0]
        for joint in motion.skel.joints[1:]:
            self.topology.append(motion.skel.get_index_joint(joint.parent_joint))

        l = []
        offsets = []
        for i in range(motion.num_frames()):
            j = []
            offsets_frame = []
            for joint in motion.skel.joints:
                offsets_frame.append(motion.poses[i].get_transform(joint, local=True)[:, 3])
                j.append(motion.poses[i].get_transform(joint, local=True))
            offsets_frame[0] = np.asarray([0.,0.,0.,1.])
            offsets.append(offsets_frame)
            l.append(j)
        self.offsets = np.array(offsets)
        self.local_transformations = np.array(l) ## this is Y
        self.motion = motion
        #motion.skel.joints[1]
        self.skeleton_transformations = self.bonespace_to_globalspace(self.local_transformations, self.motion)
        self.joints_locations = self.skeleton_transformations[:, :, :, 3]
        #self.joints_locations = self.joints_locations[:, :, :-1]
        self.label_joints=self.motion.skel.index_joint

    def bonespace_to_globalspace(self, trans_bonespace, motion):
        trans_globalspace = np.zeros((trans_bonespace.shape[0], trans_bonespace.shape[1], trans_bonespace.shape[2],trans_bonespace.shape[3]))
        #trans_globalspace[:, 1:] = 0
        for n in range(trans_bonespace.shape[0]):
            for j in range(trans_bonespace.shape[1]):
                if j == 0:
                    trans_globalspace[n][j] = trans_bonespace[n][j]
                else:
                    parent_joint = motion.skel.index_joint[motion.skel.joints[j].parent_joint.name]
                    #child_joint = self.motion.skel.index_joint[self.motion.skel.joints[j+1].child_joints[0].name]
                    trans_globalspace[n][j] = np.dot(trans_globalspace[n][parent_joint], trans_bonespace[n][j])
        return  trans_globalspace


    def globalspace_to_bonespace(self, trans_globalspace, motion):
        trans_bonespace = np.zeros((trans_globalspace.shape[0],trans_globalspace.shape[1],trans_globalspace.shape[2],trans_globalspace.shape[3]))
        for n in range(trans_globalspace.shape[0]):
            for j in range(trans_globalspace.shape[1]):
                if j == 0:
                    trans_bonespace[n][j] = trans_globalspace[n][j]
                else:
                    parent_joint = motion.skel.index_joint[motion.skel.joints[j].parent_joint.name]
                    #child_joint = self.motion.skel.index_joint[self.motion.skel.joints[j+1].child_joints[0].name]
                    trans_inv = np.linalg.inv(trans_globalspace[n][parent_joint])
                    trans_bonespace[n][j] = np.dot(trans_inv, trans_globalspace[n][j])
        return trans_bonespace

    def create_markers_offset(self, markers, joint_locations):
        '''Params: Markers from T-Pose, joint_locations from n poses, joints from skeleton joints names'''
        self.markers_offset = np.zeros((joint_locations.shape[0], markers.shape[1], joint_locations.shape[1], 4))
        for n in range(joint_locations.shape[0]):
            for m in range(markers.shape[1]):
                for j in range(joint_locations.shape[1]):
                    self.markers_offset[n][m][j] = joint_locations[n][j]-markers[0][m]
        self.markers_offset = self.markers_offset[:, :, :, :-1]


    def get_Y(self):
        pass

    def export_bvh(self, filename, transformation,  scale=1.0, rot_order="XYZ"):
        transformation = self.globalspace_to_bonespace(transformation, self.motion)
        for n in range(transformation.shape[0]):
            for j in range(transformation.shape[1]):
                self.motion.poses[n].set_transform(j, transformation[n, j], local=True)

        bvh.save(self.motion, filename, scale=scale, rot_order=rot_order)

    def export_cloud(self, point_data, file_name, scale, rate, labels):
        cloud = c3d()
        cloud["header"]["points"]['size'] = point_data.shape[1]
        cloud["header"]["points"]['frame_rate'] = rate
        cloud["header"]["points"]['first_frame'] = 0
        cloud["header"]["points"]['last_frame'] = point_data.shape[0] - 1

        point_data[:, :, [2, 1]] = point_data[:, :, [1, 2]]
        point_data[:, :, 0] *= -1
        gaps = np.isnan(np.mean(point_data, axis=2))*-1
        cloud['data']['points'] = point_data.T*10
        cloud['data']['meta_points']['residuals'] = gaps.T[np.newaxis,...]
        cloud['data']['meta_points']['camera_masks'] = np.zeros((7, point_data.shape[1], point_data.shape[0]), dtype=bool)
        cloud['parameters']['POINT']['USED']['value'] = [point_data.shape[1]]
        cloud['parameters']['POINT']['RATE']['value'] = [rate]
        cloud['parameters']['POINT']['FRAMES']['value'] = [point_data.shape[0]]
        cloud['parameters']['POINT']['LABELS']['value'] = labels.tolist()
        cloud['parameters']['POINT']['UNITS']['value'] = ['mm']
        cloud['parameters']['POINT']['DESCRIPTIONS']['value'] = ['' for i in range(point_data.shape[1])]
        cloud.write(file_name)


    def get_mean(self, X: np.ndarray) -> np.ndarray:
        return X.mean(axis=0)

    def get_std(self, X: np.ndarray) -> np.ndarray:
        return X.std(axis=0)

    def standarization(self, X, Xmean, Xstd):
        X = (X - Xmean) / Xstd
        return X

    def unstandarization(self, Y,Ymean,Ystd):
        Y = (Y*Ystd)+Ymean
        return Y
        
    @staticmethod
    def save_as_npz(filename, var_name, array):
        np.savez_compressed(filename, var_name=array)

#test_loader = Loader()
#'''test_loader.import_skeleton('./bvh/test/PruebaBVH_Mobu.bvh', scale=2.0)
#test_loader.export_bvh('PruebaC3D_Mobu2scale.bvh')'''
#
#test_loader.import_cloud('./c3d/test/PruebaC3D_Mobu.c3d',[2,2,2])
#test_loader.export_cloud(test_loader.markers.T,'PruebaC3D_Mobu2scale')