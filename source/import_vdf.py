import ViconShogunPostSDK
import ViconShogunPost
#shogun = ViconShogunPost.ViconShogunPost("186.4.199.235", 804)
import numpy as np

print("")
markers = np.loadtxt("C:/Users/juanf/Downloads/npz/Coordinates_of_Results_030723.npz", allow_pickle=True)
markers = [[] for i in range(3)]
gaps = [[] for i in range(5)]

marker_total=[]

markers_frame=[]
markers=[]


marker_total = np.array(marker_total)