import xml.dom.minidom
import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
import os
from pathlib import Path

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]



def get_offsets_from_xml(XML_LIST, tag_element, scale):
    for xml_item in range(len(XML_LIST)):
        xml = minidom.parse(XML_LIST[xml_item])
        offsets = []
        for i in range(len(xml.getElementsByTagName(tag_element))):
            marker_name = np.array(xml.getElementsByTagName(tag_element)[i].attributes._attrs['name'].firstChild.nodeValue)
            value_marker = np.array(xml.getElementsByTagName(tag_element)[i].getElementsByTagName('offset')[0].firstChild.data.split(','), dtype='f')*scale
            value_marker[0]=value_marker[0]*-(1)
            offset_with_name = np.hstack((marker_name,value_marker))
            offsets.append(offset_with_name)
        offsets = np.array(offsets)
        offsets = offsets[offsets[:, 0].argsort()]
        offsets = offsets[:,1:4].astype(float)
        np.savetxt(str(Path.cwd() /'database_cig'/'CSV'/str(os.path.basename(XML_LIST[xml_item])[0:-7]+'.csv')), offsets, delimiter=',')

def get_markersticks(xml_dir,tag_marker, tag_markerstick):
    xml = minidom.parse(xml_dir)
    name_marker = []
    for i in range(len(xml.getElementsByTagName(tag_marker))):

        name_marker.append(xml.getElementsByTagName(tag_marker)[i].attributes._attrs['name'].firstChild.nodeValue)
    name_marker=name_marker[0:54]
    name_marker.sort()
    name_marker = np.vstack(name_marker)
    name_marker = np.reshape(name_marker, (name_marker.shape[0]))
    markersticks_array = np.zeros((len(name_marker)+1,len(name_marker)+1))
    markersticks_array = markersticks_array.astype(str)
    markersticks_array[1:, 0] = name_marker
    markersticks_array[0, 1:] = name_marker.T

    for j in range(len(xml.getElementsByTagName(tag_markerstick))):
        name_marker_origin = xml.getElementsByTagName(tag_markerstick)[j].attributes._attrs['origin'].nodeValue
        name_marker_end = xml.getElementsByTagName(tag_markerstick)[j].attributes._attrs['end'].nodeValue
        index_origin = np.where(markersticks_array == name_marker_origin)[1][0]
        index_end = np.where(markersticks_array == name_marker_end)[0][1]
        markersticks_array[index_origin, index_end] = '1'



    markersticks_value = markersticks_array[1:,1:].astype(float).astype(int)
    markersticks_value_names = markersticks_array.astype(str)
    #markersticks_value= markersticks_value.argsort()
    #markersticks_value_names = markersticks_value_names.argsort()
    #markersticks_value=markersticks_value[1:54,1:54]
    np.savetxt(str(xml_dir+'_markersticks.csv'), markersticks_value, delimiter=',')
    np.savetxt(str(xml_dir + '_markersticks_names.csv'), markersticks_value_names, delimiter = ',')


def get_weights(xml_dir,tag_marker, tag_joint, tag_constraint):
    xml = minidom.parse(xml_dir)
    name_marker = []
    for i in range(len(xml.getElementsByTagName(tag_marker))):

        name_marker.append(xml.getElementsByTagName(tag_marker)[i].attributes._attrs['name'].firstChild.nodeValue)
    name_marker=name_marker[0:54]
    name_marker.sort()
    name_marker = np.vstack(name_marker)
    name_marker = np.reshape(name_marker, (name_marker.shape[0]))
    markersticks_array = np.zeros((len(name_marker)+1,len(name_marker)+1))
    markersticks_array = markersticks_array.astype(str)
    markersticks_array[1:, 0] = name_marker
    markersticks_array[0, 1:] = name_marker.T

    for j in range(len(xml.getElementsByTagName(tag_markerstick))):
        name_marker_origin = xml.getElementsByTagName(tag_markerstick)[j].attributes._attrs['origin'].nodeValue
        name_marker_end = xml.getElementsByTagName(tag_markerstick)[j].attributes._attrs['end'].nodeValue
        index_origin = np.where(markersticks_array == name_marker_origin)[1][0]
        index_end = np.where(markersticks_array == name_marker_end)[0][1]
        markersticks_array[index_origin, index_end] = '1'



    markersticks_value = markersticks_array[1:,1:].astype(float).astype(int)
    markersticks_value_names = markersticks_array.astype(str)
    #markersticks_value= markersticks_value.argsort()
    #markersticks_value_names = markersticks_value_names.argsort()
    #markersticks_value=markersticks_value[1:54,1:54]
    np.savetxt(str(xml_dir+'_markersticks.csv'), markersticks_value, delimiter=',')
    np.savetxt(str(xml_dir + '_markersticks_names.csv'), markersticks_value_names, delimiter = ',')


xml.getElementsByTagName("joint")[2].getElementsByTagName('property')[0]._attrs['value'].nodeValue

XML_DIR = Path.cwd()/"database_cig/57 markerset"
XML_DIR = "C:/Users/juanf/Downloads/neuronal simple"
XML_LIST = make_list_files(XML_DIR, '.motive')


#file = minidom.parse(character+'.motive')
#models = file.getElementsByTagName('model')
SCALE = 100

#get_offsets_from_xml(XML_LIST, 'marker', SCALE)
get_markersticks(XML_LIST[0], 'marker', 'marker_stick')