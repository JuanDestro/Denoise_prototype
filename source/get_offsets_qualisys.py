import xml.dom.minidom
import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
import os
import csv
from pathlib import Path

def make_list_files(folder, fmt):
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f)) and f.endswith(fmt)]



def get_offsets_from_xml(XML_LIST):
    for xml_item in range(len(XML_LIST)):
        xml = ET.parse(XML_LIST[xml_item])
        # Parse the XML file
        tree = ET.parse(XML_LIST[xml_item])
        root = tree.getroot()

        ## Initialize dictionaries to store positions by marker and segment
        positions_by_marker = {}

        # Iterate over segments
        for segment in root.iter('Segment'):
            segment_name = segment.get('Name')

            # Iterate over markers within the segment
            for marker in segment.iter('Marker'):
                marker_name = marker.get('Name')
                position = np.array([float(marker.find('Position').get('X')),
                                      float(marker.find('Position').get('Y')),
                                      float(marker.find('Position').get('Z'))])

                # Add the position to the dictionary under the marker name with parent segment name
                positions_by_marker[marker_name] = {"Segment": segment_name, "Position": position}

        # Print positions grouped by marker with parent segment name
        for marker, data in positions_by_marker.items():
            print(f"Marker: {marker}, Segment: {data['Segment']}, Position: {data['Position']}")

        csv_file_path = XML_LIST[xml_item].replace("xml", "csv")

        # Open the CSV file in write mode
        # Open the CSV file in write mode
        with open(csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)

            # Write the header row
            writer.writerow(['Marker_Segment', 'X', 'Y', 'Z'])

            # Write the positions
            for marker, data in positions_by_marker.items():
                marker_segment = f"{marker}___{data['Segment']}"
                writer.writerow([marker_segment, data['Position'][0], data['Position'][1], data['Position'][2]])



XML_DIR = "F:/AnimacionesDenoise/demo_qualisys/TrackerXTest20230529"
XML_LIST = make_list_files(XML_DIR, '.xml')

positions = get_offsets_from_xml(XML_LIST)