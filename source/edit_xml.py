
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import parse, Element
import numpy as np
import os
from pathlib import Path

xml_motive = parse('F:/Python_projects/denoise/denoise/motive_to_blade/Yayoi.motive')
xml_blade = parse('F:/Python_projects/denoise/denoise/motive_to_blade/SAJ.vst')
for sticks in xml_blade.iter('Stick'):
    print(sticks.attrib)

xml_blade.getroot().find('MarkerSet').find('Sticks').getchildren()
print(xml_motive.getroot())