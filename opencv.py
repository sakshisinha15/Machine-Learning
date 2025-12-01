# -*- coding: utf-8 -*-
"""
Created on Wed Oct 22 16:37:24 2025

@author: saksh
"""
  #jpg->small
  #png->high quality
 # bmp->uncompresssed
#  tiff->supperhighresolution
#imread()->rrading the image should be the 1st priority
#FLAG=1-COLOR,0-GRAYSCALE,-1=UNCHANGED

import cv2
image=cv2.imread("cartoon.png")
if image is None:
    print("Error: Image is not found")
else:
    print("Image loaded successfully")