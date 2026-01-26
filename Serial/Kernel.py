import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from datetime import datetime


def applyKernel(mask, overlapImg):
        return  np.sum(overlapImg * mask) 
    
def filtering(img, mask, image_h, image_w, h ,w):
    filteredImage = np.zeros(img.shape, dtype=np.float32)
    for l in range(0,3):
        for i in range(h, image_h - h): ## traverse image row
            for j in range(w, image_w - w):  ## traverse image col 
                overlapImg = img[i-h : i+h+1, j-h : j+h+1,l ]    # Crop image for mask product 
                filteredImage[i][j][l] = applyKernel(mask, overlapImg)  # Filtering
    
    filteredImage = np.clip(filteredImage, 0, 255).astype(np.uint8)
    return filteredImage

start_time = datetime.now()
#Get image to apply the filter
img = mpimg.imread('/Users/mircoperna/Documents/Universita/Magistrale/Cloud/Parallel_Kermel/sun.jpg')     

#Definition of the filter
sharpMask = np.array([[0,-1,0], [-1,6,-1], [0,-1,0]])

#Definition of the parameter required by the filtering
image_h, image_w = img.shape[0], img.shape[1] # Get image height and width
mask_h, mask_w = sharpMask.shape[0], sharpMask.shape[1] # Get mask height and width

h = mask_h//2 #Get vertical offset 
w = mask_w//2 #Get horizontal offset

#Apply convolution
image_filtered = filtering(img, sharpMask, image_h, image_w, h, w)
end_time = datetime.now()
interval = end_time - start_time
#Show result
print(f"Solution generate in {interval.total_seconds()}")
plt.imshow(image_filtered)
plt.axis("off")
plt.show()
