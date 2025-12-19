import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def applyKernel(mask, overlapImg):
        return  np.sum(overlapImg * mask) 
    
def filtering(img, mask, image_h, image_w, h ,w):
    filteredImage = np.zeros(img.shape)
    for l in range(0,3):
        for i in range(h, image_h - h): ## traverse image row
            for j in range(w, image_w - w):  ## traverse image col 
                overlapImg = img[i-h : i+h+1, j-h : j+h+1,l ]    # Crop image for mask product 
                filteredImage[i][j][l] = applyKernel(mask, overlapImg)  # Filtering

    return filteredImage

img = mpimg.imread('/Users/mircoperna/Documents/Universita/Magistrale/Cloud/Parallel_Kermel/palermo-cattedrale-esterno-hd.jpg')     
plt.imshow(img)
plt.show()

sharpMask = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])

image_h, image_w = img.shape[0], img.shape[1] # Get image height and width
mask_h, mask_w = sharpMask.shape[0], sharpMask.shape[1] # Get mask height and width

h = mask_h//2  
w = mask_w//2

image_filtered = filtering(img, sharpMask, image_h, image_w, h, w)
plt.imshow((image_filtered).astype(np.uint8) ,cmap="gray")
plt.show()
