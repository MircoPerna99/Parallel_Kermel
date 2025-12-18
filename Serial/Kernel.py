import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def filtering(img, mask, image_h, image_w, h ,w):
    filteredImage = np.zeros(img.shape)
    for i in range(h, image_h - h): ## traverse image row
        for j in range(w, image_w - w):  ## traverse image col 

            overlapImg = img[i-h : i+h+1, j-h : j+h+1 ]    # Crop image for mask product 
            filteredImage[i][j] = np.sum(overlapImg * mask)  # Filtering

    return filteredImage

img = mpimg.imread('/Users/mircoperna/Documents/Universita/Magistrale/Cloud/Parallel_Kermel/palermo-cattedrale-esterno-hd.jpg')     
plt.imshow(img)
plt.show()

identityMask = np.zeros((3,3),np.float32)
identityMask[1][1] = 1

image_h, image_w = img.shape[0], img.shape[1] # Get image height and width
mask_h, mask_w = identityMask.shape[0], identityMask.shape[1] # Get mask height and width

h = mask_h//2  
w = mask_w//2

image_filtered = filtering(img, identityMask, image_h, image_w, h, w)
plt.imshow((image_filtered * 255).astype(np.uint8) ,cmap="gray")
plt.show()
