import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from mpi4py import MPI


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
# plt.imshow(img)
# plt.show()


sharpMask = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])


if __name__ == "__main__":
    if not MPI.Is_initialized():
        MPI.Init()
    
    master = 0
    
    fetchFirstRow = img[0]
    fetchLastRow = img[-1]
    
    imgWrapped = img.copy()
    imgWrapped = np.insert(imgWrapped, 0, fetchLastRow, axis=0)
    imgWrapped = np.append(imgWrapped, [fetchFirstRow], axis = 0)

    # # Fetch First and Last Cols
    fetchFirstCol = imgWrapped[:,0:1]
    fetchLastCol = imgWrapped[:,-1]
    
    imgWrapped = np.insert(imgWrapped, 0, fetchLastCol, axis=1)
    imgWrapped = np.append(imgWrapped, fetchFirstCol, axis = 1)
    img = imgWrapped
    shape_y = img.shape[0]
    shape_x = img.shape[1]
    comm = MPI.COMM_WORLD
    num_tasks = comm.Get_size()
    task_id = comm.Get_rank()
    print(f"MPI Task {task_id} has started...")
    slaves = num_tasks - 1
    chuncksize =shape_x // slaves
    
    tag1 = 1 # Tag used to send the offset values of each task
    tag2 = 2 # Tag used to send the decomposition of the array + neighbours
    tag3 = 3 # Tag used to send message between tasks
    
    if task_id == master:
        print("***** PARALLEL KERNEL APPLICATION *****")
        print("chuncksize master")
        print(chuncksize)
        print(f"Starting parallelization with {slaves} tasks.")
        print(f"Starting send image portion")
        print(img.dtype)
        for id in range(1, num_tasks):
            # Telling each slaves who its neighours are - communication needed
            # Inserting value -1 if there is no neighbour
            
            # Left-task - first task does not have a left-neighbour
            left = np.array([id - 1], dtype=np.int64, order='C') if id != 1 else np.array([-1], dtype=np.int64, order='C')

            # Right-task - last task does not have a right-neighbour
            right = np.array([id + 1], dtype=np.int64, order='C') if id != num_tasks-1 else np.array([-1], dtype=np.int64, order='C')

            # Sending startup information to each slave
            comm.Send(left, dest=id, tag=tag2)
            comm.Send(right, dest=id, tag=tag2)
            
            img_portion_to_send = img[0:shape_y, chuncksize*(id-1) : chuncksize*(id),:]
            valuetosend = np.ascontiguousarray(img_portion_to_send, dtype=np.uint8)
            comm.Send([valuetosend, MPI.UINT8_T], dest=id, tag=tag2)
        
        result = np.zeros((shape_y, 0, 3))
        for id in range(1, num_tasks):
            # img_to_concate = np.zeros((shape_y, chuncksize+2,3), dtype=np.uint8)
            # comm.Recv([img_to_concate, MPI.UINT8_T], source=id, tag=tag2)

            if(1 == id):
                img_to_concate = np.zeros((shape_y, chuncksize+1,3), dtype=np.uint8)
                comm.Recv([img_to_concate, MPI.UINT8_T], source=id, tag=tag2)
                result = np.concatenate((result, img_to_concate[:,1:chuncksize-1,:]), axis=1)
            elif(id == num_tasks-1):
                img_to_concate = np.zeros((shape_y, chuncksize+1,3), dtype=np.uint8)
                comm.Recv([img_to_concate, MPI.UINT8_T], source=id, tag=tag2)
                print(img_to_concate.shape[1])
                result = np.concatenate((result, img_to_concate[:,2:chuncksize,:]), axis=1)
            else:
                img_to_concate = np.zeros((shape_y, chuncksize+2,3), dtype=np.uint8)
                comm.Recv([img_to_concate, MPI.UINT8_T], source=id, tag=tag2)
                print(img_to_concate.shape[1])
                result = np.concatenate((result, img_to_concate[:,2:chuncksize-1,:]), axis=1)

                
        plt.imshow((result).astype(np.uint8) ,cmap="gray")
        plt.show()
        

    else:
        print(f"Slave {task_id}")
        left = np.array([0], dtype=np.int64, order='C')
        right = np.array([0], dtype=np.int64, order='C')
        comm.Recv(left, source=master, tag=tag2)
        comm.Recv(right, source=master, tag=tag2)
        
        img_to_filter = np.zeros((shape_y, chuncksize,3), dtype=np.uint8)
        comm.Recv([img_to_filter, MPI.UINT8_T], source=master, tag=tag2)
        
        column_left = np.zeros((shape_y,1,3), dtype=np.uint8)
        column_right = np.zeros((shape_y,1,3), dtype=np.uint8)
        print(left)
        print(right)
        if(left != -1):
            column_left_to_send = np.ascontiguousarray(img_to_filter[0:shape_y, 0:1,:])
            print("Invio sx")
            comm.Send([column_left_to_send, MPI.UINT8_T], dest=left.item(), tag=tag3)
            print("Ricevo sx")
            comm.Recv([column_left,MPI.UINT8_T], source=left.item(), tag=tag3)
            img_to_filter = np.append(column_left,img_to_filter, 1)
                
        if(right != -1):
            print("Ricevo dx")
            comm.Recv([column_right,MPI.UINT8_T], source=right.item(), tag=tag3)
            column_right_to_send = np.ascontiguousarray(img_to_filter[0:shape_y, -1:-2,:])
            print("Invio dx")
            comm.Send([column_right_to_send, MPI.UINT8_T], dest=right.item(), tag=tag3)
            img_to_filter = np.append(img_to_filter,column_right, 1)


        
        image_h, image_w = img_to_filter.shape[0], img_to_filter.shape[1] # Get image height and width
        mask_h, mask_w = sharpMask.shape[0], sharpMask.shape[1] # Get mask height and width

        h = mask_h//2  
        w = mask_w//2
        print("avvio filtering")
        image_filtered = filtering(img_to_filter, sharpMask, image_h, image_w, h, w)
        valuetosend = np.ascontiguousarray(image_filtered[:,:,:], dtype=np.uint8)
        comm.Send([valuetosend, MPI.UINT8_T], dest=master, tag=tag2)

        if not MPI.Is_finalized():
            MPI.Finalize()