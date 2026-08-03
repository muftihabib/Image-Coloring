import numpy as np
import cv2
import os
from os.path import basename, join

class Colorizer:
    def __init__(self, height=480, width=640):
        self.height, self.width = height, width

        self.colorModel = cv2.dnn.readNetFromCaffe(
            "model/colorization_deploy_v2.prototxt",
            "model/colorization_release_v2.caffemodel"
        )

        clusterCenters = np.load("model/pts_in_hull.npy")
        clusterCenters = clusterCenters.transpose().reshape(2, 313, 1, 1)

        self.colorModel.getLayer(self.colorModel.getLayerId('class8_ab')).blobs = [clusterCenters.astype(np.float32)]
        self.colorModel.getLayer(self.colorModel.getLayerId('conv8_313_rh')).blobs = [np.full([1, 313], 2.606, np.float32)]

    def processImage(self, imgName):
        self.image = cv2.imread(imgName)  
        if self.image is None:
            print(f"Error: File '{imgName}' not found. Check the 'input' folder.")
            return
        
        self.img = cv2.resize(self.image, (self.width, self.height))
        self.processFrame()

        if not os.path.exists("output"):
            os.makedirs("output")

        output_path = join("output", basename(imgName))
        cv2.imwrite(output_path, self.imgFinal)
        
        print(f"Success! Image saved to: {output_path}")
        cv2.imshow("Colorization Result", self.imgFinal)
        print("Click the image window and press any key to exit.")
        cv2.waitKey(0) 
        cv2.destroyAllWindows()
    
    def processFrame(self):
        imgNormalized = (self.img[:,:,[2,1,0]] * 1.0/255).astype(np.float32)
        imgLab = cv2.cvtColor(imgNormalized, cv2.COLOR_RGB2Lab)
        channelL = imgLab[:,:,0]
        imgResized = cv2.resize(imgNormalized, (224, 224)) 
        imgLabResized = cv2.cvtColor(imgResized, cv2.COLOR_RGB2Lab)
        
        channelLResized = imgLabResized[:,:,0]
        channelLResized -= 50  
        self.colorModel.setInput(cv2.dnn.blobFromImage(channelLResized))
        result = self.colorModel.forward()[0,:,:,:].transpose((1,2,0))

        resultResized = cv2.resize(result, (self.width, self.height))
        self.imgOut = np.concatenate((channelL[:,:,np.newaxis], resultResized), axis=2)
        self.imageOut = np.clip(cv2.cvtColor(self.imgOut, cv2.COLOR_LAB2BGR), 0, 1)
        
        self.imgFinal = np.hstack((self.img, (self.imageOut * 255).astype(np.uint8)))

from main import Colorizer

if __name__ == "__main__":
    image_to_process = "input/OIP (1).jpeg" 
    colorizer = Colorizer(width=640, height=480)
    colorizer.processImage(image_to_process)