from main import Colorizer

if __name__ == "__main__":
    image_to_process = "input/OIP (2).jpeg" 
    colorizer = Colorizer(width=640, height=480)
    colorizer.processImage(image_to_process)