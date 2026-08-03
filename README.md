\# Image Colorization



A Python-based image colorization project that converts black-and-white images into color images using a pre-trained deep learning model.



\## Features



\* Converts grayscale images into color images

\* Uses a pre-trained Caffe colorization model

\* Supports image input from the `input` folder

\* Saves colorized images to the `output` folder

\* Simple Python implementation



\## Project Structure



```text

Image-Coloring/

│

├── input/

│   └── input images

│

├── model/

│   ├── colorization\_deploy\_v2.prototxt

│   └── colorization\_release\_v2.caffemodel

│

├── output/

│   └── colorized images

│

├── main.py

├── run.py

├── requirements.txt

├── .gitignore

└── README.md

```



\## Requirements



Install the required Python packages:



```bash

pip install opencv-python numpy

```



\## How to Run



1\. Place a black-and-white image inside the `input` folder.



2\. Make sure the required model files are available in the `model` folder.



3\. Run:



```bash

python run.py

```



4\. The colorized image will be saved in:



```text

output/

```



\## Example



Input:



```text

input/your\_image.jpg

```



Output:



```text

output/your\_image.jpg

```



\## Model



This project uses a pre-trained image colorization model based on OpenCV's Caffe implementation.



The large `.caffemodel` file is excluded from Git using `.gitignore` because GitHub has a 100 MB per-file limit.



\## Technologies



\* Python

\* OpenCV

\* NumPy

\* Deep Learning

\* Caffe model



\## Author



Habib



\## License



This project is for educational and learning purposes.





