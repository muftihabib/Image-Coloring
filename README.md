# Image Colorization

A Python-based image colorization project that converts black-and-white images into color images using a pre-trained deep learning model.

## Features

- Converts grayscale images into color images
- Uses a pre-trained Caffe colorization model
- Supports image input from the `input` folder
- Saves colorized images to the `output` folder
- Simple Python implementation

## Project Structure

```text
Image-Coloring/
│
├── input/
│   └── input images
│
├── model/
│   ├── colorization_deploy_v2.prototxt
│   └── colorization_release_v2.caffemodel
│
├── output/
│   └── colorized images
│
├── main.py
├── run.py
├── requirements.txt
├── .gitignore
└── README.md
