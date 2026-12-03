# 💡 About

A simple convolutional neural network built from scratch in C++ with a custom data loader which is being created with the final goal of denoising images produced by my ray tracer.

It has the following features:

  * A data loader with support for random splits and transforms such as crops, ect...
  * A binary file format to optimise image batching.
  * A multithreaded CPU implementation of ReLU and Convolution layers.
  * Adams optimisation to optimise the training process.

Coming soon: GPU support, a U-Net architecture and ability to save network weights to file.

# 👀 Examples - Before vs After

Note: this has been run with a small kernel size hence the patches present. I have increased the view for each layer with dilation but better examples coming. This is after 2000 training iterations of the CNN in main.cpp. The before is a rendered image with artificial noise added.

<p align="center">
  <img src="DenoiserImages/Inputs/2.png" width="45%">
  <img src="DenoiserImages/Outputs/2.png" width="45%">
</p>

<p align="center">
  <img src="DenoiserImages/Inputs/4.png" width="45%">
  <img src="DenoiserImages/Outputs/4.png" width="45%">
</p>

# 📚 Libraries and dependancies

* STB image - loading and saving individual pngs.
