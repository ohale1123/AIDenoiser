# 💡 About

A simple convolutional neural network built from scratch in C++ with a custom data loader which is being created with the final goal of denoising images produced by my ray tracer.

It has the following features:

  * A data loader with support for random splits and transforms such as crops, ect...
  * A binary file format to optimise image batching.
  * A multithreaded CPU implementation of ReLU and Convolution layers.
  * Adams optimisation to optimise the training process.

Coming soon: GPU support, a U-Net architecture and ability to save network weights to file.

# 👀 Examples



Note: this has been run with a small kernel size for 2000 iterations hence the patches present. 
I have increased the view with dilation but better examples coming.

# 📚 Libraries and dependancies

* STB image - loading and saving individual pngs.
