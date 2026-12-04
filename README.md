# A convolutional neural network denoiser

## 💡 About

A simple convolutional neural network built from scratch in C++ with a custom data loader which is being created with the final goal of denoising images produced by my ray tracer.

It has the following features:

  * A data loader with support for random splits and transforms such as crops, ect...
  * A binary file format to optimise image batching.
  * A multithreaded CPU implementation of ReLU and Convolution layers.
  * Adams optimisation to optimise the training process with support for standard scholastic gradient descent.

## 👀 Examples

Note: this has been run with a small kernel size hence the patches present. I have increased the view for each layer with dilation but better examples coming. This is after 2000 training iterations of the CNN in main.cpp. The before is a rendered image with artificial noise added. Output images are cropped before predictions are made.

| Before | After |
|--|--|
| ![](DenoiserImages/Inputs/2.png) | ![](DenoiserImages/Outputs/2.png) |
| ![](DenoiserImages/Inputs/4.png) | ![](DenoiserImages/Outputs/4.png) |

For more images: see the `DenoiserImages` folder.

## 📚 Requirements

  * C++ 23
  * STB image - loading and saving individual PNGs.

Tested on: macOS

## 🎮 Usage

The program as of now is more of a library than a standalone product. To run the model do the following in main before compiling:

```cpp
auto pngs = std::make_unique<PngDataset>("path/to/png/directory");
std::vector<DataView> v_ = { pngs->createView() };

//Convert existing PNG files in a folder to a binary file
auto binary = BinaryDataset::fromViews(v_, "path/to/.dat/file");
//As of now the batch number has to be a factor of the total number of images for training the model
auto data = binary->createView(8);

...

//CPU device support arithmetic with float and double types
std::unique_ptr<Device> device(new CpuDevice<float>());
Denoiser denoiser(device.get(), { 8, 3, 128, 128 });
    
denoiser.add<Convolution>(32, 3, 3, 3);
denoiser.add<ReLU>();
...
denoiser.add<Convolution>(3, 32, 3, 3, 1, 0.001f);
    
denoiser.train<Adam>(data, n_iters, alpha);
```

Then to get an output calculate `input - forward(input)` using `tensor.view<T>()`

## 🔨 How to run

  * First clone the repo

```console
git clone https://github.com/ohale1123/AIDenoiser.git
```
 
  * Build using build.cmake or alternately with an IDE of choice:

 ```console
 cmake -B build -DCMAKE_BUILD_TYPE=Release
 cmake --build build --config Release
 ```

  * To run the final executable:

  ```console
  ./build/AIDenoiser
  ```

## 📑 Planned features

 * GPU support - Vulkan
 * A U-Net architecture 
 * The ability to save network weights to file
