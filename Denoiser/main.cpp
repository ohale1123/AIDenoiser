#include <iostream>

#include "Data/Dataset.hpp"
#include "Data/Transform.hpp"

#include "NeuralNetwork/NeuralNetwork.hpp"
#include "NeuralNetwork/Optimiser.hpp"

#include "Device/CpuDevice.hpp"

//Transform by reading/writing individual pngs
void img_pass() {
    auto data = std::make_unique<PngDataset>("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
    
    DataView v = data->createView(1);
    
    std::vector<std::unique_ptr<Transform>> t;
    t.push_back(std::unique_ptr<Transform>(new Crop(512, 512)));
//    t.push_back(std::unique_ptr<Transform>(new Noise));
    
    v.transform(t);
}

//Transform by reading/writing an uncompressed binary file
void binary_pass() {
    auto data = std::make_unique<BinaryDataset>("/Users/olliehale/TestingData/TestData");
    
    DataView v = data->createView();
    std::vector<std::unique_ptr<Transform>> t;
    t.push_back(std::unique_ptr<Transform>(new Noise));
    
    v.transform(t);
}

class Conv : public Transform {
public:
    Conv(const Tensor& pred) : pred(pred) {}
    virtual ~Conv() = default;
    
    virtual void transform(Image& img) override {
        auto v = pred.view<float>();
        for (size_t y = 0; y < pred.shape[2]; y++)
            for (size_t x = 0; x < pred.shape[3]; x++)
                for (size_t ch = 0; ch < pred.shape[1]; ch++){
                    auto* px = img.getPixel(x, y);
                    
                    px[ch] = std::clamp(v[img_v, ch, y, x], 0.0f, 1.0f) * 255.0f;
                }
        ++img_v;
    }
    
    const Tensor& pred;
    size_t img_v = 0;
};

int main(int argc, const char * argv[]) {
    std::vector<std::unique_ptr<Transform>> transforms;
    transforms.push_back(std::make_unique<Crop>(560, 510));
    transforms.push_back(std::make_unique<Noise>());
//
    auto data = std::make_unique<PngDataset>("/Users/olliehale/Documents/Denoiser/Denoiser/TestTransfer");
    std::vector<DataView> v_ = { data->createView() };
    
    auto ds = PngDataset("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
    auto v = ds.createView(8);
    
    v.transform(transforms);
    
    auto binary = BinaryDataset::fromViews(v_, "/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
//
//    auto binary = BinaryDataset("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
    auto train = binary->createView(8);

    std::unique_ptr<Device> device(new CpuDevice<float>());
    Denoiser denoiser(device.get(), { 8, 3, 128, 128 });
    
    denoiser.add<Convolution>(32, 3, 3, 3);
    denoiser.add<ReLU>();
    
    denoiser.add<Convolution>(32, 32, 3, 3, 2);
    denoiser.add<ReLU>();
    
    denoiser.add<Convolution>(32, 32, 3, 3, 4);
    denoiser.add<ReLU>();
    
    denoiser.add<Convolution>(32, 32, 3, 3, 8);
    denoiser.add<ReLU>();
    
    denoiser.add<Convolution>(32, 32, 3, 3);
    denoiser.add<ReLU>();
    
    denoiser.add<Convolution>(3, 32, 3, 3, 1, 0.001f);
    
//    Prepping data took: 12ms
//    Forward pass took: 2453ms
//    Backward pass took: 5959ms
    
//    Prepping data took: 10ms
//    Forward pass took: 115ms
//    Backward pass took: 925ms
    
//    SGD
//    MSE: 0.00933877
//    MAE: 0.0534726
//    R^2: 0.582461
//    n=300
    
//    MSE: 0.0102132
//    MAE: 0.0579851
//    R^2: 0.54101
//    n=500

//    ADAMS
//    MSE: 0.0130608
//    MAE: 0.0533363
//    R^2: 0.813287
//    n=500
    
    denoiser.train<Adam>(train, 2000, 5e-4f);
    
    std::cout << "Training done" << std::endl;
    
    Tensor input(device.get(), { 8, 3, 510, 560 });
    auto inputV = input.view<float>();
    
    v.forEach([&](const std::vector<Image>& noisy) {
        for (size_t i = 0; i < noisy.size(); i++) {
            for (size_t y = 0; y < noisy[i].height; y++) {
                for (size_t x = 0; x < noisy[i].width; x++) {
                    const stbi_uc* px = noisy[i].getPixel(x, y);
                    
                    inputV[i, 0, y, x] = px[0] / 255.0f;
                    inputV[i, 1, y, x] = px[1] / 255.0f;
                    inputV[i, 2, y, x] = px[2] / 255.0f;
                }
            }
        }
    });
    
    Tensor pred(device.get(), { 8, 3, 510, 560 });
    auto predV = pred.view<float>();
    
    auto output = denoiser.forward(input).view<float>();
    for (size_t i = 0; i < pred.size(); i++) {
        predV[i] = inputV[i] - output[i];
    }
    
    std::vector<std::unique_ptr<Transform>> tf;
    
    tf.push_back(std::make_unique<Conv>(pred));
    v.transform(tf);
    
    return 0;
}
