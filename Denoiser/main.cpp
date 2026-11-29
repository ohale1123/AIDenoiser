#include <iostream>

#include <chrono>

#include "Data/Dataset.hpp"
#include "Data/Transform.hpp"

#include "NeuralNetwork/NeuralNetwork.hpp"
#include "NeuralNetwork/Optimiser.hpp"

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
    Conv(const Tensor<float>& pred) : pred(pred) {}
    virtual ~Conv() = default;
    
    virtual void transform(Image& img) override {
        for (size_t y = 0; y < pred.shape[2]; y++)
            for (size_t x = 0; x < pred.shape[3]; x++)
                for (size_t ch = 0; ch < pred.shape[1]; ch++){
                    auto* px = img.getPixel(x, y);
                    
                    px[ch] = std::clamp(pred[img_v, ch, y, x], 0.0f, 1.0f) * 255.0f;
                }
        ++img_v;
    }
    
    const Tensor<float>& pred;
    size_t img_v = 0;
};

int main(int argc, const char * argv[]) {
    std::vector<std::unique_ptr<Transform>> transforms;
    transforms.push_back(std::make_unique<Crop>(64, 64));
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

    Denoiser denoiser({ 8, 3, 64, 64 });
    
    denoiser.add<Convolution<float>>(16, 3, 3, 3);
    denoiser.add<ReLU<float>>();
    
    denoiser.add<Convolution<float>>(16, 16, 3, 3);
    denoiser.add<ReLU<float>>();
    
    denoiser.add<Convolution<float>>(16, 16, 3, 3);
    denoiser.add<ReLU<float>>();
    
    denoiser.add<Convolution<float>>(3, 16, 3, 3, 0.001f);
    
//    SGD
//    MSE: 0.00933877
//    MAE: 0.0534726
//    R^2: 0.582461
//    n=300
    
//    MSE: 0.0102132
//    MAE: 0.0579851
//    R^2: 0.54101
//    n=500
    
    denoiser.train<Adam<float>>(train, 500, 5e-4f);
    
    std::cout << "Training done" << std::endl;
    
    Tensor<float> input({ 8, 3, 64, 64 });
    
    v.forEach([&](const std::vector<Image>& noisy) {
        for (size_t i = 0; i < noisy.size(); i++) {
            for (size_t y = 0; y < noisy[i].height; y++) {
                for (size_t x = 0; x < noisy[i].width; x++) {
                    const stbi_uc* px = noisy[i].getPixel(x, y);
                    
                    input[i, 0, y, x] = px[0] / 255.0f;
                    input[i, 1, y, x] = px[1] / 255.0f;
                    input[i, 2, y, x] = px[2] / 255.0f;
                }
            }
        }
    });
    
    auto pred = input - denoiser.forward(input);
    
    //Calculate error
    float mse = denoiser.mse(input.data, pred.data);
    float mae = denoiser.mae(input.data, pred.data);
    float r_squared = denoiser.r_squared(input.data, pred.data);
    
    std::cout << "MSE: " << mse << std::endl;
    std::cout << "MAE: " << mae << std::endl;
    std::cout << "R^2: " << r_squared << std::endl;
    
    std::vector<std::unique_ptr<Transform>> tf;
    
    tf.push_back(std::make_unique<Conv>(pred));
    v.transform(tf);
    
    return 0;
}
