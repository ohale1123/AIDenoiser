#include <iostream>

#include <chrono>

#include "Data/Dataset.hpp"
#include "Data/Transform.hpp"

#include "NeuralNetwork/NeuralNetwork.hpp"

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

//    transforms.push_back(std::make_unique<Crop>(100, 100, 128, 128));
//
//    auto data = std::make_unique<PngDataset>("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");

//    std::vector<DataView> v = { data->createView() };
//    auto binary = BinaryDataset::fromViews(v, "/Users/olliehale/TestingData/TestData", "tmp1");
    
//    auto views = binary->randomSplit({ 0.7f, 0.3f }, 3);
//    views[0].transform({ std::make_unique<Noise>() });
//
//    PngDataset::fromViews(views, "/Users/olliehale/Documents/Denoiser/Denoiser/TestTransfer");

    // Reading pngs took: 6941ms
    // Reading binary took: 651ms
    
    //Tmp filesystem
    // Reading pngs took: 4623ms
    // Reading binary took: 425ms
    
//    auto now = std::chrono::high_resolution_clock::now();
//    img_pass();
//    std::cout << "Reading pngs took: " << duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - now) << std::endl;
//
//    auto now = std::chrono::high_resolution_clock::now();
//    binary_pass();
//    img_pass();
//    std::cout << "Reading binary took: " << duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - now) << std::endl;

class Conv : public Transform {
public:
    Conv(const Tensor<float>& pred) : pred(pred) {}
    virtual ~Conv() = default;
    
    virtual void transform(Image& img) override {
        for (size_t y = 0; y < pred.shape[2]; y++)
            for (size_t x = 0; x < pred.shape[3]; x++)
                for (size_t ch = 0; ch < pred.shape[1]; ch++){
                    auto* px = img.getPixel(x, y);
                    
                    px[ch] = pred[img_v, ch, y, x] * 255.0f;
                }
        ++img_v;
    }
    
    const Tensor<float>& pred;
    size_t img_v = 0;
};

int main(int argc, const char * argv[]) {
    std::vector<std::unique_ptr<Transform>> transforms;
    transforms.push_back(std::make_unique<Crop>(64, 64));
//    
//    auto data = std::make_unique<PngDataset>("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
//    std::vector<DataView> v = { data->createView() };
//    
//    v[0].transform(transforms);
//    
//    auto binary = BinaryDataset::fromViews(v, "/Users/olliehale/Documents/Denoiser/Denoiser/Dataset", "tmp1");
    
    auto binary = BinaryDataset("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");
    auto train = binary.createView();
    
    std::vector<LayerInfo<float>> layers;
    layers.push_back(LayerInfo<float>( std::make_unique<Convolution<float>>(16, 3, 3, 3), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 3, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<ReLU<float>>(), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<Convolution<float>>(16, 16, 3, 3), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<ReLU<float>>(), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<Convolution<float>>(16, 16, 3, 3), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<ReLU<float>>(), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
    layers.push_back(LayerInfo<float>( std::make_unique<Convolution<float>>(3, 16, 3, 3), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 3, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 16, 64, 64 }) ));
//    layers.push_back(LayerInfo<float>( std::make_unique<ReLU<float>>(), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 3, 64, 64 }), std::make_unique<Tensor<float>>(std::vector<size_t>{ 8, 3, 64, 64 }) ));
    
    //MSE from 0.131783 to 0.0651076
    Denoiser* denoiser = new Denoiser(std::move(layers));
    denoiser->learn(train, 100, 0.1);
    
    auto ds = PngDataset("/Users/olliehale/Documents/Denoiser/Denoiser/TestTransfer");
    auto v = ds.createView();
    
    v.transform(transforms);
    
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
    
    auto& pred = denoiser->forward(input);
    
    std::vector<std::unique_ptr<Transform>> tf;
    tf.push_back(std::make_unique<Conv>(pred));
    
    v.transform(tf);
    
    delete denoiser;
    
    return 0;
}
