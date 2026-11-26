#include <iostream>

#include <chrono>

#include "Data/Dataset.hpp"
#include "Data/Transform.hpp"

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

int main(int argc, const char * argv[]) {
//    transforms.push_back(std::make_unique<Crop>(100, 100, 128, 128));
//    
    auto data = std::make_unique<PngDataset>("/Users/olliehale/Documents/Denoiser/Denoiser/Dataset");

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
    auto now = std::chrono::high_resolution_clock::now();
//    binary_pass();
    img_pass();
    std::cout << "Reading binary took: " << duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - now) << std::endl;
    
    return 0;
}
