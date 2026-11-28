#include "Transform.hpp"
#include "Dataset.hpp"

#include "../../Dependencies/stb_image.h"

#include <iostream>
#include <assert.h>

void Crop::transform(Image& image) {
    //Crop around center
    if (x0 < 0) calculateCenterCrop(image);
    
    assert(x0 + w <= image.width && y0 + h <= image.height);
    
    std::vector<stbi_uc> dst(w * h * image.channels);

    for (unsigned row = 0; row < h; row++) {
        std::memcpy(dst.data() + image.channels * row * w, image.getPixel(x0, y0 + row), sizeof(stbi_uc) * w * image.channels);
    }
    
    image.width = w;
    image.height = h;
    image.data = std::move(dst);
    
    x0 = -1;
    y0 = -1;
}

void Crop::calculateCenterCrop(Image& image) {
    x0 = (image.width - w) / 2;
    y0 = (image.height - h) / 2;
}

void Noise::transform(Image& image) {
    //The average of N independent Exp(1) variables follows a Gamma distribution with shape N and scale 1/N
    for (size_t x = 0; x < image.width; x++) {
        for (size_t y = 0; y < image.height; y++) {
            stbi_uc* pixel = image.getPixel(x, y);
            
            auto r = dist(rng);
            
            for (unsigned i = 0; i < 3; i++) {
                pixel[i] *= r * intensity;
            }
        }
    }
}
