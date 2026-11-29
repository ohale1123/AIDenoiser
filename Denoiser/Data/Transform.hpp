#pragma once

#include <random>

class Image;

class Transform {
public:
    Transform() = default;
    virtual ~Transform() {}
    
    virtual void transform(Image& image) = 0;
};

//Stb doesn't support partial image loading
class Crop : public Transform {
public:
    Crop(unsigned w, unsigned h, int x0 = -1, int y0 = -1) : x0(x0), y0(y0), w(w), h(h) {}
    
    virtual void transform(Image& image) override;
    
private:
    void calculateCenterCrop(Image& image);
    
    int x0;
    int y0;
    unsigned w;
    unsigned h;
};

class Noise : public Transform {
public:
    Noise(float intensity=1.0f) : intensity(intensity), rng(device()), dist(1) {}
    virtual ~Noise() {}
    
    virtual void transform(Image& image) override;
    
private:
    float intensity;
    
    std::random_device device;
    std::mt19937 rng;
    
    std::exponential_distribution<> dist;
};
