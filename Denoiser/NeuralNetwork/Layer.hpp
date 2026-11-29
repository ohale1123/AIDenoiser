#pragma once

#include <vector>
#include <algorithm>

#include <random>
#include <iostream>

//All templates because I want something that is extendable and reusable

template<typename T>
class Tensor {
public:
    Tensor(const std::vector<size_t>& shape) : shape(shape), data(size()) {}
    Tensor(const std::vector<size_t>& shape, T value) : shape(shape), data(size(), value) {}
    
    virtual ~Tensor() {}
    
    template<typename... Indices>
    decltype(auto) operator[](this auto& self, Indices... indices) {
        std::array nthIndex = { static_cast<size_t>(indices)... };
        if (nthIndex.size() != self.shape.size()) throw std::runtime_error("Invalid number of parameters");
            
        size_t index = 0;
        
        for (size_t i = 0; i < self.order(); ++i) {
//            if (nthIndex[i] >= self.shape[i]) {
//                for (auto idx : nthIndex) std::cout << idx << ' ' << std::endl;
//                throw std::out_of_range("Tensor index out of bounds");
//            }
            index = index * self.shape[i] + nthIndex[i];
        }
        
        return self.data[index];
    }
    
    decltype(auto) operator-(this const auto& self, const Tensor<T>& other) {
        if (self.data.size() != other.data.size()) throw std::runtime_error("Size mismatch with tensors");
        Tensor<T> t(self.shape);
        for (size_t i = 0; i < self.data.size(); i++) t.data[i] = self.data[i] - other.data[i];
        
        return t;
    }
    
    decltype(auto) operator+(this const auto& self, T other) {
        Tensor<T> t(self.shape);
        for (size_t i = 0; i < self.data.size(); i++) t.data[i] = self.data[i] + other;
        
        return t;
    }
    
    decltype(auto) operator-(this const auto& self, T other) {
        Tensor<T> t(self.shape);
        for (size_t i = 0; i < self.data.size(); i++) t.data[i] = self.data[i] - other;
        
        return t;
    }
    
    size_t order() const { return shape.size(); }
    
    const std::vector<size_t> shape;
    std::vector<T> data;
    
private:
    size_t size() {
        size_t i = 1;
        for (auto dimension : shape) i *= dimension;
        return i;
    }
};

class IParameter {
public:
    IParameter() = default;
    virtual ~IParameter() {}
    
    virtual void update(float alpha) = 0;
    
    virtual void zeroInit() = 0;
    virtual void heInit() = 0;
    virtual void zeroGradient() = 0;
};

template<typename T>
class Parameter {
public:
    Parameter(std::vector<size_t> shape): data(shape, 0), gradient(shape, 0) {}
    virtual ~Parameter() {}
    
    virtual void update(float alpha) override {
        for (size_t i = 0; i < data.data.size(); i++) {
            data.data[i] -= alpha * gradient.data[i];
        }
    }
    
    virtual void zeroInit() override {
        std::fill(data.data.begin(), data.data.end(), T(0));
    }
    
    virtual void heInit(float scale=1.0f) override {
        const size_t fanIn = data.shape[1] * data.shape[2] * data.shape[3];
        std::normal_distribution<T> N(T(0), std::sqrt(T(2) / T(fanIn)));
        for (auto& w : data.data) w = N(rng) * scale;
    }
    
    
    virtual void zeroGradient() override {
        std::fill(gradient.data.begin(), gradient.data.end(), T(0));
    }
    
    Tensor<T> data;
    Tensor<T> gradient;
};

template<typename T>
class Layer {
public:
    Layer() = default;
    virtual ~Layer() {}
    
    virtual void forward(const Tensor<T>& in, Tensor<T>& out) = 0;
    virtual void backward(const Tensor<T>& gIn, Tensor<T>& gOut, const Tensor<T>& output) = 0;
    
    virtual std::vector<IParameter*> getParams() { return {}; }
    
    virtual void zeroGradient() {}
    virtual void update(float alpha) {}
};

//Grid of px to take weighted average of center px
//Input of form [N, C, h, w]
//Output of form [N, C, h, w]
//Biases of form [Number of kernals]

//channelsIn = number of input channels in image
//channelsOut = number of kernals/filters (number of features to learn)
//width = kernal width
//height = kernal height

//Implement basic then move to a vulkan compute shader
template<typename T>
class Convolution : public Layer<T> {
public:
    Convolution(size_t channelsOut, size_t channelsIn, size_t height, size_t width, float scale=1.0f) :
    weights({
        channelsOut,
        channelsIn,
        height,
        width,
    }),
    bias({
        channelsOut
    }) {
        weights.heInit(scale);
        bias.zeroInit();
    }
    
    //Take kernal and apply to each px (The layers 'prediction')
    //[Images, Channels, h, w]
    virtual void forward(const Tensor<T>& in, Tensor<T>& out) override {
        for (size_t image = 0; image < in.shape[0]; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < out.shape[1]; channelOut++) {
                //For each pixel in each input feature
                for (size_t y = 0; y < in.shape[2]; y++) {
                    for (size_t x = 0; x < in.shape[3]; x++) {
                        //For each input feature
                        T sum = bias.data[channelOut];
                        for (size_t channelIn = 0; channelIn < in.shape[1]; channelIn++) {
                            //Apply the nxn kernal and add weighted result to sum which is stored in output
                            long width_ = weights.data.shape[3];
                            long height_ = weights.data.shape[2];
                            
                            for (long dy = 0; dy < height_; dy++) {
                                for (long dx = 0; dx < width_; dx++) {
                                    long kernalX = x + dx - width_ / 2;
                                    long kernalY = y + dy - height_ / 2;
                                    
                                    if (kernalX < 0 || kernalX >= in.shape[3] || kernalY < 0 || kernalY >= in.shape[2]) continue;
                                    
                                    sum += weights.data[channelOut, channelIn, dy, dx] * in[image, channelIn, kernalY, kernalX];
                                }
                            }
                        }
                        out[image, channelOut, y, x] = sum;
                    }
                }
            }
        }
    }
    
    //Chain rule to calculate input gradient given input x using the output gradient y
    virtual void backward(const Tensor<T>& gOut, Tensor<T>& gIn, const Tensor<T>& input) override {
        std::fill(gIn.data.begin(), gIn.data.end(), T(0));
        
        for (size_t image = 0; image < gIn.shape[0]; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < gOut.shape[1]; channelOut++) {
                //For each pixel in each input feature
                for (size_t y = 0; y < gOut.shape[2]; y++) {
                    for (size_t x = 0; x < gOut.shape[3]; x++) {
                        //For each input feature
                        bias.gradient[channelOut] += gOut[image, channelOut, y, x];
                        for (size_t channelIn = 0; channelIn < gIn.shape[1]; channelIn++) {
                            long width_ = weights.data.shape[3];
                            long height_ = weights.data.shape[2];
                            
                            for (long dy = 0; dy < height_; dy++) {
                                for (long dx = 0; dx < width_; dx++) {
                                    long kernalX = x + dx - width_ / 2;
                                    long kernalY = y + dy - height_ / 2;
                                    
                                    if (kernalX < 0 || kernalX >= gOut.shape[3] || kernalY < 0 || kernalY >= gOut.shape[2]) continue;
                                    
                                    weights.gradient[channelOut, channelIn, dy, dx] += gOut[image, channelOut, y, x] * input[image, channelIn, kernalY, kernalX];
                                    gIn[image, channelIn, kernalY, kernalX] += gOut[image, channelOut, y, x] * weights.data[channelOut, channelIn, dy, dx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    virtual std::vector<IParameter*> getParams() override {
        return { &weights, &bias };
    }
    
    virtual void zeroGradient() override {
        std::fill(weights.gradient.data.begin(), weights.gradient.data.end(), 0);
        std::fill(bias.gradient.data.begin(), bias.gradient.data.end(), 0);
    }
    
    virtual void update(float alpha) override {
        for (size_t i = 0; i < weights.data.data.size(); i++) {
            weights.data.data[i] -= alpha * weights.gradient.data[i];
        }
        
        for (size_t i = 0; i < bias.data.data.size(); i++) {
            bias.data.data[i] -= alpha * bias.gradient.data[i];
        }
    }
    
private:
    Parameter<T> weights;
    Parameter<T> bias;
    
    std::mt19937 rng;
    
    static constexpr size_t channelsOut = 0;
    static constexpr size_t channelsIn = 1;
    static constexpr size_t height = 2;
    static constexpr size_t width = 3;
    
    friend class Denoiser;
};

template<typename T>
class ReLU : public Layer<T> {
public:
    ReLU() = default;
    virtual ~ReLU() {}
    
    virtual void forward(const Tensor<T>& in, Tensor<T>& out) override {
        if (in.order() != out.order()) throw std::out_of_range("Tensor input and output order mismatch");
        for (size_t i = 0; i < in.order(); i++) {
            if (in.shape[i] != out.shape[i]) throw std::out_of_range("Tensor input and output dimension mismatch");
        }
        
        //Dont care about tensor structure here
        for (size_t i = 0; i < in.data.size(); i++) {
            out.data[i] = std::max(static_cast<T>(0), in.data[i]);
        }
    }
    
    virtual void backward(const Tensor<T>& gOut, Tensor<T>& gIn, const Tensor<T>& input) override {
        if (gOut.order() != gIn.order()) throw std::out_of_range("Tensor input and output order mismatch");
        for (size_t i = 0; i < gOut.order(); i++) {
            if (gOut.shape[i] != gIn.shape[i]) throw std::out_of_range("Tensor input and output dimension mismatch");
        }
        
        for (size_t i = 0; i < gOut.data.size(); i++) {
            gIn.data[i] = input.data[i] > 0 ? gOut.data[i] : 0;
        }
    }
};
