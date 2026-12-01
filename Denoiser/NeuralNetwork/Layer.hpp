#pragma once

#include "Tensor.hpp"

#include <algorithm>

#include <random>
#include <iostream>

class Parameter {
public:
    Parameter(Device* device, std::vector<size_t> shape): data(device, shape), gradient(device, shape) {}
    virtual ~Parameter() {}
    
    void zeroInit();
    void heInit(float scale=1.0f);
    void zeroGradient();
    
    size_t size() const { return data.size(); }
    
    Tensor data;
    Tensor gradient;
};

class Layer {
public:
    Layer(Device* device) : device(device) {}
    virtual ~Layer() {}
    
    virtual void forward(const Tensor& in, Tensor& out) = 0;
    virtual void backward(const Tensor& gOut, Tensor& gIn, const Tensor& input) = 0;
    
    virtual std::vector<Parameter*> getParams() { return {}; }
    virtual std::vector<size_t> getOutputShape(const std::vector<size_t>& shapeIn) = 0;
    
    virtual size_t threadSplit() { return 1; }
    
protected:
    Device* device;
};

//Grid of px to take weighted average of center px
//Input of form [N, C, h, w]
//Output of form [N, C, h, w]
//Biases of form [Number of kernals]

//channelsIn = number of input channels in image
//channelsOut = number of kernals/filters (number of features to learn)
//width = kernal width
//height = kernal height

class Convolution : public Layer {
public:
    Convolution(Device* device, size_t channelsOut, size_t channelsIn, size_t height, size_t width, float scale=1.0f) : Layer(device),
    weights(device, {
        channelsOut,
        channelsIn,
        height,
        width,
    }),
    bias(device, {
        channelsOut
    }) {
        weights.heInit(scale);
        bias.zeroInit();
    }
    
    //Take kernal and apply to each px (The layers 'prediction')
    //[Images, Channels, h, w]
    virtual void forward(const Tensor& in, Tensor& out) override {
        device->convForward(in, weights.data, bias.data, out);
    }
    
    //Chain rule to calculate input gradient given input x using the output gradient y
    virtual void backward(const Tensor& gOut, Tensor& gIn, const Tensor& input) override {
        device->convBackward(gOut, gIn, weights.data);
        device->convBackwardParams(gOut, input, weights.gradient, bias.gradient);
    }

    virtual std::vector<Parameter*> getParams() override {
        return { &weights, &bias };
    }
    
    virtual std::vector<size_t> getOutputShape(const std::vector<size_t>& shapeIn) override {
        auto out = shapeIn;
        out[1] = weights.data.shape[0];
        return out;
    }
    
    virtual size_t threadSplit() override {
        return weights.data.shape[0];
    }
    
private:
    Parameter weights;
    Parameter bias;
    
    static constexpr size_t channelsOut = 0;
    static constexpr size_t channelsIn = 1;
    static constexpr size_t height = 2;
    static constexpr size_t width = 3;
    
    friend class Denoiser;
};

class ReLU : public Layer {
public:
    ReLU(Device* device) : Layer(device) {}
    virtual ~ReLU() {}
    
    virtual void forward(const Tensor& in, Tensor& out) override {
        device->ReLUForward(in, out);
    }
    
    virtual void backward(const Tensor& gOut, Tensor& gIn, const Tensor& input) override {
        device->ReLUBackward(gOut, gIn, input);
    }
    
    virtual std::vector<size_t> getOutputShape(const std::vector<size_t>& shapeIn) override {
        return shapeIn;
    }
};
