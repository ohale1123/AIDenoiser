#pragma once

#include "Layer.hpp"

#include <memory>

template <typename T>
struct LayerInfo {
    LayerInfo(std::unique_ptr<Layer<T>> layer, std::unique_ptr<Tensor<T>> output, std::unique_ptr<Tensor<T>> gradient) : layer(std::move(layer)), output(std::move(output)), gradient(std::move(gradient)) {}
    
    std::unique_ptr<Layer<T>> layer;
    std::unique_ptr<Tensor<T>> output;
    std::unique_ptr<Tensor<T>> gradient;
    const Tensor<T>* input = nullptr;
};

template<typename T>
class NeuralNetwork {
public:
    NeuralNetwork(std::vector<LayerInfo<T>> layers) : layers(std::move(layers)) {}
    
    virtual const Tensor<T>& forward(const Tensor<T>& in);
    virtual const Tensor<T>& backward(const Tensor<T>& gradient);
    
    virtual void zeroGradient();
    
    T mse(const std::vector<T>& observed, const std::vector<T>& predicted);
    
protected:
    std::vector<LayerInfo<T>> layers;
};

class Denoiser : public NeuralNetwork<float> {
public:
    Denoiser(std::vector<LayerInfo<float>> layers) : NeuralNetwork(std::move(layers)) {}
    
    void learn(class DataView& trainingData, size_t iterations, float alpha);
};
