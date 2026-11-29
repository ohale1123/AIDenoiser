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
    NeuralNetwork(std::vector<LayerInfo<T>> layers);
    
    virtual const Tensor<T>& forward(const Tensor<T>& in);
    virtual const Tensor<T>& backward(const Tensor<T>& gradient);
    
    virtual void zeroGradient();
    
    T mse(const std::vector<T>& observed, const std::vector<T>& predicted);
    T mae(const std::vector<T>& observed, const std::vector<T>& predicted);
    T r_squared(const std::vector<T>& observed, const std::vector<T>& predicted);
    
protected:
    std::vector<LayerInfo<T>> layers;
    std::vector<IParameter*> parameters;
};

class Denoiser : public NeuralNetwork<float> {
public:
    Denoiser(std::vector<LayerInfo<float>> layers) : NeuralNetwork(std::move(layers)) {}
    
    void learn(class DataView& trainingData, size_t iterations, float alpha);
    void check(const Tensor<float>& input, const Tensor<float>& observed);
};
