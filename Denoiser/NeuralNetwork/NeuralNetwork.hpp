#pragma once

#include "Layer.hpp"
#include "Optimiser.hpp"

#include <memory>

class DataView;

template<typename T>
class NeuralNetwork {
public:
    NeuralNetwork(const std::vector<size_t>& inputShape) : inputShape(inputShape), shape(inputShape) {}
    
    virtual const Tensor<T>& forward(const Tensor<T>& in);
    virtual const Tensor<T>& backward(const Tensor<T>& input, const Tensor<T>& gradient);
    
    template<typename LayerT, typename... Args>
    void add(Args&&... args) {
        layers.emplace_back(std::make_unique<LayerT>(args...));
        
        gradients.emplace_back(Tensor<T>(shape));
        
        shape = (*(layers.end()-1))->getOutputShape(shape);
        activations.emplace_back(Tensor<T>(shape));
        
        auto params = (*(layers.end()-1))->getParams();
        parameters.insert(parameters.end(), params.begin(), params.end());
    }
    
    template<typename OptT, typename... Args>
    void train(DataView& data, size_t iterations, Args&&... args) {
        optimiser = std::make_unique<OptT>(parameters, args...);
        learn(data, iterations);
    }
    
    T mse(const std::vector<T>& observed, const std::vector<T>& predicted);
    T mae(const std::vector<T>& observed, const std::vector<T>& predicted);
    T r_squared(const std::vector<T>& observed, const std::vector<T>& predicted);
    
protected:
    virtual void learn(DataView& trainingData, size_t iterations) = 0;
    
    std::unique_ptr<Optimiser> optimiser;
    std::vector<std::unique_ptr<Layer<T>>> layers;
    
    std::vector<size_t> shape;
    std::vector<size_t> inputShape;
    
    std::vector<Tensor<T>> activations;
    std::vector<Tensor<T>> gradients;
    
    std::vector<IParameter*> parameters;
};

class Denoiser : public NeuralNetwork<float> {
public:
    Denoiser(const std::vector<size_t>& inputShape) : NeuralNetwork(inputShape) {}
    
    void check(const Tensor<float>& input, const Tensor<float>& observed);
    
protected:
    virtual void learn(DataView& trainingData, size_t iterations) override;
    
private:
    void getTrainingTensors(std::vector<class Image>& images, Tensor<float>& input, Tensor<float>& observed);
    
    std::random_device device;
    std::mt19937 rng;
};
