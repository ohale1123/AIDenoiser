#pragma once

#include "Layer.hpp"
#include "Optimiser.hpp"

#include <algorithm>
#include <numeric>
#include <memory>

class DataView;
class Device;

class NeuralNetwork {
public:
    NeuralNetwork(Device* device, const std::vector<size_t>& inputShape) : device(device), inputShape(inputShape), shape(inputShape) {}
    
    virtual const Tensor& forward(const Tensor& in);
    virtual const Tensor& backward(const Tensor& input, const Tensor& gradient);
    
    template<typename LayerT, typename... Args>
    void add(Args&&... args) {
        layers.emplace_back(std::make_unique<LayerT>(device, args...));
        
        gradients.emplace_back(device, shape);
        
        shape = (*(layers.end()-1))->getOutputShape(shape);
        activations.emplace_back(device, shape);
        
        auto params = (*(layers.end()-1))->getParams();
        parameters.insert(parameters.end(), params.begin(), params.end());
    }
    
    template<typename OptT, typename... Args>
    void train(DataView& data, size_t iterations, Args&&... args) {
        optimiser = std::make_unique<OptT>(parameters, args...);
        learn(data, iterations);
    }
    
    template<typename T>
    T mse(const T* observed, const T* predicted, size_t n) {
        auto sum = std::inner_product(observed, observed + n, predicted, 0.0, std::plus(),
        [](T a, T b){
            return (a - b) * (a - b);
        });
        
        return sum / (T)n;
    }
    
    template<typename T>
    T mae(const T* observed, const T* predicted, size_t n) {
        auto sum = std::inner_product(observed, observed + n, predicted, 0.0, std::plus(),
        [](T a, T b){
            return std::abs(a - b);
        });
        
        return sum / (T)n;
    }
    
    template<typename T>
    T r_squared(const T* observed, const T* predicted, size_t n) {
        float mean = std::accumulate(observed, observed + n, 0.0) / (T)n;
        
        auto top = std::inner_product(observed, observed + n, predicted, 0.0, std::plus(),
        [&](T a, T b){
            return (a - b) * (a - b);
        });
        
        T bottom = 0.0;
        
        for (size_t i = 0; i < n; i++) bottom += (observed[i] - mean) * (observed[i] - mean);
        
        return 1 - top / bottom;
    }
    
protected:
    virtual void learn(DataView& trainingData, size_t iterations) = 0;
    void reshape(const std::vector<size_t>& shape);
    
    Device* device;
    
    std::unique_ptr<Optimiser> optimiser;
    std::vector<std::unique_ptr<Layer>> layers;
    
    std::vector<size_t> shape;
    std::vector<size_t> inputShape;
    
    std::vector<Tensor> activations;
    std::vector<Tensor> gradients;
    
    std::vector<Parameter*> parameters;
};

class Denoiser : public NeuralNetwork {
public:
    Denoiser(Device* device, const std::vector<size_t>& inputShape) : NeuralNetwork(device, inputShape), rng(dev()) {}
    
    void check(const TensorView<float>& input, const TensorView<float>& observed, const TensorView<float>& prediction);
    
protected:
    virtual void learn(DataView& trainingData, size_t iterations) override;
    
private:
    void getTrainingTensors(std::vector<class Image>& images, TensorView<float>& input, TensorView<float>& observed);
    
    std::random_device dev;
    std::mt19937 rng;
};
