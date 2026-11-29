#include "NeuralNetwork.hpp"

#include "../Data/Dataset.hpp"
#include "../Data/Transform.hpp"

#include <iostream>
#include <numeric>

template<typename T>
NeuralNetwork<T>::NeuralNetwork(std::vector<LayerInfo<T>> layers) : layers(std::move(layers)) {
    
}

template<typename T>
const Tensor<T>& NeuralNetwork<T>::forward(const Tensor<T>& in) {
    auto* current = &in;
    
    for (auto& layer : layers) {
        layer.layer->forward(*current, *layer.output);
        layer.input = current;
        current = layer.output.get();
    }
    
    return *current;
}

template<typename T>
const Tensor<T>& NeuralNetwork<T>::backward(const Tensor<T>& gradient) {
    auto* current = &gradient;
    
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        (*it).layer->backward(*current, *(*it).gradient, *(*it).input);
        current = (*it).gradient.get();
    }
    
    return *current;
}

template<typename T>
void NeuralNetwork<T>::zeroGradient() {
    for (auto& layer : layers) layer.layer->zeroGradient();
}

template<typename T>
T NeuralNetwork<T>::mse(const std::vector<T>& observed, const std::vector<T>& predicted) {
    auto sum = std::inner_product(observed.begin(), observed.end(), predicted.begin(), 0.0, std::plus(),
    [](T a, T b){
        return (a - b) * (a - b);
    });
    
    return sum / (T)observed.size();
}

template<typename T>
T NeuralNetwork<T>::mae(const std::vector<T>& observed, const std::vector<T>& predicted) {
    auto sum = std::inner_product(observed.begin(), observed.end(), predicted.begin(), 0.0, std::plus(),
    [](T a, T b){
        return std::abs(a - b);
    });
    
    return sum / (T)observed.size();
}

template<typename T>
T NeuralNetwork<T>::r_squared(const std::vector<T>& observed, const std::vector<T>& predicted) {
    float mean = std::accumulate(observed.begin(), observed.end(), 0.0) / (T)observed.size();
    
    auto top = std::inner_product(observed.begin(), observed.end(), predicted.begin(), 0.0, std::plus(),
    [&](T a, T b){
        return (a - b) * (a - b);
    });
    
    T bottom = 0.0;
    
    for (auto& value : observed) bottom += (value - mean) * (value - mean);
    
    return 1 - top / bottom;
}

//Gradient descent
void Denoiser::learn(DataView& trainingData, size_t iterations, float alpha) {
    std::random_device device;
    std::mt19937 rng;
    
    for (size_t i = 0; i < layers.size() - 1; i++) { layers[i].layer->init(); }
    layers[layers.size() - 1].layer->init(0);
    
    for (size_t i = 0; i < iterations; i++) {
        //Get batch from loader along with noisy images
        //For now just guassian noise to image and feed it in as target that way I can use real images without having to run the raytracer for loads of scenes
        //Run transform in here so comparisions can be made to original image
        trainingData.forEach([&, this](const std::vector<Image>& images) {
            //Unneccesary copies to input tensor optimise later
            Tensor<float> input({ images.size(), 3, 64, 64 });
            Tensor<float> observed(input.shape);
            Tensor<float> gradient(input.shape);
            
            //Copy batch and add noise for now
            auto noisy = images;
           
            for (size_t i = 0; i < noisy.size(); i++) {
                std::uniform_int_distribution<> distX(0, noisy[i].width - 64);
                std::uniform_int_distribution<> distY(0, noisy[i].height - 64);
                
                Crop c(64, 64, distX(rng), distY(rng));
                c.transform(noisy[i]);
                
                for (size_t y = 0; y < noisy[i].height; y++) {
                    for (size_t x = 0; x < noisy[i].width; x++) {
                        const stbi_uc* px = noisy[i].getPixel(x, y);
                        
                        observed[i, 0, y, x] = px[0] / 255.0f;
                        observed[i, 1, y, x] = px[1] / 255.0f;
                        observed[i, 2, y, x] = px[2] / 255.0f;
                    }
                }
            }
            
            for (size_t i = 0; i < noisy.size(); i++) {
                Noise n;
                n.transform(noisy[i]);
                
                for (size_t y = 0; y < noisy[i].height; y++) {
                    for (size_t x = 0; x < noisy[i].width; x++) {
                        stbi_uc* px = noisy[i].getPixel(x, y);
                        
                        input[i, 0, y, x] = px[0] / 255.0f;
                        input[i, 1, y, x] = px[1] / 255.0f;
                        input[i, 2, y, x] = px[2] / 255.0f;
                    }
                }
            }
    
            //Predict images
            auto prediction = input - this->forward(input);
           
            //Layers output gradient
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] = -2.0 * (prediction.data[i] - observed.data[i]) / gradient.data.size();
            }
            
//            std::cout << "MSE: " << mse(observed.data, prediction.data) << std::endl;
            
            //Calculate gradients with backwards pass
            this->zeroGradient();
            this->backward(gradient);
            
            //Numeric solution to check backward pass works
//            this->check(input, observed);
            
            //Update params
            for (auto& layer : layers) {
                layer.layer->update(alpha);
            }
        });
    }
}

void Denoiser::check(const Tensor<float>& input, const Tensor<float>& observed) {
    auto* p = (*(layers.end() - 1)).layer.get();
    auto* layer = (Convolution<float>*)p;
    
    std::vector<float> analytic = layer->weights.gradient.data;

    for (size_t k : { 43, 15, 0, 12, 54, 8, 32 }) {
        float tmp = layer->weights.data.data[k];
        float h = 5.0e-4f;
        
        layer->weights.data.data[k] = tmp + h;
        float Lp = mse(observed.data, (input - forward(input)).data);

        layer->weights.data.data[k] = tmp - h;
        float Lm = mse(observed.data, (input - forward(input)).data);

        layer->weights.data.data[k] = tmp;
        
        float numeric = (Lp - Lm) / (2 * h);
        float rel = std::abs(numeric - layer->weights.gradient.data[k]) / std::max({std::abs(numeric), std::abs(analytic[k]), 1.0e-12f});
        std::cout << "w[" << k << "]: APPROX: " << numeric << ", BACKPASS: " << analytic[k] << ", ERROR: " << rel << std::endl;
    }
}

//Add other types later like a low-p one for testing quickly
template class NeuralNetwork<float>;
template class NeuralNetwork<double>;
