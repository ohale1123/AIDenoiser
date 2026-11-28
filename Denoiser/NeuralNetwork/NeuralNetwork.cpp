#include "NeuralNetwork.hpp"

#include "../Data/Dataset.hpp"
#include "../Data/Transform.hpp"

#include <iostream>
#include <numeric>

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

//Gradient descent
void Denoiser::learn(DataView& trainingData, size_t iterations, float alpha) {
    Noise n;
    
    for (size_t i = 0; i < iterations; i++) {
        float mse;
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
            
            for (size_t i = 0; i < images.size(); i++) {
                for (size_t y = 0; y < images[i].height; y++) {
                    for (size_t x = 0; x < images[i].width; x++) {
                        const stbi_uc* px = images[i].getPixel(x, y);
                        
                        observed[i, 0, y, x] = px[0] / 255.0f;
                        observed[i, 1, y, x] = px[1] / 255.0f;
                        observed[i, 2, y, x] = px[2] / 255.0f;
                    }
                }
            }
    
            //Predict images
            auto& prediction = this->forward(input);
            //Calculate error
            mse = this->mse(observed.data, prediction.data);
            
            //Layers output gradient
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] = 2.0 * (prediction.data[i] - observed.data[i]) / gradient.data.size();
            }
            
            //Calculate gradients with backwards pass
            this->zeroGradient();
            this->backward(gradient);
            
            //Update params
            for (auto& layer : layers) {
                layer.layer->update(alpha);
            }
        });
        
//        std::cout << "Epoch MSE: " << mse << std::endl;
    }
}

//Add other types later like a low-p one for testing quickly
template class NeuralNetwork<float>;
template class NeuralNetwork<double>;
