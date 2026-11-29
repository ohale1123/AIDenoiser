#include "NeuralNetwork.hpp"

#include "../Data/Dataset.hpp"
#include "../Data/Transform.hpp"

#include <iostream>
#include <algorithm>
#include <numeric>

template<typename T>
const Tensor<T>& NeuralNetwork<T>::forward(const Tensor<T>& in) {
    auto* current = &in;
    
    for (size_t i = 0; i < layers.size(); i++) {
        layers[i]->forward(*current, activations[i]);
        current = &activations[i];
    }
    
    return *current;
}

template<typename T>
const Tensor<T>& NeuralNetwork<T>::backward(const Tensor<T>& input, const Tensor<T>& gradient) {
    auto* current = &gradient;
    
    for (size_t i = layers.size(); i-- > 0;) {
        //Activations is the ith layers output NOT input
        const auto* in = i > 0 ? &activations[i-1] : &input;
        layers[i]->backward(*current, gradients[i], *in);
        current = &gradients[i];
    }
    
    return *current;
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
void Denoiser::learn(DataView& trainingData, size_t iterations) {
    //Unneccesary copies to input tensor optimise later
    Tensor<float> input({ trainingData.batchSize(), inputShape[1], inputShape[2], inputShape[3] });
    Tensor<float> observed(input.shape);
    Tensor<float> gradient(input.shape);
    
    for (size_t i = 0; i < iterations; i++) {
        //Get batch from loader along with noisy images
        //For now just guassian noise to image and feed it in as target that way I can use real images without having to run the raytracer for loads of scenes
        //Run transform in here so comparisions can be made to original image
        trainingData.forEach([&, this](const std::vector<Image>& images) {
            //Copy batch and add noise for now
            auto noisy = images;
            getTrainingTensors(noisy, input, observed);
    
            //Predict images
            auto prediction = input - this->forward(input);
           
            //Layers output gradient
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] = -2.0 * (prediction.data[i] - observed.data[i]) / gradient.data.size();
            }
            
//            std::cout << "MSE: " << mse(observed.data, prediction.data) << std::endl;
            
            //Calculate gradients with backwards pass
            for (auto param : this->parameters) param->zeroGradient();
            this->backward(input, gradient);
            
            //Numeric solution to check backward pass works
//            this->check(input, observed);
            
            //Update params
            this->optimiser->update();
        });
    }
}

void Denoiser::check(const Tensor<float>& input, const Tensor<float>& observed) {
    auto* p = (*(layers.end() - 1)).get();
    auto* layer = (Convolution<float>*)p;
    
    std::vector<float> analytic = layer->weights.gradient.data;

    for (size_t k : { 43, 15, 0, 12, 54, 8, 32 }) {
        float tmp = layer->weights.data.data[k];
        float h = 0.5e-3f;
        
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

void Denoiser::getTrainingTensors(std::vector<Image>& images, Tensor<float>& input, Tensor<float>& observed) {
     for (size_t i = 0; i < images.size(); i++) {
         std::uniform_int_distribution<> distX(0, images[i].width - 64);
         std::uniform_int_distribution<> distY(0, images[i].height - 64);
         
         Crop c(64, 64, distX(rng), distY(rng));
         c.transform(images[i]);
         
         for (size_t y = 0; y < images[i].height; y++) {
             for (size_t x = 0; x < images[i].width; x++) {
                 const stbi_uc* px = images[i].getPixel(x, y);
                 
                 observed[i, 0, y, x] = px[0] / 255.0f;
                 observed[i, 1, y, x] = px[1] / 255.0f;
                 observed[i, 2, y, x] = px[2] / 255.0f;
             }
         }
     }
     
     for (size_t i = 0; i < images.size(); i++) {
         Noise n;
         n.transform(images[i]);
         
         for (size_t y = 0; y < images[i].height; y++) {
             for (size_t x = 0; x < images[i].width; x++) {
                 stbi_uc* px = images[i].getPixel(x, y);
                 
                 input[i, 0, y, x] = px[0] / 255.0f;
                 input[i, 1, y, x] = px[1] / 255.0f;
                 input[i, 2, y, x] = px[2] / 255.0f;
             }
         }
     }
}

//Add other types later like a low-p one for testing quickly
template class NeuralNetwork<float>;
template class NeuralNetwork<double>;
