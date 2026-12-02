#include "NeuralNetwork.hpp"

#include "../Data/Dataset.hpp"
#include "../Data/Transform.hpp"

#include <chrono>

#include <iostream>

const Tensor& NeuralNetwork::forward(const Tensor& in) {
    if (in.shape != inputShape) reshape(in.shape);
    auto* current = &in;
    
    for (size_t i = 0; i < layers.size(); i++) {
        layers[i]->forward(*current, activations[i]);
        current = &activations[i];
    }
        
    return *current;
}

const Tensor& NeuralNetwork::backward(const Tensor& input, const Tensor& gradient) {
    auto* current = &gradient;
    
    for (size_t i = layers.size(); i-- > 0;) {
        const auto* in = i > 0 ? &activations[i-1] : &input;
        
        if (gradients[i].shape != in->shape) gradients[i] = Tensor(device, in->shape);
        
        layers[i]->backward(*current, gradients[i], *in);
        current = &gradients[i];
    }
    
    return *current;
}

void NeuralNetwork::reshape(const std::vector<size_t>& shape) {
    inputShape = shape;
    auto shape_ = shape;
    
    for (size_t i = 0; i < layers.size(); i++) {
        shape_ = layers[i]->getOutputShape(shape_);
        activations[i] = Tensor(device, shape_);
    }
}

//Gradient descent
void Denoiser::learn(DataView& trainingData, size_t iterations) {
    //Unneccesary copies to input tensor optimise later
    auto input = Tensor(device, { trainingData.batchSize(), inputShape[1], inputShape[2], inputShape[3] });
    auto observed = Tensor(device, input.shape);
    auto gradient = Tensor(device, input.shape);
    auto prediction = Tensor(device, input.shape);
    
    for (size_t i = 0; i < iterations; i++) {
        //Get batch from loader along with noisy images
        //For now just guassian noise to image and feed it in as target that way I can use real images without having to run the raytracer for loads of scenes
        //Run transform in here so comparisions can be made to original image
        trainingData.forEach([&, this](const std::vector<Image>& images) {
            auto inputV = input.view<float>();
            auto predictionV = prediction.view<float>();
            auto gradientV = gradient.view<float>();
            auto observedV = observed.view<float>();
            
//            auto now = std::chrono::system_clock::now();
            //Copy batch and add noise for now
            auto noisy = images;
            getTrainingTensors(noisy, inputV, observedV);
            
//            std::cout << "Prepping data took: " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - now) << std::endl;
            
//            now = std::chrono::system_clock::now();
            auto output = this->forward(input).view<float>();
            
            //Predict images
            for (size_t i = 0; i < prediction.size(); i++) {
                predictionV[i] = inputV[i] - output[i];
            }
    
            //Layers output gradient
            for (size_t i = 0; i < prediction.size(); i++) {
                gradientV[i] = -2.0 * (predictionV[i] - observedV[i]) / gradient.size();
            }
            
//            std::cout << "Forward pass took: " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - now) << std::endl;
            
//            now = std::chrono::system_clock::now();
            
            //Calculate gradients with backwards pass
            for (auto param : this->parameters) param->zeroGradient();
            this->backward(input, gradient);
            
//            std::cout << "Backward pass took: " << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now() - now) << std::endl;
            
            //Numeric solution to check backward pass works
//            this->check(input, observed, prediction);
            
            if (i % 100 == 0) {
                //Calculate error
                float mse_ = mse(observedV.get(), predictionV.get(), prediction.size());
                float mae_ = mae(observedV.get(), predictionV.get(), prediction.size());
                float r_squared_ = r_squared(observedV.get(), predictionV.get(), prediction.size());
                
                std::cout << "MSE: " << mse_ << std::endl;
                std::cout << "MAE: " << mae_ << std::endl;
                std::cout << "R^2: " << r_squared_ << std::endl;
            }
                
                //Update params
                this->optimiser->update();
        });
    }
}

void Denoiser::check(const Tensor& input, const Tensor& observed, Tensor& prediction) {
    auto* p = (*(layers.end() - 1)).get();
    auto* layer = (Convolution*)p;
    
    auto data = layer->weights.data.view<float>();
    auto gradient = layer->weights.gradient.view<float>();
    
    auto predictionV = prediction.view<float>();
    auto observedV = observed.view<float>();
    auto inputV = input.view<float>();
    
    auto getLoss = [&]() {
        auto output = this->forward(input).view<float>();
        for (size_t i = 0; i < prediction.size(); i++) {
            predictionV[i] = inputV[i] - output[i];
        }
        return mse(observedV.get(), predictionV.get(), prediction.size());
    };

    
    for (size_t k : { 43, 15, 0, 12, 54, 8, 32 }) {
        float tmp = data[k];
        float h = 0.5e-3f;
        
        data[k] = tmp + h;
        float Lp = getLoss();

        data[k] = tmp - h;
        float Lm = getLoss();

        data[k] = tmp;
        
        float numeric = (Lp - Lm) / (2 * h);
        float error = std::abs(numeric - gradient[k]) / std::max({std::abs(numeric), std::abs(gradient[k]), 1.0e-12f});
        std::cout << "WEIGHTS[" << k << "]: APPROX: " << numeric << ", BACKPASS: " << gradient[k] << ", ERROR: " << error << std::endl;
    }
}

void Denoiser::getTrainingTensors(std::vector<Image>& images, TensorView<float>& input, TensorView<float>& observed) {
     for (size_t i = 0; i < images.size(); i++) {
         std::uniform_int_distribution<> distX(0, images[i].width - inputShape[3]);
         std::uniform_int_distribution<> distY(0, images[i].height - inputShape[2]);
         
         Crop c(inputShape[3], inputShape[2], distX(rng), distY(rng));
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
