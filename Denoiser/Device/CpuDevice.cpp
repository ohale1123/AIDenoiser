#include "CpuDevice.hpp"

#include "Buffer.hpp"
#include "../NeuralNetwork/Tensor.hpp"

template<typename T>
std::unique_ptr<Buffer> CpuDevice<T>::allocate(size_t size) {
    return std::unique_ptr<Buffer>(new CpuBuffer(this, size));
}

template<typename T>
void CpuDevice<T>::multithread(size_t split, const std::function<void(size_t, size_t)>& fn) {
    size_t threads = std::min<size_t>(maxThreads, split);
    pool.clear();
    
    //Overestimate so min can clamp the last value down if needed
    size_t tasksPerThread = (split + 1) / threads;
    
    //Split - number of tasks spread over n threads
    for (size_t i = 0; i < threads; i++) {
        pool.emplace_back(fn, split * i / threads, split * (i + 1) / threads);
    }
    
    //Put waiting here and not in wait so I don't have to store loads of random variables in the class itself (otherwise they go out of scope once the threads are dispatched)
    for (auto& thread : pool) thread.join();
    pool.clear();
}

template<typename T>
void CpuDevice<T>::convForward(const Tensor& tInput, const Tensor& tWeights, const Tensor& tBias, Tensor& tOutput) {
    auto input = tInput.view<T>();
    auto weights = tWeights.view<T>();
    auto bias = tBias.view<T>();
    auto output = tOutput.view<T>();
    
    size_t channelsOut = tOutput.shape[1];
    size_t channelsIn = tInput.shape[1];
    size_t height = tInput.shape[2];
    size_t width = tInput.shape[3];
    
    //Negatives must be dealt with so using signed data type
    long kernalHeight = tWeights.shape[2];
    long kernalWidth = tWeights.shape[3];
    
    multithread(tInput.shape[0], [&](size_t start, size_t end) {
        for (size_t image = start; image < end; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < channelsOut; channelOut++) {
                //For each pixel in each input feature
                for (size_t y = 0; y < height; y++) {
                    for (size_t x = 0; x < width; x++) {
                        //For each input feature
                        T sum = bias[channelOut];
                        for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                            for (long dy = 0; dy < kernalHeight; dy++) {
                                for (long dx = 0; dx < kernalWidth; dx++) {
                                    long kernalX = x + dx - kernalWidth / 2;
                                    long kernalY = y + dy - kernalHeight / 2;
                                    
                                    if (kernalX < 0 || kernalX >= width || kernalY < 0 || kernalY >= height) continue;
                                    
                                    sum += weights[channelOut, channelIn, dy, dx] * input[image, channelIn, kernalY, kernalX];
                                }
                            }
                        }
                        output[image, channelOut, y, x] = sum;
                    }
                }
            }
        }
    });
}

template<typename T>
void CpuDevice<T>::convBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tWeights) {
    auto gOut = tGOut.view<T>();
    auto gIn = tGIn.view<T>();
    auto weights = tWeights.view<T>();
    
    size_t channelsOut = tGOut.shape[1];
    size_t channelsIn = tGIn.shape[1];
    size_t height = tGOut.shape[2];
    size_t width = tGOut.shape[3];
    
    long kernalHeight = tWeights.shape[2];
    long kernalWidth = tWeights.shape[3];
    
    multithread(tGOut.shape[0], [&](size_t start, size_t end) {
        size_t m = tGIn.size() / tGIn.shape[0];
        std::fill(gIn.get() + start * m, gIn.get() + end * m, T(0));
        
        for (size_t image = start; image < end; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < channelsOut; channelOut++) {
                //For each pixel in each input feature
                for (size_t y = 0; y < height; y++) {
                    for (size_t x = 0; x < width; x++) {
                        //For each input feature
                        for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                            for (long dy = 0; dy < kernalHeight; dy++) {
                                for (long dx = 0; dx < kernalWidth; dx++) {
                                    long kernalX = x + dx - kernalWidth / 2;
                                    long kernalY = y + dy - kernalHeight / 2;
                                    
                                    if (kernalX < 0 || kernalX >= width || kernalY < 0 || kernalY >= height) continue;
                                    
                                    gIn[image, channelIn, kernalY, kernalX] += gOut[image, channelOut, y, x] * weights[channelOut, channelIn, dy, dx];
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

template<typename T>
void CpuDevice<T>::convBackwardParams(const Tensor& tGOut, const Tensor& tInput, Tensor& tGWeights, Tensor& tGBias) {
    auto gOut = tGOut.view<T>();
    auto gWeights = tGWeights.view<T>();
    auto gBias = tGBias.view<T>();
    auto input = tInput.view<T>();
    
    size_t images = tGOut.shape[0];
    size_t channelsIn = tInput.shape[1];
    size_t height = tGOut.shape[2];
    size_t width = tGOut.shape[3];
    
    long kernalHeight = tGWeights.shape[2];
    long kernalWidth = tGWeights.shape[3];
    
    multithread(tGOut.shape[1], [&](size_t start, size_t end) {
        for (size_t channelOut = start; channelOut < end; channelOut++) {
            //For each output feature
            for (size_t image = 0; image < images; image++) {
                //For each pixel in each input feature
                for (size_t y = 0; y < height; y++) {
                    for (size_t x = 0; x < width; x++) {
                        //For each input feature
                        gBias[channelOut] += gOut[image, channelOut, y, x];
                        for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                            for (long dy = 0; dy < kernalHeight; dy++) {
                                for (long dx = 0; dx < kernalWidth; dx++) {
                                    long kernalX = x + dx - kernalWidth / 2;
                                    long kernalY = y + dy - kernalHeight / 2;
                                    
                                    if (kernalX < 0 || kernalX >= width || kernalY < 0 || kernalY >= height) continue;
                                    
                                    gWeights[channelOut, channelIn, dy, dx] += gOut[image, channelOut, y, x] * input[image, channelIn, kernalY, kernalX];
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

template<typename T>
void CpuDevice<T>::ReLUForward(const Tensor& tInput, Tensor& tOutput) {
    if (tInput.order() != tOutput.order()) throw std::out_of_range("Tensor input and output order mismatch");
    for (size_t i = 0; i < tInput.order(); i++) {
        if (tInput.shape[i] != tOutput.shape[i]) throw std::out_of_range("Tensor input and output dimension mismatch");
    }
    
    auto input = tInput.view<T>();
    auto output = tOutput.view<T>();
    
    size_t m = tInput.size() / tInput.shape[0];
    
    multithread(tInput.shape[0], [&](size_t start, size_t end) {
        for (size_t i = start * m; i < end * m; i++) {
            *output.get(i) = std::max(static_cast<T>(0), *input.get(i));
        }
    });
}

template<typename T>
void CpuDevice<T>::ReLUBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tInput) {
    if (tGIn.order() != tGOut.order()) throw std::out_of_range("Tensor input and output order mismatch");
    for (size_t i = 0; i < tInput.order(); i++) {
        if (tGIn.shape[i] != tGOut.shape[i]) throw std::out_of_range("Tensor input and output dimension mismatch");
    }
    
    auto gIn = tGIn.view<T>();
    auto gOut = tGOut.view<T>();
    auto input = tInput.view<T>();
    
    size_t m = tInput.size() / tInput.shape[0];
    
    multithread(tInput.shape[0], [&](size_t start, size_t end) {
        for (size_t i = start * m; i < end * m; i++) {
            gIn[i] = input[i] > 0 ? gOut[i] : 0;
        }
    });
}

template<typename T>
void CpuDevice<T>::SGDUpdate(Tensor& tData, const Tensor& tGradient, float alpha) {
    auto data = tData.view<T>();
    auto gradient = tGradient.view<T>();
    
    for (size_t i = 0; i < tData.size(); i++) {
        data[i] -= alpha * gradient[i];
    }
}

template<typename T>
void CpuDevice<T>::adamUpdate(Tensor& tData, const Tensor& tGradient, Tensor& tMomentum, Tensor& tStepSize, float alpha, float beta1, float beta2, size_t i) {
    T biasCorrection1 = T(1) - std::pow(beta1, (T)i);
    T biasCorrection2 = T(1) - std::pow(beta2, (T)i);
    
    auto data = tData.view<T>();
    auto gradient = tGradient.view<T>();
    auto momentum = tMomentum.view<T>();
    auto stepSize = tStepSize.view<T>();
    
    for (size_t k = 0; k < tData.size(); k++) {
        T gradientValue = gradient[k];
        
        momentum[k] = beta1 * momentum[k] + (T(1) - beta1) * gradientValue;
        stepSize[k] = beta2 * stepSize[k] + (T(1) - beta2) * gradientValue * gradientValue;
        
        T mHat = momentum[k] / biasCorrection1;
        T vHat = stepSize[k] / biasCorrection2;
        
        data[k] -= alpha * mHat / (std::sqrt(vHat) + T(1e-8));
    }
}

template class CpuDevice<float>;
template class CpuDevice<double>;
