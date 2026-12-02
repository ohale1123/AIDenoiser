#include "CpuDevice.hpp"

#include "Buffer.hpp"
#include "../NeuralNetwork/Tensor.hpp"

#include <numeric>

template<typename T>
std::unique_ptr<Buffer> CpuDevice<T>::allocate(size_t size) {
    return std::unique_ptr<Buffer>(new CpuBuffer(this, size));
}

template<typename T>
void CpuDevice<T>::multithread(size_t split, const std::function<void(size_t, size_t)>& fn) {
    size_t threads = std::min<size_t>(maxThreads, split);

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
void CpuDevice<T>::convForward(const Tensor& tInput, const Tensor& tWeights, const Tensor& tBias, Tensor& tOutput, int64_t dilation) {
    auto input = tInput.view<T>();
    auto weights = tWeights.view<T>();
    auto bias = tBias.view<T>();
    auto output = tOutput.view<T>();
    
    size_t channelsOut = tOutput.shape[1];
    size_t channelsIn = tInput.shape[1];
    
    //Negatives must be dealt with so using signed data type
    long height = tInput.shape[2];
    long width = tInput.shape[3];
    
    long kernalHeight = tWeights.shape[2];
    long kernalWidth = tWeights.shape[3];
    
    multithread(tInput.shape[0], [&](size_t start, size_t end) {
        for (size_t image = start; image < end; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < channelsOut; channelOut++) {
                T* imgOut = output.get() + (image * channelsOut + channelOut) * height * width;
                std::fill(imgOut, imgOut + height * width, bias[channelOut]);
                for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                    const T* imgIn = input.get() + (image * channelsIn + channelIn) * height * width;
            
                    for (long dy = 0; dy < kernalHeight; dy++) {
                        for (long dx = 0; dx < kernalWidth; dx++) {
                            T weight = weights[channelOut, channelIn, dy, dx];
                            
                            long kernalX = (dx - kernalWidth / 2) * dilation;
                            long kernalY = (dy - kernalHeight / 2) * dilation;
                            
                            long startY = std::max(0L, -kernalY);
                            long startX = std::max(0L, -kernalX);
                            
                            long endY = std::min(height, height - kernalY);
                            long endX = std::min(width, width - kernalX);
                            
                            //Try and sweep each row
                            for (long y = startY; y < endY; y++) {
                                T* rowOut = imgOut + y * width;
                                const T* rowIn = imgIn + (y + kernalY) * width;
                                
                                for (long x = startX; x < endX; x++) {
                                    rowOut[x] += weight * rowIn[x + kernalX];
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
void CpuDevice<T>::convBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tWeights, int64_t dilation) {
    auto gOut = tGOut.view<T>();
    auto gIn = tGIn.view<T>();
    auto weights = tWeights.view<T>();
    
    size_t channelsOut = tGOut.shape[1];
    size_t channelsIn = tGIn.shape[1];
    
    long height = tGOut.shape[2];
    long width = tGOut.shape[3];
    
    long kernalHeight = tWeights.shape[2];
    long kernalWidth = tWeights.shape[3];
    
    multithread(tGOut.shape[0], [&](size_t start, size_t end) {
        size_t m = tGIn.size() / tGIn.shape[0];
        std::fill(gIn.get() + start * m, gIn.get() + end * m, T(0));
        
        for (size_t image = start; image < end; image++) {
            //For each output feature
            for (size_t channelOut = 0; channelOut < channelsOut; channelOut++) {
                const T* channelOut_ = gOut.get() + (image * channelsOut + channelOut) * height * width;
                for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                    T* channelIn_ = gIn.get() + (image * channelsIn + channelIn) * height * width;
            
                    for (long dy = 0; dy < kernalHeight; dy++) {
                        for (long dx = 0; dx < kernalWidth; dx++) {
                            T weight = weights[channelOut, channelIn, dy, dx];
                            
                            long kernalX = (dx - kernalWidth / 2) * dilation;
                            long kernalY = (dy - kernalHeight / 2) * dilation;
                            
                            long startY = std::max(0L, -kernalY);
                            long startX = std::max(0L, -kernalX);
                            
                            long endY = std::min(height, height - kernalY);
                            long endX = std::min(width, width - kernalX);
                            
                            for (long y = startY; y < endY; y++) {
                                const T* rowOut = channelOut_ + y * width;
                                T* rowIn = channelIn_ + (y + kernalY) * width;
                                
                                for (long x = startX; x < endX; x++) {
                                    rowIn[x + kernalX] += weight * rowOut[x];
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
void CpuDevice<T>::convBackwardParams(const Tensor& tGOut, const Tensor& tInput, Tensor& tGWeights, Tensor& tGBias, int64_t dilation) {
    auto gOut = tGOut.view<T>();
    auto gWeights = tGWeights.view<T>();
    auto gBias = tGBias.view<T>();
    auto input = tInput.view<T>();
    
    size_t images = tGOut.shape[0];
    size_t channelsOut = tGOut.shape[1];
    size_t channelsIn = tInput.shape[1];

    long height = tGOut.shape[2];
    long width = tGOut.shape[3];
    
    long kernalHeight = tGWeights.shape[2];
    long kernalWidth = tGWeights.shape[3];
    
    multithread(tGOut.shape[1], [&](size_t start, size_t end) {
        for (size_t channelOut = start; channelOut < end; channelOut++) {
            //For each output feature
            for (size_t image = 0; image < images; image++) {
                const T* channelOut_ = gOut.get() + (image * channelsOut + channelOut) * height * width;
                gBias[channelOut] += std::accumulate(channelOut_, channelOut_ + width * height, T(0));
                
                for (size_t channelIn = 0; channelIn < channelsIn; channelIn++) {
                    const T* channelIn_ = input.get() + (image * channelsIn + channelIn) * height * width;
            
                    for (long dy = 0; dy < kernalHeight; dy++) {
                        for (long dx = 0; dx < kernalWidth; dx++) {
                            long kernalX = (dx - kernalWidth / 2) * dilation;
                            long kernalY = (dy - kernalHeight / 2) * dilation;
                            
                            long startY = std::max(0L, -kernalY);
                            long startX = std::max(0L, -kernalX);
                            
                            long endY = std::min(height, height - kernalY);
                            long endX = std::min(width, width - kernalX);
                            
                            T sum(0);
                            //Sweep each row
                            for (long y = startY; y < endY; y++) {
                                const T* rowOut = channelOut_ + y * width;
                                const T* rowIn = channelIn_ + (y + kernalY) * width;
                                
                                for (long x = startX; x < endX; x++) {
                                    sum += rowOut[x] * rowIn[x + kernalX];
                                }
                            }
                            
                            gWeights[channelOut, channelIn, dy, dx] += sum;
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
