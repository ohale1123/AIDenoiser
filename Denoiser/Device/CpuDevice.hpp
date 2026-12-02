#pragma once

#include "Device.hpp"

#include <functional>
#include <thread>

template<typename T>
class CpuDevice : public Device {
public:
    CpuDevice() : Device(getDType<T>()), maxThreads(std::max(1u, std::thread::hardware_concurrency())) {}
    virtual ~CpuDevice() {}
    
    virtual std::unique_ptr<class Buffer> allocate(size_t size) override;
    
    virtual void wait() override {}
    
    virtual void convForward(const Tensor& tInput, const Tensor& tWeights, const Tensor& tBias, Tensor& tOutput, int64_t dilation) override;
    virtual void convBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tWeights, int64_t dilation) override;
    virtual void convBackwardParams(const Tensor& tGOut, const Tensor& tInput, Tensor& tGWeights, Tensor& tGBias, int64_t dilation) override;
    
    virtual void ReLUForward(const Tensor& tInput, Tensor& tOutput) override;
    virtual void ReLUBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tInput) override;
    
    virtual void SGDUpdate(Tensor& tData, const Tensor& tGradient, float alpha) override;
    virtual void adamUpdate(Tensor& tData, const Tensor& tGradient, Tensor& tMomentum, Tensor& tStepSize, float alpha, float beta1, float beta2, size_t i) override;
    
private:
    void multithread(size_t split, const std::function<void(size_t, size_t)>& fn);
    
    size_t maxThreads;
    std::vector<std::thread> pool;
};
