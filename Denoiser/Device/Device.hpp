#pragma once

#include "Buffer.hpp"

#include <vector>
#include <memory>

class Tensor;

//Dynamic type to enforce consistency and make the code cleaner
enum class DType {
    Float,
    Double
};

class Device {
public:
    Device(DType type) : type(type) {}
    virtual ~Device() {}
    
    virtual std::unique_ptr<Buffer> allocate(size_t size) = 0;
    virtual void wait() = 0;

    virtual void convForward(const Tensor& input, const Tensor& weights, const Tensor& bias, Tensor& output, int64_t dilation) = 0;
    virtual void convBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tWeights, int64_t dilation) = 0;
    virtual void convBackwardParams(const Tensor& tGOut, const Tensor& tInput, Tensor& tGWeights, Tensor& tGBias, int64_t dilation) = 0;
    
    virtual void ReLUForward(const Tensor& tInput, Tensor& tOutput) = 0;
    virtual void ReLUBackward(const Tensor& tGOut, Tensor& tGIn, const Tensor& tInput) = 0;
    
    virtual void SGDUpdate(Tensor& tData, const Tensor& tGradient, float alpha) = 0;
    virtual void adamUpdate(Tensor& tData, const Tensor& tGradient, Tensor& tMomentum, Tensor& tStepSize, float alpha, float beta1, float beta2, size_t i) = 0;
    
    size_t elementSize() const;
    
    template<typename Fn>
    decltype(auto) dispatch(this auto& self, Fn&& func) {
        switch (self.type) {
            case DType::Float: return func.template operator()<float>();
            case DType::Double: return func.template operator()<double>();
        }
        
        throw std::logic_error("Unknown DType");
    }
    
    template<typename T> DType getDType();
    
protected:
    DType type;
};
