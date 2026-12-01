#pragma once

#include "../Device/Device.hpp"
#include "../Device/Buffer.hpp"

#include <vector>
#include <memory>
#include <numeric>

#include <iostream>

template<typename T>
class TensorView;

class Tensor {
public:
    Tensor(Device* device, const std::vector<size_t>& shape);

    template<typename T>
    TensorView<T> view() { return TensorView<T>(*this); }
    
    template<typename T>
    const TensorView<const T> view() const { return TensorView<const T>(*this); }
    
    decltype(auto) getDevice() { return data->getDevice(); }
    
    //Made explict as copying a large tensor is expensive
    void copy(const Tensor& other);
    
    size_t order() const { return shape.size(); }
    size_t size() const;
    
    std::vector<size_t> shape;
    std::unique_ptr<Buffer> data;
};

template<typename T>
class TensorView {
public:
    using TensorRef = std::conditional_t<std::is_const_v<T>, const Tensor&, Tensor&>;
    
    TensorView(TensorRef t) : t(t), mapped(map()), strides(t.shape.size()) {
        size_t stride = 1;
        for (size_t i = t.shape.size(); i-- > 0;) {
            strides[i] = stride;
            stride *= t.shape[i];
        }
    }
    
    ~TensorView() {
        t.data->unmap();
    }
    
    template<typename... Args>
    decltype(auto) operator[](this auto& self, Args&&... args) {
        if (sizeof...(Args) != self.strides.size()) {
            std::cout << self.strides.size() << std::endl;
            throw std::runtime_error("Order mismatch");
        }
        
        size_t i = 0;
        size_t index = 0;
        
        ((index += static_cast<size_t>(args) * self.strides[i++]), ...);
        return self.mapped[index];
    }
    
    template<typename... Args>
    decltype(auto) operator[](this auto& self, size_t i) {
        return self.mapped[i];
    }
    
    decltype(auto) operator+=(this auto& self, TensorView<T>& other) {
        for (size_t i = 0; i < self.t.size(); i++) self[i] += other[i];
    }

    decltype(auto) operator-=(this auto& self, TensorView<T>& other) {
        for (size_t i = 0; i < self.t.size(); i++) self[i] -= other[i];
    }
    
    decltype(auto) tensor(this auto& self) { return self.t; }
    decltype(auto) get(this auto& self, size_t offset=0) { return self.mapped + offset; }
    
private:
    T* map() {
        t.data->getDevice()->wait();
        return (T*)t.data->map();
    }
    
    TensorRef t;
    T* mapped;
    
    std::vector<size_t> strides;
};
