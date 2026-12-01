#include "Tensor.hpp"

Tensor::Tensor(Device* device, const std::vector<size_t>& shape) : shape(shape) {
    data = device->allocate(size() * device->elementSize());
}

void Tensor::copy(const Tensor& other) {
    data->getDevice()->wait();
    
    void* dst = data->map();
    void* src = data->map();
    
    std::memcpy(dst, src, data->size());
    
    data->unmap();
    other.data->unmap();
}

size_t Tensor::size() const {
    return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies());
}
