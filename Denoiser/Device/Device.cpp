#include "Device.hpp"

size_t Device::elementSize() const {
    return dispatch([]<typename T>(){
        return sizeof(T);
    });
}

template<>
DType Device::getDType<float>() {
    return DType::Float;
}

template<>
DType Device::getDType<double>() {
    return DType::Double;
}
