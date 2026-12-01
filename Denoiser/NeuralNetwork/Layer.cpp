#include "Layer.hpp"

void Parameter::zeroInit() {
    data.getDevice()->dispatch([this]<typename T>(){
        auto view = data.view<T>();
        std::fill(view.get(), view.get(data.size()), T(0));
    });
}

void Parameter::heInit(float scale) {
    static std::mt19937 rng;
    
    data.getDevice()->dispatch([&, this]<typename T>(){
        auto view = data.view<T>();
        
        const size_t fanIn = data.shape[1] * data.shape[2] * data.shape[3];
        std::normal_distribution<T> N(T(0), std::sqrt(T(2) / T(fanIn)));
        for (size_t i = 0; i < data.size(); i++) view[i] = N(rng) * scale;
    });
}

void Parameter::zeroGradient() {
    data.getDevice()->dispatch([this]<typename T>(){
        auto view = gradient.view<T>();
        std::fill(view.get(), view.get(gradient.size()), T(0));
    });
}
