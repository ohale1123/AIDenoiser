#include "Optimiser.hpp"

#include "Layer.hpp"

void SGD::update() {
    for (auto param : params) {
        param->update(alpha);
    }
}

template<typename T>
Adam<T>::Adam(const std::vector<IParameter*>& params, float alpha, T beta1, T beta2) : Optimiser(params), alpha(alpha), beta1(beta1), beta2(beta2) {
    for (auto param : params) {
        momentum.emplace_back(param->size(), T(0));
        stepSize.emplace_back(param->size(), T(0));
    }
}

template<typename T>
void Adam<T>::update() {
    ++i;
    T biasCorrection1 = T(1) - std::pow(beta1, (T)i);
    T biasCorrection2 = T(1) - std::pow(beta2, (T)i);
    
    for (size_t n = 0; n < params.size(); n++) {
        auto& param = *dynamic_cast<Parameter<T>*>(params[n]);
        
        auto& m = momentum[n];
        auto& v = stepSize[n];
        
        for (size_t k = 0; k < param.size(); k++) {
            T gradient = param.gradient.data[k];
            
            m[k] = beta1 * m[k] + (T(1) - beta1) * gradient;
            v[k] = beta2 * v[k] + (T(1) - beta2) * gradient * gradient;
            
            T mHat = m[k] / biasCorrection1;
            T vHat = v[k] / biasCorrection2;
            
            param.data.data[k] -= alpha * mHat / (std::sqrt(vHat) + T(1e-8));
        }
    }
}

template class Adam<float>;
template class Adam<double>;

