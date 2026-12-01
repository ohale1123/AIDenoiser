#include "Optimiser.hpp"

#include "Tensor.hpp"
#include "Layer.hpp"

void SGD::update() {
    for (auto param : params) {
        Device* device = param->data.getDevice();
        device->SGDUpdate(param->data, param->gradient, alpha);
    }
}

Adam::Adam(const std::vector<Parameter*>& params, float alpha, float beta1, float beta2) : Optimiser(params), alpha(alpha), beta1(beta1), beta2(beta2) {
    for (auto* param : params) {
        Device* device = param->data.getDevice();
        momentum.emplace_back(device, param->data.shape);
        stepSize.emplace_back(device, param->data.shape);
        //TODO: MAKE SURE THESE START AT ZERO: MAY NOT BE THE CASE FOR A GPU BUFFER
    }
}

void Adam::update() {
    ++i;
    for (size_t j = 0; j < params.size(); j++) {
        Device* device = params[j]->data.getDevice();
        device->adamUpdate(params[j]->data, params[j]->gradient, momentum[j], stepSize[j], alpha, beta1, beta2, i);
    }
}
