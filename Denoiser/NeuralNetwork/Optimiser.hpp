#pragma once

#include <vector>

class Parameter;
class Tensor;

class Optimiser {
public:
    Optimiser(const std::vector<Parameter*>& params) : params(params) {}
    virtual ~Optimiser() {}
    
    virtual void update() = 0;
    
protected:
    std::vector<Parameter*> params;
};

class SGD : public Optimiser {
public:
    SGD(const std::vector<Parameter*>& params, float alpha) : Optimiser(params), alpha(alpha) {}
    virtual ~SGD() {}
    
    virtual void update() override;
private:
    float alpha;
};

class Adam : public Optimiser {
public:
    Adam(const std::vector<Parameter*>& params, float alpha, float beta1=0.9f, float beta2=0.999f);
    
    virtual void update() override;
private:
    float alpha;
    
    float beta1;
    float beta2;
    
    size_t i = 0;
    
    std::vector<Tensor> momentum;
    std::vector<Tensor> stepSize;
};
