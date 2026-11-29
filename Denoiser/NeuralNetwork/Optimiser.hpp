#pragma once

#include <vector>

class IParameter;

class Optimiser {
public:
    Optimiser(const std::vector<IParameter*>& params) : params(params) {}
    virtual ~Optimiser() {}
    
    virtual void update() = 0;
    
protected:
    std::vector<IParameter*> params;
};

class SGD : public Optimiser {
public:
    SGD(const std::vector<IParameter*>& params, float alpha) : Optimiser(params), alpha(alpha) {}
    virtual ~SGD() {}
    
    virtual void update() override;
private:
    float alpha;
};

template<typename T>
class Adam : public Optimiser {
public:
    Adam(const std::vector<IParameter*>& params, float alpha, T beta1=T(0.99), T beta2=T(0.999));
    
    virtual void update() override;
private:
    float alpha;
    
    T beta1;
    T beta2;
    
    size_t i = 0;
    
    std::vector<std::vector<T>> momentum;
    std::vector<std::vector<T>> stepSize;
};
