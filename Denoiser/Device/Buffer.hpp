#pragma once

#include <vector>

class Device;

class Buffer {
public:
    Buffer(Device* device) : device(device) {}
    virtual ~Buffer() {}
    
    void* map();
    void unmap();
    
    virtual size_t size() const = 0;
    
    Device* getDevice() { return device; }
    const Device* getDevice() const { return device; }
    
protected:
    virtual void* mapData() = 0;
    virtual void unmapData() = 0;
    
    Device* device;
    size_t mapped = 0;
};

//Don't add virtual bytes method as it will be called for every tensor access
class CpuBuffer : public Buffer {
public:
    CpuBuffer(Device* device, size_t bytes) : Buffer(device), data(bytes) {}
    virtual ~CpuBuffer() {}
    
    virtual size_t size() const override { return data.size(); }
    
protected:
    virtual void* mapData() override { return data.data(); }
    virtual void unmapData() override {}
    
private:
    std::vector<std::byte> data;
};

