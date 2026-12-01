#include "Buffer.hpp"

void* Buffer::map() {
    ++mapped;
    return mapData();
}

void Buffer::unmap() {
    if (mapped < 1) throw std::runtime_error("Data cannot be unmapped if it is not mapped");
    --mapped;
    unmapData();
}
