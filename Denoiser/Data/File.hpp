#pragma once

#include <string>

class File {
public:
    File(const std::string& name, const std::string& mode);
    ~File();
    
    void flush(bool tmp = false) { if (std::fflush(getFile(tmp)) != 0) throw std::runtime_error("Couldn't flush file"); }
    size_t getPos(bool tmp = false) { return ftello(getFile(tmp)); }
    
    std::FILE* getFile(bool tmp = false);
    
    void read(void* data, size_t size, bool tmp = false);
    void readAt(void* data, size_t size, size_t pos, bool tmp = false);
    
    void write(void* data, size_t size, bool tmp = false);
    void writeAt(void* data, size_t size, size_t pos, bool tmp = false);
    
private:
    std::FILE* file = nullptr;
    std::FILE* tmpFile = nullptr;
};
