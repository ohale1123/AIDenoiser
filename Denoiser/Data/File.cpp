#include "File.hpp"

File::File(const std::string& name, const std::string& mode) {
    file = std::fopen((name + ".dat").c_str(), mode.c_str());
    if (!file) throw std::runtime_error("Failed to open file");
    
    //1 MiB buffer
    if (std::setvbuf(file, nullptr, _IOFBF, 1 << 20) != 0) throw std::runtime_error("Failed to set buffer");
}

File::~File() {
    if (file) std::fclose(file);
    if (tmpFile) std::fclose(tmpFile);
}

std::FILE* File::getFile(bool tmp) {
    if (tmp) {
        if (!tmpFile) {
            tmpFile = std::tmpfile();
            if (!tmpFile) throw std::runtime_error("Failed to open tmp file");
            
            //1 MiB buffer
            if (std::setvbuf(tmpFile, nullptr, _IOFBF, 1 << 20) != 0) throw std::runtime_error("Failed to set buffer");
        }
        
        return tmpFile;
    }
    
    return file;
}

void File::read(void* data, size_t size, bool tmp) {
    auto file_ = getFile(tmp);
    if (std::fread(data, 1, size, file_) != size) throw std::runtime_error("read failed");
}

void File::readAt(void* data, size_t size, size_t pos, bool tmp) {
    auto file_ = getFile(tmp);
    if (fseeko(file_, pos, SEEK_SET) != 0) throw std::runtime_error("seek failed");
    if (std::fread(data, 1, size, file_) != size) throw std::runtime_error("read failed");
}

void File::write(void* data, size_t size, bool tmp) {
    auto file_ = getFile(tmp);
    if (std::fwrite(data, 1, size, file_) != size) throw std::runtime_error("write failed");
}

void File::writeAt(void* data, size_t size, size_t pos, bool tmp) {
    auto file_ = getFile(tmp);
    if (fseeko(file_, pos, SEEK_SET) != 0) throw std::runtime_error("seek failed");
    if (std::fwrite(data, 1, size, file_) != size) throw std::runtime_error("write failed");
}

