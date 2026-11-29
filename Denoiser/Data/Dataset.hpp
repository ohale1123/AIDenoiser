#pragma once

#include "File.hpp"

#include <vector>
#include <string>
#include <random>
#include <memory>

#include <functional>
#include <fstream>

typedef unsigned char stbi_uc;
class Transform;

struct Image {
    std::vector<stbi_uc> data;
    
    uint32_t width = 0;
    uint32_t height = 0;
    
    uint8_t channels = 0;
    
    stbi_uc* getPixel(size_t x, size_t y);
    const stbi_uc* getPixel(size_t x, size_t y) const;
};

//Future proof for multiple stored vectors and debugging purposes
class Sampler {
public:
    Sampler(size_t size, int seed = 0);
    Sampler(size_t start, size_t end, int seed = 0);
    Sampler(const Sampler& sampler, size_t start, size_t end, int seed = 0);
    
    void shuffle();
    size_t next() { return indices[ptr++]; }
    
    size_t getPosition() const { return ptr; }
    void setPosition(size_t pos) { ptr = pos; }
    
    size_t size() const { return indices.size(); }
    
private:
    std::vector<size_t> indices;
    size_t ptr = 0;

    std::mt19937 rng;
    
    friend class BinaryDataset;
};

class DataView;

class Dataset {
public:
    Dataset(const std::string& path, const std::string& tmp="tmp") : path(path), tmp(tmp) {}
    virtual ~Dataset() {}
    
    virtual void map(std::vector<Image>& data, size_t elements, size_t offset, Sampler& sampler, bool toTmp=true) = 0;
    virtual void unmap(const std::vector<Image>& data, size_t offset, Sampler& sampler, bool toTmp=true) = 0;
    
    DataView createView(size_t batchSize=0);
    
    std::vector<DataView> split(const std::vector<float>& splits, size_t batchSize=0);
    std::vector<DataView> randomSplit(const std::vector<float>& splits, size_t batchSize=0, int seed=0);
    
    virtual size_t size() const = 0;
    const std::string& filepath() const { return path; }
    
protected:
    virtual void flush() {}
    
    std::string path;
    std::string tmp;
    
    friend DataView;
};

class PngDataset : public Dataset {
public:
    PngDataset(const std::string& path, const std::string& tmp="tmp");
    virtual ~PngDataset() {}
    
    static std::unique_ptr<Dataset> fromViews(std::vector<DataView>& dataViews, const std::string& path, const std::string& tmp="tmp");
    
    virtual void map(std::vector<Image>& data, size_t elements, size_t offset, Sampler& sampler, bool toTmp=true) override;
    virtual void unmap(const std::vector<Image>& data, size_t offset, Sampler& sampler, bool toTmp=true) override;
    
    size_t size() const override { return files.size(); }
    
protected:
    PngDataset(const std::string& path, const std::string& tmp, size_t images, std::vector<DataView>& dataViews);
    
    void writeImage(const Image& data, unsigned i, bool toTmp);
    
private:
    std::string generateName(size_t images, unsigned i);
    
    std::vector<std::string> files;
};

//File format first number=number of images, next a list of image offsets
class BinaryDataset : public Dataset {
public:
    BinaryDataset(const std::string& path, const std::string& tmp="tmp");
    virtual ~BinaryDataset() {}
    
    static std::unique_ptr<Dataset> fromViews(std::vector<DataView>& dataViews, const std::string& path, const std::string& tmp="tmp");
    
    virtual void map(std::vector<Image>& data, size_t elements, size_t offset, Sampler& sampler, bool toTmp=true) override;
    virtual void unmap(const std::vector<Image>& data, size_t offset, Sampler& sampler, bool toTmp=true) override;
    
    size_t size() const override { return offsets.size(); }
    
protected:
    BinaryDataset(const std::string& path, const std::string& tmp, size_t images, std::vector<DataView>& dataViews);
    
    virtual void flush() override { file.flush(); }
    void writeImage(const Image& data, uint32_t offset, bool toTmp);
    
private:
    File file;
    std::vector<uint32_t> offsets;
};

//Write method creates a new dataset where multiple views are written to file

class DataView {
public:
    //Set non zero to override auto batch size
    DataView(Dataset* data, const Sampler& sampler, size_t maxBatchSize=0);
    
    virtual ~DataView() {}
    
    void transform(const std::vector<std::unique_ptr<Transform>>& transforms);
    void forEach(const std::function<void(const Image&)>& fn);
    void forEach(const std::function<void(const std::vector<Image>&)>& fn);
    
    void show() {}
    
    //TODO: Add optional other output later (ie save noisy and clean images to a different file)
    void save();
    
    void reset() { loaded = false; batchMin = 0; batchOffset = 0; currentBatch.clear(); }
    
    Image& next() { return next(batchMin, batchOffset); }
    std::vector<Image>& nextBatch();
    
    void shuffle();
    
    size_t size() const { return sampler.size(); }
    size_t batchSize() const { return maxBatchSize; }
    
    Dataset* getData() { return data; }
    const Dataset* getData() const { return data; }

private:
    Image& next(size_t& min, size_t& offset);
    void nextBatch(size_t& min, size_t& offset);
    
    std::vector<Image> currentBatch;
    
    Dataset* data = nullptr;
    
    Sampler sampler;
    
    size_t batchMin = 0;
    size_t batchOffset = 0;
    
    size_t maxBatchSize;
    
    bool isBatched;
    bool loaded = false;
    
    bool transformed = false;
    
    friend Dataset;
    friend PngDataset;
    friend BinaryDataset;
};
