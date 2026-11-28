#include "Dataset.hpp"

#include "Transform.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "../../Dependencies/stb_image.h"
#include "../../Dependencies/stb_image_write.h"

#include <filesystem>
#include <algorithm>

#include <chrono>

#include <sstream>

#include <iostream>

//TODO: Create tmp file using std::tmpfile();

stbi_uc* Image::getPixel(size_t x, size_t y) {
    return data.data() + channels * (y * width + x);
}

const stbi_uc* Image::getPixel(size_t x, size_t y) const {
    return data.data() + channels * (y * width + x);
}

Sampler::Sampler(size_t size, int seed) : indices(size), rng(seed) {
    std::iota(indices.begin(), indices.end(), 0);
}

Sampler::Sampler(size_t start, size_t end, int seed) : indices(end - start), rng(seed) {
    std::iota(indices.begin(), indices.end(), start);
}

Sampler::Sampler(const Sampler& sampler, size_t start, size_t end, int seed) : indices(end - start), rng(seed) {
    std::copy(sampler.indices.begin() + start, sampler.indices.begin() + end, indices.begin());
}

void Sampler::shuffle() {
    ptr = 0;
    std::shuffle(indices.begin(), indices.end(), rng);
}

DataView Dataset::createView(size_t batchSize) {
    return DataView(this, Sampler(size()), batchSize);
}

std::vector<DataView> Dataset::split(const std::vector<float>& splits, size_t batchSize) {
    if (std::accumulate(splits.begin(), splits.end(), 0.0f) > 1.0f) {
        std::cout << "Total of split proportions must be at most 1" << std::endl;
        return {};
    }
    
    std::vector<DataView> views;
    views.reserve(splits.size());
    
    size_t sampleStart = 0;
    
    for (unsigned i = 0; i < splits.size(); i++) {
        //Account for any missing samples due to rounding errors
        size_t sampleEnd = i == splits.size() - 1 ? size() : sampleStart + size() * splits[i];
        
        views.push_back(DataView(this, Sampler(sampleStart, sampleEnd, i + 1), batchSize));
        sampleStart = sampleEnd;
    }
    
    return views;
}

//Optimise later
std::vector<DataView> Dataset::randomSplit(const std::vector<float>& splits, size_t batchSize, int seed) {
    if (std::accumulate(splits.begin(), splits.end(), 0.0f) > 1.0f) {
        std::cout << "Total of split proportions must be at most 1" << std::endl;
        return {};
    }
    
    std::vector<DataView> views;
    views.reserve(splits.size());
    
    Sampler random(size(), seed);
    random.shuffle();
    
    size_t sampleStart = 0;
    
    for (unsigned i = 0; i < splits.size(); i++) {
        //Account for any missing samples due to rounding errors
        size_t sampleEnd = i == splits.size() - 1 ? size() : sampleStart + size() * splits[i];
        views.push_back(DataView(this, Sampler(random, sampleStart, sampleEnd, seed + i + 1), batchSize));
        sampleStart = sampleEnd;
    }
    
    return views;
}

PngDataset::PngDataset(const std::string& path, const std::string& tmp) : Dataset(path, tmp) {
    for (auto const& entry : std::filesystem::directory_iterator(path)) {
        if (entry.path().filename().string().ends_with(".png")) files.push_back(entry.path().filename().string());
    }
    
    if (files.size() < 1) {
        std::cout << "Empty dataset loaded" << std::endl;
    }
}

PngDataset::PngDataset(const std::string& path, const std::string& tmp, size_t images, std::vector<DataView>& dataViews) : Dataset(path, tmp) {
    files.reserve(images);
    
    unsigned c = 0;
    
    for (auto& view : dataViews) {
        size_t offset = 0;
        size_t batchMin = 0;
        
        view.loaded = false;
        view.currentBatch.clear();
        
        for (unsigned i = 0; i < view.size(); i++) {
            auto data = view.next(batchMin, offset);
            files.push_back(generateName(images, c));
            writeImage(data, c++, false);
        }
    }
}

std::unique_ptr<Dataset> PngDataset::fromViews(std::vector<DataView>& dataViews, const std::string& path, const std::string& tmp) {
    size_t size = 0;
    for (const auto& view : dataViews) {
        size += view.size();
    }
    
    return std::unique_ptr<Dataset>(new PngDataset(path, tmp, size, dataViews));
}

void PngDataset::map(std::vector<Image>& data, size_t elements, size_t offset, Sampler& sampler, bool toTmp) {
    data.resize(elements);
    sampler.setPosition(offset);
    
    for (size_t i = 0; i < elements; i++) {
        auto filepath = path + '/' + (toTmp ? tmp + '/': "") + files[sampler.next()];
        
        Image image;
        int w, h, c;
        
        auto p = stbi_load(filepath.c_str(), &w, &h, &c, 0);
    
        if (!p) std::cout << "Error! Reading: " << filepath << std::endl;
        
        image.width = w;
        image.height = h;
        image.channels = c;
        image.data = std::vector<stbi_uc>(p, p + image.width * image.height * image.channels);
        
        stbi_image_free(p);
        
        data[i] = image;
    }
}

void PngDataset::unmap(const std::vector<Image>& data, size_t offset, Sampler& sampler, bool toTmp) {
    sampler.setPosition(offset);
    
    for (size_t i = 0; i < data.size(); i++) {
        writeImage(data[i], (unsigned)sampler.next(), toTmp);
    }
}

void PngDataset::writeImage(const Image& data, unsigned i, bool toTmp) {
    auto filepath = path + (toTmp ? '/' + tmp : "") + '/' + files[i];
    stbi_write_png(filepath.c_str(), data.width, data.height, data.channels, data.data.data(), 0);
}

std::string PngDataset::generateName(size_t images, unsigned i) {
    std::stringstream ss;
    for (unsigned j = 1; j < images; j *= 10) {
        ss << (i / j);
    }
    ss << ".png";
    
    return ss.str();
}

BinaryDataset::BinaryDataset(const std::string& path, const std::string& tmp) : Dataset(path, tmp), file(path, "rb+") {
    //Read the number of images
    uint32_t count;
    file.read((void*)&count, sizeof(count));
    
    //Read the offsets
    offsets.resize(count);
    file.read((void*)offsets.data(), offsets.size() * sizeof(uint32_t));
}

BinaryDataset::BinaryDataset(const std::string& path, const std::string& tmp, size_t images, std::vector<DataView>& dataViews) : Dataset(path, tmp), file(path, "wb+") {
    uint32_t offsetCount = (uint32_t)images;
    file.write((void*)&offsetCount, sizeof(uint32_t));
    
    //Placeholder values
    offsets.resize(images);
    file.write((void*)offsets.data(), offsetCount * sizeof(uint32_t));
        
    auto c = 0;
    
    for (unsigned i = 0; i < dataViews.size(); i++) {
        size_t offset = 0;
        size_t batchMin = 0;
        
        dataViews[i].currentBatch.clear();
        dataViews[i].loaded = false;
        
        for (unsigned j = 0; j < dataViews[i].size(); j++) {
            auto data = dataViews[i].next(batchMin, offset);
            offsets[c] = (uint32_t)file.getPos();
            writeImage(data, offsets[c++], false);
        }
    }
    
    //Back to offset table
    file.writeAt((void*)offsets.data(), offsets.size() * sizeof(uint32_t), sizeof(uint32_t));
    //No seek after writes so flush required
    file.flush();
}

std::unique_ptr<Dataset> BinaryDataset::fromViews(std::vector<DataView>& dataViews, const std::string& path, const std::string& tmp) {
    size_t size = 0;
    for (const auto& view : dataViews) {
        size += view.size();
    }
    
    return std::unique_ptr<Dataset>(new BinaryDataset(path, tmp, size, dataViews));
}

void BinaryDataset::map(std::vector<Image>& data, size_t elements, size_t offset, Sampler& sampler, bool toTmp) {
//    auto now = std::chrono::high_resolution_clock::now();
    data.resize(elements);

    sampler.setPosition(offset);
    
    for (size_t i = 0; i < elements; i++) {
        Image image;
        
        //Minimise reads
        unsigned char metadata[sizeof(uint32_t) * 2 + sizeof(uint8_t)];
        file.readAt((void*)metadata, sizeof(metadata), offsets[sampler.next()], toTmp);
        
        std::memcpy(&image.width, metadata, sizeof(uint32_t));
        std::memcpy(&image.height, metadata + sizeof(uint32_t), sizeof(uint32_t));
        image.channels = metadata[sizeof(uint32_t) * 2];
        
        assert(image.width > 0 && image.height > 0 && image.channels > 0);
        
        image.data.resize(image.width * image.height * image.channels);
        file.read((void*)image.data.data(), image.data.size() * sizeof(stbi_uc), toTmp);
        
        data[i] = image;
    }
//    std::cout << "Mapping binary took: " << duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - now) << std::endl;
}

void BinaryDataset::unmap(const std::vector<Image>& data, size_t offset, Sampler& sampler, bool toTmp) {
//    auto now = std::chrono::high_resolution_clock::now();
    sampler.setPosition(offset);
    
    for (auto& image : data) {
        writeImage(image, offsets[sampler.next()], toTmp);
    }
    
//    std::cout << "Unmapping binary took: " << duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - now) << std::endl;
}

void BinaryDataset::writeImage(const Image& data, uint32_t offset, bool toTmp) {
    //Minimise reads
    unsigned char metadata[sizeof(uint32_t) * 2 + sizeof(uint8_t)];

    std::memcpy(metadata, &data.width, sizeof(uint32_t));
    std::memcpy(metadata + sizeof(uint32_t), &data.height, sizeof(uint32_t));
    metadata[sizeof(uint32_t) * 2] = data.channels;
    
    file.writeAt((void*)metadata, sizeof(metadata), offset, toTmp);
    file.write((void*)data.data.data(), data.data.size() * sizeof(stbi_uc), toTmp);
}

DataView::DataView(Dataset* data, const Sampler& sampler, size_t maxBatchSize) : data(data), sampler(sampler), maxBatchSize(maxBatchSize == 0 ? 8 : maxBatchSize), isBatched(maxBatchSize < size()) {}

void DataView::transform(const std::vector<std::unique_ptr<Transform>>& transforms) {
    std::vector<Image> batch;
    
    for (size_t i = 0; i < size(); i += maxBatchSize) {
            size_t size_ = std::min(maxBatchSize, size() - i);
        
            data->map(batch, size_, i, sampler, transformed);
        
            for (Image& image : batch) {
                for (auto& transform : transforms) transform->transform(image);
            }
            
            //Always write to tmp from a transform
            data->unmap(batch, i, sampler, true);
        }
    
        transformed = true;
    
        //Force a read from updated tmp file
        loaded = false;
        currentBatch.clear();
}

void DataView::forEach(const std::function<void(const Image&)>& fn) {
    forEach([&](const std::vector<Image>& batch){
        for (const Image& image : batch) {
            fn(image);
        }
    });
}

void DataView::forEach(const std::function<void(const std::vector<Image>&)>& fn) {
    std::vector<Image> batch;
    
    for (size_t i = 0; i < size(); i += maxBatchSize) {
        size_t size_ = std::min(maxBatchSize, size() - i);
    
        data->map(batch, size_, i, sampler, transformed);
        fn(batch);
    }
}

void DataView::save() {
    if(!transformed) return;
    
    loaded = false;
    currentBatch.clear();
    
    std::vector<Image> batch;
    
    for (size_t i = 0; i < size(); i += maxBatchSize) {
        size_t size_ = std::min(maxBatchSize, size() - i);
        
        data->map(batch, size_, i, sampler, true);
        data->unmap(batch, i, sampler, false);
    }

    data->flush();
}

std::vector<Image>& DataView::nextBatch() {
    if (batchMin > size() - 1) batchMin = 0;
    
    nextBatch(batchMin, batchOffset);
    return currentBatch;
}

Image& DataView::next(size_t& min, size_t& offset) {
    //Wrap around to first again
    if (min + offset > size() - 1) {
        min = 0;
        offset = 0;
        nextBatch(min, offset);
    }
    
    if (!loaded) {
        loaded = true;
        nextBatch(min, offset);
    }
    else if (offset > currentBatch.size() - 1) {
        nextBatch(min, offset);
    }
    
    return currentBatch[offset++];
}

void DataView::shuffle() {
    sampler.shuffle();
}

void DataView::nextBatch(size_t& min, size_t& offset) {
    offset = 0;
    min += currentBatch.size();
    data->map(currentBatch, std::min(maxBatchSize, size() - min), min, sampler, transformed);
}
