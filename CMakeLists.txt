cmake_minimum_required(VERSION 3.21)
project(AIDenoiser LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to an optimised (Release) build
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS Denoiser/*.cpp)

add_executable(AIDenoiser ${SOURCES})

target_include_directories(AIDenoiser PRIVATE
    Denoiser
    Denoiser/Data
    Denoiser/Device
    Denoiser/NeuralNetwork
    Dependencies
)

target_compile_definitions(AIDenoiser PRIVATE 
     PROJECT_DIR_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/Denoiser")
