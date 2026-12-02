#pragma once
#include "CudaUtils.hpp"
#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>

enum class DEVICE
{
    CUDA,
    CPU
};


enum class USE
{
    MINE,
    OPENCV
};

template <typename LaunchFunction>
float executeOpenCV(LaunchFunction&& launch, const DEVICE& backend, const bool& bBenchmark, const int& iWarmups = 10, const int& iIterations = 100)
{

    if(iWarmups < 0 || iIterations <= 0)
    {
        throw std::invalid_argument("Invalid benchmark parameters");
    }

    if(!bBenchmark)
    {
        throw std::invalid_argument("Can only launch comparision while benchmarking, add --benchmark");
    }

    float fTimeElapsed = 0.0f;


#ifdef PROFILE_CUDA
    throw std::runtime_error("Can not launch comparision while cuda profiling is activated, add -DPROFILE_CUDA=OFF");
#endif

    if(backend == DEVICE::CPU)
    {

        for(int i = 0; i < iWarmups; i++)
        {
            launch();
        }

        auto oStart = std::chrono::steady_clock::now();

        for(int i = 0; i < iIterations; i++)
        {
            launch();
        }

        auto oStop = std::chrono::steady_clock::now();

        fTimeElapsed = std::chrono::duration<float, std::milli>(oStop - oStart).count();
        fTimeElapsed /= static_cast<float>(iIterations);
        std::cout << "Average OpenCV CPU Kernel time: " << fTimeElapsed << "ms\n";
    }
    else if(backend == DEVICE::CUDA)
    {
        for(int i = 0; i < iWarmups; i++)
        {
            launch();
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t oStart, oStop;
        CUDA_CHECK(cudaEventCreate(&oStart));
        CUDA_CHECK(cudaEventCreate(&oStop));
        CUDA_CHECK(cudaEventRecord(oStart));

        for(int i = 0; i < iIterations; i++)
        {
            launch();
        }

        CUDA_CHECK(cudaEventRecord(oStop));
        CUDA_CHECK(cudaEventSynchronize(oStop));
        CUDA_CHECK(cudaEventElapsedTime(&fTimeElapsed, oStart, oStop));

        fTimeElapsed /= static_cast<float>(iIterations);
        std::cout << "Average OpenCV CUDA Kernel time: " << fTimeElapsed << "ms\n";
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventDestroy(oStart));
        CUDA_CHECK(cudaEventDestroy(oStop));
    }
    else
    {
        throw std::runtime_error("Unkown mode, only two modes available GPU or CUDA");
    }


    return fTimeElapsed;
}
