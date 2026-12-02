#pragma once
#include <cuda/common/CudaExecution.hpp>
#include <cuda/common/OpenCVExecution.hpp>
#include <stdexcept>

class Benchmark
{
  public:
    Benchmark(int iWarmUps = 10, int iIterations = 100)
    : m_iWarmUps{iWarmUps},
      m_iIterations{iIterations}
    {
    }

    void ResetParameters(int iWarmUps, int iIterations)
    {
        m_iWarmUps = iWarmUps;
        m_iIterations = iIterations;
    }

    template <typename Function>
    float run(Function&& function, USE oUse, DEVICE oDevice);

  private:
    int m_iWarmUps;
    int m_iIterations;
};


template <typename Function>
float Benchmark::run(Function&& function, USE oUse, DEVICE oDevice)
{
    switch(oUse)
    {
        case USE::MINE:
        {
            return executeCuda(std::forward<Function>(function),
                               true,
                               m_iWarmUps,
                               m_iIterations);
        }
        case USE::OPENCV:
        {

            return executeOpenCV(std::forward<Function>(function),
                                 oDevice,
                                 true,
                                 m_iWarmUps,
                                 m_iIterations);
        }
        default:
        {
            throw std::runtime_error("Unknown Device");
        }
    }
}
