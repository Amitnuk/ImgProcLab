#include "ImgProc/filters/GaussianFilter.hpp"
#include "ImgProc/cuda/filters/gaussian/GaussianCuda.hpp" //
#include "common/BenchmarkWriter.hpp"
#include "common/GaussianUtils.hpp"
#include "common/benchmark.hpp"
#include "config.h"
#include "cuda/common/OpenCVExecution.hpp"
#include <cmath>
#include <cstddef>
#include <iostream>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>
#include <stdio.h>

using uchar = unsigned char;


namespace ImgProcLab
{
    namespace Filter
    {


        GaussianFilter::GaussianFilter(cv::Mat& oDstImage,
                                       const cv::Mat oSrcImage,
                                       const std::size_t iKernelSize /*=3*/,
                                       const float fSigma /*= 1.0f*/,
                                       const GaussianVersion eVersion /*=GaussianVersion::V1*/,
                                       bool bIsBenchmark /*= false*/,
                                       int iWarmup /*= 10*/,
                                       int iIterations /*= 100*/,
                                       bool bCanVisualizeOpenCVVersions /*= false*/)
        : m_iKernelSize(iKernelSize),
          m_fSigma(fSigma),
          m_oInputImage(oSrcImage),
          m_eVersion(eVersion)
        {

            if(m_oInputImage.empty())
            {
                std::cout << m_oInputImage << std::endl;
                throw std::invalid_argument("Input Image is empty");
            }

            if(m_oInputImage.type() != CV_8UC3)
            {
                throw std::invalid_argument("Gaussian filter only supporst CV_8UC3 as image type");
            }

            if(m_iKernelSize % 2 == 0)
            {
                std::cout << "[WARNING] : A KERNEL SIZE SHOULD BE A ODD NUMBER SUP THAN 1, eg 3, 5, 7, 9, ..., 2*n+1" << std::endl;
            }

            if(m_fSigma <= 0.0f)
            {
                throw std::invalid_argument("Gaussian sigma must be positive");
            }


            auto [iWidth, iHeight] = oSrcImage.size();
            std::cout << "Gaussian Filter" << std::endl;
            std::cout << "(height, width)="
                      << "(" << iHeight << "," << iWidth << ")" << std::endl;
            std::cout << "(height, width)="
                      << "(" << m_oInputImage.rows << "," << m_oInputImage.cols << ")" << std::endl;

            GaussianVersion eGaussianVersion = m_eVersion;
            const std::string& sAlgorithm = "gaussian";
            std::string sVersion;

            switch(eGaussianVersion)
            {
                case GaussianVersion::V1:
                {
                    uchar* pImage = m_oInputImage.ptr<uchar>();
                    m_eGaussianData = detail::prepareGaussian(pImage, m_fSigma, m_iKernelSize, iHeight, iWidth);
                    sVersion = "v1";
                    break;
                }
                case GaussianVersion::V2:
                {
                    uchar* pImage = m_oInputImage.ptr<uchar>();
                    m_eGaussianData = detail::prepareGaussian(pImage, m_fSigma, m_iKernelSize, iHeight, iWidth, Separable::TRUE, METHOD::NAIVE);
                    sVersion = "v2";
                    break;
                }
                case GaussianVersion::V3:
                {
                    uchar* pImage = m_oInputImage.ptr<uchar>();
                    m_eGaussianData = detail::prepareGaussian(pImage, m_fSigma, m_iKernelSize, iHeight, iWidth, Separable::TRUE, METHOD::CONSTANT);
                    sVersion = "v3";
                    break;
                }
                case GaussianVersion::V4:
                {
                    uchar* pImage = m_oInputImage.ptr<uchar>();
                    m_eGaussianData = detail::prepareGaussian(pImage, m_fSigma, m_iKernelSize, iHeight, iWidth, Separable::TRUE, METHOD::SHARED);
                    sVersion = "v4";
                    break;
                }
                case GaussianVersion::V5:
                {
                    uchar* pImage = m_oInputImage.ptr<uchar>();
                    m_eGaussianData = detail::prepareGaussian(pImage, m_fSigma, m_iKernelSize, iHeight, iWidth, Separable::TRUE, METHOD::SHARED_CONSTANT);
                    sVersion = "v5";
                    break;
                }
                default:
                {
                    std::runtime_error("Unknown gaussian version");
                }
            }


            Benchmark oBenchmark(iWarmup, iIterations);
            cv::Mat oOutputImageCPU;
            cv::Mat oOutputImageCUDA;
            if(bIsBenchmark)
            {


                const std::string& sPath = GetBenchmarkDir() + sAlgorithm + sVersion + ".csv";

                float fElapsedTimeMine = oBenchmark.run([&]()
                                                        { apply(eGaussianVersion); },
                                                        USE::MINE,
                                                        DEVICE::CUDA);


                BenchmarResult oBenchmarResult{iWidth,
                                               iHeight,
                                               static_cast<int>(m_iKernelSize),
                                               iWarmup,
                                               iIterations,
                                               fElapsedTimeMine,
                                               sAlgorithm,
                                               sVersion};

                BenchmarkWriter::writeCSV(sPath, oBenchmarResult);

                float fElapsedTimeCPU = oBenchmark.run([&]()
                                                       { cv::GaussianBlur(oSrcImage,
                                                                          oOutputImageCPU,
                                                                          cv::Size(m_iKernelSize, m_iKernelSize),
                                                                          m_fSigma,
                                                                          m_fSigma,
                                                                          cv::BORDER_CONSTANT); },
                                                       USE::OPENCV,
                                                       DEVICE::CPU);


                BenchmarResult oBenchmarResultCPU{iWidth,
                                                  iHeight,
                                                  static_cast<int>(m_iKernelSize),
                                                  iWarmup,
                                                  iIterations,
                                                  fElapsedTimeCPU,
                                                  sAlgorithm,
                                                  "CPU"};

                BenchmarkWriter::writeCSV(sPath, oBenchmarResultCPU);


                cv::cuda::GpuMat d_input, d_output;
                d_input.upload(oSrcImage);
                cv::cuda::Stream stream;

                auto oGaussian = cv::cuda::createGaussianFilter(oSrcImage.type(),
                                                                oSrcImage.type(),
                                                                cv::Size(m_iKernelSize, m_iKernelSize),
                                                                m_fSigma,
                                                                m_fSigma,
                                                                cv::BORDER_CONSTANT);
                float fElapsedTimeCUDA = oBenchmark.run([&]()
                                                        { oGaussian->apply(d_input, d_output, stream); },
                                                        USE::OPENCV,
                                                        DEVICE::CUDA);

                d_output.download(oOutputImageCUDA);


                BenchmarResult oBenchmarResultCUDA{iWidth,
                                                   iHeight,
                                                   static_cast<int>(m_iKernelSize),
                                                   iWarmup,
                                                   iIterations,
                                                   fElapsedTimeCUDA,
                                                   sAlgorithm,
                                                   "CUDA"};

                BenchmarkWriter::writeCSV(sPath, oBenchmarResultCUDA);
            }
            else
            {
                iWarmup = 0;
                iIterations = 1;
                oBenchmark.ResetParameters(iWarmup, iIterations);
                oBenchmark.run([&]()
                               { apply(eGaussianVersion); },
                               USE::MINE,
                               DEVICE::CUDA);
            }

            m_eGaussianData.m_eCudaExecutionContext.m_oDeviceOutputs.copyFromDevice(oDstImage.data);

            if(bCanVisualizeOpenCVVersions)
            {
                cv::imshow("GaussianFilterCPU", oOutputImageCPU);
                cv::imshow("GaussianFilterCUDA", oOutputImageCUDA);
            }
        }


        void GaussianFilter::apply(GaussianVersion eVersion)
        {
            switch(eVersion)
            {
                case ImgProcLab::GaussianVersion::V1:
                {
                    ImgProcLab::detail::gaussianV1(m_eGaussianData, Separable::FALSE);
                    break;
                }
                case ImgProcLab::GaussianVersion::V2:
                {
                    ImgProcLab::detail::gaussianV2(m_eGaussianData, Separable::TRUE);
                    break;
                }
                case ImgProcLab::GaussianVersion::V3:
                {
                    ImgProcLab::detail::gaussianV3(m_eGaussianData, Separable::TRUE);
                    break;
                }
                case ImgProcLab::GaussianVersion::V4:
                {
                    ImgProcLab::detail::gaussianV4(m_eGaussianData, Separable::TRUE);
                    break;
                }
                case ImgProcLab::GaussianVersion::V5:
                {
                    ImgProcLab::detail::gaussianV5(m_eGaussianData, Separable::TRUE);
                    break;
                }
                default:
                {
                    throw std::runtime_error("Unknow gaussian version");
                }
            }
        }
    } // namespace Filter

} // namespace ImgProcLab


//  = [&](){ ImgProcLab::detail::gaussianV4(m_eGaussianData, Separable::TRUE); };
