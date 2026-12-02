#include "ImageDifference.hpp"
#include "config.h"
#include <ImgProc/filters/GaussianFilter.hpp>
#include <cstdlib>
#include <iostream>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char* argv[])
{

    if(argc != 5)
    {
        return EXIT_FAILURE;
    }

    const std::string& sPath = argv[1];
    std::cout << sPath << std::endl;
    cv::Mat oSrcImage = cv::imread(sPath);


    cv::Mat oDstImage(oSrcImage.size(), oSrcImage.type());
    int iKernelSize = std::stoi(argv[2]);
    float fSigma = std::stof(argv[3]);
    bool bBenchmark = false;
    int iWarmup = 0;
    int iIteration = 1;
    bool bVisualize = false;

    ImgProcLab::Filter::GaussianFilter oGaussianFilter(oDstImage,
                                                       oSrcImage,
                                                       iKernelSize,
                                                       fSigma,
                                                       ImgProcLab::GaussianVersion::V3,
                                                       bBenchmark,
                                                       iWarmup,
                                                       iIteration,
                                                       bVisualize);


    cv::Mat oOutputImageCPU;
    cv::GaussianBlur(
        oSrcImage,
        oOutputImageCPU,
        cv::Size(iKernelSize, iKernelSize),
        fSigma,
        fSigma,
        cv::BORDER_CONSTANT);

    int iRadius = iKernelSize / 2;

    cv::Rect oRoi(
        iRadius,
        iRadius,
        oDstImage.cols - 2 * iRadius,
        oDstImage.rows - 2 * iRadius);


    cv::cuda::GpuMat d_input, d_output;
    d_input.upload(oSrcImage);
    cv::cuda::Stream stream;
    auto oGaussian = cv::cuda::createGaussianFilter(oSrcImage.type(),
                                                    oSrcImage.type(),
                                                    cv::Size(iKernelSize, iKernelSize),
                                                    fSigma,
                                                    fSigma,
                                                    cv::BORDER_CONSTANT);

    oGaussian->apply(d_input, d_output, stream);


    cv::Mat oOutputImageCUDA;
    d_output.download(oOutputImageCUDA);

    float fMine2CPU = compareImage(oDstImage(oRoi), oOutputImageCPU(oRoi));
    float fMine2CUDA = compareImage(oDstImage(oRoi), oOutputImageCUDA(oRoi));

    if(std::stoi(argv[4]))
    {
        cv::imshow("original", oSrcImage);
        cv::imshow("mine", oDstImage);
        cv::imshow("cpu", oOutputImageCPU);
        cv::imshow("cuda", oOutputImageCUDA);
    }

    cv::waitKey(0);

    if(fMine2CPU <= 2 || fMine2CUDA <= 2)
    {
        return 0;
    }

    return 1;
}
