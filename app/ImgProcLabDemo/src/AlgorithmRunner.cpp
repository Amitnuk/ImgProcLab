#include "AlgorithmRunner.hpp"
#include "ArgumentParser.hpp"
#include <ImgProc/basicOperations/TransformColor.hpp>
#include <ImgProc/filters/GaussianFilter.hpp>
#include <common/GaussianUtils.hpp>
#include <common/ImgProcLabUtils.hpp>
#include <cstddef>
#include <exception>
#include <opencv2/core/utility.hpp>
#include <opencv2/cudafilters.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <utility>


namespace
{
    void compareImage(const cv::Mat& oAtual, const cv::Mat& oReference)
    {
        if(oAtual.size() != oReference.size() || oAtual.type() != oReference.type())
        {
            throw std::invalid_argument("Selected images are incompatible");
        }

        cv::Mat oDifference;
        cv::absdiff(oAtual, oReference, oDifference);
        cv::Scalar oMean = cv::mean(oDifference);
        float fMAE = 0.0f;
        const size_t iChannels = oAtual.channels();
        for(size_t i = 0; i < iChannels; ++i)
        {
            fMAE += oMean[i];
        }

        fMAE /= iChannels;
        double fMaxError = 0.0;
        cv::minMaxLoc(oDifference.reshape(1), nullptr, &fMaxError);

        std::cout << "Mean Absolute Error: " << fMAE << std::endl;
        std::cout << "Maximum Absolute Error: " << fMaxError << std::endl;
    }

    auto displayInfo = [](const AlgorithmConfig& eConfig)
    {
        if(eConfig.m_iKernelSize)
        {
            std::cout << "Kernel size: " << *eConfig.m_iKernelSize << std::endl;
        }

        if(eConfig.m_iHeight)
        {
            std::cout << "Height: " << *eConfig.m_iHeight << std::endl;
        }

        if(eConfig.m_iWidth)
        {
            std::cout << "Width: " << *eConfig.m_iWidth << std::endl;
        }

        if(eConfig.m_fSigma)
        {
            std::cout << "Sigma: " << *eConfig.m_fSigma << std::endl;
        }
        if(!(*eConfig.m_sImagePath).empty())
        {
            std::cout << "ImagePath: " << *eConfig.m_sImagePath << std::endl;
        }
    };

} // namespace

void AlgorithmRunner::prepare()
{
    bool bVisualize = m_eConfig.m_bVisualize;
    cv::Mat oSrcImage = cv::imread(std::string(*m_eConfig.m_sImagePath));
    auto [iWidth, iHeight] = oSrcImage.size();
    // std::cout << "fo :" << std::boolalpha << bVisualize << std::endl;

    switch(*m_eConfig.m_eAlgorithmType)
    {
        case Algorithm::GaussianFilter:
        {

            float fExecuteTime[3] = {0.0f, 0.0f, 0.0};
            Version oVersion = *m_eConfig.m_eVersion;
            ::displayInfo(m_eConfig);
            cv::Mat oDstImage = cv::Mat(iHeight, iWidth, CV_8UC3);
            ImgProcLab::Filter::GaussianFilter oGaussianFilter(oDstImage,
                                                               oSrcImage,
                                                               *m_eConfig.m_iKernelSize,
                                                               *m_eConfig.m_fSigma,
                                                               static_cast<ImgProcLab::GaussianVersion>(oVersion),
                                                               m_eConfig.m_bBenchmark,
                                                               m_eConfig.m_iGPUWarmUps,
                                                               m_eConfig.m_iIterations,
                                                               bVisualize);

            if(bVisualize)
            {
                cv::imshow("Original Image", oSrcImage);
                cv::imshow("Gaussian Blurred Image", oDstImage);
                cv::waitKey(0);
            }

            break;
        }
        case Algorithm::Grayscale:
        {
            cv::Mat oDstImage = cv::Mat(iHeight, iWidth, CV_8UC1);
            ImgProcLab::basicOps::rgb2gray oGray(oDstImage, oSrcImage);

            if(bVisualize)
            {
                cv::imshow("Original Image", oSrcImage);
                cv::imshow("Gray", oDstImage);
                cv::waitKey(0);
            }

            break;
        }
    }
}


void AlgorithmRunner::run()
{
    prepare();
}
