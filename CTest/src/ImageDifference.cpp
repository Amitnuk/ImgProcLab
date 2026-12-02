
#include "ImageDifference.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/opencv.hpp>


float compareImage(const cv::Mat& oAtual, const cv::Mat& oReference)
{
    if(oAtual.size() != oReference.size() || oAtual.type() != oReference.type())
    {
        throw std::invalid_argument("Selected images are incompatible");
    }
    return 0;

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

    return fMaxError;
}
