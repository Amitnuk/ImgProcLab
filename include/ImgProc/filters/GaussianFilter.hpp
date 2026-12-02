#pragma once
#include "ImgProc/cuda/filters/gaussian/GaussianData.hpp"
#include "common/GaussianUtils.hpp"
#include <opencv2/opencv.hpp>
#include <string_view>

namespace ImgProcLab
{

    enum class GaussianVersion
    {
        V1,
        V2,
        V3,
        V4,
        V5,
        V6
    };

    namespace Filter
    {

        class GaussianFilter
        {
          public:
            // TODO: Optimize GaussianFilter Constructor
            explicit GaussianFilter(cv::Mat& oDstImage,
                                    const cv::Mat oSrcImage,
                                    const std::size_t iKernelSize = 3,
                                    const float fSigma = 1.0f,
                                    const GaussianVersion oVersion = GaussianVersion::V1,
                                    bool bIsBenchmark = false,
                                    int iWarmup = 0,
                                    int iIterations = 1,
                                    bool bCanVisualizeOpenCVVersions = false);


            GaussianFilter(const GaussianFilter&) = delete;
            GaussianFilter& operator=(const GaussianFilter&) = delete;

            GaussianFilter(GaussianFilter&& oRhs) noexcept
            : m_iKernelSize(oRhs.m_iKernelSize),
              m_eVersion(oRhs.m_eVersion),
              m_fSigma(oRhs.m_fSigma),
              m_oInputImage(std::move(oRhs.m_oInputImage)),
              m_eGaussianData(std::move(oRhs.m_eGaussianData))
            {
            }

            GaussianFilter& operator=(GaussianFilter&& oRhs) noexcept
            {
                if(this == &oRhs)
                {
                    return *this;
                }

                m_iKernelSize = oRhs.m_iKernelSize;
                m_eVersion = oRhs.m_eVersion;
                m_fSigma = oRhs.m_fSigma;
                m_oInputImage = std::move(oRhs.m_oInputImage);
                m_eGaussianData = std::move(oRhs.m_eGaussianData);

                return *this;
            }

            ~GaussianFilter() = default;

            const detail::GaussianData& getGaussianData() const { return std::move(m_eGaussianData); };
            detail::GaussianData&& getGaussianData() { return std::move(m_eGaussianData); }
            const cv::Mat getImage() const { return m_oInputImage; }

          private:
            std::size_t m_iKernelSize;
            float m_fSigma;
            cv::Mat m_oInputImage;
            GaussianVersion m_eVersion;
            detail::GaussianData m_eGaussianData;

            void apply(GaussianVersion eVersion);
        };
    } // namespace Filter

} // namespace ImgProcLab
