#pragma once
#include "BenchmarkResult.hpp"
#include <string>

class BenchmarkWriter
{
  private:
    /* data */
  public:
    BenchmarkWriter() = delete;
    BenchmarkWriter(const BenchmarkWriter& rhs) = delete;
    BenchmarkWriter& operator=(const BenchmarkWriter& rhs) = delete;
    static void writeCSV(const std::string& sPath, const BenchmarResult& oBenchmarkResult);
    ~BenchmarkWriter();
};
