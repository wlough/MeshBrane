#pragma once

/**
 * @file time_series.hpp
 * @brief Defines TimeSeries class and associated classes
 */

#include "meshbrane/meshbrane_data_types.hpp"
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>

namespace meshbrane {

class TimeSeriesBase {
public:
  std::filesystem::path save_path_;
  TimeSeriesBase() = default;
  virtual ~TimeSeriesBase() = default;
  virtual void save_file() = 0;
  virtual void append_file() = 0;
  virtual void load_file() = 0;
};

class SimDataBase {
public:
  std::vector<std::unique_ptr<TimeSeriesBase>> series_;
};

template <typename T> class TimeSeries {
public:
  TimeSeries() = default;
  TimeSeries(const std::filesystem::path &save_path) : save_path_(save_path) {}
  void add_sample(const T &sample) { samples_.push_back(sample); }
  std::vector<T> samples_;
  std::filesystem::path save_path_;
  T first() { return samples_.front(); }
  T last() { return samples_.back(); }
  void save_file() {
    std::ofstream file(save_path_, std::ios::binary);
    if (!file) {
      throw std::runtime_error("Could not open file for writing");
    }
    size_t size = samples_.size();
    file.write(reinterpret_cast<const char *>(&size), sizeof(size));
    file.write(reinterpret_cast<const char *>(samples_.data()),
               size * sizeof(T));
  }
  void append_file() {
    // Open the file in read-write mode
    std::fstream file(save_path_,
                      std::ios::binary | std::ios::in | std::ios::out);
    if (!file) {
      throw std::runtime_error("Could not open file for appending");
    }

    // Read the current size from the header
    size_t current_size;
    file.read(reinterpret_cast<char *>(&current_size), sizeof(current_size));

    // Update the size header
    current_size += samples_.size();
    file.seekp(0, std::ios::beg); // Move to the beginning of the file
    file.write(reinterpret_cast<const char *>(&current_size),
               sizeof(current_size));

    // Append the new data
    file.seekp(0, std::ios::end); // Move to the end of the file
    file.write(reinterpret_cast<const char *>(samples_.data()),
               samples_.size() * sizeof(T));

    samples_.clear(); // Clear the data after appending
  }
  void load_file() {
    std::ifstream file(save_path_, std::ios::binary);
    if (!file) {
      throw std::runtime_error("Could not open file for reading");
    }
    size_t size;
    file.read(reinterpret_cast<char *>(&size), sizeof(size));
    samples_.resize(size);
    file.read(reinterpret_cast<char *>(samples_.data()), size * sizeof(T));
  }
};

//
//
// struct TimeSeriesSpec {
//   // path to save the time series data, e.g. "data/t.dat" for time samples
//   std::filesystem::path save_path;
//   // dtype of the time series data, e.g. "double" for time samples
//   std::string dtype;
//   // shape of the time series data, e.g. (1,) for time samples, (3,) for
//   // mt_xyz_center, (n,2) for zr_coords_V
//   std::vector<int64_t> sample_shape;
// };

} // namespace meshbrane
