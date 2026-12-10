/**
 * @file time_series.cpp
 */

#include "meshbrane/time_series.hpp"

namespace meshbrane {
// Samples2d
template <> void TimeSeries<Samples2d>::save_file() {
  std::ofstream file(save_path_, std::ios::binary);
  if (!file)
    throw std::runtime_error("Could not open file for writing");
  uint64_t n = static_cast<uint64_t>(samples_.size());
  file.write(reinterpret_cast<const char *>(&n), sizeof(n));

  int64_t rows = n ? samples_[0].rows() : 0;
  int64_t cols = 2;
  file.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
  file.write(reinterpret_cast<const char *>(&cols), sizeof(cols));

  for (const auto &M : samples_) {
    assert(M.rows() == rows && M.cols() == cols);
    // write row-major for easy numpy reshape
    Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor> tmp = M;
    file.write(reinterpret_cast<const char *>(tmp.data()),
               sizeof(double) * rows * cols);
  }
}

template <> void TimeSeries<Samples2d>::append_file() {
  std::fstream file(save_path_,
                    std::ios::binary | std::ios::in | std::ios::out);
  if (!file)
    throw std::runtime_error("Could not open file for appending");

  uint64_t current_size;
  file.read(reinterpret_cast<char *>(&current_size), sizeof(current_size));
  uint64_t add = static_cast<uint64_t>(samples_.size());
  uint64_t new_size = current_size + add;

  file.seekp(0, std::ios::beg);
  file.write(reinterpret_cast<const char *>(&new_size), sizeof(new_size));
  file.seekp(0, std::ios::end);

  // assume rows/cols header already present and equal for all frames
  for (const auto &M : samples_) {
    Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor> tmp = M;
    file.write(reinterpret_cast<const char *>(tmp.data()),
               sizeof(double) * tmp.rows() * tmp.cols());
  }
  samples_.clear();
}

template <> void TimeSeries<Samples2d>::load_file() {
  std::ifstream file(save_path_, std::ios::binary);
  if (!file)
    throw std::runtime_error("Could not open file for reading");
  uint64_t n;
  file.read(reinterpret_cast<char *>(&n), sizeof(n));
  int64_t rows, cols;
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));
  samples_.clear();
  samples_.reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    Eigen::Matrix<double, Eigen::Dynamic, 2> M(rows, cols);
    Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor> tmp(rows, cols);
    file.read(reinterpret_cast<char *>(tmp.data()),
              sizeof(double) * rows * cols);
    M = tmp; // copy to column-major Samples2d
    samples_.push_back(std::move(M));
  }
}

// Samples3d
template <> void TimeSeries<Samples3d>::save_file() {
  std::ofstream file(save_path_, std::ios::binary);
  if (!file)
    throw std::runtime_error("Could not open file for writing");
  uint64_t n = static_cast<uint64_t>(samples_.size());
  file.write(reinterpret_cast<const char *>(&n), sizeof(n));

  int64_t rows = n ? samples_[0].rows() : 0;
  int64_t cols = 3;
  file.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
  file.write(reinterpret_cast<const char *>(&cols), sizeof(cols));

  for (const auto &M : samples_) {
    assert(M.rows() == rows && M.cols() == cols);
    // write row-major for easy numpy reshape
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> tmp = M;
    file.write(reinterpret_cast<const char *>(tmp.data()),
               sizeof(double) * rows * cols);
  }
}

template <> void TimeSeries<Samples3d>::append_file() {
  std::fstream file(save_path_,
                    std::ios::binary | std::ios::in | std::ios::out);
  if (!file)
    throw std::runtime_error("Could not open file for appending");

  uint64_t current_size;
  file.read(reinterpret_cast<char *>(&current_size), sizeof(current_size));
  uint64_t add = static_cast<uint64_t>(samples_.size());
  uint64_t new_size = current_size + add;

  file.seekp(0, std::ios::beg);
  file.write(reinterpret_cast<const char *>(&new_size), sizeof(new_size));
  file.seekp(0, std::ios::end);

  // assume rows/cols header already present and equal for all frames
  for (const auto &M : samples_) {
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> tmp = M;
    file.write(reinterpret_cast<const char *>(tmp.data()),
               sizeof(double) * tmp.rows() * tmp.cols());
  }
  samples_.clear();
}

template <> void TimeSeries<Samples3d>::load_file() {
  std::ifstream file(save_path_, std::ios::binary);
  if (!file)
    throw std::runtime_error("Could not open file for reading");
  uint64_t n;
  file.read(reinterpret_cast<char *>(&n), sizeof(n));
  int64_t rows, cols;
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));
  samples_.clear();
  samples_.reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    Eigen::Matrix<double, Eigen::Dynamic, 3> M(rows, cols);
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> tmp(rows, cols);
    file.read(reinterpret_cast<char *>(tmp.data()),
              sizeof(double) * rows * cols);
    M = tmp; // copy to column-major Samples3d
    samples_.push_back(std::move(M));
  }
}

// Eigen::Vector3d
template <> void TimeSeries<Eigen::Vector3d>::save_file() {
  std::ofstream file(save_path_, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open file for writing");
  }

  uint64_t n = static_cast<uint64_t>(samples_.size());
  int64_t rows = 3;
  int64_t cols = 1;

  file.write(reinterpret_cast<const char *>(&n), sizeof(n));
  file.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
  file.write(reinterpret_cast<const char *>(&cols), sizeof(cols));

  for (const auto &v : samples_) {
    double data[3] = {v[0], v[1], v[2]};
    file.write(reinterpret_cast<const char *>(data), sizeof(data));
  }
}

template <> void TimeSeries<Eigen::Vector3d>::append_file() {
  std::fstream file(save_path_,
                    std::ios::binary | std::ios::in | std::ios::out);
  if (!file) {
    throw std::runtime_error("Could not open file for appending");
  }

  uint64_t current_size;
  file.read(reinterpret_cast<char *>(&current_size), sizeof(current_size));

  int64_t rows, cols;
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));

  if (rows != 3 || cols != 1) {
    throw std::runtime_error(
        "TimeSeries<Eigen::Vector3d>: file shape mismatch");
  }

  uint64_t add = static_cast<uint64_t>(samples_.size());
  uint64_t new_size = current_size + add;

  file.seekp(0, std::ios::beg);
  file.write(reinterpret_cast<const char *>(&new_size), sizeof(new_size));

  file.seekp(0, std::ios::end);
  for (const auto &v : samples_) {
    double data[3] = {v[0], v[1], v[2]};
    file.write(reinterpret_cast<const char *>(data), sizeof(data));
  }

  samples_.clear();
}

template <> void TimeSeries<Eigen::Vector3d>::load_file() {
  std::ifstream file(save_path_, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open file for reading");
  }

  uint64_t n;
  int64_t rows, cols;

  file.read(reinterpret_cast<char *>(&n), sizeof(n));
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));

  if (rows != 3 || cols != 1) {
    throw std::runtime_error(
        "TimeSeries<Eigen::Vector3d>: file shape mismatch");
  }

  samples_.clear();
  samples_.reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    double data[3];
    file.read(reinterpret_cast<char *>(data), sizeof(data));
    samples_.emplace_back(data[0], data[1], data[2]);
  }
}

// Samples1d
template <> void TimeSeries<Samples1d>::save_file() {
  std::ofstream file(save_path_, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open file for writing");
  }

  uint64_t n = static_cast<uint64_t>(samples_.size());
  int64_t rows = n ? samples_[0].rows() : 0;
  int64_t cols = 1;

  file.write(reinterpret_cast<const char *>(&n), sizeof(n));
  file.write(reinterpret_cast<const char *>(&rows), sizeof(rows));
  file.write(reinterpret_cast<const char *>(&cols), sizeof(cols));

  for (const auto &v : samples_) {
    if (v.rows() != rows || v.cols() != cols) {
      throw std::runtime_error(
          "TimeSeries<Samples1d>: inconsistent sample shape");
    }
    file.write(reinterpret_cast<const char *>(v.data()),
               sizeof(double) * rows * cols);
  }
}

template <> void TimeSeries<Samples1d>::append_file() {
  std::fstream file(save_path_,
                    std::ios::binary | std::ios::in | std::ios::out);
  if (!file) {
    throw std::runtime_error("Could not open file for appending");
  }

  uint64_t current_size;
  file.read(reinterpret_cast<char *>(&current_size), sizeof(current_size));

  int64_t rows, cols;
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));

  if (cols != 1) {
    throw std::runtime_error("TimeSeries<Samples1d>: file shape mismatch");
  }

  for (const auto &v : samples_) {
    if (v.rows() != rows || v.cols() != cols) {
      throw std::runtime_error("TimeSeries<Samples1d>: sample shape mismatch");
    }
  }

  uint64_t add = static_cast<uint64_t>(samples_.size());
  uint64_t new_size = current_size + add;

  file.seekp(0, std::ios::beg);
  file.write(reinterpret_cast<const char *>(&new_size), sizeof(new_size));

  file.seekp(0, std::ios::end);
  for (const auto &v : samples_) {
    file.write(reinterpret_cast<const char *>(v.data()),
               sizeof(double) * rows * cols);
  }

  samples_.clear();
}

template <> void TimeSeries<Samples1d>::load_file() {
  std::ifstream file(save_path_, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Could not open file for reading");
  }

  uint64_t n;
  int64_t rows, cols;

  file.read(reinterpret_cast<char *>(&n), sizeof(n));
  file.read(reinterpret_cast<char *>(&rows), sizeof(rows));
  file.read(reinterpret_cast<char *>(&cols), sizeof(cols));

  if (cols != 1) {
    throw std::runtime_error("TimeSeries<Samples1d>: file shape mismatch");
  }

  samples_.clear();
  samples_.reserve(n);
  for (uint64_t i = 0; i < n; ++i) {
    Samples1d v(rows, cols);
    file.read(reinterpret_cast<char *>(v.data()), sizeof(double) * rows * cols);
    samples_.push_back(std::move(v));
  }
}

//
} // namespace meshbrane
