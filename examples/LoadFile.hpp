#pragma once

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Reads a flat binary file of T, the format that tools/gen_points.py writes.
template <typename T>
std::vector<T> LoadFile(const std::string& filename) {
  std::ifstream file(filename, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("Failed to open file: " + filename);

  const std::streamsize size = file.tellg();
  if (size <= 0 || size % static_cast<std::streamsize>(sizeof(T)) != 0) {
    throw std::runtime_error("Unexpected file size: " + filename);
  }

  std::vector<T> data(size / sizeof(T));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(data.data()), size)) {
    throw std::runtime_error("Failed to read file: " + filename);
  }
  return data;
}
