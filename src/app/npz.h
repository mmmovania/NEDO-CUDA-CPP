// Minimal reader for NumPy .npz files (a zip of .npy arrays).
#pragma once
#include <map>
#include <string>
#include <vector>
namespace nedo {
struct NpyArray {
    std::vector<size_t> shape;
    std::vector<double> f;      // values, for small arrays of any type
    std::vector<float> f32;     // values, when the file stores float32
    std::vector<int> i;         // values, when the file stores integers
    size_t count() const { size_t n = 1; for (size_t s : shape) n *= s; return n; }
    std::vector<float> floats() const;
};
// Loads every array whose name is listed. Missing names are simply absent from the result.
std::map<std::string, NpyArray> loadNpz(const std::string& path, const std::vector<std::string>& names);
}  // namespace nedo
