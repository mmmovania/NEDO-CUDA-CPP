#include "npz.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG        // only the zlib decoder is used
#define STBI_NO_STDIO
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb/stb_image.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace nedo {
namespace {
uint32_t u32(const unsigned char* p) { return p[0] | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24; }
uint32_t u16(const unsigned char* p) { return p[0] | p[1] << 8; }

// Reorders an array whose first index varies fastest.
template <class T>
void toRowMajor(std::vector<T>& v, const std::vector<size_t>& shape) {
    if (v.empty()) return;
    std::vector<T> out(v.size());
    for (size_t k = 0; k < v.size(); k++) {
        size_t rest = k, source = 0, stride = v.size();
        for (size_t d = shape.size(); d-- > 0;) { stride /= shape[d]; source += (rest % shape[d]) * stride; rest /= shape[d]; }
        out[k] = v[source];
    }
    v.swap(out);
}

NpyArray parseNpy(const std::vector<char>& d, const std::string& what) {
    auto bad = [&](const char* why) { return std::runtime_error(what + ": " + why); };
    if (d.size() < 12 || std::memcmp(d.data(), "\x93NUMPY", 6) != 0) throw bad("not a NumPy array");
    const unsigned char* p = reinterpret_cast<const unsigned char*>(d.data());
    size_t start = p[6] == 1 ? 10 : 12, length = p[6] == 1 ? u16(p + 8) : u32(p + 8);
    if (start + length > d.size()) throw bad("truncated header");
    std::string h(d.data() + start, length);
    size_t t = h.find("'descr'"), s = h.find("'shape'");
    if (t == std::string::npos || s == std::string::npos) throw bad("unexpected header");
    t = h.find('\'', t + 7);
    std::string type = h.substr(t + 1, h.find('\'', t + 1) - t - 1);
    const bool columnMajor = h.find("'fortran_order': True") != std::string::npos;
    NpyArray a;
    for (size_t q = h.find('(', s) + 1; q < h.size() && h[q] != ')';) {
        if (h[q] >= '0' && h[q] <= '9') { size_t used = 0; a.shape.push_back(std::stoull(h.substr(q), &used)); q += used; } else q++;
    }
    const size_t n = a.count(), size = type.empty() ? 0 : size_t(type.back() - '0');
    const char* v = d.data() + start + length;
    if (start + length + n * size > d.size()) throw bad("truncated data");
    if (type == "<f4") { a.f32.resize(n); std::memcpy(a.f32.data(), v, n * 4); }
    else if (type == "<f8") { a.f.resize(n); std::memcpy(a.f.data(), v, n * 8); }
    else if (type == "<i4") { a.i.resize(n); std::memcpy(a.i.data(), v, n * 4); }
    else if (type == "<i8") { a.i.resize(n); for (size_t k = 0; k < n; k++) { int64_t x; std::memcpy(&x, v + 8 * k, 8); a.i[k] = static_cast<int>(x); } }
    else throw bad(("unsupported type " + type).c_str());
    if (columnMajor && a.shape.size() > 1) { toRowMajor(a.f, a.shape); toRowMajor(a.f32, a.shape); toRowMajor(a.i, a.shape); }
    return a;
}
}  // namespace

std::vector<float> NpyArray::floats() const {
    if (!f32.empty()) return f32;
    return std::vector<float>(f.begin(), f.end());
}

std::map<std::string, NpyArray> loadNpz(const std::string& path, const std::vector<std::string>& names) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<unsigned char> z(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(z.data()), static_cast<std::streamsize>(z.size()));
    auto bad = [&](const char* why) { return std::runtime_error(path + ": " + why); };
    // The table of contents is at the end of the file.
    if (!in || z.size() < 22) throw bad("not a zip file");
    size_t end = z.size() - 22;
    while (end > 0 && u32(&z[end]) != 0x06054b50) end--;
    if (u32(&z[end]) != 0x06054b50) throw bad("not a zip file");
    size_t entry = u32(&z[end + 16]);
    std::map<std::string, NpyArray> out;
    for (uint32_t k = u16(&z[end + 10]); k > 0; k--) {
        if (entry + 46 > z.size() || u32(&z[entry]) != 0x02014b50) throw bad("damaged zip directory");
        const unsigned char* e = &z[entry];
        const uint32_t method = u16(e + 10), packed = u32(e + 20), size = u32(e + 24), nameLen = u16(e + 28), local = u32(e + 42);
        if (entry + 46 + nameLen > z.size()) throw bad("damaged zip directory");
        std::string name(reinterpret_cast<const char*>(e + 46), nameLen);
        entry += 46 + nameLen + u16(e + 30) + u16(e + 32);
        if (name.size() < 4 || name.substr(name.size() - 4) != ".npy") continue;
        name.resize(name.size() - 4);
        if (std::find(names.begin(), names.end(), name) == names.end()) continue;
        if (size_t(local) + 30 > z.size()) throw bad("damaged zip entry");
        size_t data = local + 30 + u16(&z[local + 26]) + u16(&z[local + 28]);
        if (data + packed > z.size() || packed > 0x7fffffffu || size > 0x7fffffffu) throw bad("damaged zip entry");
        std::vector<char> raw(size);
        const char* src = reinterpret_cast<const char*>(&z[0]) + data;
        if (method == 0) { if (packed != size) throw bad("damaged zip entry"); std::copy(src, src + size, raw.begin()); }
        else if (method != 8 || stbi_zlib_decode_noheader_buffer(raw.data(), int(size), src, int(packed)) != int(size)) throw bad("cannot decompress");
        out[name] = parseNpy(raw, path + "/" + name);
    }
    return out;
}
}  // namespace nedo
