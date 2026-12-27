#include "xfeat_onnx.h"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

cv::Mat read_image_safe(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uchar> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return cv::imdecode(buf, cv::IMREAD_COLOR);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "model/xfeat.onnx";
    int max_kp = 2000;
    bool grid_mode = false;
    std::string img_path;
    std::string out_prefix;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--max-keypoints" && i + 1 < argc) {
            max_kp = std::atoi(argv[++i]);
        } else if (arg == "--grid") {
            grid_mode = true;
        } else if (img_path.empty()) {
            img_path = arg;
        } else if (out_prefix.empty()) {
            out_prefix = arg;
        }
    }

    if (img_path.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " [--model model/xfeat.onnx] [--max-keypoints N] [--grid] <img_path> [out_prefix]\n";
        return 1;
    }

    cv::Mat img = read_image_safe(fs::path(img_path));
    if (img.empty()) {
        std::cerr << "[kpdump] Failed to read image: " << img_path << "\n";
        return 1;
    }

    XFeatOnnx xfeat(model_path, 480, 640, max_kp, grid_mode);
    if (!xfeat.isValid()) {
        std::cerr << "[kpdump] Failed to load XFeat model: " << model_path << "\n";
        return 1;
    }

    std::vector<cv::KeyPoint> kpts;
    cv::Mat desc;
    xfeat.detectAndCompute(img, kpts, desc);

    // Check descriptor L2-norm statistics
    double min_n = 1e9, max_n = 0.0;
    for (int i = 0; i < desc.rows; ++i) {
        double n2 = cv::norm(desc.row(i), cv::NORM_L2);
        min_n = std::min(min_n, n2);
        max_n = std::max(max_n, n2);
    }

    std::cout << "[kpdump] image=" << img_path << " (" << img.cols << "x" << img.rows << ")\n";
    std::cout << "[kpdump] keypoints=" << kpts.size() << ", desc=" << desc.rows << "x" << desc.cols
              << ", desc_L2_norm=[" << std::fixed << std::setprecision(5) << min_n << ", " << max_n << "]\n";

    int preview = std::min(10, static_cast<int>(kpts.size()));
    for (int i = 0; i < preview; ++i) {
        std::cout << "  kp[" << i << "]: x=" << std::setprecision(2) << kpts[i].pt.x
                  << ", y=" << kpts[i].pt.y
                  << ", score=" << std::setprecision(5) << kpts[i].response
                  << ", d0..3=(" << std::setprecision(4)
                  << desc.at<float>(i, 0) << "," << desc.at<float>(i, 1) << ","
                  << desc.at<float>(i, 2) << "," << desc.at<float>(i, 3) << ")\n";
    }

    if (!out_prefix.empty()) {
        fs::path p_kpt(out_prefix + ".kpts.bin");
        fs::path p_desc(out_prefix + ".desc.bin");
        if (p_kpt.has_parent_path()) fs::create_directories(p_kpt.parent_path());

        std::ofstream fk(p_kpt, std::ios::binary);
        int32_t n = static_cast<int32_t>(kpts.size());
        fk.write(reinterpret_cast<const char*>(&n), sizeof(n));
        for (const auto& kp : kpts) {
            float rec[3] = {kp.pt.x, kp.pt.y, kp.response};
            fk.write(reinterpret_cast<const char*>(rec), sizeof(rec));
        }

        std::ofstream fd(p_desc, std::ios::binary);
        int32_t rows = desc.rows, cols = desc.cols;
        fd.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        fd.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        if (rows > 0 && cols > 0) {
            cv::Mat cont = desc.isContinuous() ? desc : desc.clone();
            fd.write(reinterpret_cast<const char*>(cont.ptr<float>(0)),
                     static_cast<std::streamsize>(rows) * cols * sizeof(float));
        }
        std::cout << "[kpdump] Wrote " << p_kpt.string() << " and " << p_desc.string() << "\n";
    }

    return 0;
}
