#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/stitching.hpp>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <img1> <img2> [img3 ...]\n";
        return 1;
    }
    std::vector<cv::Mat> imgs;
    for (int i = 1; i < argc; ++i) {
        cv::Mat img = cv::imread(argv[i]);
        if (img.empty()) {
            std::cerr << "Failed to load: " << argv[i] << "\n";
            return 1;
        }
        imgs.push_back(img);
    }
    cv::Mat pano;
    cv::Ptr<cv::Stitcher> stitcher = cv::Stitcher::create(cv::Stitcher::PANORAMA);
    auto status = stitcher->stitch(imgs, pano);
    if (status != cv::Stitcher::OK) {
        std::cerr << "Stitching failed, error code: " << static_cast<int>(status) << "\n";
        return 1;
    }
    cv::imwrite("simple_panorama.jpg", pano);
    std::cout << "Saved simple_panorama.jpg (" << pano.cols << "x" << pano.rows << ")\n";
    return 0;
}
