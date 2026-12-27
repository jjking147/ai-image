#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

class XFeatOnnx {
public:
    explicit XFeatOnnx(const std::string& model_path,
                       int fixed_h = 480,
                       int fixed_w = 640,
                       int max_keypoints = 2000,
                       bool grid_mode = false,
                       float det_thresh = 0.05f);
    ~XFeatOnnx();

    XFeatOnnx(const XFeatOnnx&) = delete;
    XFeatOnnx& operator=(const XFeatOnnx&) = delete;

    bool isValid() const;
    int fixedHeight() const;
    int fixedWidth() const;
    const std::string& modelPath() const;

    // Unified interface shared with future ARM RKNN backend (xfeat_rknn)
    void detectAndCompute(const cv::Mat& img,
                          std::vector<cv::KeyPoint>& keypoints,
                          cv::Mat& descriptors,
                          int max_keypoints_override = -1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
