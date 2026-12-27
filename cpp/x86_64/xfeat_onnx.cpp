#include "xfeat_onnx.h"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

inline float bilinear_sample_1c(const float* data, int H, int W, float y, float x) {
    x = std::clamp(x, 0.0f, static_cast<float>(W - 1));
    y = std::clamp(y, 0.0f, static_cast<float>(H - 1));
    int x0 = static_cast<int>(std::floor(x));
    int y0 = static_cast<int>(std::floor(y));
    int x1 = std::min(x0 + 1, W - 1);
    int y1 = std::min(y0 + 1, H - 1);
    float wx = x - static_cast<float>(x0);
    float wy = y - static_cast<float>(y0);

    float v00 = data[y0 * W + x0];
    float v10 = data[y0 * W + x1];
    float v01 = data[y1 * W + x0];
    float v11 = data[y1 * W + x1];
    return v00 * (1.0f - wx) * (1.0f - wy)
         + v10 * wx * (1.0f - wy)
         + v01 * (1.0f - wx) * wy
         + v11 * wx * wy;
}

}  // namespace

struct XFeatOnnx::Impl {
    std::string model_path;
    int fixed_h = 480;
    int fixed_w = 640;
    int input_channels = 1;
    int max_keypoints = 2000;
    bool grid_mode = false;
    float det_thresh = 0.05f;
    bool valid = false;

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "xfeat_onnx"};
    Ort::SessionOptions session_opts;
    std::unique_ptr<Ort::Session> session;

    std::string input_name;
    std::vector<std::string> output_names;
    int idx_feats = 0;
    int idx_kpts = 1;
    int idx_heat = 2;

    Impl(const std::string& path, int fh, int fw, int max_kp, bool grid, float thresh)
        : model_path(path),
          fixed_h(fh),
          fixed_w(fw),
          max_keypoints(max_kp),
          grid_mode(grid),
          det_thresh(thresh) {
        if (!fs::exists(fs::path(path))) {
            std::cerr << "[XFeatOnnx] Model file not found: " << path << "\n";
            return;
        }
        try {
            session_opts.SetIntraOpNumThreads(4);
            session_opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
            std::wstring wpath = fs::path(path).wstring();
            session = std::make_unique<Ort::Session>(env, wpath.c_str(), session_opts);
#else
            session = std::make_unique<Ort::Session>(env, path.c_str(), session_opts);
#endif

            Ort::AllocatorWithDefaultOptions alloc;
            auto in_name = session->GetInputNameAllocated(0, alloc);
            input_name = in_name.get();

            // Query static input shape from ONNX model to stay synced (Pitfall #9)
            auto in_info = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
            auto in_shape = in_info.GetShape();
            if (in_shape.size() == 4) {
                if (in_shape[1] > 0) input_channels = static_cast<int>(in_shape[1]);
                if (in_shape[2] > 0) fixed_h = static_cast<int>(in_shape[2]);
                if (in_shape[3] > 0) fixed_w = static_cast<int>(in_shape[3]);
            }
            if ((fixed_h % 32) != 0 || (fixed_w % 32) != 0) {
                std::cerr << "[XFeatOnnx] WARNING: fixed_h/fixed_w (" << fixed_h << "x" << fixed_w
                          << ") not divisible by 32!\n";
            }

            size_t num_out = session->GetOutputCount();
            output_names.resize(num_out);
            idx_feats = -1;
            idx_kpts = -1;
            idx_heat = -1;
            for (size_t i = 0; i < num_out; ++i) {
                auto oname = session->GetOutputNameAllocated(i, alloc);
                output_names[i] = oname.get();
                if (output_names[i] == "feats") idx_feats = static_cast<int>(i);
                else if (output_names[i] == "keypoints") idx_kpts = static_cast<int>(i);
                else if (output_names[i] == "heatmap" || output_names[i] == "heatmaps") idx_heat = static_cast<int>(i);
            }
            // Fallback to 0/1/2 order if names don't match
            if (idx_feats < 0) idx_feats = 0;
            if (idx_kpts < 0) idx_kpts = 1;
            if (idx_heat < 0) idx_heat = 2;

            if (num_out < 3) {
                std::cerr << "[XFeatOnnx] Expected 3 outputs (feats, keypoints, heatmap), got " << num_out << "\n";
                return;
            }

            valid = true;
            std::cout << "[XFeatOnnx] Loaded " << path
                      << " (input=[1," << input_channels << "," << fixed_h << "," << fixed_w
                      << "], outputs=[" << output_names[idx_feats] << ","
                      << output_names[idx_kpts] << "," << output_names[idx_heat] << "])\n";
        } catch (const std::exception& e) {
            std::cerr << "[XFeatOnnx] Init failed: " << e.what() << "\n";
            valid = false;
        }
    }
};

XFeatOnnx::XFeatOnnx(const std::string& model_path,
                     int fixed_h,
                     int fixed_w,
                     int max_keypoints,
                     bool grid_mode,
                     float det_thresh)
    : impl_(std::make_unique<Impl>(model_path, fixed_h, fixed_w, max_keypoints, grid_mode, det_thresh)) {}

XFeatOnnx::~XFeatOnnx() = default;

bool XFeatOnnx::isValid() const { return impl_ && impl_->valid; }
int XFeatOnnx::fixedHeight() const { return impl_ ? impl_->fixed_h : 0; }
int XFeatOnnx::fixedWidth() const { return impl_ ? impl_->fixed_w : 0; }
const std::string& XFeatOnnx::modelPath() const { return impl_->model_path; }

void XFeatOnnx::detectAndCompute(const cv::Mat& img,
                                 std::vector<cv::KeyPoint>& keypoints,
                                 cv::Mat& descriptors,
                                 int max_keypoints_override) {
    keypoints.clear();
    descriptors.release();
    if (!isValid() || img.empty()) return;

    const int orig_h = img.rows;
    const int orig_w = img.cols;
    const int fh = impl_->fixed_h;
    const int fw = impl_->fixed_w;
    const int max_kp = (max_keypoints_override > 0) ? max_keypoints_override : impl_->max_keypoints;

    // 1. Grayscale conversion
    cv::Mat gray;
    if (img.channels() == 3) {
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else if (img.channels() == 4) {
        cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
    } else {
        gray = img;
    }

    // 2. Downsample proportionally if long side > 1000 (anti-OOM per P8 spec)
    cv::Mat work = gray;
    int long_side = std::max(work.rows, work.cols);
    if (long_side > 1000) {
        double scale = 1000.0 / static_cast<double>(long_side);
        int nw = std::max(32, static_cast<int>(std::round(work.cols * scale)));
        int nh = std::max(32, static_cast<int>(std::round(work.rows * scale)));
        cv::resize(work, work, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);
    }

    // 3. Resize to fixed_w x fixed_h and normalize to [0, 1]
    cv::Mat resized;
    if (work.rows != fh || work.cols != fw) {
        cv::resize(work, resized, cv::Size(fw, fh), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = work;
    }
    cv::Mat f32;
    resized.convertTo(f32, CV_32F, 1.0 / 255.0);

    const int C_in = impl_->input_channels;
    const size_t plane_sz = static_cast<size_t>(fh) * fw;
    std::vector<float> input_tensor_vals(static_cast<size_t>(C_in) * plane_sz);
    for (int c = 0; c < C_in; ++c) {
        float* dst = input_tensor_vals.data() + static_cast<size_t>(c) * plane_sz;
        for (int y = 0; y < fh; ++y) {
            const float* src = f32.ptr<float>(y);
            std::copy(src, src + fw, dst + static_cast<size_t>(y) * fw);
        }
    }

    std::array<int64_t, 4> in_dims = {1, C_in, fh, fw};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_tensor_vals.data(), input_tensor_vals.size(),
        in_dims.data(), in_dims.size());

    const char* in_names[] = {impl_->input_name.c_str()};
    std::vector<const char*> out_names_c;
    out_names_c.reserve(impl_->output_names.size());
    for (const auto& s : impl_->output_names) out_names_c.push_back(s.c_str());

    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        in_names, &input_tensor, 1,
        out_names_c.data(), out_names_c.size());

    // Extract feats [1, 64, H8, W8], keypoints [1, 65, H8, W8], heatmap [1, 1, H8, W8]
    const auto& t_feats = outputs[impl_->idx_feats];
    const auto& t_kpts = outputs[impl_->idx_kpts];
    const auto& t_heat = outputs[impl_->idx_heat];

    auto f_shape = t_feats.GetTensorTypeAndShapeInfo().GetShape();
    const int F_dim = static_cast<int>(f_shape[1]); // 64
    const int H8 = static_cast<int>(f_shape[2]);
    const int W8 = static_cast<int>(f_shape[3]);

    const float* feats_raw = t_feats.GetTensorData<float>();
    const float* kpts_raw = t_kpts.GetTensorData<float>();
    const float* heat_raw = t_heat.GetTensorData<float>();

    const int grid_area = H8 * W8;

    // 4. L2-normalize dense feature map along channel dimension (matching XFeat F.normalize(M1, dim=1))
    std::vector<float> feats_norm(static_cast<size_t>(F_dim) * grid_area);
    for (int idx = 0; idx < grid_area; ++idx) {
        float sq = 0.0f;
        for (int c = 0; c < F_dim; ++c) {
            float v = feats_raw[static_cast<size_t>(c) * grid_area + idx];
            sq += v * v;
        }
        float inv_n = 1.0f / std::max(std::sqrt(sq), 1e-12f);
        for (int c = 0; c < F_dim; ++c) {
            feats_norm[static_cast<size_t>(c) * grid_area + idx] =
                feats_raw[static_cast<size_t>(c) * grid_area + idx] * inv_n;
        }
    }

    // 5. Decode keypoint logits [1, 65, H8, W8] -> softmax(dim=1)[:, :64] -> [fh, fw] heatmap K1h
    cv::Mat k1h(fh, fw, CV_32FC1, cv::Scalar(0.0f));
    for (int gy = 0; gy < H8; ++gy) {
        for (int gx = 0; gx < W8; ++gx) {
            int gidx = gy * W8 + gx;
            float max_v = -1e30f;
            for (int c = 0; c < 65; ++c) {
                float v = kpts_raw[static_cast<size_t>(c) * grid_area + gidx];
                if (v > max_v) max_v = v;
            }
            float exps[65];
            float sum_e = 0.0f;
            for (int c = 0; c < 65; ++c) {
                float e = std::exp(kpts_raw[static_cast<size_t>(c) * grid_area + gidx] - max_v);
                exps[c] = e;
                sum_e += e;
            }
            float inv_s = 1.0f / std::max(sum_e, 1e-12f);
            for (int c = 0; c < 64; ++c) {
                int py = gy * 8 + (c / 8);
                int px = gx * 8 + (c % 8);
                if (py < fh && px < fw) {
                    k1h.at<float>(py, px) = exps[c] * inv_s;
                }
            }
        }
    }

    // 6. 5x5 NMS on K1h + reliability weighting K1h * bilinear(H1)
    cv::Mat dilated;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::dilate(k1h, dilated, kernel);

    struct Cand {
        int x;
        int y;
        float sx;
        float sy;
        float score;
    };
    const char* no_subpix_env = std::getenv("NO_XFEAT_SUBPIX");
    const bool use_subpix = !(no_subpix_env && std::string(no_subpix_env) == "1");
    std::vector<Cand> cands;
    cands.reserve(8192);

    auto collect_cands = [&](float thresh) {
        cands.clear();
        for (int y = 2; y < fh - 2; ++y) {
            const float* kp = k1h.ptr<float>(y);
            const float* kpu = k1h.ptr<float>(y - 1);
            const float* kpd = k1h.ptr<float>(y + 1);
            const float* dp = dilated.ptr<float>(y);
            for (int x = 2; x < fw - 2; ++x) {
                float v = kp[x];
                if (v > thresh && v >= dp[x]) {
                    float dx = 0.0f;
                    float dy = 0.0f;
                    if (use_subpix) {
                        float denom_x = kp[x - 1] - 2.0f * v + kp[x + 1];
                        if (denom_x < -1e-6f) {
                            dx = std::clamp(0.5f * (kp[x - 1] - kp[x + 1]) / denom_x, -0.5f, 0.5f);
                        }
                        float denom_y = kpu[x] - 2.0f * v + kpd[x];
                        if (denom_y < -1e-6f) {
                            dy = std::clamp(0.5f * (kpu[x] - kpd[x]) / denom_y, -0.5f, 0.5f);
                        }
                    }
                    float sx = static_cast<float>(x) + dx;
                    float sy = static_cast<float>(y) + dy;
                    float hy = (sy + 0.5f) / 8.0f - 0.5f;
                    float hx = (sx + 0.5f) / 8.0f - 0.5f;
                    float h_val = bilinear_sample_1c(heat_raw, H8, W8, hy, hx);
                    float sc = v * h_val;
                    if (sc > 0.0f) {
                        cands.push_back({x, y, sx, sy, sc});
                    }
                }
            }
        }
    };

    collect_cands(impl_->det_thresh);
    if (static_cast<int>(cands.size()) < std::min(200, max_kp / 2)) {
        collect_cands(0.01f);
    }

    // 7. Select top-K (global or 4x4 grid-distributed)
    std::vector<Cand> selected;
    if (!impl_->grid_mode || static_cast<int>(cands.size()) <= max_kp) {
        std::sort(cands.begin(), cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });
        int keep = std::min(max_kp, static_cast<int>(cands.size()));
        selected.assign(cands.begin(), cands.begin() + keep);
    } else {
        constexpr int GX = 4, GY = 4;
        std::vector<std::vector<Cand>> buckets(GX * GY);
        for (const auto& c : cands) {
            int bx = std::min(GX - 1, c.x * GX / fw);
            int by = std::min(GY - 1, c.y * GY / fh);
            buckets[by * GX + bx].push_back(c);
        }
        int per_cell = std::max(1, max_kp / (GX * GY));
        std::vector<Cand> leftovers;
        selected.reserve(max_kp);
        for (auto& b : buckets) {
            std::sort(b.begin(), b.end(),
                      [](const Cand& a, const Cand& c) { return a.score > c.score; });
            int take = std::min(per_cell, static_cast<int>(b.size()));
            selected.insert(selected.end(), b.begin(), b.begin() + take);
            if (take < static_cast<int>(b.size())) {
                leftovers.insert(leftovers.end(), b.begin() + take, b.end());
            }
        }
        if (static_cast<int>(selected.size()) < max_kp && !leftovers.empty()) {
            std::sort(leftovers.begin(), leftovers.end(),
                      [](const Cand& a, const Cand& b) { return a.score > b.score; });
            int rem = std::min(max_kp - static_cast<int>(selected.size()),
                               static_cast<int>(leftovers.size()));
            selected.insert(selected.end(), leftovers.begin(), leftovers.begin() + rem);
        }
    }

    // 8. Bilinear descriptor interpolation at keypoint coords + L2 normalization + rescale to orig coords
    const int n_kp = static_cast<int>(selected.size());
    keypoints.resize(n_kp);
    descriptors.create(n_kp, F_dim, CV_32FC1);

    const float scale_x = static_cast<float>(orig_w) / static_cast<float>(fw);
    const float scale_y = static_cast<float>(orig_h) / static_cast<float>(fh);

    for (int i = 0; i < n_kp; ++i) {
        const auto& c = selected[i];
        float orig_x = use_subpix ? ((c.sx + 0.5f) * scale_x - 0.5f) : (static_cast<float>(c.x) * scale_x);
        float orig_y = use_subpix ? ((c.sy + 0.5f) * scale_y - 0.5f) : (static_cast<float>(c.y) * scale_y);
        keypoints[i] = cv::KeyPoint(
            std::clamp(orig_x, 0.0f, static_cast<float>(orig_w - 1)),
            std::clamp(orig_y, 0.0f, static_cast<float>(orig_h - 1)),
            8.0f, -1.0f, c.score);

        float fy = (c.sy + 0.5f) / 8.0f - 0.5f;
        float fx = (c.sx + 0.5f) / 8.0f - 0.5f;

        float* desc_row = descriptors.ptr<float>(i);
        float sq = 0.0f;
        for (int d = 0; d < F_dim; ++d) {
            const float* plane = feats_norm.data() + static_cast<size_t>(d) * grid_area;
            float v = bilinear_sample_1c(plane, H8, W8, fy, fx);
            desc_row[d] = v;
            sq += v * v;
        }
        float inv_norm = 1.0f / std::max(std::sqrt(sq), 1e-12f);
        for (int d = 0; d < F_dim; ++d) {
            desc_row[d] *= inv_norm;
        }
    }
}
