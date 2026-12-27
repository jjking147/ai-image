#include "xfeat_onnx.h"

#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <opencv2/stitching/detail/warpers.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Config {
    std::string feature_method = "sift";  // sift | orb | xfeat
    std::string grid_mode = "global";     // global | grid
    int max_keypoints = 2000;
    int adaptive_kp = 0;
    bool no_adaptive_dof = false;
    std::string seam_method = "dijkstra"; // off | greedy | voronoi | dp | dijkstra | gc
    double seam_gate = 17.0;
    std::string warp_mode = "planar";     // planar | cylindrical
    bool multiband = false;
    bool cpu_only = false;
    bool no_rga = false;
    bool no_gpu = false;
    bool no_npu = false;
    int repeat = 1;
    bool profile = false;
    std::vector<std::string> image_paths;
};

void print_usage(const char* prog) {
    std::cerr << "Usage:\n  " << prog
              << " [--xfeat|--sift|--orb] [--global|--grid]\n"
              << "  [--max-keypoints N] [--adaptive-kp N] [--no-adaptive-dof]\n"
              << "  [--seam-method off|greedy|voronoi|dp|dijkstra|gc] [--seam-gate F]\n"
              << "  [--warp planar|cylindrical] [--multiband|--no-multiband]\n"
              << "  [--cpu-only|--no-rga|--no-gpu|--no-npu] [--repeat N] [--profile]\n"
              << "  <img1> <img2> ... <imgN>\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--xfeat") {
            cfg.feature_method = "xfeat";
        } else if (arg == "--sift") {
            cfg.feature_method = "sift";
        } else if (arg == "--orb") {
            cfg.feature_method = "orb";
        } else if (arg == "--global") {
            cfg.grid_mode = "global";
        } else if (arg == "--grid") {
            cfg.grid_mode = "grid";
        } else if (arg == "--max-keypoints" && i + 1 < argc) {
            cfg.max_keypoints = std::atoi(argv[++i]);
        } else if (arg == "--adaptive-kp" && i + 1 < argc) {
            cfg.adaptive_kp = std::atoi(argv[++i]);
        } else if (arg == "--no-adaptive-dof") {
            cfg.no_adaptive_dof = true;
        } else if (arg == "--seam-method" && i + 1 < argc) {
            cfg.seam_method = argv[++i];
        } else if (arg == "--seam-gate" && i + 1 < argc) {
            cfg.seam_gate = std::atof(argv[++i]);
        } else if (arg == "--warp" && i + 1 < argc) {
            cfg.warp_mode = argv[++i];
        } else if (arg == "--multiband") {
            cfg.multiband = true;
        } else if (arg == "--no-multiband") {
            cfg.multiband = false;
        } else if (arg == "--cpu-only") {
            cfg.cpu_only = true;
        } else if (arg == "--no-rga") {
            cfg.no_rga = true;
        } else if (arg == "--no-gpu") {
            cfg.no_gpu = true;
        } else if (arg == "--no-npu") {
            cfg.no_npu = true;
        } else if (arg == "--repeat" && i + 1 < argc) {
            cfg.repeat = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--profile") {
            cfg.profile = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "[ERROR] Unknown option: " << arg << "\n";
            print_usage(argv[0]);
            return false;
        } else {
            cfg.image_paths.push_back(arg);
        }
    }

    if (cfg.image_paths.size() < 2) {
        std::cerr << "[ERROR] Need at least 2 input images, got " << cfg.image_paths.size() << "\n";
        print_usage(argv[0]);
        return false;
    }
    return true;
}

cv::Mat mat_mul_3x3(const cv::Mat& A, const cv::Mat& B) {
    cv::Mat out = cv::Mat::zeros(3, 3, CV_64F);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) {
                s += A.at<double>(r, k) * B.at<double>(k, c);
            }
            out.at<double>(r, c) = s;
        }
    }
    return out;
}

struct PairMatchResult {
    cv::Mat H_src_to_dst;
    std::string dof_model = "fullH";
    int dof = 8;
    int good_matches = 0;
    int inliers = 0;
    double mean_reproj_err = 0.0;
    double err_trans = 0.0;
    double err_sim = 0.0;
    double err_aff = 0.0;
    double err_full = 0.0;
    bool ok = false;
};

double compute_reproj_error(
    const cv::Mat& H,
    const std::vector<cv::Point2f>& src,
    const std::vector<cv::Point2f>& dst)
{
    if (H.empty() || src.empty()) return std::numeric_limits<double>::infinity();
    double sum = 0.0;
    int cnt = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        double x = src[i].x;
        double y = src[i].y;
        double w = H.at<double>(2, 0) * x + H.at<double>(2, 1) * y + H.at<double>(2, 2);
        if (std::abs(w) < 1e-12) return std::numeric_limits<double>::infinity();
        double px = (H.at<double>(0, 0) * x + H.at<double>(0, 1) * y + H.at<double>(0, 2)) / w;
        double py = (H.at<double>(1, 0) * x + H.at<double>(1, 1) * y + H.at<double>(1, 2)) / w;
        double dx = px - dst[i].x;
        double dy = py - dst[i].y;
        sum += std::sqrt(dx * dx + dy * dy);
        ++cnt;
    }
    return (cnt > 0) ? (sum / cnt) : std::numeric_limits<double>::infinity();
}

cv::Mat fit_translation_2dof(
    const std::vector<cv::Point2f>& src,
    const std::vector<cv::Point2f>& dst)
{
    std::vector<double> dxs, dys;
    dxs.reserve(src.size());
    dys.reserve(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        dxs.push_back(static_cast<double>(dst[i].x) - static_cast<double>(src[i].x));
        dys.push_back(static_cast<double>(dst[i].y) - static_cast<double>(src[i].y));
    }
    size_t mid = dxs.size() / 2;
    std::nth_element(dxs.begin(), dxs.begin() + mid, dxs.end());
    std::nth_element(dys.begin(), dys.begin() + mid, dys.end());

    cv::Mat H = cv::Mat::eye(3, 3, CV_64F);
    H.at<double>(0, 2) = dxs[mid];
    H.at<double>(1, 2) = dys[mid];
    return H;
}

cv::Mat fit_similarity_4dof(
    const std::vector<cv::Point2f>& src,
    const std::vector<cv::Point2f>& dst)
{
    const int m = static_cast<int>(src.size());
    cv::Mat A(2 * m, 4, CV_64F);
    cv::Mat b(2 * m, 1, CV_64F);
    for (int i = 0; i < m; ++i) {
        double x = src[i].x;
        double y = src[i].y;
        A.at<double>(2 * i, 0) = x;
        A.at<double>(2 * i, 1) = -y;
        A.at<double>(2 * i, 2) = 1.0;
        A.at<double>(2 * i, 3) = 0.0;
        b.at<double>(2 * i, 0) = dst[i].x;

        A.at<double>(2 * i + 1, 0) = y;
        A.at<double>(2 * i + 1, 1) = x;
        A.at<double>(2 * i + 1, 2) = 0.0;
        A.at<double>(2 * i + 1, 3) = 1.0;
        b.at<double>(2 * i + 1, 0) = dst[i].y;
    }
    cv::Mat p;
    if (!cv::solve(A, b, p, cv::DECOMP_SVD)) return {};
    cv::Mat H = cv::Mat::eye(3, 3, CV_64F);
    H.at<double>(0, 0) = p.at<double>(0, 0);
    H.at<double>(0, 1) = -p.at<double>(1, 0);
    H.at<double>(0, 2) = p.at<double>(2, 0);
    H.at<double>(1, 0) = p.at<double>(1, 0);
    H.at<double>(1, 1) = p.at<double>(0, 0);
    H.at<double>(1, 2) = p.at<double>(3, 0);
    return H;
}

cv::Mat fit_affine_6dof(
    const std::vector<cv::Point2f>& src,
    const std::vector<cv::Point2f>& dst)
{
    const int m = static_cast<int>(src.size());
    cv::Mat A(2 * m, 6, CV_64F, cv::Scalar(0.0));
    cv::Mat b(2 * m, 1, CV_64F);
    for (int i = 0; i < m; ++i) {
        double x = src[i].x;
        double y = src[i].y;
        A.at<double>(2 * i, 0) = x;
        A.at<double>(2 * i, 1) = y;
        A.at<double>(2 * i, 2) = 1.0;
        b.at<double>(2 * i, 0) = dst[i].x;

        A.at<double>(2 * i + 1, 3) = x;
        A.at<double>(2 * i + 1, 4) = y;
        A.at<double>(2 * i + 1, 5) = 1.0;
        b.at<double>(2 * i + 1, 0) = dst[i].y;
    }
    cv::Mat p;
    if (!cv::solve(A, b, p, cv::DECOMP_SVD)) return {};
    cv::Mat H = cv::Mat::eye(3, 3, CV_64F);
    H.at<double>(0, 0) = p.at<double>(0, 0);
    H.at<double>(0, 1) = p.at<double>(1, 0);
    H.at<double>(0, 2) = p.at<double>(2, 0);
    H.at<double>(1, 0) = p.at<double>(3, 0);
    H.at<double>(1, 1) = p.at<double>(4, 0);
    H.at<double>(1, 2) = p.at<double>(5, 0);
    return H;
}

PairMatchResult match_pair(
    const std::vector<cv::KeyPoint>& kp_src,
    const cv::Mat& desc_src,
    const std::vector<cv::KeyPoint>& kp_dst,
    const cv::Mat& desc_dst,
    int norm_type,
    bool adaptive_dof,
    float ratio_thresh = 0.75f,
    double ransac_thresh = 4.0)
{
    PairMatchResult res;
    if (desc_src.empty() || desc_dst.empty() || desc_src.rows < 4 || desc_dst.rows < 4) {
        return res;
    }

    cv::BFMatcher matcher(norm_type);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(desc_src, desc_dst, knn, 2);

    std::vector<cv::Point2f> pts_src;
    std::vector<cv::Point2f> pts_dst;
    pts_src.reserve(knn.size());
    pts_dst.reserve(knn.size());

    for (const auto& m : knn) {
        if (m.size() >= 2 && m[0].distance < ratio_thresh * m[1].distance) {
            pts_src.push_back(kp_src[m[0].queryIdx].pt);
            pts_dst.push_back(kp_dst[m[0].trainIdx].pt);
        }
    }
    res.good_matches = static_cast<int>(pts_src.size());
    if (res.good_matches < 4) {
        return res;
    }

    cv::Mat inlier_mask;
    cv::Mat H = cv::findHomography(pts_src, pts_dst, cv::RANSAC, ransac_thresh, inlier_mask, 2000, 0.995);
    if (H.empty() || inlier_mask.empty()) {
        return res;
    }

    cv::Mat H_full;
    H.convertTo(H_full, CV_64F);
    if (std::abs(H_full.at<double>(2, 2)) > 1e-12) {
        H_full /= H_full.at<double>(2, 2);
    }

    // Extract RANSAC inliers only (raw matches can contain 50~70% outliers)
    std::vector<cv::Point2f> in_src, in_dst;
    in_src.reserve(pts_src.size());
    in_dst.reserve(pts_dst.size());
    for (size_t i = 0; i < pts_src.size(); ++i) {
        if (inlier_mask.at<uchar>(static_cast<int>(i), 0)) {
            in_src.push_back(pts_src[i]);
            in_dst.push_back(pts_dst[i]);
        }
    }

    res.inliers = static_cast<int>(in_src.size());
    if (res.inliers < 4) {
        return res;
    }

    res.err_full = compute_reproj_error(H_full, in_src, in_dst);

    if (!adaptive_dof) {
        res.H_src_to_dst = H_full;
        res.dof_model = "fullH";
        res.dof = 8;
        res.mean_reproj_err = res.err_full;
        res.ok = true;
        return res;
    }

    // P1: Fit translation(2), similarity(4), affine(6) on RANSAC inliers
    cv::Mat H_trans = fit_translation_2dof(in_src, in_dst);
    cv::Mat H_sim = fit_similarity_4dof(in_src, in_dst);
    cv::Mat H_aff = fit_affine_6dof(in_src, in_dst);

    res.err_trans = compute_reproj_error(H_trans, in_src, in_dst);
    res.err_sim = compute_reproj_error(H_sim, in_src, in_dst);
    res.err_aff = compute_reproj_error(H_aff, in_src, in_dst);

    // Pick lowest-DOF constrained model within 2px tolerance of best constrained err
    constexpr double kTieTolPx = 2.0;
    double min_c_err = std::min({res.err_trans, res.err_sim, res.err_aff});

    cv::Mat best_c_H;
    std::string best_c_name;
    int best_c_dof = 2;
    double best_c_err = res.err_trans;

    if (res.err_trans <= min_c_err + kTieTolPx) {
        best_c_H = H_trans;
        best_c_name = "translation";
        best_c_dof = 2;
        best_c_err = res.err_trans;
    } else if (res.err_sim <= min_c_err + kTieTolPx) {
        best_c_H = H_sim;
        best_c_name = "similarity";
        best_c_dof = 4;
        best_c_err = res.err_sim;
    } else {
        best_c_H = H_aff;
        best_c_name = "affine";
        best_c_dof = 6;
        best_c_err = res.err_aff;
    }

    // Keep full H only if it beats best constrained model by BOTH >10% AND >3px
    double gain = best_c_err - res.err_full;
    if (gain > 3.0 && gain > 0.10 * best_c_err) {
        res.H_src_to_dst = H_full;
        res.dof_model = "fullH";
        res.dof = 8;
        res.mean_reproj_err = res.err_full;
    } else {
        res.H_src_to_dst = best_c_H;
        res.dof_model = best_c_name;
        res.dof = best_c_dof;
        res.mean_reproj_err = best_c_err;
    }
    res.ok = true;
    return res;
}

struct OverlapStats {
    int pixels = 0;
    double mean_abs_diff = 0.0;
    double edge_err = 0.0;
    double edge_p99 = 0.0;
};

OverlapStats compute_overlap_stats(
    const cv::Mat& img_a, const cv::Mat& mask_a,
    const cv::Mat& img_b, const cv::Mat& mask_b)
{
    OverlapStats st;
    cv::Mat overlap;
    cv::bitwise_and(mask_a, mask_b, overlap);
    st.pixels = cv::countNonZero(overlap);
    if (st.pixels == 0) {
        return st;
    }

    cv::Rect bbox = cv::boundingRect(overlap);
    cv::Mat a_roi = img_a(bbox);
    cv::Mat b_roi = img_b(bbox);
    cv::Mat ov_roi = overlap(bbox);

    cv::Mat ga, gb;
    cv::cvtColor(a_roi, ga, cv::COLOR_BGR2GRAY);
    cv::cvtColor(b_roi, gb, cv::COLOR_BGR2GRAY);

    cv::Mat diff;
    cv::absdiff(ga, gb, diff);
    st.mean_abs_diff = cv::mean(diff, ov_roi)[0];

    cv::Mat gx, gy, gmag;
    cv::Sobel(ga, gx, CV_32F, 1, 0, 3);
    cv::Sobel(ga, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gmag);

    cv::Mat edge_mask;
    cv::compare(gmag, 30.0, edge_mask, cv::CMP_GT);
    cv::Mat ov_edge;
    cv::bitwise_and(ov_roi, edge_mask, ov_edge);

    std::vector<uchar> edge_diffs;
    edge_diffs.reserve(static_cast<size_t>(cv::countNonZero(ov_edge)));
    double edge_sum = 0.0;
    for (int y = 0; y < diff.rows; ++y) {
        const uchar* dp = diff.ptr<uchar>(y);
        const uchar* mp = ov_edge.ptr<uchar>(y);
        for (int x = 0; x < diff.cols; ++x) {
            if (mp[x]) {
                edge_diffs.push_back(dp[x]);
                edge_sum += dp[x];
            }
        }
    }
    if (!edge_diffs.empty()) {
        st.edge_err = edge_sum / static_cast<double>(edge_diffs.size());
        std::sort(edge_diffs.begin(), edge_diffs.end());
        size_t idx = std::min(edge_diffs.size() - 1,
                              static_cast<size_t>(std::floor(0.99 * static_cast<double>(edge_diffs.size()))));
        st.edge_p99 = static_cast<double>(edge_diffs[idx]);
    }
    return st;
}

fs::path path_from_cli(const std::string& s) {
#ifdef _WIN32
    auto to_wide = [](const std::string& str, UINT cp, DWORD flags) -> std::wstring {
        if (str.empty()) return {};
        int len = MultiByteToWideChar(cp, flags, str.data(), static_cast<int>(str.size()), nullptr, 0);
        if (len <= 0) return {};
        std::wstring ws(static_cast<size_t>(len), L'\0');
        MultiByteToWideChar(cp, flags, str.data(), static_cast<int>(str.size()), &ws[0], len);
        return ws;
    };
    std::wstring w = to_wide(s, CP_UTF8, MB_ERR_INVALID_CHARS);
    if (w.empty() && !s.empty()) {
        w = to_wide(s, CP_ACP, 0);
    }
    return fs::path(w);
#else
    return fs::path(s);
#endif
}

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

bool write_image_safe(const fs::path& p, const cv::Mat& img) {
    std::string ext = p.extension().string();
    std::vector<uchar> buf;
    if (!cv::imencode(ext, img, buf)) return false;
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return ofs.good();
}

bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && std::string(v) == "1");
}

struct PhaseRefineResult {
    bool attempted = false;
    bool applied = false;
    double dx = 0.0;
    double dy = 0.0;
    double err_before = 0.0;
    double err_after = 0.0;
    double p99_before = 0.0;
    double p99_after = 0.0;
    std::string reason;
};

void compute_gray_edge_err(
    const cv::Mat& gray_a,
    const cv::Mat& gray_b,
    const cv::Mat& mask,
    double& out_mean,
    double& out_p99)
{
    out_mean = 1e9;
    out_p99 = 1e9;
    if (cv::countNonZero(mask) < 64) return;

    cv::Mat gx, gy, gmag;
    cv::Sobel(gray_b, gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray_b, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gmag);

    cv::Mat edge_mask;
    cv::compare(gmag, 30.0, edge_mask, cv::CMP_GT);
    cv::Mat ov_edge;
    cv::bitwise_and(mask, edge_mask, ov_edge);

    cv::Mat diff;
    cv::absdiff(gray_a, gray_b, diff);

    std::vector<uchar> vals;
    vals.reserve(static_cast<size_t>(cv::countNonZero(ov_edge)));
    double sum = 0.0;
    for (int y = 0; y < diff.rows; ++y) {
        const uchar* dp = diff.ptr<uchar>(y);
        const uchar* mp = ov_edge.ptr<uchar>(y);
        for (int x = 0; x < diff.cols; ++x) {
            if (mp[x]) {
                vals.push_back(dp[x]);
                sum += dp[x];
            }
        }
    }
    if (vals.empty()) return;
    out_mean = sum / static_cast<double>(vals.size());
    std::sort(vals.begin(), vals.end());
    size_t idx = std::min(vals.size() - 1,
                          static_cast<size_t>(std::floor(0.99 * static_cast<double>(vals.size()))));
    out_p99 = static_cast<double>(vals[idx]);
}

PhaseRefineResult refine_homography_phase(
    cv::Mat& H_src_to_dst,
    const cv::Mat& src_gray,
    const cv::Mat& dst_gray)
{
    PhaseRefineResult pr;
    const double a = H_src_to_dst.at<double>(0, 0);
    const double b = H_src_to_dst.at<double>(0, 1);
    const double c = H_src_to_dst.at<double>(1, 0);
    const double d = H_src_to_dst.at<double>(1, 1);
    const double p0 = H_src_to_dst.at<double>(2, 0);
    const double p1 = H_src_to_dst.at<double>(2, 1);

    // P2 guard: only rigid-translation-like H
    if (!(std::abs(b) < 0.02 && std::abs(c) < 0.02 && std::abs(a - d) < 0.04
          && a > 0.5 && a < 1.5 && d > 0.5 && d < 1.5
          && std::abs(p0) < 1e-4 && std::abs(p1) < 1e-4)) {
        pr.reason = "non-rigid-translation";
        return pr;
    }

    pr.attempted = true;
    const cv::Size dst_sz = dst_gray.size();
    cv::Mat ones(src_gray.rows, src_gray.cols, CV_8UC1, cv::Scalar(255));

    auto eval_H = [&](const cv::Mat& H_cand, cv::Mat& warped_out, cv::Mat& mask_out,
                      double& edge_err, double& edge_p99) {
        cv::warpPerspective(src_gray, warped_out, H_cand, dst_sz,
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
        cv::warpPerspective(ones, mask_out, H_cand, dst_sz,
                            cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
        // Erode 4px to exclude warp border artifacts
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9));
        cv::erode(mask_out, mask_out, k);
        compute_gray_edge_err(warped_out, dst_gray, mask_out, edge_err, edge_p99);
    };

    cv::Mat warped0, mask0;
    eval_H(H_src_to_dst, warped0, mask0, pr.err_before, pr.p99_before);
    pr.err_after = pr.err_before;
    pr.p99_after = pr.p99_before;

    cv::Rect bbox = cv::boundingRect(mask0);
    if (bbox.width < 32 || bbox.height < 32) {
        pr.reason = "overlap-too-small";
        return pr;
    }

    cv::Mat patch_src, patch_dst;
    warped0(bbox).convertTo(patch_src, CV_64F);
    dst_gray(bbox).convertTo(patch_dst, CV_64F);

    cv::Mat hann;
    cv::createHanningWindow(hann, bbox.size(), CV_64F);
    double response = 0.0;
    cv::Point2d shift = cv::phaseCorrelate(patch_src, patch_dst, hann, &response);

    // Clamp displacement to +-6px
    double sx = std::clamp(shift.x, -6.0, 6.0);
    double sy = std::clamp(shift.y, -6.0, 6.0);
    if (std::abs(sx) < 1e-3 && std::abs(sy) < 1e-3) {
        pr.reason = "zero-shift";
        return pr;
    }

    // Try both +shift and -shift; accept only if edge_err strictly decreases
    cv::Mat H_plus = H_src_to_dst.clone();
    H_plus.at<double>(0, 2) += sx;
    H_plus.at<double>(1, 2) += sy;

    cv::Mat H_minus = H_src_to_dst.clone();
    H_minus.at<double>(0, 2) -= sx;
    H_minus.at<double>(1, 2) -= sy;

    cv::Mat wp, mp, wm, mm;
    double err_p = 1e9, p99_p = 1e9;
    double err_m = 1e9, p99_m = 1e9;
    eval_H(H_plus, wp, mp, err_p, p99_p);
    eval_H(H_minus, wm, mm, err_m, p99_m);

    if (err_p < pr.err_before && err_p <= err_m) {
        H_src_to_dst = H_plus;
        pr.applied = true;
        pr.dx = sx;
        pr.dy = sy;
        pr.err_after = err_p;
        pr.p99_after = p99_p;
        pr.reason = "applied(+)";
    } else if (err_m < pr.err_before) {
        H_src_to_dst = H_minus;
        pr.applied = true;
        pr.dx = -sx;
        pr.dy = -sy;
        pr.err_after = err_m;
        pr.p99_after = p99_m;
        pr.reason = "applied(-)";
    } else {
        pr.reason = "no-improvement";
    }
    return pr;
}

struct GaugeFixResult {
    bool applied = false;
    double geom_scale = 1.0;
    double applied_scale = 1.0;
    double pca_angle_deg = 0.0;
    double applied_rot_deg = 0.0;
};

GaugeFixResult apply_gauge_fixing(
    std::vector<cv::Mat>& H_to_ref,
    const std::vector<cv::Mat>& images)
{
    GaugeFixResult gf;
    const int n = static_cast<int>(H_to_ref.size());
    if (n < 2) return gf;

    // 1. Geometric mean of linear scales sqrt(|det(H[0:2,0:2])|)
    double log_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double h22 = H_to_ref[i].at<double>(2, 2);
        if (std::abs(h22) > 1e-12) {
            H_to_ref[i] /= h22;
        }
        double det = H_to_ref[i].at<double>(0, 0) * H_to_ref[i].at<double>(1, 1)
                   - H_to_ref[i].at<double>(0, 1) * H_to_ref[i].at<double>(1, 0);
        double s = std::sqrt(std::max(1e-12, std::abs(det)));
        log_sum += std::log(s);
    }
    gf.geom_scale = std::exp(log_sum / static_cast<double>(n));
    gf.applied_scale = 1.0 / gf.geom_scale;

    cv::Mat S_mat = cv::Mat::eye(3, 3, CV_64F);
    S_mat.at<double>(0, 0) = gf.applied_scale;
    S_mat.at<double>(1, 1) = gf.applied_scale;

    // 2. Collect all warped corners (after S_mat) and run PCA for principal axis
    std::vector<cv::Point2d> all_pts;
    all_pts.reserve(static_cast<size_t>(n) * 4);
    for (int i = 0; i < n; ++i) {
        cv::Mat Hs = mat_mul_3x3(S_mat, H_to_ref[i]);
        std::vector<cv::Point2f> corners = {
            cv::Point2f(0.0f, 0.0f),
            cv::Point2f(static_cast<float>(images[i].cols), 0.0f),
            cv::Point2f(static_cast<float>(images[i].cols), static_cast<float>(images[i].rows)),
            cv::Point2f(0.0f, static_cast<float>(images[i].rows))
        };
        std::vector<cv::Point2f> wc;
        cv::perspectiveTransform(corners, wc, Hs);
        for (const auto& p : wc) {
            if (std::isfinite(p.x) && std::isfinite(p.y)) {
                all_pts.emplace_back(p.x, p.y);
            }
        }
    }

    double cx = 0.0, cy = 0.0;
    for (const auto& p : all_pts) {
        cx += p.x;
        cy += p.y;
    }
    cx /= static_cast<double>(all_pts.size());
    cy /= static_cast<double>(all_pts.size());

    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (const auto& p : all_pts) {
        double dx = p.x - cx;
        double dy = p.y - cy;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    double theta_rad = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
    gf.pca_angle_deg = theta_rad * 180.0 / CV_PI;

    // Level relative to the NEAREST cardinal axis (0 deg horizontal OR +-90 deg vertical)
    // so vertical/portrait scans (e.g. pca_tilt ~ 87 deg) straighten by +3 deg instead of twisting -45 deg!
    double tilt_from_axis = gf.pca_angle_deg;
    if (tilt_from_axis > 45.0) {
        tilt_from_axis -= 90.0;
    } else if (tilt_from_axis < -45.0) {
        tilt_from_axis += 90.0;
    }
    gf.applied_rot_deg = std::clamp(-tilt_from_axis, -45.0, 45.0);
    double rot_rad = gf.applied_rot_deg * CV_PI / 180.0;
    double ca = std::cos(rot_rad);
    double sa = std::sin(rot_rad);

    cv::Mat T_neg = cv::Mat::eye(3, 3, CV_64F);
    T_neg.at<double>(0, 2) = -cx;
    T_neg.at<double>(1, 2) = -cy;

    cv::Mat R = cv::Mat::eye(3, 3, CV_64F);
    R.at<double>(0, 0) = ca;
    R.at<double>(0, 1) = -sa;
    R.at<double>(1, 0) = sa;
    R.at<double>(1, 1) = ca;

    cv::Mat T_pos = cv::Mat::eye(3, 3, CV_64F);
    T_pos.at<double>(0, 2) = cx;
    T_pos.at<double>(1, 2) = cy;

    // Single global left-multiplier M = T_pos * R * T_neg * S_mat (preserves all relative H!)
    cv::Mat M = mat_mul_3x3(T_pos, mat_mul_3x3(R, mat_mul_3x3(T_neg, S_mat)));
    for (int i = 0; i < n; ++i) {
        H_to_ref[i] = mat_mul_3x3(M, H_to_ref[i]);
        if (std::abs(H_to_ref[i].at<double>(2, 2)) > 1e-12) {
            H_to_ref[i] /= H_to_ref[i].at<double>(2, 2);
        }
    }
    gf.applied = true;
    return gf;
}

double mean_gray_masked(const cv::Mat& bgr, const cv::Mat& mask) {
    cv::Rect bbox = cv::boundingRect(mask);
    if (bbox.empty()) return 0.0;
    cv::Mat g;
    cv::cvtColor(bgr(bbox), g, cv::COLOR_BGR2GRAY);
    return cv::mean(g, mask(bbox))[0];
}

std::vector<double> compute_exposure_offsets(
    const std::vector<cv::Mat>& warped_imgs,
    const std::vector<cv::Mat>& warped_masks,
    int ref_idx)
{
    const int n = static_cast<int>(warped_imgs.size());
    std::vector<double> offsets(n, 0.0);
    std::cout << "[P4] img " << ref_idx << ": offset=+0.00 [ref anchor]\n";

    auto solve_one = [&](int i, int nb) {
        cv::Mat ov_ref;
        cv::bitwise_and(warped_masks[i], warped_masks[ref_idx], ov_ref);
        int cnt_ref = cv::countNonZero(ov_ref);
        if (cnt_ref >= 500) {
            double m_ref = mean_gray_masked(warped_imgs[ref_idx], ov_ref);
            double m_i = mean_gray_masked(warped_imgs[i], ov_ref);
            offsets[i] = m_ref - m_i;
            std::cout << "[P4] img " << i << ": offset=" << std::showpos << std::fixed << std::setprecision(2)
                      << offsets[i] << std::noshowpos
                      << " [overlap-region vs ref] (ov_px=" << cnt_ref << ")\n";
            return;
        }

        cv::Mat ov_nb;
        cv::bitwise_and(warped_masks[i], warped_masks[nb], ov_nb);
        int cnt_nb = cv::countNonZero(ov_nb);
        if (cnt_nb >= 500) {
            double m_nb = mean_gray_masked(warped_imgs[nb], ov_nb);
            double m_i = mean_gray_masked(warped_imgs[i], ov_nb);
            double delta = m_nb - m_i;
            offsets[i] = offsets[nb] + delta;
            std::cout << "[P4] img " << i << ": offset=" << std::showpos << std::fixed << std::setprecision(2)
                      << offsets[i] << std::noshowpos
                      << " [chained via neighbor " << nb << "] (ov_px=" << cnt_nb
                      << ", delta=" << std::showpos << delta << std::noshowpos << ")\n";
            return;
        }

        double m_ref = mean_gray_masked(warped_imgs[ref_idx], warped_masks[ref_idx]);
        double m_i = mean_gray_masked(warped_imgs[i], warped_masks[i]);
        offsets[i] = m_ref - m_i;
        std::cout << "[P4] img " << i << ": offset=" << std::showpos << std::fixed << std::setprecision(2)
                  << offsets[i] << std::noshowpos
                  << " [FALLBACK whole-image mean]\n";
    };

    for (int i = ref_idx - 1; i >= 0; --i) {
        solve_one(i, i + 1);
    }
    for (int i = ref_idx + 1; i < n; ++i) {
        solve_one(i, i - 1);
    }
    return offsets;
}

void apply_exposure_offset_inplace(cv::Mat& img, const cv::Mat& mask, double offset) {
    if (std::abs(offset) < 1e-4) return;
    for (int y = 0; y < img.rows; ++y) {
        const uchar* mp = mask.ptr<uchar>(y);
        cv::Vec3b* px = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; ++x) {
            if (mp[x]) {
                px[x][0] = cv::saturate_cast<uchar>(static_cast<double>(px[x][0]) + offset);
                px[x][1] = cv::saturate_cast<uchar>(static_cast<double>(px[x][1]) + offset);
                px[x][2] = cv::saturate_cast<uchar>(static_cast<double>(px[x][2]) + offset);
            }
        }
    }
}

struct SeamCutInfo {
    int left_idx = -1;
    int right_idx = -1;
    cv::Rect ov_bbox;
    std::vector<int> seam_x;       // canvas x per row in ov_bbox (or -1 if no overlap on row)
    std::vector<double> feather_w; // adaptive FEATHER(y) per row in ov_bbox
    double pair_mean_diff = 0.0;
};

struct SeamJumpStats {
    int rows = 0;
    double mean = 0.0;
    double median = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
    double max_val = 0.0;
};

double mask_center_x(const cv::Mat& mask) {
    cv::Rect r = cv::boundingRect(mask);
    return r.x + r.width * 0.5;
}

std::vector<int> find_seam_voronoi(const cv::Mat& ov_roi) {
    const int H = ov_roi.rows, W = ov_roi.cols;
    std::vector<int> sx(H, -1);
    for (int y = 0; y < H; ++y) {
        const uchar* mp = ov_roi.ptr<uchar>(y);
        int x0 = -1, x1 = -1;
        for (int x = 0; x < W; ++x) {
            if (mp[x]) {
                if (x0 < 0) x0 = x;
                x1 = x;
            }
        }
        if (x0 >= 0) sx[y] = (x0 + x1) / 2;
    }
    return sx;
}

std::vector<int> find_seam_greedy(const cv::Mat& cost_roi, const cv::Mat& ov_roi) {
    const int H = ov_roi.rows, W = ov_roi.cols;
    std::vector<int> sx(H, -1);
    int cur = -1;
    for (int y = 0; y < H; ++y) {
        const uchar* mp = ov_roi.ptr<uchar>(y);
        const float* cp = cost_roi.ptr<float>(y);
        if (cur < 0) {
            float best = 1e30f;
            for (int x = 0; x < W; ++x) {
                if (mp[x] && cp[x] < best) {
                    best = cp[x];
                    cur = x;
                }
            }
        } else {
            float best = 1e30f;
            int best_x = -1;
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = cur + dx;
                if (nx >= 0 && nx < W && mp[nx] && cp[nx] < best) {
                    best = cp[nx];
                    best_x = nx;
                }
            }
            if (best_x < 0) {
                for (int x = 0; x < W; ++x) {
                    if (mp[x] && cp[x] < best) {
                        best = cp[x];
                        best_x = x;
                    }
                }
            }
            cur = best_x;
        }
        sx[y] = cur;
    }
    return sx;
}

std::vector<int> find_seam_dp(const cv::Mat& cost_roi, const cv::Mat& ov_roi) {
    const int H = ov_roi.rows, W = ov_roi.cols;
    const float INF = 1e25f;
    std::vector<float> dp(static_cast<size_t>(H) * W, INF);
    std::vector<int> parent(static_cast<size_t>(H) * W, -1);

    int first_row = -1, last_row = -1;
    for (int y = 0; y < H; ++y) {
        if (cv::countNonZero(ov_roi.row(y)) > 0) {
            if (first_row < 0) first_row = y;
            last_row = y;
        }
    }
    if (first_row < 0) return std::vector<int>(H, -1);

    for (int x = 0; x < W; ++x) {
        if (ov_roi.at<uchar>(first_row, x)) {
            dp[static_cast<size_t>(first_row) * W + x] = cost_roi.at<float>(first_row, x);
        }
    }
    for (int y = first_row + 1; y <= last_row; ++y) {
        const uchar* mp = ov_roi.ptr<uchar>(y);
        const float* cp = cost_roi.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            if (!mp[x]) continue;
            float best = INF;
            int best_px = -1;
            for (int dx = -1; dx <= 1; ++dx) {
                int px = x + dx;
                if (px >= 0 && px < W) {
                    float v = dp[static_cast<size_t>(y - 1) * W + px];
                    if (v < best) {
                        best = v;
                        best_px = px;
                    }
                }
            }
            if (best < INF * 0.5f) {
                dp[static_cast<size_t>(y) * W + x] = best + cp[x];
                parent[static_cast<size_t>(y) * W + x] = best_px;
            } else {
                // Disconnected overlap strip: restart cost
                dp[static_cast<size_t>(y) * W + x] = cp[x];
                parent[static_cast<size_t>(y) * W + x] = -1;
            }
        }
    }

    int best_x = -1;
    float best_cost = INF;
    for (int x = 0; x < W; ++x) {
        float v = dp[static_cast<size_t>(last_row) * W + x];
        if (v < best_cost) {
            best_cost = v;
            best_x = x;
        }
    }
    std::vector<int> sx(H, -1);
    int cur = best_x;
    for (int y = last_row; y >= first_row && cur >= 0; --y) {
        sx[y] = cur;
        cur = parent[static_cast<size_t>(y) * W + cur];
    }
    return sx;
}

std::vector<int> find_seam_dijkstra(const cv::Mat& cost_roi, const cv::Mat& ov_roi) {
    const int H = ov_roi.rows, W = ov_roi.cols;
    // Multi-scale acceleration for high-resolution overlaps (e.g., 10MP 2200x2590 = 5.7M px)
    constexpr int64_t kMaxFullResPx = 300000;
    if (static_cast<int64_t>(H) * W > kMaxFullResPx) {
        const double ds = std::sqrt(240000.0 / (static_cast<double>(H) * static_cast<double>(W)));
        const int dw = std::max(32, static_cast<int>(std::round(W * ds)));
        const int dh = std::max(32, static_cast<int>(std::round(H * ds)));
        cv::Mat cost_s, ov_s;
        cv::resize(cost_roi, cost_s, cv::Size(dw, dh), 0, 0, cv::INTER_AREA);
        cv::resize(ov_roi, ov_s, cv::Size(dw, dh), 0, 0, cv::INTER_NEAREST);
        std::vector<int> sx_s = find_seam_dijkstra(cost_s, ov_s);

        std::vector<int> sx_full(H, -1);
        const double scale_x = static_cast<double>(W) / static_cast<double>(dw);
        const double scale_y = static_cast<double>(dh) / static_cast<double>(H);
        for (int y = 0; y < H; ++y) {
            const uchar* op = ov_roi.ptr<uchar>(y);
            double sy = (y + 0.5) * scale_y - 0.5;
            int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, dh - 1);
            int y1 = std::min(dh - 1, y0 + 1);
            double fy = std::clamp(sy - y0, 0.0, 1.0);
            int x_est = -1;
            if (sx_s[y0] >= 0 && sx_s[y1] >= 0) {
                double xs = (1.0 - fy) * sx_s[y0] + fy * sx_s[y1];
                x_est = std::clamp(static_cast<int>(std::round((xs + 0.5) * scale_x - 0.5)), 0, W - 1);
            } else if (sx_s[y0] >= 0) {
                x_est = std::clamp(static_cast<int>(std::round((sx_s[y0] + 0.5) * scale_x - 0.5)), 0, W - 1);
            } else if (sx_s[y1] >= 0) {
                x_est = std::clamp(static_cast<int>(std::round((sx_s[y1] + 0.5) * scale_x - 0.5)), 0, W - 1);
            }
            if (x_est >= 0 && op[x_est]) {
                sx_full[y] = x_est;
            } else if (x_est >= 0) {
                // Snap to nearest valid pixel on this row
                int best_x = -1, best_d = W + 1;
                for (int x = 0; x < W; ++x) {
                    if (op[x]) {
                        int d = std::abs(x - x_est);
                        if (d < best_d) { best_d = d; best_x = x; }
                    }
                }
                sx_full[y] = best_x;
            }
        }
        return sx_full;
    }

    const float INF = 1e25f;
    const size_t N = static_cast<size_t>(H) * W;

    int first_row = -1, last_row = -1;
    for (int y = 0; y < H; ++y) {
        if (cv::countNonZero(ov_roi.row(y)) > 0) {
            if (first_row < 0) first_row = y;
            last_row = y;
        }
    }
    if (first_row < 0) return std::vector<int>(H, -1);

    std::vector<float> dist(N, INF);
    std::vector<int> prev_node(N, -1);

    using PQItem = std::pair<float, int>;
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

    for (int x = 0; x < W; ++x) {
        if (ov_roi.at<uchar>(first_row, x)) {
            int id = first_row * W + x;
            dist[id] = cost_roi.at<float>(first_row, x);
            pq.push({dist[id], id});
        }
    }

    // 5-neighbor downward + lateral transitions (prevents upward loops, allows arbitrary horizontal detours)
    const int dxs[5] = {-1, 1, -1, 0, 1};
    const int dys[5] = { 0, 0,  1, 1, 1};
    const float step_w[5] = {1.0f, 1.0f, 1.414f, 1.0f, 1.414f};

    int goal_id = -1;
    while (!pq.empty()) {
        auto [d, u] = pq.top();
        pq.pop();
        if (d > dist[u]) continue;
        int uy = u / W;
        int ux = u % W;
        if (uy == last_row) {
            goal_id = u;
            break;
        }
        for (int k = 0; k < 5; ++k) {
            int ny = uy + dys[k];
            int nx = ux + dxs[k];
            if (ny < first_row || ny > last_row || nx < 0 || nx >= W) continue;
            if (!ov_roi.at<uchar>(ny, nx)) continue;
            float w = (cost_roi.at<float>(ny, nx) + 0.1f) * step_w[k];
            float nd = d + w;
            int v = ny * W + nx;
            if (nd < dist[v]) {
                dist[v] = nd;
                prev_node[v] = u;
                pq.push({nd, v});
            }
        }
    }

    if (goal_id < 0) {
        return find_seam_dp(cost_roi, ov_roi);
    }

    // Extract single x per row along optimal path
    std::vector<int> sx(H, -1);
    for (int cur = goal_id; cur >= 0; cur = prev_node[cur]) {
        int y = cur / W;
        int x = cur % W;
        if (sx[y] < 0) sx[y] = x;
    }
    return sx;
}

SeamJumpStats evaluate_cross_seam_jump(const cv::Mat& pano, const SeamCutInfo& sc, int half_win = 10) {
    SeamJumpStats st;
    if (sc.seam_x.empty()) return st;
    cv::Mat gray;
    cv::cvtColor(pano, gray, cv::COLOR_BGR2GRAY);

    std::vector<double> jumps;
    jumps.reserve(sc.seam_x.size());
    for (int ry = 0; ry < sc.ov_bbox.height; ++ry) {
        int sx = sc.seam_x[ry];
        int cy = sc.ov_bbox.y + ry;
        if (sx < 0 || cy < 0 || cy >= gray.rows) continue;
        int lx0 = std::max(0, sx - half_win);
        int lx1 = std::max(0, sx - 1);
        int rx0 = std::min(gray.cols - 1, sx + 1);
        int rx1 = std::min(gray.cols - 1, sx + half_win);
        if (lx1 <= lx0 || rx1 <= rx0) continue;

        const uchar* gp = gray.ptr<uchar>(cy);
        double lsum = 0.0, rsum = 0.0;
        int lcnt = 0, rcnt = 0;
        for (int x = lx0; x <= lx1; ++x) { lsum += gp[x]; ++lcnt; }
        for (int x = rx0; x <= rx1; ++x) { rsum += gp[x]; ++rcnt; }
        if (lcnt > 0 && rcnt > 0) {
            jumps.push_back(std::abs(lsum / lcnt - rsum / rcnt));
        }
    }

    if (jumps.empty()) return st;
    std::sort(jumps.begin(), jumps.end());
    st.rows = static_cast<int>(jumps.size());
    st.mean = std::accumulate(jumps.begin(), jumps.end(), 0.0) / static_cast<double>(jumps.size());
    st.median = jumps[jumps.size() / 2];
    st.p90 = jumps[std::min(jumps.size() - 1, static_cast<size_t>(0.90 * jumps.size()))];
    st.p99 = jumps[std::min(jumps.size() - 1, static_cast<size_t>(0.99 * jumps.size()))];
    st.max_val = jumps.back();
    return st;
}

struct PoissonRoiResult {
    cv::Rect roi;
    cv::Mat gain_f32;  // CV_32FC3 additive gain (solved - dst) for steady-state replay (P11)
    double vs_seamless_mean = -1.0;
    double vs_seamless_max = -1.0;
    bool applied = false;
};

PoissonRoiResult solve_poisson_roi_dirichlet(
    cv::Mat& panorama,
    const cv::Mat& src_full,
    const cv::Mat& mask_full,
    const cv::Rect& seam_bbox,
    bool verify_against_seamless,
    const SeamCutInfo* seam_ribbon = nullptr)
{
    PoissonRoiResult res;
    const int W_all = panorama.cols;
    const int H_all = panorama.rows;

    // Expand seam bbox by +-60px as ROI
    int rx0 = std::max(0, seam_bbox.x - 60);
    int ry0 = std::max(0, seam_bbox.y - 60);
    int rx1 = std::min(W_all, seam_bbox.x + seam_bbox.width + 60);
    int ry1 = std::min(H_all, seam_bbox.y + seam_bbox.height + 60);
    cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
    if (roi.width < 5 || roi.height < 5) return res;

    cv::Mat dst_roi = panorama(roi).clone();
    cv::Mat src_roi = src_full(roi).clone();
    cv::Mat m_roi = mask_full(roi).clone();

    const int H = roi.height;
    const int W = roi.width;

    // For very wide winding seams on 10MP panoramas, restrict solve mask to a +-60px ribbon along the seam
    // so Dirichlet boundary stays tight and SOR stays sub-100ms.
    if (seam_ribbon && static_cast<int64_t>(H) * W > 500000) {
        cv::Mat ribbon = cv::Mat::zeros(H, W, CV_8UC1);
        for (int y = 0; y < H; ++y) {
            int cy = roi.y + y;
            int ry = cy - seam_ribbon->ov_bbox.y;
            if (ry < 0 || ry >= seam_ribbon->ov_bbox.height) continue;
            int sx_c = seam_ribbon->seam_x[ry];
            if (sx_c < 0) continue;
            int lx0 = std::max(0, sx_c - 60 - roi.x);
            int lx1 = std::min(W - 1, sx_c + 60 - roi.x);
            if (lx0 <= lx1) {
                uchar* rp = ribbon.ptr<uchar>(y);
                for (int x = lx0; x <= lx1; ++x) rp[x] = 255;
            }
        }
        cv::bitwise_and(m_roi, ribbon, m_roi);
    }

    // Enforce ROI border pinned to dst (Dirichlet boundary)
    m_roi.row(0).setTo(0);
    m_roi.row(H - 1).setTo(0);
    m_roi.col(0).setTo(0);
    m_roi.col(W - 1).setTo(0);

    // Strict interior mask: inside m_roi, not on ROI border, and ALL 4 neighbors inside m_roi
    cv::Mat interior = cv::Mat::zeros(H, W, CV_8UC1);
    std::vector<int> row_xmin(H, W);
    std::vector<int> row_xmax(H, -1);
    int interior_cnt = 0;
    for (int y = 1; y < H - 1; ++y) {
        const uchar* mp = m_roi.ptr<uchar>(y);
        const uchar* mu = m_roi.ptr<uchar>(y - 1);
        const uchar* md = m_roi.ptr<uchar>(y + 1);
        uchar* ip = interior.ptr<uchar>(y);
        int xmin = W, xmax = -1;
        for (int x = 1; x < W - 1; ++x) {
            if (mp[x] && mp[x - 1] && mp[x + 1] && mu[x] && md[x]) {
                ip[x] = 1;
                if (x < xmin) xmin = x;
                if (x > xmax) xmax = x;
                ++interior_cnt;
            }
        }
        row_xmin[y] = xmin;
        row_xmax[y] = xmax;
    }
    if (interior_cnt < 16) return res;

    // Precompute guidance Laplacian div_src and initialize u = dst (Dirichlet pinned outside interior)
    cv::Mat src_f, dst_f;
    src_roi.convertTo(src_f, CV_32FC3);
    dst_roi.convertTo(dst_f, CV_32FC3);

    cv::Mat rhs = cv::Mat::zeros(H, W, CV_32FC3);
    for (int y = 1; y < H - 1; ++y) {
        const uchar* ip = interior.ptr<uchar>(y);
        const cv::Vec3f* sc = src_f.ptr<cv::Vec3f>(y);
        const cv::Vec3f* su = src_f.ptr<cv::Vec3f>(y - 1);
        const cv::Vec3f* sd = src_f.ptr<cv::Vec3f>(y + 1);
        cv::Vec3f* rp = rhs.ptr<cv::Vec3f>(y);
        for (int x = 1; x < W - 1; ++x) {
            if (ip[x]) {
                rp[x] = 4.0f * sc[x] - sc[x - 1] - sc[x + 1] - su[x] - sd[x];
            }
        }
    }

    // Initialize interior to src + mean_boundary(dst - src):
    // Since Lap(src + const) == Lap(src), interior residual is identically zero at iter 0,
    // leaving only smooth low-frequency boundary offset variation (converges rapidly with zero bleed!).
    cv::Vec3d bnd_sum(0.0, 0.0, 0.0);
    int bnd_cnt = 0;
    for (int y = 0; y < H; ++y) {
        const uchar* mp = m_roi.ptr<uchar>(y);
        const uchar* ip = interior.ptr<uchar>(y);
        const cv::Vec3f* dp = dst_f.ptr<cv::Vec3f>(y);
        const cv::Vec3f* sp = src_f.ptr<cv::Vec3f>(y);
        for (int x = 0; x < W; ++x) {
            if (mp[x] && !ip[x]) {
                bnd_sum[0] += static_cast<double>(dp[x][0] - sp[x][0]);
                bnd_sum[1] += static_cast<double>(dp[x][1] - sp[x][1]);
                bnd_sum[2] += static_cast<double>(dp[x][2] - sp[x][2]);
                ++bnd_cnt;
            }
        }
    }
    cv::Vec3f bnd_mean(0.0f, 0.0f, 0.0f);
    if (bnd_cnt > 0) {
        bnd_mean[0] = static_cast<float>(bnd_sum[0] / bnd_cnt);
        bnd_mean[1] = static_cast<float>(bnd_sum[1] / bnd_cnt);
        bnd_mean[2] = static_cast<float>(bnd_sum[2] / bnd_cnt);
    }

    cv::Mat u = dst_f.clone();
    for (int y = 1; y < H - 1; ++y) {
        const uchar* ip = interior.ptr<uchar>(y);
        const cv::Vec3f* sp = src_f.ptr<cv::Vec3f>(y);
        cv::Vec3f* up = u.ptr<cv::Vec3f>(y);
        for (int x = 1; x < W - 1; ++x) {
            if (ip[x]) up[x] = sp[x] + bnd_mean;
        }
    }

    const float omega = 1.90f;
    const int max_iters = 400;
    #pragma omp parallel if(interior_cnt > 16384)
    {
        for (int it = 0; it < max_iters; ++it) {
            for (int parity = 0; parity < 2; ++parity) {
                #pragma omp for schedule(static)
                for (int y = 1; y < H - 1; ++y) {
                    const int xmin = row_xmin[y];
                    const int xmax = row_xmax[y];
                    if (xmax < xmin) continue;
                    const uchar* ip = interior.ptr<uchar>(y);
                    const cv::Vec3f* rp = rhs.ptr<cv::Vec3f>(y);
                    cv::Vec3f* uc = u.ptr<cv::Vec3f>(y);
                    const cv::Vec3f* uu = u.ptr<cv::Vec3f>(y - 1);
                    const cv::Vec3f* ud = u.ptr<cv::Vec3f>(y + 1);
                    int x_start = xmin;
                    if (((y + x_start) & 1) != parity) ++x_start;
                    for (int x = x_start; x <= xmax; x += 2) {
                        if (ip[x]) {
                            cv::Vec3f target = 0.25f * (uc[x - 1] + uc[x + 1] + uu[x] + ud[x] + rp[x]);
                            uc[x] += omega * (target - uc[x]);
                        }
                    }
                }
            }
        }
    }

    // Compute additive gain (exact quantized delta solved_u8 - dst_roi for bit-exact P11 replay)
    cv::Mat solved_u8(H, W, CV_8UC3);
    cv::Mat gain_f(H, W, CV_32FC3, cv::Scalar(0, 0, 0));
    for (int y = 0; y < H; ++y) {
        const cv::Vec3f* up = u.ptr<cv::Vec3f>(y);
        const cv::Vec3b* dp = dst_roi.ptr<cv::Vec3b>(y);
        cv::Vec3f* gp = gain_f.ptr<cv::Vec3f>(y);
        cv::Vec3b* op = solved_u8.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                float val = std::clamp(up[x][c], 0.0f, 255.0f);
                uchar q = cv::saturate_cast<uchar>(val + 0.5f);
                op[x][c] = q;
                gp[x][c] = static_cast<float>(static_cast<int>(q) - static_cast<int>(dp[x][c]));
            }
        }
    }

    // Verify against cv::seamlessClone using PAD=40 and mask bbox center (Pitfall #5!)
    if (verify_against_seamless) {
        constexpr int PAD = 40;
        cv::Mat src_pad, dst_pad, mask_pad;
        cv::copyMakeBorder(src_roi, src_pad, PAD, PAD, PAD, PAD, cv::BORDER_REPLICATE);
        cv::copyMakeBorder(dst_roi, dst_pad, PAD, PAD, PAD, PAD, cv::BORDER_REPLICATE);
        // Use exact mask that produces the same strict interior
        cv::copyMakeBorder(m_roi, mask_pad, PAD, PAD, PAD, PAD, cv::BORDER_CONSTANT, cv::Scalar(0));

        cv::Rect mb = cv::boundingRect(mask_pad);
        if (mb.width > 2 && mb.height > 2) {
            cv::Point center(mb.x + mb.width / 2, mb.y + mb.height / 2);
            cv::Mat sc_out;
            cv::seamlessClone(src_pad, dst_pad, mask_pad, center, sc_out, cv::NORMAL_CLONE);
            cv::Mat sc_roi = sc_out(cv::Rect(PAD, PAD, W, H)).clone();

            cv::Mat diff_sc;
            cv::absdiff(solved_u8, sc_roi, diff_sc);
            double sum_d = 0.0;
            double max_d = 0.0;
            int cnt_d = 0;
            for (int y = 0; y < H; ++y) {
                const uchar* ip = interior.ptr<uchar>(y);
                const cv::Vec3b* dp = diff_sc.ptr<cv::Vec3b>(y);
                for (int x = 0; x < W; ++x) {
                    if (ip[x]) {
                        for (int c = 0; c < 3; ++c) {
                            sum_d += dp[x][c];
                            max_d = std::max(max_d, static_cast<double>(dp[x][c]));
                            ++cnt_d;
                        }
                    }
                }
            }
            if (cnt_d > 0) {
                res.vs_seamless_mean = sum_d / static_cast<double>(cnt_d);
                res.vs_seamless_max = max_d;
            }
        }
    }

    solved_u8.copyTo(panorama(roi));
    res.roi = roi;
    res.gain_f32 = gain_f;
    res.applied = true;
    return res;
}

double rotation_angle_deg(const cv::Mat& R1, const cv::Mat& R2) {
    cv::Mat R1d, R2d;
    R1.convertTo(R1d, CV_64F);
    R2.convertTo(R2d, CV_64F);
    cv::Mat Rrel = R2d * R1d.t();
    double tr = Rrel.at<double>(0, 0) + Rrel.at<double>(1, 1) + Rrel.at<double>(2, 2);
    double cos_a = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(cos_a) * 180.0 / CV_PI;
}

cv::Mat make_rot_y_32f(double yaw_rad) {
    double c = std::cos(yaw_rad), s = std::sin(yaw_rad);
    cv::Mat R = cv::Mat::eye(3, 3, CV_32F);
    R.at<float>(0, 0) = static_cast<float>(c);
    R.at<float>(0, 2) = static_cast<float>(s);
    R.at<float>(2, 0) = static_cast<float>(-s);
    R.at<float>(2, 2) = static_cast<float>(c);
    return R;
}

cv::Mat rodrigues_axis_angle_32f(const cv::Vec3d& axis, double angle_rad) {
    cv::Mat rvec(3, 1, CV_64F);
    rvec.at<double>(0, 0) = axis[0] * angle_rad;
    rvec.at<double>(1, 0) = axis[1] * angle_rad;
    rvec.at<double>(2, 0) = axis[2] * angle_rad;
    cv::Mat R64, R32;
    cv::Rodrigues(rvec, R64);
    R64.convertTo(R32, CV_32F);
    return R32;
}

inline cv::Point2f project_point_h64(const cv::Mat& H, const cv::Point2f& p) {
    const double x = H.at<double>(0, 0) * p.x + H.at<double>(0, 1) * p.y + H.at<double>(0, 2);
    const double y = H.at<double>(1, 0) * p.x + H.at<double>(1, 1) * p.y + H.at<double>(1, 2);
    const double z = H.at<double>(2, 0) * p.x + H.at<double>(2, 1) * p.y + H.at<double>(2, 2);
    if (std::abs(z) < 1e-12) return cv::Point2f(-1e9f, -1e9f);
    return cv::Point2f(static_cast<float>(x / z), static_cast<float>(y / z));
}

bool run_cylindrical_warp_pipeline(
    const std::vector<cv::Mat>& images,
    const std::vector<cv::Mat>& grays,
    const std::vector<std::vector<cv::KeyPoint>>& keypoints,
    const std::vector<cv::Mat>& descriptors,
    int norm_type,
    float ratio_thresh,
    double ransac_thresh,
    bool mutual_check,
    bool use_lk_refine,
    int ref_idx,
    std::vector<cv::Mat>& warped_imgs,
    std::vector<cv::Mat>& warped_masks,
    int& canvas_w,
    int& canvas_h)
{
    const int n = static_cast<int>(images.size());
    std::vector<cv::detail::ImageFeatures> feats(n);
    for (int i = 0; i < n; ++i) {
        feats[i].img_idx = i;
        feats[i].img_size = images[i].size();
        feats[i].keypoints = keypoints[i];
        descriptors[i].copyTo(feats[i].descriptors);
    }

    // Build N x N pairwise_matches for adjacent pairs (i, i+1) and (i+1, i)
    std::vector<cv::detail::MatchesInfo> pmatches(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            auto& mi = pmatches[static_cast<size_t>(i) * n + j];
            mi.src_img_idx = i;
            mi.dst_img_idx = j;
            mi.confidence = 0.0;
            mi.num_inliers = 0;
        }
    }

    // Prebuild LK optical-flow pyramids in parallel when high-res XFeat refinement is enabled
    std::vector<std::vector<cv::Mat>> lk_pyrs;
    if (use_lk_refine) {
        lk_pyrs.resize(n);
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < n; ++i) {
            cv::buildOpticalFlowPyramid(grays[i], lk_pyrs[i], cv::Size(21, 21), 3);
        }
        std::cout << "[P9-LK] High-res GFTT+LK match refinement=ON (scale_max>1.5)\n";
    }

    cv::BFMatcher matcher(norm_type);
    std::vector<double> tx_steps(std::max(0, n - 1), 0.0);
    for (int i = 0; i + 1 < n; ++i) {
        std::vector<std::vector<cv::DMatch>> knn;
        matcher.knnMatch(descriptors[i], descriptors[i + 1], knn, 2);

        // Mutual nearest-neighbor check (eliminates false matches on water/sky/clouds for both SIFT & XFeat)
        std::vector<int> rev_best;
        const bool use_mutual = mutual_check || (norm_type == cv::NORM_L2);
        if (use_mutual && !descriptors[i + 1].empty() && !descriptors[i].empty()) {
            std::vector<cv::DMatch> rev_m;
            matcher.match(descriptors[i + 1], descriptors[i], rev_m);
            rev_best.assign(descriptors[i + 1].rows, -1);
            for (const auto& rm : rev_m) {
                if (rm.queryIdx >= 0 && rm.queryIdx < static_cast<int>(rev_best.size())) {
                    rev_best[rm.queryIdx] = rm.trainIdx;
                }
            }
        }

        // OpenCV detail::HomographyBasedEstimator expects MatchesInfo::H in image-centered coordinates
        // (origin at img_size * 0.5), matching cv::detail::BestOf2NearestMatcher.
        const cv::Point2f ctr_src(images[i].cols * 0.5f, images[i].rows * 0.5f);
        const cv::Point2f ctr_dst(images[i + 1].cols * 0.5f, images[i + 1].rows * 0.5f);

        std::vector<cv::DMatch> good;
        std::vector<cv::Point2f> pts_src, pts_dst;
        std::vector<cv::Point2f> raw_src, raw_dst;
        for (const auto& m : knn) {
            if (m.size() >= 2 && m[0].distance < ratio_thresh * m[1].distance) {
                if (use_mutual && !rev_best.empty()) {
                    if (m[0].trainIdx < 0 || m[0].trainIdx >= static_cast<int>(rev_best.size()) ||
                        rev_best[m[0].trainIdx] != m[0].queryIdx) {
                        continue;
                    }
                }
                good.push_back(m[0]);
                const cv::Point2f ps = keypoints[i][m[0].queryIdx].pt;
                const cv::Point2f pd = keypoints[i + 1][m[0].trainIdx].pt;
                raw_src.push_back(ps);
                raw_dst.push_back(pd);
                pts_src.push_back(ps - ctr_src);
                pts_dst.push_back(pd - ctr_dst);
            }
        }
        if (pts_src.size() < 6) continue;

        cv::Mat inlier_mask;
        cv::Mat H = cv::findHomography(pts_src, pts_dst, cv::RANSAC, ransac_thresh, inlier_mask, 3000, 0.995);
        if (H.empty() || inlier_mask.empty()) continue;

        int num_in = cv::countNonZero(inlier_mask);
        if (num_in < 6) continue;

        // High-res XFeat refinement: use coarse XFeat H to guide full-res Shi-Tomasi corners +
        // forward-backward LK optical flow + tight 2.5px RANSAC (eliminates cloud/ice drift & upscaling jitter).
        bool lk_replaced = false;
        if (use_lk_refine && num_in >= 8) {
            cv::Mat inl_raw;
            cv::Mat H_coarse = cv::findHomography(raw_src, raw_dst, cv::RANSAC, ransac_thresh, inl_raw, 2000, 0.995);
            if (!H_coarse.empty() && cv::checkRange(H_coarse)) {
                cv::Mat H_inv = H_coarse.inv();
                if (!H_inv.empty() && cv::checkRange(H_inv)) {
                    const float margin = 20.0f;
                    std::vector<cv::Point2f> dst_corners = {
                        {margin, margin},
                        {images[i + 1].cols - margin, margin},
                        {images[i + 1].cols - margin, images[i + 1].rows - margin},
                        {margin, images[i + 1].rows - margin}
                    };
                    std::vector<cv::Point2f> poly_f;
                    cv::perspectiveTransform(dst_corners, poly_f, H_inv);
                    cv::Mat ov_mask = cv::Mat::zeros(images[i].size(), CV_8UC1);
                    std::vector<cv::Point> poly_i;
                    poly_i.reserve(4);
                    for (const auto& pt : poly_f) {
                        poly_i.emplace_back(static_cast<int>(std::round(pt.x)), static_cast<int>(std::round(pt.y)));
                    }
                    cv::fillConvexPoly(ov_mask, poly_i, cv::Scalar(255));
                    if (images[i].rows > 40 && images[i].cols > 40) {
                        ov_mask.rowRange(0, 20).setTo(0);
                        ov_mask.rowRange(images[i].rows - 20, images[i].rows).setTo(0);
                        ov_mask.colRange(0, 20).setTo(0);
                        ov_mask.colRange(images[i].cols - 20, images[i].cols).setTo(0);
                    }
                    cv::Rect ov_bb = cv::boundingRect(ov_mask);
                    if (ov_bb.width >= 64 && ov_bb.height >= 64) {
                        std::vector<cv::Point2f> corners_roi;
                        cv::goodFeaturesToTrack(grays[i](ov_bb), corners_roi, 800, 0.015, 24.0,
                                                ov_mask(ov_bb), 3, false, 0.04);
                        std::vector<cv::Point2f> p1_cand, p2_init;
                        p1_cand.reserve(corners_roi.size());
                        p2_init.reserve(corners_roi.size());
                        for (const auto& c : corners_roi) {
                            cv::Point2f p1(c.x + ov_bb.x, c.y + ov_bb.y);
                            cv::Point2f p2 = project_point_h64(H_coarse, p1);
                            if (p2.x >= 16.0f && p2.x < images[i + 1].cols - 16.0f &&
                                p2.y >= 16.0f && p2.y < images[i + 1].rows - 16.0f) {
                                p1_cand.push_back(p1);
                                p2_init.push_back(p2);
                            }
                        }
                        if (p1_cand.size() >= 24) {
                            std::vector<cv::Point2f> p2_ref = p2_init;
                            std::vector<uchar> st_f, st_b;
                            std::vector<float> err_f, err_b;
                            cv::TermCriteria tc(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
                            cv::calcOpticalFlowPyrLK(lk_pyrs[i], lk_pyrs[i + 1], p1_cand, p2_ref, st_f, err_f,
                                                     cv::Size(21, 21), 3, tc, cv::OPTFLOW_USE_INITIAL_FLOW, 1e-3);
                            std::vector<cv::Point2f> p1_back = p1_cand;
                            cv::calcOpticalFlowPyrLK(lk_pyrs[i + 1], lk_pyrs[i], p2_ref, p1_back, st_b, err_b,
                                                     cv::Size(21, 21), 3, tc, cv::OPTFLOW_USE_INITIAL_FLOW, 1e-3);

                            std::vector<cv::Point2f> lk_ps, lk_pd;
                            std::vector<cv::Point2f> lk_p1_raw, lk_p2_raw;
                            for (size_t k = 0; k < p1_cand.size(); ++k) {
                                if (!st_f[k] || !st_b[k]) continue;
                                if (cv::norm(p1_cand[k] - p1_back[k]) > 0.4) continue;
                                if (cv::norm(p2_ref[k] - p2_init[k]) > ransac_thresh * 1.5) continue;
                                lk_p1_raw.push_back(p1_cand[k]);
                                lk_p2_raw.push_back(p2_ref[k]);
                                lk_ps.push_back(p1_cand[k] - ctr_src);
                                lk_pd.push_back(p2_ref[k] - ctr_dst);
                            }
                            if (lk_ps.size() >= 20) {
                                cv::Mat lk_inl;
                                cv::Mat H_lk = cv::findHomography(lk_ps, lk_pd, cv::RANSAC, 2.5, lk_inl, 3000, 0.995);
                                int lk_nin = (!H_lk.empty() && !lk_inl.empty()) ? cv::countNonZero(lk_inl) : 0;
                                if (lk_nin >= 20) {
                                    std::vector<cv::DMatch> lk_good;
                                    lk_good.reserve(lk_ps.size());
                                    for (size_t k = 0; k < lk_ps.size(); ++k) {
                                        int qidx = static_cast<int>(feats[i].keypoints.size());
                                        int tidx = static_cast<int>(feats[i + 1].keypoints.size());
                                        feats[i].keypoints.emplace_back(lk_p1_raw[k], 8.0f);
                                        feats[i + 1].keypoints.emplace_back(lk_p2_raw[k], 8.0f);
                                        lk_good.emplace_back(qidx, tidx, 0.1f);
                                    }
                                    good = std::move(lk_good);
                                    pts_src = std::move(lk_ps);
                                    pts_dst = std::move(lk_pd);
                                    inlier_mask = lk_inl;
                                    H = H_lk;
                                    num_in = lk_nin;
                                    lk_replaced = true;
                                    std::cout << "[P9-LK] Pair (" << i << "->" << (i + 1)
                                              << "): corners=" << p1_cand.size()
                                              << " lk_ok=" << good.size()
                                              << " inl@2.5px=" << num_in << "\n";
                                }
                            }
                        }
                    }
                }
            }
        }
        (void)lk_replaced;

        // Refine H on RANSAC inliers (matching BestOf2NearestMatcher two-stage estimation)
        std::vector<cv::Point2f> in_src, in_dst;
        in_src.reserve(num_in);
        in_dst.reserve(num_in);
        for (size_t k = 0; k < pts_src.size(); ++k) {
            if (inlier_mask.at<uchar>(static_cast<int>(k), 0)) {
                in_src.push_back(pts_src[k]);
                in_dst.push_back(pts_dst[k]);
            }
        }
        cv::Mat H_ref = cv::findHomography(in_src, in_dst, 0);
        if (!H_ref.empty() && cv::checkRange(H_ref)) {
            H = H_ref;
        }

        // Median horizontal shift for Tier-2 tx-increment yaw defense
        std::vector<double> dxs;
        dxs.reserve(num_in);
        for (size_t k = 0; k < in_src.size(); ++k) {
            dxs.push_back(static_cast<double>(in_src[k].x - in_dst[k].x));
        }
        if (!dxs.empty()) {
            std::nth_element(dxs.begin(), dxs.begin() + dxs.size() / 2, dxs.end());
            tx_steps[i] = dxs[dxs.size() / 2];
        }

        double conf = static_cast<double>(num_in) / (8.0 + 0.3 * static_cast<double>(good.size()));

        auto& m_fwd = pmatches[static_cast<size_t>(i) * n + (i + 1)];
        m_fwd.matches = good;
        m_fwd.inliers_mask.assign(inlier_mask.begin<uchar>(), inlier_mask.end<uchar>());
        m_fwd.num_inliers = num_in;
        m_fwd.H = H.clone();
        m_fwd.confidence = conf;

        // Symmetric reverse entry (i+1 -> i)
        auto& m_rev = pmatches[static_cast<size_t>(i + 1) * n + i];
        m_rev.matches.reserve(good.size());
        for (const auto& dm : good) {
            m_rev.matches.emplace_back(dm.trainIdx, dm.queryIdx, dm.distance);
        }
        m_rev.inliers_mask = m_fwd.inliers_mask;
        m_rev.num_inliers = num_in;
        m_rev.H = H.inv();
        m_rev.confidence = conf;
    }

    // 1. HomographyBasedEstimator + BundleAdjusterReproj (refine shared focal length only)
    std::vector<cv::detail::CameraParams> cameras;
    cv::detail::HomographyBasedEstimator estimator;
    bool ba_ok = estimator(feats, pmatches, cameras);

    double f_shared = -1.0;
    if (ba_ok && static_cast<int>(cameras.size()) == n) {
        for (auto& cam : cameras) {
            cv::Mat R32;
            cam.R.convertTo(R32, CV_32F);
            cam.R = R32;
        }
        cv::detail::BundleAdjusterReproj adjuster;
        adjuster.setConfThresh(0.5f);
        cv::Mat refine_mask = cv::Mat::zeros(3, 3, CV_8U);
        refine_mask.at<uchar>(0, 0) = 1;  // focal only (ppx/ppy/aspect fixed)
        adjuster.setRefinementMask(refine_mask);
        ba_ok = adjuster(feats, pmatches, cameras);

        if (ba_ok) {
            std::vector<double> focals;
            for (const auto& cam : cameras) {
                if (std::isfinite(cam.focal) && cam.focal > 10.0) {
                    focals.push_back(cam.focal);
                }
            }
            if (static_cast<int>(focals.size()) == n) {
                std::sort(focals.begin(), focals.end());
                f_shared = focals[focals.size() / 2];

                // Unify shared focal, then re-optimize rotations R with fixed shared focal
                // so R absorbs any per-camera focal difference without inducing alignment drift.
                for (int i = 0; i < n; ++i) {
                    cameras[i].focal = f_shared;
                    cameras[i].aspect = 1.0;
                    cameras[i].ppx = images[i].cols * 0.5;
                    cameras[i].ppy = images[i].rows * 0.5;
                }
                cv::detail::BundleAdjusterReproj adjuster_r;
                adjuster_r.setConfThresh(0.5f);
                cv::Mat r_only_mask = cv::Mat::zeros(3, 3, CV_8U);
                adjuster_r.setRefinementMask(r_only_mask);
                if (!adjuster_r(feats, pmatches, cameras)) {
                    ba_ok = false;
                }
            } else {
                ba_ok = false;
            }
        }
    }

    // BA failure / negative focal fallback -> tx-increment + common-axis yaw
    if (!ba_ok || !std::isfinite(f_shared) || f_shared <= 10.0) {
        std::cout << "[P9] BA failed or invalid focal -> fallback to tx-increment common-axis yaw\n";
        f_shared = 0.8 * static_cast<double>(std::max(images[0].cols, images[0].rows));
        cameras.resize(n);
        std::vector<double> yaws(n, 0.0);
        for (int i = ref_idx - 1; i >= 0; --i) {
            yaws[i] = yaws[i + 1] - std::clamp(std::atan2(tx_steps[i], f_shared), -0.4, 0.4);
        }
        for (int i = ref_idx + 1; i < n; ++i) {
            yaws[i] = yaws[i - 1] + std::clamp(std::atan2(tx_steps[i - 1], f_shared), -0.4, 0.4);
        }
        for (int i = 0; i < n; ++i) {
            cameras[i].focal = f_shared;
            cameras[i].aspect = 1.0;
            cameras[i].ppx = images[i].cols * 0.5;
            cameras[i].ppy = images[i].rows * 0.5;
            cameras[i].R = make_rot_y_32f(yaws[i]);
        }
    } else {
        // Re-center world frame so ref_idx faces forward:
        // CylindricalProjector maps X_world = R_i * K_i^-1 * p_i, so world rotation MUST be LEFT-multiplied!
        cv::Mat R_ref_inv = cameras[ref_idx].R.t();
        for (int i = 0; i < n; ++i) {
            cameras[i].R = R_ref_inv * cameras[i].R;
            cameras[i].focal = f_shared;
            cameras[i].aspect = 1.0;
            cameras[i].ppx = images[i].cols * 0.5;
            cameras[i].ppy = images[i].rows * 0.5;
        }
        std::cout << "[P9] HomographyBasedEstimator + BundleAdjusterReproj OK: shared_focal="
                  << std::fixed << std::setprecision(1) << f_shared << "\n";
    }

    // 2. Three-tier rotation defense (>25 deg step jump detection)
    std::vector<int> bad_steps;
    std::vector<double> step_angles(std::max(0, n - 1), 0.0);
    for (int i = 0; i + 1 < n; ++i) {
        step_angles[i] = rotation_angle_deg(cameras[i].R, cameras[i + 1].R);
        std::cout << "[P9] Step (" << i << "->" << (i + 1) << ") rot="
                  << std::fixed << std::setprecision(2) << step_angles[i] << "deg\n";
        if (!std::isfinite(step_angles[i]) || step_angles[i] > 25.0) {
            bad_steps.push_back(i);
        }
    }

    if (bad_steps.size() == 1) {
        // Tier 1: Single >25 deg jump -> common-axis re-synthesis
        std::cout << "[P9-DEFENSE-T1] Single >25deg jump at step " << bad_steps[0]
                  << " -> common-axis re-synthesis\n";
        cv::Vec3d axis_sum(0.0, 0.0, 0.0);
        double ang_sum = 0.0;
        int good_cnt = 0;
        for (int i = 0; i + 1 < n; ++i) {
            if (i == bad_steps[0]) continue;
            cv::Mat R1d, R2d, rvec;
            cameras[i].R.convertTo(R1d, CV_64F);
            cameras[i + 1].R.convertTo(R2d, CV_64F);
            cv::Rodrigues(R2d * R1d.t(), rvec);
            double norm = cv::norm(rvec);
            if (norm > 1e-6) {
                axis_sum += cv::Vec3d(rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2)) / norm;
                ang_sum += norm;
                ++good_cnt;
            }
        }
        cv::Vec3d common_axis = (good_cnt > 0 && cv::norm(axis_sum) > 1e-6)
                              ? (axis_sum / cv::norm(axis_sum))
                              : cv::Vec3d(0.0, 1.0, 0.0);
        double avg_step = (good_cnt > 0) ? (ang_sum / good_cnt) : 0.15;
        for (int i = 0; i < n; ++i) {
            cameras[i].R = rodrigues_axis_angle_32f(common_axis, (i - ref_idx) * avg_step);
        }
    } else if (bad_steps.size() >= 2) {
        // Tier 2: Multiple >25 deg jumps -> tx-increment yaw reconstruction
        std::cout << "[P9-DEFENSE-T2] Multi >25deg jumps (" << bad_steps.size()
                  << ") -> tx-increment yaw reconstruction\n";
        std::vector<double> yaws(n, 0.0);
        for (int i = ref_idx - 1; i >= 0; --i) {
            yaws[i] = yaws[i + 1] - std::clamp(std::atan2(tx_steps[i], f_shared), -0.38, 0.38);
        }
        for (int i = ref_idx + 1; i < n; ++i) {
            yaws[i] = yaws[i - 1] + std::clamp(std::atan2(tx_steps[i - 1], f_shared), -0.38, 0.38);
        }
        for (int i = 0; i < n; ++i) {
            cameras[i].R = make_rot_y_32f(yaws[i]);
        }
    }

    // Tier 3 check: still pathological (NaN / huge span / non-finite)? -> identity fallback
    bool pathological = false;
    for (int i = 0; i < n; ++i) {
        if (cameras[i].R.empty() || !cv::checkRange(cameras[i].R)) {
            pathological = true;
            break;
        }
    }
    if (!pathological) {
        for (int i = 0; i + 1 < n; ++i) {
            if (rotation_angle_deg(cameras[i].R, cameras[i + 1].R) > 35.0) {
                pathological = true;
                break;
            }
        }
    }
    if (pathological) {
        std::cout << "[P9-DEFENSE-T3] Still pathological -> identity tiling fallback\n";
        for (int i = 0; i < n; ++i) {
            cameras[i].R = cv::Mat::eye(3, 3, CV_32F);
        }
    }

    // 3. Cylindrical warp each image using complete K (fx, fy, ppx, ppy)
    cv::detail::CylindricalWarper warper(static_cast<float>(f_shared));
    std::vector<cv::Point> corners(n);
    std::vector<cv::Size> sizes(n);
    std::vector<cv::Mat> local_warped(n);
    std::vector<cv::Mat> local_masks(n);

    int min_x = std::numeric_limits<int>::max();
    int min_y = std::numeric_limits<int>::max();
    int max_x = std::numeric_limits<int>::lowest();
    int max_y = std::numeric_limits<int>::lowest();

    for (int i = 0; i < n; ++i) {
        cv::Mat K = cv::Mat::eye(3, 3, CV_32F);
        K.at<float>(0, 0) = static_cast<float>(f_shared);
        K.at<float>(1, 1) = static_cast<float>(f_shared);
        K.at<float>(0, 2) = static_cast<float>(images[i].cols * 0.5);
        K.at<float>(1, 2) = static_cast<float>(images[i].rows * 0.5);

        cv::Mat src_mask(images[i].rows, images[i].cols, CV_8UC1, cv::Scalar(255));
        corners[i] = warper.warp(images[i], K, cameras[i].R, cv::INTER_LINEAR, cv::BORDER_CONSTANT, local_warped[i]);
        warper.warp(src_mask, K, cameras[i].R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, local_masks[i]);
        sizes[i] = local_warped[i].size();

        min_x = std::min(min_x, corners[i].x);
        min_y = std::min(min_y, corners[i].y);
        max_x = std::max(max_x, corners[i].x + sizes[i].width);
        max_y = std::max(max_y, corners[i].y + sizes[i].height);
    }

    canvas_w = max_x - min_x;
    canvas_h = max_y - min_y;
    std::cout << "[P9] Cylindrical canvas size: " << canvas_w << "x" << canvas_h << "\n";
    if (canvas_w <= 0 || canvas_h <= 0 || canvas_w > 20000 || canvas_h > 20000) {
        std::cerr << "[ERROR] Unreasonable cylindrical canvas size: " << canvas_w << "x" << canvas_h << "\n";
        return false;
    }

    warped_imgs.resize(n);
    warped_masks.resize(n);
    for (int i = 0; i < n; ++i) {
        warped_imgs[i] = cv::Mat::zeros(canvas_h, canvas_w, CV_8UC3);
        warped_masks[i] = cv::Mat::zeros(canvas_h, canvas_w, CV_8UC1);
        cv::Rect dst_r(corners[i].x - min_x, corners[i].y - min_y, sizes[i].width, sizes[i].height);
        local_warped[i].copyTo(warped_imgs[i](dst_r));
        local_masks[i].copyTo(warped_masks[i](dst_r));
    }
    return true;
}

cv::Rect find_largest_inscribed_rect(const cv::Mat& valid_mask) {
    const int H = valid_mask.rows;
    const int W = valid_mask.cols;
    std::vector<int> heights(W, 0);
    std::vector<int> stk;
    stk.reserve(W + 1);

    int64_t best_area = 0;
    cv::Rect best_rect(0, 0, W, H);

    for (int y = 0; y < H; ++y) {
        const uchar* mp = valid_mask.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            heights[x] = mp[x] ? (heights[x] + 1) : 0;
        }
        stk.clear();
        for (int x = 0; x <= W; ++x) {
            int cur_h = (x < W) ? heights[x] : 0;
            while (!stk.empty() && cur_h < heights[stk.back()]) {
                int h = heights[stk.back()];
                stk.pop_back();
                int left = stk.empty() ? 0 : (stk.back() + 1);
                int w = x - left;
                int64_t area = static_cast<int64_t>(h) * static_cast<int64_t>(w);
                if (area > best_area) {
                    best_area = area;
                    best_rect = cv::Rect(left, y - h + 1, w, h);
                }
            }
            stk.push_back(x);
        }
    }
    return best_rect;
}

inline void sample_bilinear_bgr_interior(
    const uchar* __restrict src_data,
    size_t src_step,
    double sx,
    double sy,
    cv::Vec3b& out)
{
    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const float fx = static_cast<float>(sx - static_cast<double>(x0));
    const float fy = static_cast<float>(sy - static_cast<double>(y0));
    const float omx = 1.0f - fx;
    const float omy = 1.0f - fy;
    const float w00 = omx * omy;
    const float w10 = fx * omy;
    const float w01 = omx * fy;
    const float w11 = fx * fy;

    const uchar* r0 = src_data + static_cast<size_t>(y0) * src_step + x0 * 3;
    const uchar* r1 = r0 + src_step;

    out[0] = static_cast<uchar>(r0[0] * w00 + r0[3] * w10 + r1[0] * w01 + r1[3] * w11 + 0.5f);
    out[1] = static_cast<uchar>(r0[1] * w00 + r0[4] * w10 + r1[1] * w01 + r1[4] * w11 + 0.5f);
    out[2] = static_cast<uchar>(r0[2] * w00 + r0[5] * w10 + r1[2] * w01 + r1[5] * w11 + 0.5f);
}

inline bool sample_bilinear_bgr_raw(
    const uchar* __restrict src_data,
    size_t src_step,
    int W,
    int H,
    double sx,
    double sy,
    cv::Vec3b& out)
{
    if (sx < 0.0 || sy < 0.0 || sx > static_cast<double>(W - 1) || sy > static_cast<double>(H - 1)) {
        out = cv::Vec3b(0, 0, 0);
        return false;
    }
    const int x0 = static_cast<int>(sx);
    const int y0 = static_cast<int>(sy);
    const int x1 = (x0 + 1 < W) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < H) ? (y0 + 1) : y0;
    const float fx = static_cast<float>(sx - static_cast<double>(x0));
    const float fy = static_cast<float>(sy - static_cast<double>(y0));
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const uchar* r0 = src_data + static_cast<size_t>(y0) * src_step;
    const uchar* r1 = src_data + static_cast<size_t>(y1) * src_step;
    const uchar* p00 = r0 + x0 * 3;
    const uchar* p10 = r0 + x1 * 3;
    const uchar* p01 = r1 + x0 * 3;
    const uchar* p11 = r1 + x1 * 3;

    out[0] = static_cast<uchar>(p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11 + 0.5f);
    out[1] = static_cast<uchar>(p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11 + 0.5f);
    out[2] = static_cast<uchar>(p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11 + 0.5f);
    return true;
}

inline bool sample_bilinear_bgr(const cv::Mat& src, double sx, double sy, cv::Vec3b& out) {
    return sample_bilinear_bgr_raw(src.data, src.step, src.cols, src.rows, sx, sy, out);
}

void warp_planar_exact(
    const cv::Mat& src,
    const cv::Mat& M_inv,
    int canvas_w,
    int canvas_h,
    cv::Mat& dst_bgr,
    cv::Mat* dst_mask)
{
    dst_bgr.create(canvas_h, canvas_w, CV_8UC3);
    if (dst_mask) dst_mask->create(canvas_h, canvas_w, CV_8UC1);

    const double m0 = M_inv.at<double>(0, 0), m1 = M_inv.at<double>(0, 1), m2 = M_inv.at<double>(0, 2);
    const double m3 = M_inv.at<double>(1, 0), m4 = M_inv.at<double>(1, 1), m5 = M_inv.at<double>(1, 2);
    const double m6 = M_inv.at<double>(2, 0), m7 = M_inv.at<double>(2, 1), m8 = M_inv.at<double>(2, 2);
    const bool is_affine = (std::abs(m6) < 1e-12 && std::abs(m7) < 1e-12);
    const double inv_m8 = (std::abs(m8) > 1e-12) ? (1.0 / m8) : 1.0;

    cv::parallel_for_(cv::Range(0, canvas_h), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            cv::Vec3b* dp = dst_bgr.ptr<cv::Vec3b>(y);
            uchar* mp = dst_mask ? dst_mask->ptr<uchar>(y) : nullptr;
            const double X0 = m1 * y + m2;
            const double Y0 = m4 * y + m5;
            const double W0 = m7 * y + m8;
            if (is_affine) {
                const double ax = m0 * inv_m8;
                const double ay = m3 * inv_m8;
                const double bx = X0 * inv_m8;
                const double by = Y0 * inv_m8;
                for (int x = 0; x < canvas_w; ++x) {
                    const double sx = ax * x + bx;
                    const double sy = ay * x + by;
                    bool ok = sample_bilinear_bgr(src, sx, sy, dp[x]);
                    if (mp) mp[x] = ok ? 255 : 0;
                }
            } else {
                for (int x = 0; x < canvas_w; ++x) {
                    const double w = m6 * x + W0;
                    if (std::abs(w) < 1e-12) {
                        dp[x] = cv::Vec3b(0, 0, 0);
                        if (mp) mp[x] = 0;
                        continue;
                    }
                    const double inv_w = 1.0 / w;
                    const double sx = (m0 * x + X0) * inv_w;
                    const double sy = (m3 * x + Y0) * inv_w;
                    bool ok = sample_bilinear_bgr(src, sx, sy, dp[x]);
                    if (mp) mp[x] = ok ? 255 : 0;
                }
            }
        }
    });
}

struct RowSpan {
    int img_idx;
    int x0; // relative to crop_rect.x (inclusive)
    int x1; // relative to crop_rect.x (exclusive)
};

struct SteadyStateCache {
    bool valid = false;
    bool cylindrical = false;
    int canvas_w = 0;
    int canvas_h = 0;
    std::vector<cv::Mat> M_warp;       // planar: T * H_to_ref[i]
    std::vector<cv::Mat> M_inv;        // inverse of M_warp[i] (shared bit-exact with frame 0!)
    std::vector<cv::Mat> warped_masks; // cached masks for naive path
    std::vector<double> exp_offsets;   // folded into warp/blend
    std::vector<cv::Mat> norm_weights; // pre-normalized P6 weights (sum == 1)
    std::vector<PoissonRoiResult> poisson_rois; // cached gain_f32 for replay
    cv::Rect crop_rect;

    // Fast-path precomputed tables (built once after frame 0, zero per-frame recompute)
    bool fast_ready = false;
    std::vector<cv::Rect> active_rois;              // tight ROI per image in crop_rect coords
    std::vector<std::array<double, 9>> m_inv_flat;  // flat double[9] per image
    std::vector<uint8_t> m_is_affine;               // 1 if |m6|,|m7| < 1e-12 (no div per pixel!)
    std::vector<std::array<float, 256>> exp_lut_f;  // exact float LUT matching saturate_cast<uchar>(double(v)+off)
    std::vector<cv::Mat> roi_weights;               // norm_weights cropped to active_rois[i] (contiguous CV_32FC1)
    std::vector<std::vector<RowSpan>> row_spans;    // per crop row: ordered (0..N-1) active spans
    cv::Mat crop_gain_f32;                          // baked Poisson gain in crop_rect coords (CV_32FC3)
    std::vector<uint8_t> row_has_gain;              // per crop row flag

    // Reusable scratch buffers (zero per-frame alloc in steady state)
    std::vector<cv::Mat> warp_bufs;
    cv::Mat accum_buf;
    cv::Mat pano_buf;
    cv::Mat out_crop_buf;
};

void build_steady_fast_tables(SteadyStateCache& cache) {
    const int n = static_cast<int>(cache.M_warp.size());
    const int cw = cache.crop_rect.width;
    const int ch = cache.crop_rect.height;
    const int cx0 = cache.crop_rect.x;
    const int cy0 = cache.crop_rect.y;

    cache.active_rois.assign(n, cv::Rect());
    cache.m_inv_flat.resize(n);
    cache.m_is_affine.assign(n, 0);
    cache.exp_lut_f.resize(n);
    cache.roi_weights.resize(n);
    cache.row_spans.assign(ch, {});

    for (int i = 0; i < n; ++i) {
        const double off = cache.exp_offsets[i];
        const bool has_off = (std::abs(off) >= 1e-4);
        for (int v = 0; v < 256; ++v) {
            uchar q = has_off ? cv::saturate_cast<uchar>(static_cast<double>(v) + off)
                              : static_cast<uchar>(v);
            cache.exp_lut_f[i][v] = static_cast<float>(q);
        }

        const cv::Mat& Mi = cache.M_inv[i];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cache.m_inv_flat[i][r * 3 + c] = Mi.at<double>(r, c);
            }
        }
        cache.m_is_affine[i] = (std::abs(cache.m_inv_flat[i][6]) < 1e-12 &&
                                std::abs(cache.m_inv_flat[i][7]) < 1e-12) ? 1 : 0;

        // Find exact contiguous w > 0 runs per row inside crop_rect (eliminates inner if(w>0) branch!)
        int min_x = cw, max_x = -1, min_y = ch, max_y = -1;
        for (int ry = 0; ry < ch; ++ry) {
            const float* wp = cache.norm_weights[i].ptr<float>(cy0 + ry) + cx0;
            int rx = 0;
            while (rx < cw) {
                while (rx < cw && wp[rx] <= 0.0f) ++rx;
                if (rx >= cw) break;
                int run_start = rx;
                while (rx < cw && wp[rx] > 0.0f) ++rx;
                int run_end = rx;
                min_x = std::min(min_x, run_start);
                max_x = std::max(max_x, run_end);
                min_y = std::min(min_y, ry);
                max_y = std::max(max_y, ry + 1);
                cache.row_spans[ry].push_back({i, run_start, run_end});
            }
        }

        if (max_x > min_x && max_y > min_y) {
            cv::Rect r_crop(min_x, min_y, max_x - min_x, max_y - min_y);
            cache.active_rois[i] = r_crop;
            cv::Rect r_canvas(cx0 + r_crop.x, cy0 + r_crop.y, r_crop.width, r_crop.height);
            cache.roi_weights[i] = cache.norm_weights[i](r_canvas).clone();
        }
    }

    // Bake all Poisson ROI gain_f32 maps directly into crop_rect coordinates
    cache.row_has_gain.assign(ch, 0);
    if (!cache.poisson_rois.empty()) {
        cache.crop_gain_f32 = cv::Mat::zeros(ch, cw, CV_32FC3);
        for (const auto& pr : cache.poisson_rois) {
            if (!pr.applied || pr.gain_f32.empty()) continue;
            cv::Rect inter = pr.roi & cache.crop_rect;
            if (inter.empty()) continue;
            for (int y = inter.y; y < inter.y + inter.height; ++y) {
                int cy = y - cy0;
                int gy = y - pr.roi.y;
                cv::Vec3f* dst_g = cache.crop_gain_f32.ptr<cv::Vec3f>(cy) + (inter.x - cx0);
                const cv::Vec3f* src_g = pr.gain_f32.ptr<cv::Vec3f>(gy) + (inter.x - pr.roi.x);
                bool any_nz = false;
                for (int k = 0; k < inter.width; ++k) {
                    dst_g[k] += src_g[k];
                    if (src_g[k][0] != 0.0f || src_g[k][1] != 0.0f || src_g[k][2] != 0.0f) {
                        any_nz = true;
                    }
                }
                if (any_nz) cache.row_has_gain[cy] = 1;
            }
        }
    }

    cache.out_crop_buf.create(ch, cw, CV_8UC3);
    cache.fast_ready = true;
}

struct SteadyTiming {
    double warp_ms = 0.0;
    double blend_ms = 0.0;
    double gain_ms = 0.0;
    double crop_ms = 0.0;
    double total_ms = 0.0;
};

cv::Mat render_steady_frame_fast(
    const std::vector<cv::Mat>& images,
    SteadyStateCache& cache,
    SteadyTiming& tm)
{
    if (!cache.fast_ready) {
        build_steady_fast_tables(cache);
    }
    const int cw = cache.crop_rect.width;
    const int ch = cache.crop_rect.height;
    const int cx0 = cache.crop_rect.x;
    const int cy0 = cache.crop_rect.y;
    const bool has_any_gain = !cache.crop_gain_f32.empty();
    const auto t0 = std::chrono::steady_clock::now();

    // Single fused OpenMP multi-core pass: warp + LUT exposure + pre-normalized blend + Poisson gain + direct crop!
    // Zero intermediate warp_bufs, zero full-canvas accum_buf, zero per-frame heap allocation!
    const size_t need = static_cast<size_t>(cw) * 3;
    #pragma omp parallel
    {
        thread_local std::vector<float> row_acc;
        if (row_acc.size() < need) row_acc.resize(need);

        #pragma omp for schedule(static)
        for (int ry = 0; ry < ch; ++ry) {
            std::fill(row_acc.begin(), row_acc.begin() + need, 0.0f);
            const int cy = cy0 + ry;

            const auto& spans = cache.row_spans[ry];
            for (const auto& sp : spans) {
                const int i = sp.img_idx;
                const cv::Mat& src = images[i];
                const uchar* __restrict src_data = src.data;
                const size_t src_step = src.step;
                const int src_w = src.cols;
                const int src_h = src.rows;
                const cv::Rect& ar = cache.active_rois[i];
                const int local_y = ry - ar.y;
                const int local_x0 = sp.x0 - ar.x;
                const int len = sp.x1 - sp.x0;

                const float* __restrict w_row = cache.roi_weights[i].ptr<float>(local_y) + local_x0;
                const float* __restrict lut = cache.exp_lut_f[i].data();
                float* __restrict acc = row_acc.data() + static_cast<size_t>(sp.x0) * 3;

                const auto& m = cache.m_inv_flat[i];
                const double X0 = m[1] * cy + m[2];
                const double Y0 = m[4] * cy + m[5];
                const double W0 = m[7] * cy + m[8];

                if (cache.m_is_affine[i]) {
                    const double inv_m8 = (std::abs(m[8]) > 1e-12) ? (1.0 / m[8]) : 1.0;
                    const double ax = m[0] * inv_m8;
                    const double ay = m[3] * inv_m8;
                    const double bx = X0 * inv_m8;
                    const double by = Y0 * inv_m8;
                    const int cx_base = cx0 + sp.x0;

                    // Check if the entire affine span lies strictly inside [0, W-1) x [0, H-1) (zero bounds branches!)
                    const double sx0 = ax * cx_base + bx;
                    const double sy0 = ay * cx_base + by;
                    const double sx1 = ax * (cx_base + len - 1) + bx;
                    const double sy1 = ay * (cx_base + len - 1) + by;
                    const double lim_x = static_cast<double>(src_w - 1);
                    const double lim_y = static_cast<double>(src_h - 1);
                    const bool strictly_inside =
                        (sx0 >= 0.0 && sx0 < lim_x && sx1 >= 0.0 && sx1 < lim_x &&
                         sy0 >= 0.0 && sy0 < lim_y && sy1 >= 0.0 && sy1 < lim_y);

                    if (strictly_inside) {
                        const bool is_pure_trans = (std::abs(ax - 1.0) < 1e-12 && std::abs(ay) < 1e-12);
                        if (is_pure_trans) {
                            // Pure translation: y0, fy, fx, w00..w11 and row pointers r0/r1 are CONSTANT for the entire row!
                            const int y0 = static_cast<int>(sy0);
                            const float fy = static_cast<float>(sy0 - static_cast<double>(y0));
                            const int x0_base = static_cast<int>(sx0);
                            const float fx = static_cast<float>(sx0 - static_cast<double>(x0_base));
                            const uchar* __restrict r0 = src_data + static_cast<size_t>(y0) * src_step + x0_base * 3;
                            const uchar* __restrict r1 = r0 + src_step;
                            if (fx == 0.0f && fy == 0.0f) {
                                for (int k = 0; k < len; ++k) {
                                    const float w = w_row[k];
                                    const uchar* p = r0 + k * 3;
                                    acc[3 * k + 0] += lut[p[0]] * w;
                                    acc[3 * k + 1] += lut[p[1]] * w;
                                    acc[3 * k + 2] += lut[p[2]] * w;
                                }
                            } else {
                                const float omx = 1.0f - fx;
                                const float omy = 1.0f - fy;
                                const float w00 = omx * omy;
                                const float w10 = fx * omy;
                                const float w01 = omx * fy;
                                const float w11 = fx * fy;
                                for (int k = 0; k < len; ++k) {
                                    const float w = w_row[k];
                                    const uchar* p0 = r0 + k * 3;
                                    const uchar* p1 = r1 + k * 3;
                                    const uchar b = static_cast<uchar>(p0[0] * w00 + p0[3] * w10 + p1[0] * w01 + p1[3] * w11 + 0.5f);
                                    const uchar g = static_cast<uchar>(p0[1] * w00 + p0[4] * w10 + p1[1] * w01 + p1[4] * w11 + 0.5f);
                                    const uchar r = static_cast<uchar>(p0[2] * w00 + p0[5] * w10 + p1[2] * w01 + p1[5] * w11 + 0.5f);
                                    acc[3 * k + 0] += lut[b] * w;
                                    acc[3 * k + 1] += lut[g] * w;
                                    acc[3 * k + 2] += lut[r] * w;
                                }
                            }
                        } else {
                            for (int k = 0; k < len; ++k) {
                                const float w = w_row[k];
                                const int cx = cx_base + k;
                                cv::Vec3b px;
                                sample_bilinear_bgr_interior(src_data, src_step,
                                                             ax * cx + bx, ay * cx + by, px);
                                acc[3 * k + 0] += lut[px[0]] * w;
                                acc[3 * k + 1] += lut[px[1]] * w;
                                acc[3 * k + 2] += lut[px[2]] * w;
                            }
                        }
                    } else {
                        for (int k = 0; k < len; ++k) {
                            const float w = w_row[k];
                            const int cx = cx_base + k;
                            cv::Vec3b px;
                            sample_bilinear_bgr_raw(src_data, src_step, src_w, src_h,
                                                    ax * cx + bx, ay * cx + by, px);
                            acc[3 * k + 0] += lut[px[0]] * w;
                            acc[3 * k + 1] += lut[px[1]] * w;
                            acc[3 * k + 2] += lut[px[2]] * w;
                        }
                    }
                } else {
                    const int cx_base = cx0 + sp.x0;
                    for (int k = 0; k < len; ++k) {
                        const float w = w_row[k];
                        const int cx = cx_base + k;
                        const double denom = m[6] * cx + W0;
                        cv::Vec3b px(0, 0, 0);
                        if (std::abs(denom) >= 1e-12) {
                            const double inv_w = 1.0 / denom;
                            sample_bilinear_bgr_raw(src_data, src_step, src_w, src_h,
                                                    (m[0] * cx + X0) * inv_w,
                                                    (m[3] * cx + Y0) * inv_w, px);
                        }
                        acc[3 * k + 0] += lut[px[0]] * w;
                        acc[3 * k + 1] += lut[px[1]] * w;
                        acc[3 * k + 2] += lut[px[2]] * w;
                    }
                }
            }

            cv::Vec3b* out_row = cache.out_crop_buf.ptr<cv::Vec3b>(ry);
            const float* acc = row_acc.data();
            if (has_any_gain && cache.row_has_gain[ry]) {
                const cv::Vec3f* g_row = cache.crop_gain_f32.ptr<cv::Vec3f>(ry);
                for (int rx = 0; rx < cw; ++rx) {
                    uchar b = cv::saturate_cast<uchar>(acc[3 * rx + 0] + 0.5f);
                    uchar g = cv::saturate_cast<uchar>(acc[3 * rx + 1] + 0.5f);
                    uchar r = cv::saturate_cast<uchar>(acc[3 * rx + 2] + 0.5f);
                    out_row[rx][0] = cv::saturate_cast<uchar>(static_cast<float>(b) + g_row[rx][0]);
                    out_row[rx][1] = cv::saturate_cast<uchar>(static_cast<float>(g) + g_row[rx][1]);
                    out_row[rx][2] = cv::saturate_cast<uchar>(static_cast<float>(r) + g_row[rx][2]);
                }
            } else {
                for (int rx = 0; rx < cw; ++rx) {
                    out_row[rx][0] = cv::saturate_cast<uchar>(acc[3 * rx + 0] + 0.5f);
                    out_row[rx][1] = cv::saturate_cast<uchar>(acc[3 * rx + 1] + 0.5f);
                    out_row[rx][2] = cv::saturate_cast<uchar>(acc[3 * rx + 2] + 0.5f);
                }
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double total = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tm.warp_ms = 0.0;      // fused into single pass
    tm.blend_ms = total;   // single fused warp+exp+blend+gain+crop pass
    tm.gain_ms = 0.0;
    tm.crop_ms = 0.0;
    tm.total_ms = total;
    return cache.out_crop_buf;
}

cv::Mat render_steady_frame_naive(
    const std::vector<cv::Mat>& images,
    SteadyStateCache& cache,
    SteadyTiming& tm)
{
    const int n = static_cast<int>(images.size());
    const auto t0 = std::chrono::steady_clock::now();

    // 1. Full-canvas warp per frame (naive multi-pass baseline)
    if (cache.warp_bufs.size() != static_cast<size_t>(n)) {
        cache.warp_bufs.resize(n);
    }
    for (int i = 0; i < n; ++i) {
        warp_planar_exact(images[i], cache.M_inv[i], cache.canvas_w, cache.canvas_h,
                          cache.warp_bufs[i], nullptr);
    }
    const auto t1 = std::chrono::steady_clock::now();

    // 2. Folded exposure offset + pre-normalized weighted blend (pass 0 is_init=1 direct write, no wsum/div)
    if (cache.accum_buf.rows != cache.canvas_h || cache.accum_buf.cols != cache.canvas_w) {
        cache.accum_buf.create(cache.canvas_h, cache.canvas_w, CV_32FC3);
    }
    for (int i = 0; i < n; ++i) {
        const bool is_init = (i == 0);
        const double off = cache.exp_offsets[i];
        const bool has_off = (std::abs(off) >= 1e-4);
        for (int y = 0; y < cache.canvas_h; ++y) {
            const float* wp = cache.norm_weights[i].ptr<float>(y);
            const uchar* mp = cache.warped_masks[i].ptr<uchar>(y);
            const cv::Vec3b* sp = cache.warp_bufs[i].ptr<cv::Vec3b>(y);
            cv::Vec3f* ap = cache.accum_buf.ptr<cv::Vec3f>(y);
            if (is_init) {
                for (int x = 0; x < cache.canvas_w; ++x) {
                    float w = wp[x];
                    if (w > 0.0f) {
                        uchar b = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][0]) + off) : sp[x][0];
                        uchar g = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][1]) + off) : sp[x][1];
                        uchar r = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][2]) + off) : sp[x][2];
                        ap[x][0] = static_cast<float>(b) * w;
                        ap[x][1] = static_cast<float>(g) * w;
                        ap[x][2] = static_cast<float>(r) * w;
                    } else {
                        ap[x] = cv::Vec3f(0.0f, 0.0f, 0.0f);
                    }
                }
            } else {
                for (int x = 0; x < cache.canvas_w; ++x) {
                    float w = wp[x];
                    if (w > 0.0f) {
                        uchar b = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][0]) + off) : sp[x][0];
                        uchar g = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][1]) + off) : sp[x][1];
                        uchar r = (has_off && mp[x]) ? cv::saturate_cast<uchar>(static_cast<double>(sp[x][2]) + off) : sp[x][2];
                        ap[x][0] += static_cast<float>(b) * w;
                        ap[x][1] += static_cast<float>(g) * w;
                        ap[x][2] += static_cast<float>(r) * w;
                    }
                }
            }
        }
    }

    if (cache.pano_buf.rows != cache.canvas_h || cache.pano_buf.cols != cache.canvas_w) {
        cache.pano_buf.create(cache.canvas_h, cache.canvas_w, CV_8UC3);
    }
    for (int y = 0; y < cache.canvas_h; ++y) {
        const cv::Vec3f* ap = cache.accum_buf.ptr<cv::Vec3f>(y);
        cv::Vec3b* dp = cache.pano_buf.ptr<cv::Vec3b>(y);
        for (int x = 0; x < cache.canvas_w; ++x) {
            dp[x][0] = cv::saturate_cast<uchar>(ap[x][0] + 0.5f);
            dp[x][1] = cv::saturate_cast<uchar>(ap[x][1] + 0.5f);
            dp[x][2] = cv::saturate_cast<uchar>(ap[x][2] + 0.5f);
        }
    }
    const auto t2 = std::chrono::steady_clock::now();

    // 3. Poisson gain replay (poisson_gain_add)
    for (const auto& pr : cache.poisson_rois) {
        if (!pr.applied || pr.gain_f32.empty()) continue;
        const cv::Rect& r = pr.roi;
        for (int ry = 0; ry < r.height; ++ry) {
            cv::Vec3b* dp = cache.pano_buf.ptr<cv::Vec3b>(r.y + ry) + r.x;
            const cv::Vec3f* gp = pr.gain_f32.ptr<cv::Vec3f>(ry);
            for (int rx = 0; rx < r.width; ++rx) {
                dp[rx][0] = cv::saturate_cast<uchar>(static_cast<float>(dp[rx][0]) + gp[rx][0]);
                dp[rx][1] = cv::saturate_cast<uchar>(static_cast<float>(dp[rx][1]) + gp[rx][1]);
                dp[rx][2] = cv::saturate_cast<uchar>(static_cast<float>(dp[rx][2]) + gp[rx][2]);
            }
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    // 4. Crop with cached crop_rect (Pitfall #4: clone!)
    cv::Mat out = cache.pano_buf(cache.crop_rect).clone();
    const auto t4 = std::chrono::steady_clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    tm.warp_ms = ms(t0, t1);
    tm.blend_ms = ms(t1, t2);
    tm.gain_ms = ms(t2, t3);
    tm.crop_ms = ms(t3, t4);
    tm.total_ms = ms(t0, t4);
    return out;
}

void run_pass_diag(const cv::Mat& frame0, const cv::Mat& frameN, int frame_idx) {
    if (frame0.size() != frameN.size() || frame0.type() != frameN.type()) {
        std::cout << "[PASS_DIAG] MISMATCH size/type between frame0 and frame" << frame_idx << "\n";
        return;
    }
    double sum_d = 0.0;
    int max_d = 0;
    int64_t n_gt1 = 0;
    int64_t n_gt8 = 0;
    int min_col = frame0.cols;
    int max_col = -1;
    const int64_t total_vals = static_cast<int64_t>(frame0.rows) * frame0.cols * 3;

    for (int y = 0; y < frame0.rows; ++y) {
        const cv::Vec3b* p0 = frame0.ptr<cv::Vec3b>(y);
        const cv::Vec3b* pN = frameN.ptr<cv::Vec3b>(y);
        for (int x = 0; x < frame0.cols; ++x) {
            int pix_max = 0;
            for (int c = 0; c < 3; ++c) {
                int d = std::abs(static_cast<int>(p0[x][c]) - static_cast<int>(pN[x][c]));
                sum_d += d;
                if (d > max_d) max_d = d;
                if (d > pix_max) pix_max = d;
            }
            if (pix_max > 1) ++n_gt1;
            if (pix_max > 8) {
                ++n_gt8;
                min_col = std::min(min_col, x);
                max_col = std::max(max_col, x);
            }
        }
    }
    double mean_d = (total_vals > 0) ? (sum_d / static_cast<double>(total_vals)) : 0.0;
    std::cout << "[PASS_DIAG] frame0 vs frame" << frame_idx
              << ": mean|d|=" << std::fixed << std::setprecision(4) << mean_d
              << " max=" << max_d
              << " n(>1)=" << n_gt1
              << " n(>8)=" << n_gt8
              << " bigdiff_col_range=";
    if (max_col >= min_col) {
        std::cout << "[" << min_col << ".." << max_col << "]";
    } else {
        std::cout << "none";
    }
    std::cout << "\n";
}

std::string resolve_xfeat_model_path(const char* argv0) {
    auto exists_safe = [](const std::string& s) -> bool {
        std::error_code ec;
        try {
            return fs::exists(fs::path(s), ec);
        } catch (...) {
            return false;
        }
    };
    const char* env_p = std::getenv("XFEAT_MODEL");
    if (env_p && std::string(env_p).size() > 0 && exists_safe(env_p)) {
        return std::string(env_p);
    }
    const std::vector<std::string> rel_candidates = {
        "model/xfeat.onnx",
        "../model/xfeat.onnx",
        "../../model/xfeat.onnx",
        "../../../model/xfeat.onnx",
    };
    for (const auto& c : rel_candidates) {
        if (exists_safe(c)) return c;
    }
    try {
        std::error_code ec;
        fs::path exe_dir = fs::path(argv0).parent_path();
        for (const auto& rel : {"../../../model/xfeat.onnx", "model/xfeat.onnx"}) {
            fs::path p = exe_dir / rel;
            if (fs::exists(p, ec)) return p.string();
        }
    } catch (...) {}
    return "model/xfeat.onnx";
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }

    if (cfg.warp_mode != "planar" && cfg.warp_mode != "cylindrical") {
        std::cerr << "[ERROR] Unsupported --warp mode: " << cfg.warp_mode << " (use planar|cylindrical).\n";
        return 2;
    }

    const auto t_total_start = std::chrono::steady_clock::now();

    // 1. Load images
    const auto t_read_start = std::chrono::steady_clock::now();
    const int n = static_cast<int>(cfg.image_paths.size());
    std::vector<cv::Mat> images(n);
    for (int i = 0; i < n; ++i) {
        images[i] = read_image_safe(path_from_cli(cfg.image_paths[i]));
        if (images[i].empty()) {
            std::cerr << "[ERROR] Failed to read image: " << cfg.image_paths[i] << "\n";
            return 1;
        }
    }
    const auto t_read_end = std::chrono::steady_clock::now();

    // 2. Feature extraction (XFeat / SIFT / ORB)
    const auto t_feat_start = std::chrono::steady_clock::now();
    cv::Ptr<cv::Feature2D> detector;
    std::unique_ptr<XFeatOnnx> xfeat;
    int norm_type = cv::NORM_L2;
    float match_ratio = 0.75f;
    const int effective_kp = (cfg.adaptive_kp > 0) ? cfg.adaptive_kp : cfg.max_keypoints;
    const bool grid_mode = (cfg.grid_mode == "grid");

    if (cfg.feature_method == "xfeat") {
        std::string model_path = resolve_xfeat_model_path(argv[0]);
        xfeat = std::make_unique<XFeatOnnx>(model_path, 480, 640, effective_kp, grid_mode);
        if (!xfeat->isValid()) {
            std::cerr << "[ERROR] Failed to initialize XFeat ONNX backend (model: " << model_path << ")\n";
            return 1;
        }
        norm_type = cv::NORM_L2;
        match_ratio = 0.80f;
    } else if (cfg.feature_method == "sift") {
        detector = cv::SIFT::create(effective_kp);
        norm_type = cv::NORM_L2;
        match_ratio = 0.75f;
    } else if (cfg.feature_method == "orb") {
        detector = cv::ORB::create(effective_kp);
        norm_type = cv::NORM_HAMMING;
        match_ratio = 0.75f;
    } else {
        std::cerr << "[ERROR] Unsupported feature method: " << cfg.feature_method << "\n";
        return 1;
    }

    std::vector<cv::Mat> grays(n);
    std::vector<std::vector<cv::KeyPoint>> keypoints(n);
    std::vector<cv::Mat> descriptors(n);
    for (int i = 0; i < n; ++i) {
        cv::cvtColor(images[i], grays[i], cv::COLOR_BGR2GRAY);
        if (xfeat) {
            xfeat->detectAndCompute(images[i], keypoints[i], descriptors[i]);
        } else {
            detector->detectAndCompute(grays[i], cv::noArray(), keypoints[i], descriptors[i]);
        }
        std::cout << "[P0] Image " << i << " (" << images[i].cols << "x" << images[i].rows
                  << "): " << keypoints[i].size() << " keypoints (" << cfg.feature_method
                  << (grid_mode ? ",grid" : "") << ")\n";
    }
    const auto t_feat_end = std::chrono::steady_clock::now();

    // 3~5. Registration & Warping (Planar channel vs P9 Cylindrical channel)
    const auto t_match_start = std::chrono::steady_clock::now();
    const int ref_idx = n / 2;
    std::vector<cv::Mat> H_to_ref(n);
    std::vector<cv::Mat> M_warp_planar(n);
    std::vector<cv::Mat> M_inv_planar(n);
    int canvas_w = 0, canvas_h = 0;
    std::vector<cv::Mat> warped_imgs(n);
    std::vector<cv::Mat> warped_masks(n);
    std::chrono::steady_clock::time_point t_match_end;
    std::chrono::steady_clock::time_point t_warp_start;

    double ransac_thresh = 4.0;
    bool mutual_check = false;
    bool use_lk_refine = false;
    if (xfeat && !images.empty()) {
        double scale_x = static_cast<double>(images[0].cols) / static_cast<double>(std::max(1, xfeat->fixedWidth()));
        double scale_y = static_cast<double>(images[0].rows) / static_cast<double>(std::max(1, xfeat->fixedHeight()));
        double scale_max = std::max(scale_x, scale_y);
        ransac_thresh = std::clamp(2.5 * scale_max, 4.0, 16.0);
        mutual_check = true;
        use_lk_refine = (scale_max > 1.5) && !env_flag_enabled("NO_LK_REFINE");
    }

    if (cfg.warp_mode == "cylindrical") {
        std::cout << "[P3] gauge_fix=OFF (bypassed in cylindrical mode)\n";
        t_match_end = std::chrono::steady_clock::now();
        t_warp_start = t_match_end;
        if (!run_cylindrical_warp_pipeline(images, grays, keypoints, descriptors, norm_type,
                                           match_ratio, ransac_thresh, mutual_check, use_lk_refine, ref_idx,
                                           warped_imgs, warped_masks, canvas_w, canvas_h)) {
            return 1;
        }
    } else {
        H_to_ref[ref_idx] = cv::Mat::eye(3, 3, CV_64F);

        const bool adaptive_dof = !cfg.no_adaptive_dof;
        const bool phase_refine = !env_flag_enabled("NO_PHASE_REFINE");
        std::cout << "[P1] adaptive_dof=" << (adaptive_dof ? "ON" : "OFF")
                  << ", [P2] phase_refine=" << (phase_refine ? "ON" : "OFF") << "\n";

        // Chain left side: ref_idx-1 down to 0 (src=i -> dst=i+1)
        for (int i = ref_idx - 1; i >= 0; --i) {
            PairMatchResult pm = match_pair(keypoints[i], descriptors[i],
                                            keypoints[i + 1], descriptors[i + 1], norm_type, adaptive_dof, match_ratio);
            std::cout << "[P1] Pair (" << i << " -> " << (i + 1) << "): good=" << pm.good_matches
                      << ", inliers=" << pm.inliers
                      << ", chosen=" << pm.dof_model << "(" << pm.dof << ")"
                      << ", err=" << std::fixed << std::setprecision(2) << pm.mean_reproj_err << "px";
            if (adaptive_dof) {
                std::cout << " [T=" << pm.err_trans << ", S=" << pm.err_sim
                          << ", A=" << pm.err_aff << ", H=" << pm.err_full << "]";
            }
            std::cout << "\n";
            if (!pm.ok) {
                std::cerr << "[ERROR] Failed to estimate homography for pair (" << i << " -> " << (i + 1) << ")\n";
                return 1;
            }
            if (phase_refine) {
                PhaseRefineResult pr = refine_homography_phase(pm.H_src_to_dst, grays[i], grays[i + 1]);
                std::cout << "[P2] Pair (" << i << " -> " << (i + 1) << "): " << pr.reason;
                if (pr.attempted) {
                    std::cout << " shift=(" << std::setprecision(2) << pr.dx << "," << pr.dy << ")"
                              << " edge_err " << pr.err_before << "->" << pr.err_after
                              << " p99 " << pr.p99_before << "->" << pr.p99_after;
                }
                std::cout << "\n";
            }
            H_to_ref[i] = mat_mul_3x3(H_to_ref[i + 1], pm.H_src_to_dst);
        }

        // Chain right side: ref_idx+1 up to n-1 (src=i -> dst=i-1)
        for (int i = ref_idx + 1; i < n; ++i) {
            PairMatchResult pm = match_pair(keypoints[i], descriptors[i],
                                            keypoints[i - 1], descriptors[i - 1], norm_type, adaptive_dof, match_ratio);
            std::cout << "[P1] Pair (" << i << " -> " << (i - 1) << "): good=" << pm.good_matches
                      << ", inliers=" << pm.inliers
                      << ", chosen=" << pm.dof_model << "(" << pm.dof << ")"
                      << ", err=" << std::fixed << std::setprecision(2) << pm.mean_reproj_err << "px";
            if (adaptive_dof) {
                std::cout << " [T=" << pm.err_trans << ", S=" << pm.err_sim
                          << ", A=" << pm.err_aff << ", H=" << pm.err_full << "]";
            }
            std::cout << "\n";
            if (!pm.ok) {
                std::cerr << "[ERROR] Failed to estimate homography for pair (" << i << " -> " << (i - 1) << ")\n";
                return 1;
            }
            if (phase_refine) {
                PhaseRefineResult pr = refine_homography_phase(pm.H_src_to_dst, grays[i], grays[i - 1]);
                std::cout << "[P2] Pair (" << i << " -> " << (i - 1) << "): " << pr.reason;
                if (pr.attempted) {
                    std::cout << " shift=(" << std::setprecision(2) << pr.dx << "," << pr.dy << ")"
                              << " edge_err " << pr.err_before << "->" << pr.err_after
                              << " p99 " << pr.p99_before << "->" << pr.p99_after;
                }
                std::cout << "\n";
            }
            H_to_ref[i] = mat_mul_3x3(H_to_ref[i - 1], pm.H_src_to_dst);
        }
        t_match_end = std::chrono::steady_clock::now();

        // P3: Floating reference frame gauge fixing (planar channel only)
        const bool gauge_fix = !env_flag_enabled("NO_GAUGE_FIX");
        if (gauge_fix) {
            GaugeFixResult gf = apply_gauge_fixing(H_to_ref, images);
            std::cout << "[P3] gauge_fix=ON: geom_scale=" << std::fixed << std::setprecision(4) << gf.geom_scale
                      << ", applied_scale=" << gf.applied_scale
                      << ", pca_tilt=" << std::setprecision(2) << gf.pca_angle_deg << "deg"
                      << ", applied_rot=" << gf.applied_rot_deg << "deg\n";
        } else {
            std::cout << "[P3] gauge_fix=OFF\n";
        }

        // 4. Compute canvas bounds from all transformed image corners
        double min_x = std::numeric_limits<double>::max();
        double min_y = std::numeric_limits<double>::max();
        double max_x = std::numeric_limits<double>::lowest();
        double max_y = std::numeric_limits<double>::lowest();

        for (int i = 0; i < n; ++i) {
            std::vector<cv::Point2f> corners = {
                cv::Point2f(0.0f, 0.0f),
                cv::Point2f(static_cast<float>(images[i].cols), 0.0f),
                cv::Point2f(static_cast<float>(images[i].cols), static_cast<float>(images[i].rows)),
                cv::Point2f(0.0f, static_cast<float>(images[i].rows))
            };
            std::vector<cv::Point2f> warped_corners;
            cv::perspectiveTransform(corners, warped_corners, H_to_ref[i]);
            double f_min_x = 1e18, f_min_y = 1e18, f_max_x = -1e18, f_max_y = -1e18;
            for (const auto& pt : warped_corners) {
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
                    std::cerr << "[ERROR] Non-finite warped corner on image " << i << "\n";
                    return 1;
                }
                min_x = std::min(min_x, static_cast<double>(pt.x));
                min_y = std::min(min_y, static_cast<double>(pt.y));
                max_x = std::max(max_x, static_cast<double>(pt.x));
                max_y = std::max(max_y, static_cast<double>(pt.y));
                f_min_x = std::min(f_min_x, static_cast<double>(pt.x));
                f_min_y = std::min(f_min_y, static_cast<double>(pt.y));
                f_max_x = std::max(f_max_x, static_cast<double>(pt.x));
                f_max_y = std::max(f_max_y, static_cast<double>(pt.y));
            }
            double det = H_to_ref[i].at<double>(0, 0) * H_to_ref[i].at<double>(1, 1)
                       - H_to_ref[i].at<double>(0, 1) * H_to_ref[i].at<double>(1, 0);
            double scale = std::sqrt(std::abs(det));
            std::cout << "[FOOTPRINT] img " << i << ": "
                      << std::fixed << std::setprecision(1) << (f_max_x - f_min_x) << "x" << (f_max_y - f_min_y)
                      << " (linear_scale=" << std::setprecision(4) << scale << ")\n";
        }

        canvas_w = static_cast<int>(std::ceil(max_x - min_x));
        canvas_h = static_cast<int>(std::ceil(max_y - min_y));
        std::cout << "[P0] Reference frame: " << ref_idx
                  << ", Canvas size: " << canvas_w << "x" << canvas_h << "\n";

        constexpr int kMaxCanvasDim = 20000;
        if (canvas_w <= 0 || canvas_h <= 0 || canvas_w > kMaxCanvasDim || canvas_h > kMaxCanvasDim) {
            std::cerr << "[ERROR] Unreasonable canvas size: " << canvas_w << "x" << canvas_h << "\n";
            return 1;
        }

        cv::Mat T = cv::Mat::eye(3, 3, CV_64F);
        T.at<double>(0, 2) = -min_x;
        T.at<double>(1, 2) = -min_y;

        // 5. Warp to canvas (using shared exact bilinear warp kernel for bit-exact Frame-0/steady parity)
        t_warp_start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            M_warp_planar[i] = mat_mul_3x3(T, H_to_ref[i]);
            cv::invert(M_warp_planar[i], M_inv_planar[i], cv::DECOMP_LU);
            warp_planar_exact(images[i], M_inv_planar[i], canvas_w, canvas_h,
                              warped_imgs[i], &warped_masks[i]);
        }
    }

    // P4: Exposure compensation (overlap-region mean offset, chained outward from ref)
    const bool exposure_comp = !env_flag_enabled("NO_EXPOSURE");
    std::vector<double> exp_offsets(n, 0.0);
    if (exposure_comp) {
        std::cout << "[P4] exposure_comp=ON\n";
        exp_offsets = compute_exposure_offsets(warped_imgs, warped_masks, ref_idx);
        for (int i = 0; i < n; ++i) {
            apply_exposure_offset_inplace(warped_imgs[i], warped_masks[i], exp_offsets[i]);
        }
    } else {
        std::cout << "[P4] exposure_comp=OFF\n";
    }

    // P5: Seam cutting (Dijkstra/DP/Greedy/Voronoi) + Adaptive Feather
    std::vector<cv::Mat> cover_masks(n);
    for (int i = 0; i < n; ++i) {
        cover_masks[i] = warped_masks[i].clone();
    }

    const bool feather_on = !env_flag_enabled("NO_FEATHER");
    std::string active_seam_method = cfg.seam_method;
    if (active_seam_method == "gc") {
        std::cout << "[P5] gc rejected (negative edge weight assertion); falling back to dijkstra\n";
        active_seam_method = "dijkstra";
    }
    std::cout << "[P5] seam_method=" << active_seam_method
              << ", seam_gate=" << std::fixed << std::setprecision(1) << cfg.seam_gate
              << ", adaptive_feather=" << (feather_on ? "ON" : "OFF") << "\n";

    std::vector<SeamCutInfo> seam_cuts;
    // Per-image soft blend weights initialized to 1.0 inside cover_masks
    std::vector<cv::Mat> soft_weights(n);
    for (int i = 0; i < n; ++i) {
        soft_weights[i] = cv::Mat::zeros(canvas_h, canvas_w, CV_32FC1);
        soft_weights[i].setTo(1.0f, cover_masks[i]);
    }

    const bool edge_seam_gate = !env_flag_enabled("NO_EDGE_SEAM_GATE");
    if (active_seam_method != "off") {
        for (int i = 0; i + 1 < n; ++i) {
            cv::Mat ov;
            cv::bitwise_and(warped_masks[i], warped_masks[i + 1], ov);
            int ov_px = cv::countNonZero(ov);
            if (ov_px < 100) continue;

            cv::Rect bbox = cv::boundingRect(ov);
            cv::Mat ga, gb, diff_u8;
            cv::cvtColor(warped_imgs[i](bbox), ga, cv::COLOR_BGR2GRAY);
            cv::cvtColor(warped_imgs[i + 1](bbox), gb, cv::COLOR_BGR2GRAY);
            cv::absdiff(ga, gb, diff_u8);
            double mean_diff = cv::mean(diff_u8, ov(bbox))[0];
            double edge_err = 0.0, edge_p99 = 0.0;
            compute_gray_edge_err(ga, gb, ov(bbox), edge_err, edge_p99);
            const double valid_edge_err = (edge_err < 1e8) ? edge_err : 0.0;

            const double gate_metric = edge_seam_gate ? std::max(mean_diff, valid_edge_err) : mean_diff;
            if (gate_metric <= cfg.seam_gate) {
                std::cout << "[P5] Pair (" << i << "," << (i + 1) << "): mean|diff|="
                          << std::setprecision(2) << mean_diff
                          << ", edge_err=" << valid_edge_err
                          << " <= gate(" << cfg.seam_gate << "), skip cut\n";
                continue;
            }

            // Determine left vs right image
            int left_idx = i, right_idx = i + 1;
            if (mask_center_x(warped_masks[i]) > mask_center_x(warped_masks[i + 1])) {
                std::swap(left_idx, right_idx);
            }

            // Use per-pixel max RGB channel diff as Dijkstra seam cost so color/tint mismatches
            // (e.g., blue sky vs cloud edge) are also avoided, not just grayscale luminance.
            cv::Mat bgr_diff;
            cv::absdiff(warped_imgs[i](bbox), warped_imgs[i + 1](bbox), bgr_diff);
            std::vector<cv::Mat> ch_diffs(3);
            cv::split(bgr_diff, ch_diffs);
            cv::Mat max_rgb_diff;
            cv::max(ch_diffs[0], ch_diffs[1], max_rgb_diff);
            cv::max(max_rgb_diff, ch_diffs[2], max_rgb_diff);

            cv::Mat cost_f;
            max_rgb_diff.convertTo(cost_f, CV_32F);

            // Precompute local gradient magnitude in overlap for smooth-sky/water feather widening
            cv::Mat gx_a, gy_a, grad_a;
            cv::Sobel(ga, gx_a, CV_32F, 1, 0, 3);
            cv::Sobel(ga, gy_a, CV_32F, 0, 1, 3);
            cv::magnitude(gx_a, gy_a, grad_a);
            cv::Mat ov_roi = ov(bbox);
            // Constrain seam to still-alive overlap cover_masks[left] & cover_masks[right]
            // so consecutive seams stay monotonically ordered in 3-way overlaps.
            cv::Mat live_ov;
            cv::bitwise_and(cover_masks[left_idx](bbox), cover_masks[right_idx](bbox), live_ov);
            cv::Mat base_valid = (cv::countNonZero(live_ov) > ov_px / 8) ? live_ov : ov_roi;

            // Keep seam away from outer 12px overlap border so adaptive feather has room on both sides
            cv::Mat seam_valid = base_valid;
            if (bbox.width > 40) {
                cv::Mat k_margin = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(25, 1));
                cv::Mat eroded;
                cv::erode(base_valid, eroded, k_margin);
                if (cv::countNonZero(eroded) > cv::countNonZero(base_valid) / 4) {
                    seam_valid = eroded;
                }
            }

            std::vector<int> local_sx;
            if (active_seam_method == "dijkstra") {
                local_sx = find_seam_dijkstra(cost_f, seam_valid);
            } else if (active_seam_method == "dp") {
                local_sx = find_seam_dp(cost_f, seam_valid);
            } else if (active_seam_method == "greedy") {
                local_sx = find_seam_greedy(cost_f, seam_valid);
            } else {
                local_sx = find_seam_voronoi(seam_valid);
            }

            SeamCutInfo sc;
            sc.left_idx = left_idx;
            sc.right_idx = right_idx;
            sc.ov_bbox = bbox;
            sc.pair_mean_diff = mean_diff;
            sc.seam_x.assign(bbox.height, -1);
            sc.feather_w.assign(bbox.height, 3.0);

            double f_min = 1e9, f_max = 0.0, f_sum = 0.0;
            int f_cnt = 0;

            for (int ry = 0; ry < bbox.height; ++ry) {
                if (local_sx[ry] < 0) continue;
                int sx_canvas = bbox.x + local_sx[ry];
                int cy = bbox.y + ry;
                sc.seam_x[ry] = sx_canvas;

                // Local row diff around seam (+-5px) for adaptive FEATHER(y) = clamp(2.0 * diff(y), 3, 80)
                // On smooth low-gradient rows (sky/water, grad < 15), widen feather up to 80px to suppress Mach bands
                // while keeping sharp high-gradient rows (buildings/text) tight for single-frame clarity.
                const uchar* dp = max_rgb_diff.ptr<uchar>(ry);
                const float* gp = grad_a.ptr<float>(ry);
                const uchar* op = ov_roi.ptr<uchar>(ry);
                double row_d_sum = 0.0;
                double row_g_sum = 0.0;
                int row_d_cnt = 0;
                int rx0 = std::max(0, local_sx[ry] - 5);
                int rx1 = std::min(bbox.width - 1, local_sx[ry] + 5);
                for (int rx = rx0; rx <= rx1; ++rx) {
                    if (op[rx]) {
                        row_d_sum += dp[rx];
                        row_g_sum += gp[rx];
                        ++row_d_cnt;
                    }
                }
                double row_diff = (row_d_cnt > 0) ? (row_d_sum / row_d_cnt) : mean_diff;
                double row_grad = (row_d_cnt > 0) ? (row_g_sum / row_d_cnt) : 30.0;
                double fw = std::clamp(2.0 * row_diff, 3.0, 80.0);
                if (row_grad < 15.0) {
                    double smooth_fw = std::clamp(80.0 * (1.0 - row_grad / 15.0), 3.0, 80.0);
                    fw = std::max(fw, smooth_fw);
                }
                sc.feather_w[ry] = fw;
                f_min = std::min(f_min, fw);
                f_max = std::max(f_max, fw);
                f_sum += fw;
                ++f_cnt;

                // Reassign cover_masks (left of seam -> left_idx, right -> right_idx)
                uchar* ml = cover_masks[left_idx].ptr<uchar>(cy);
                uchar* mr = cover_masks[right_idx].ptr<uchar>(cy);
                float* wl = soft_weights[left_idx].ptr<float>(cy);
                float* wr = soft_weights[right_idx].ptr<float>(cy);
                const uchar* wml = warped_masks[left_idx].ptr<uchar>(cy);
                const uchar* wmr = warped_masks[right_idx].ptr<uchar>(cy);

                const double half_f = feather_on ? (fw * 0.5) : 0.0;

                for (int rx = 0; rx < bbox.width; ++rx) {
                    if (!op[rx]) continue;
                    int cx = bbox.x + rx;
                    // Only clear the losing side (never resurrect pixels already cleared by an earlier seam in 3-way overlaps)
                    if (cx < sx_canvas) {
                        mr[cx] = 0;
                    } else {
                        ml[cx] = 0;
                    }

                    if (!feather_on) {
                        if (cx < sx_canvas) wr[cx] = 0.0f;
                        else wl[cx] = 0.0f;
                    } else if (wml[cx] && wmr[cx] && (ml[cx] || mr[cx])) {
                        double dist = static_cast<double>(cx - sx_canvas);
                        double t = std::clamp((dist + half_f) / (2.0 * half_f), 0.0, 1.0);
                        wl[cx] = static_cast<float>(1.0 - t);
                        wr[cx] = static_cast<float>(t);
                    }
                }
            }

            std::cout << "[P5] Cut (" << left_idx << "|" << right_idx << ") via " << active_seam_method
                      << ": mean|diff|=" << std::setprecision(2) << mean_diff
                      << ", edge_err=" << edge_err
                      << " > gate(" << cfg.seam_gate << "), rows=" << f_cnt
                      << ", feather(min/avg/max)=" << std::setprecision(1)
                      << (f_cnt > 0 ? f_min : 0.0) << "/"
                      << (f_cnt > 0 ? f_sum / f_cnt : 0.0) << "/"
                      << (f_cnt > 0 ? f_max : 0.0) << "px\n";
            seam_cuts.push_back(std::move(sc));
        }
    }

    // P6: Distance-field weighted blending with pre-normalized weights (weight_i = dist_i / sum_j dist_j)
    const bool dist_blend = !env_flag_enabled("NO_DIST_BLEND");
    std::cout << "[P6] dist_blend=" << (dist_blend ? "ON (DIST_L2 mask=3, pre-normalized)" : "OFF (uniform/feather)") << "\n";

    std::vector<cv::Mat> norm_weights(n);
    if (dist_blend) {
        for (int i = 0; i < n; ++i) {
            cv::Mat dt;
            cv::distanceTransform(cover_masks[i], dt, cv::DIST_L2, 3);
            // Guarantee non-zero weight inside cover_masks[i]
            for (int y = 0; y < canvas_h; ++y) {
                const uchar* mp = cover_masks[i].ptr<uchar>(y);
                float* dp = dt.ptr<float>(y);
                for (int x = 0; x < canvas_w; ++x) {
                    if (mp[x] && dp[x] < 1e-3f) dp[x] = 1e-3f;
                }
            }
            norm_weights[i] = dt;
        }
        // Preserve P5 adaptive feather ramps along cut seams
        if (feather_on) {
            for (const auto& sc : seam_cuts) {
                const cv::Rect& bbox = sc.ov_bbox;
                for (int ry = 0; ry < bbox.height; ++ry) {
                    int sx_canvas = sc.seam_x[ry];
                    if (sx_canvas < 0) continue;
                    int cy = bbox.y + ry;
                    double half_f = sc.feather_w[ry] * 0.5;
                    int x0 = std::max(bbox.x, static_cast<int>(std::floor(sx_canvas - half_f)));
                    int x1 = std::min(bbox.x + bbox.width - 1, static_cast<int>(std::ceil(sx_canvas + half_f)));

                    float* wl = norm_weights[sc.left_idx].ptr<float>(cy);
                    float* wr = norm_weights[sc.right_idx].ptr<float>(cy);
                    const uchar* wml = warped_masks[sc.left_idx].ptr<uchar>(cy);
                    const uchar* wmr = warped_masks[sc.right_idx].ptr<uchar>(cy);
                    const uchar* cml = cover_masks[sc.left_idx].ptr<uchar>(cy);
                    const uchar* cmr = cover_masks[sc.right_idx].ptr<uchar>(cy);

                    for (int cx = x0; cx <= x1; ++cx) {
                        if (wml[cx] && wmr[cx] && (cml[cx] || cmr[cx])) {
                            double dist = static_cast<double>(cx - sx_canvas);
                            double t = std::clamp((dist + half_f) / (2.0 * half_f), 0.0, 1.0);
                            float scale = std::max({wl[cx], wr[cx], 1.0f});
                            wl[cx] = static_cast<float>(1.0 - t) * scale;
                            wr[cx] = static_cast<float>(t) * scale;
                        }
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            norm_weights[i] = soft_weights[i];
        }
    }

    // Pre-normalize weights: weight_i = w_i / sum_j w_j so sum_i weight_i == 1
    cv::Mat wsum_tmp = cv::Mat::zeros(canvas_h, canvas_w, CV_32FC1);
    for (int i = 0; i < n; ++i) {
        cv::add(wsum_tmp, norm_weights[i], wsum_tmp);
    }

    cv::Mat union_mask = cv::Mat::zeros(canvas_h, canvas_w, CV_8UC1);
    for (int i = 0; i < n; ++i) {
        cv::bitwise_or(union_mask, warped_masks[i], union_mask);
    }

    int zero_weight_holes = 0;
    double max_norm_err = 0.0;
    for (int y = 0; y < canvas_h; ++y) {
        const float* sp = wsum_tmp.ptr<float>(y);
        const uchar* up = union_mask.ptr<uchar>(y);
        for (int x = 0; x < canvas_w; ++x) {
            float s = sp[x];
            if (s > 1e-6f) {
                float inv = 1.0f / s;
                float check = 0.0f;
                for (int i = 0; i < n; ++i) {
                    float& wi = norm_weights[i].at<float>(y, x);
                    wi *= inv;
                    check += wi;
                }
                max_norm_err = std::max(max_norm_err, std::abs(static_cast<double>(check) - 1.0));
            } else if (up[x]) {
                // Fallback if a union pixel lost weight: assign equally to covering warped_masks
                int cnt = 0;
                for (int i = 0; i < n; ++i) {
                    if (warped_masks[i].at<uchar>(y, x)) ++cnt;
                }
                if (cnt > 0) {
                    float w = 1.0f / static_cast<float>(cnt);
                    for (int i = 0; i < n; ++i) {
                        if (warped_masks[i].at<uchar>(y, x)) norm_weights[i].at<float>(y, x) = w;
                    }
                }
                ++zero_weight_holes;
            }
        }
    }
    std::cout << "[P6] pre-norm check: max|sum(w)-1|=" << std::scientific << std::setprecision(2)
              << max_norm_err << std::fixed << ", repaired_zero_holes=" << zero_weight_holes << "\n";

    // Blend loop: no wsum read/write, no final division; pass 0 writes directly (is_init=1)
    cv::Mat accum(canvas_h, canvas_w, CV_32FC3);
    for (int i = 0; i < n; ++i) {
        const bool is_init = (i == 0);
        for (int y = 0; y < canvas_h; ++y) {
            const float* wp = norm_weights[i].ptr<float>(y);
            const cv::Vec3b* sp = warped_imgs[i].ptr<cv::Vec3b>(y);
            cv::Vec3f* ap = accum.ptr<cv::Vec3f>(y);
            if (is_init) {
                for (int x = 0; x < canvas_w; ++x) {
                    float w = wp[x];
                    ap[x][0] = static_cast<float>(sp[x][0]) * w;
                    ap[x][1] = static_cast<float>(sp[x][1]) * w;
                    ap[x][2] = static_cast<float>(sp[x][2]) * w;
                }
            } else {
                for (int x = 0; x < canvas_w; ++x) {
                    float w = wp[x];
                    if (w > 0.0f) {
                        ap[x][0] += static_cast<float>(sp[x][0]) * w;
                        ap[x][1] += static_cast<float>(sp[x][1]) * w;
                        ap[x][2] += static_cast<float>(sp[x][2]) * w;
                    }
                }
            }
        }
    }

    cv::Mat panorama(canvas_h, canvas_w, CV_8UC3);
    for (int y = 0; y < canvas_h; ++y) {
        const cv::Vec3f* ap = accum.ptr<cv::Vec3f>(y);
        cv::Vec3b* dp = panorama.ptr<cv::Vec3b>(y);
        for (int x = 0; x < canvas_w; ++x) {
            dp[x][0] = cv::saturate_cast<uchar>(ap[x][0] + 0.5f);
            dp[x][1] = cv::saturate_cast<uchar>(ap[x][1] + 0.5f);
            dp[x][2] = cv::saturate_cast<uchar>(ap[x][2] + 0.5f);
        }
    }
    const auto t_warp_end = std::chrono::steady_clock::now();

    // P7: Poisson ROI exposure balancing on cut seams (Dirichlet pinned to dst outside strict interior)
    const bool poisson_on = !env_flag_enabled("NO_POISSON");
    const bool verify_poisson = env_flag_enabled("VERIFY_POISSON");
    std::vector<PoissonRoiResult> poisson_rois;
    if (poisson_on && !seam_cuts.empty()) {
        if (!feather_on) {
            std::cout << "[P7] WARNING: NO_FEATHER=1 active; hard-cut + Poisson may overshoot (feather+Poisson are paired)\n";
        }
        std::cout << "[P7] poisson_roi=ON (rois=" << seam_cuts.size() << ")\n";
        for (const auto& sc : seam_cuts) {
            // Build tight seam bounding box from seam_x
            int sx_min = canvas_w, sx_max = 0, sy_min = canvas_h, sy_max = 0;
            for (int ry = 0; ry < sc.ov_bbox.height; ++ry) {
                if (sc.seam_x[ry] >= 0) {
                    sx_min = std::min(sx_min, sc.seam_x[ry]);
                    sx_max = std::max(sx_max, sc.seam_x[ry]);
                    sy_min = std::min(sy_min, sc.ov_bbox.y + ry);
                    sy_max = std::max(sy_max, sc.ov_bbox.y + ry);
                }
            }
            if (sx_min > sx_max || sy_min > sy_max) continue;
            cv::Rect seam_tight(sx_min, sy_min, sx_max - sx_min + 1, sy_max - sy_min + 1);

            // Solve Dirichlet Poisson for right_idx's covered region inside seam ROI (src = warped right image, dst = blended pano)
            PoissonRoiResult pr = solve_poisson_roi_dirichlet(
                panorama, warped_imgs[sc.right_idx], cover_masks[sc.right_idx],
                seam_tight, verify_poisson, &sc);
            if (pr.applied) {
                std::cout << "[P7] ROI (" << sc.left_idx << "|" << sc.right_idx << ") "
                          << pr.roi.width << "x" << pr.roi.height
                          << " @(" << pr.roi.x << "," << pr.roi.y << ")";
                if (pr.vs_seamless_mean >= 0.0) {
                    std::cout << " vs seamlessClone: mean|d|=" << std::fixed << std::setprecision(2)
                              << pr.vs_seamless_mean << " max=" << pr.vs_seamless_max;
                }
                std::cout << "\n";
                poisson_rois.push_back(std::move(pr));
            }
        }
    } else {
        std::cout << "[P7] poisson_roi=" << (poisson_on ? "ON (0 cut seams)" : "OFF") << "\n";
    }

    // P5/P7 cross-seam brightness jump evaluation (W=10px left/right)
    for (const auto& sc : seam_cuts) {
        SeamJumpStats js = evaluate_cross_seam_jump(panorama, sc, 10);
        std::cout << "[P5-JUMP] Seam (" << sc.left_idx << "|" << sc.right_idx
                  << ", W=10): rows=" << js.rows
                  << " mean=" << std::fixed << std::setprecision(2) << js.mean
                  << " median=" << js.median
                  << " p90=" << js.p90
                  << " p99=" << js.p99
                  << " max=" << js.max_val << "\n";
    }

    // Adjacent-pair overlap alignment metrics (baseline for P1/P2/P4/P5)
    double total_ov_diff = 0.0;
    double total_edge_err = 0.0;
    int valid_pairs = 0;
    for (int i = 0; i + 1 < n; ++i) {
        OverlapStats st = compute_overlap_stats(warped_imgs[i], warped_masks[i],
                                                warped_imgs[i + 1], warped_masks[i + 1]);
        std::cout << "[P0] Overlap (" << i << "," << (i + 1) << "): pixels=" << st.pixels
                  << ", mean|diff|=" << std::fixed << std::setprecision(2) << st.mean_abs_diff
                  << ", edge_err=" << st.edge_err
                  << ", edge_p99=" << st.edge_p99 << "\n";
        if (st.pixels > 0) {
            total_ov_diff += st.mean_abs_diff;
            total_edge_err += st.edge_err;
            ++valid_pairs;
        }
    }
    if (valid_pairs > 0) {
        std::cout << "[P0] Avg overlap mean|diff|=" << std::fixed << std::setprecision(2)
                  << (total_ov_diff / valid_pairs)
                  << ", avg edge_err=" << (total_edge_err / valid_pairs) << "\n";
    }

    // P12: Crop black borders using pure-geometry union of cover_masks (O(rows*cols) monotonic stack)
    const bool crop_black = !env_flag_enabled("NO_CROP");
    cv::Rect crop_rect(0, 0, canvas_w, canvas_h);
    if (crop_black) {
        cv::Mat geom_valid = cv::Mat::zeros(canvas_h, canvas_w, CV_8UC1);
        for (int i = 0; i < n; ++i) {
            cv::bitwise_or(geom_valid, cover_masks[i], geom_valid);
        }
        crop_rect = find_largest_inscribed_rect(geom_valid);
        int valid_in_crop = cv::countNonZero(geom_valid(crop_rect));
        int invalid_in_crop = crop_rect.area() - valid_in_crop;
        double keep_pct = 100.0 * static_cast<double>(crop_rect.area()) /
                          std::max(1.0, static_cast<double>(cv::countNonZero(geom_valid)));
        // Pitfall #4: ROI must clone()!
        panorama = panorama(crop_rect).clone();
        std::cout << "[P12] crop=ON: " << canvas_w << "x" << canvas_h
                  << " -> " << crop_rect.width << "x" << crop_rect.height
                  << " @(" << crop_rect.x << "," << crop_rect.y << ")"
                  << ", valid_keep=" << std::fixed << std::setprecision(1) << keep_pct << "%"
                  << ", invalid_mask_px=" << invalid_in_crop << "\n";
    } else {
        std::cout << "[P12] crop=OFF (" << canvas_w << "x" << canvas_h << ")\n";
    }

    // P11: Steady-state cached rendering loop (--repeat N) & PASS_DIAG=1 pixel-exact verification
    const bool pass_diag = env_flag_enabled("PASS_DIAG");
    if (cfg.repeat > 1) {
        if (cfg.warp_mode != "planar") {
            std::cout << "[P11] steady-state cache currently enabled for planar mode\n";
        } else {
            SteadyStateCache cache;
            cache.valid = true;
            cache.cylindrical = false;
            cache.canvas_w = canvas_w;
            cache.canvas_h = canvas_h;
            cache.M_warp = M_warp_planar;
            cache.M_inv = M_inv_planar;
            cache.warped_masks = warped_masks;
            cache.exp_offsets = exp_offsets;
            cache.norm_weights = norm_weights;
            cache.poisson_rois = poisson_rois;
            cache.crop_rect = crop_rect;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifdef _OPENMP
            std::cout << "[P11] OpenMP max_threads=" << omp_get_max_threads()
                      << ", OpenCV threads=" << cv::getNumThreads() << "\n";
#else
            std::cout << "[P11] OpenCV threads=" << cv::getNumThreads() << "\n";
#endif
            const bool steady_naive = env_flag_enabled("STEADY_NAIVE");
            if (!steady_naive) {
                build_steady_fast_tables(cache);
            }

            double sum_warp = 0.0, sum_blend = 0.0, sum_gain = 0.0, sum_crop = 0.0, sum_tot = 0.0;
            cv::Mat last_steady;
            const int steady_runs = cfg.repeat - 1;
            for (int r = 1; r < cfg.repeat; ++r) {
                SteadyTiming tm;
                if (steady_naive) {
                    last_steady = render_steady_frame_naive(images, cache, tm);
                } else {
                    last_steady = render_steady_frame_fast(images, cache, tm);
                }
                sum_warp += tm.warp_ms;
                sum_blend += tm.blend_ms;
                sum_gain += tm.gain_ms;
                sum_crop += tm.crop_ms;
                sum_tot += tm.total_ms;
            }
            double avg_tot = sum_tot / steady_runs;
            std::cout << "[P11] Steady-state CPU (" << (steady_naive ? "naive" : "fast-fused")
                      << ", " << steady_runs << " frames avg): "
                      << std::fixed << std::setprecision(2) << avg_tot << "ms/frame ("
                      << std::setprecision(1) << (1000.0 / std::max(0.01, avg_tot)) << " FPS) "
                      << "[warp=" << std::setprecision(2) << (sum_warp / steady_runs)
                      << "ms, blend+exp+gain=" << (sum_blend / steady_runs)
                      << "ms, gain_replay=" << (sum_gain / steady_runs)
                      << "ms, crop=" << (sum_crop / steady_runs) << "ms]\n";
            if (pass_diag) {
                run_pass_diag(panorama, last_steady, cfg.repeat - 1);
            }
        }
    }

    // 6. Save jpg + png to <first_img_dir>/output/panorama_<method>.{jpg,png}
    const auto t_write_start = std::chrono::steady_clock::now();
    fs::path first_path = fs::absolute(path_from_cli(cfg.image_paths[0]));
    fs::path out_dir = first_path.parent_path() / "output";
    fs::create_directories(out_dir);

    fs::path out_jpg = out_dir / ("panorama_" + cfg.feature_method + ".jpg");
    fs::path out_png = out_dir / ("panorama_" + cfg.feature_method + ".png");

    if (!write_image_safe(out_jpg, panorama)) {
        std::cerr << "[ERROR] Failed to write " << out_jpg.string() << "\n";
        return 1;
    }
    if (!write_image_safe(out_png, panorama)) {
        std::cerr << "[ERROR] Failed to write " << out_png.string() << "\n";
        return 1;
    }
    const auto t_write_end = std::chrono::steady_clock::now();
    const auto t_total_end = std::chrono::steady_clock::now();

    std::cout << "[P0] Saved: " << out_jpg.string() << "\n";
    std::cout << "[P0] Saved: " << out_png.string() << "\n";

    if (cfg.profile) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::cout << "[PROFILE] read=" << std::fixed << std::setprecision(1) << ms(t_read_start, t_read_end)
                  << "ms, feat=" << ms(t_feat_start, t_feat_end)
                  << "ms, match_H=" << ms(t_match_start, t_match_end)
                  << "ms, warp_avg=" << ms(t_warp_start, t_warp_end)
                  << "ms, write=" << ms(t_write_start, t_write_end)
                  << "ms, total=" << ms(t_total_start, t_total_end) << "ms\n";
    }

    return 0;
}
