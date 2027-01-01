#include "adapters/dataset/lens_profile_parser.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace dvc::dataset {
namespace {

size_t SkipWs(const std::string& s, size_t pos) {
  while (pos < s.size() &&
         (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
    ++pos;
  }
  return pos;
}

// Find '"key":' starting from search_from, returning position right after ':'
bool FindKeyValueStart(const std::string& s,
                       const std::string& key,
                       size_t search_from,
                       size_t& out_pos) {
  const std::string needle = "\"" + key + "\"";
  size_t pos = s.find(needle, search_from);
  if (pos == std::string::npos) {
    return false;
  }
  pos = SkipWs(s, pos + needle.size());
  if (pos >= s.size() || s[pos] != ':') {
    return false;
  }
  out_pos = SkipWs(s, pos + 1);
  return true;
}

bool ParseJsonNumber(const std::string& s, size_t& pos, double& out) noexcept {
  pos = SkipWs(s, pos);
  if (pos >= s.size()) {
    return false;
  }
  const size_t start = pos;
  while (pos < s.size()) {
    const char c = s[pos];
    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
      ++pos;
    } else {
      break;
    }
  }
  if (pos == start) {
    return false;
  }
  try {
    size_t consumed = 0;
    const std::string token = s.substr(start, pos - start);
    const double v = std::stod(token, &consumed);
    if (consumed != token.size() || !std::isfinite(v)) {
      return false;
    }
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseJsonString(const std::string& s, size_t pos, std::string& out) {
  pos = SkipWs(s, pos);
  if (pos >= s.size() || s[pos] != '"') {
    return false;
  }
  ++pos;
  std::string result;
  while (pos < s.size()) {
    const char c = s[pos++];
    if (c == '\\' && pos < s.size()) {
      result.push_back(s[pos++]);
      continue;
    }
    if (c == '"') {
      out = std::move(result);
      return true;
    }
    result.push_back(c);
  }
  return false;
}

// Extract flat sequence of numbers inside a JSON array starting at '[' (supports nested arrays like 3x3).
bool ParseNestedNumberArray(const std::string& s,
                            size_t pos,
                            std::vector<double>& out_nums) {
  out_nums.clear();
  pos = SkipWs(s, pos);
  if (pos >= s.size() || s[pos] != '[') {
    return false;
  }
  int depth = 0;
  while (pos < s.size()) {
    pos = SkipWs(s, pos);
    if (pos >= s.size()) {
      return false;
    }
    const char c = s[pos];
    if (c == '[') {
      ++depth;
      ++pos;
    } else if (c == ']') {
      --depth;
      ++pos;
      if (depth == 0) {
        return true;
      }
    } else if (c == ',') {
      ++pos;
    } else {
      double num = 0.0;
      if (!ParseJsonNumber(s, pos, num)) {
        return false;
      }
      out_nums.push_back(num);
    }
  }
  return false;
}

}  // namespace

Result ParseGyroflowLensProfileJson(const std::string& json_text,
                                    GyroflowLensProfile& out_profile) {
  out_profile = GyroflowLensProfile{};

  size_t pos = 0;
  if (FindKeyValueStart(json_text, "name", 0, pos)) {
    (void)ParseJsonString(json_text, pos, out_profile.name);
  }

  // calib_dimension.{w, h}
  size_t calib_pos = 0;
  if (!FindKeyValueStart(json_text, "calib_dimension", 0, calib_pos)) {
    return Result::kErrParseFailed;
  }
  size_t w_pos = 0;
  size_t h_pos = 0;
  double w = 0.0;
  double h = 0.0;
  if (!FindKeyValueStart(json_text, "w", calib_pos, w_pos) ||
      !ParseJsonNumber(json_text, w_pos, w) ||
      !FindKeyValueStart(json_text, "h", calib_pos, h_pos) ||
      !ParseJsonNumber(json_text, h_pos, h) ||
      w <= 0.0 || h <= 0.0) {
    return Result::kErrParseFailed;
  }
  out_profile.intrinsics.width = static_cast<uint32_t>(std::llround(w));
  out_profile.intrinsics.height = static_cast<uint32_t>(std::llround(h));

  // fisheye_params block
  size_t fp_pos = 0;
  if (!FindKeyValueStart(json_text, "fisheye_params", 0, fp_pos)) {
    return Result::kErrParseFailed;
  }

  size_t rms_pos = 0;
  if (FindKeyValueStart(json_text, "RMS_error", fp_pos, rms_pos)) {
    (void)ParseJsonNumber(json_text, rms_pos, out_profile.rms_error);
  }

  // camera_matrix (3x3 row-major)
  size_t cm_pos = 0;
  std::vector<double> cm;
  if (!FindKeyValueStart(json_text, "camera_matrix", fp_pos, cm_pos) ||
      !ParseNestedNumberArray(json_text, cm_pos, cm) ||
      cm.size() != 9) {
    return Result::kErrParseFailed;
  }
  const double fx = cm[0];
  const double fy = cm[4];
  const double cx = cm[2];
  const double cy = cm[5];
  if (fx <= 0.0 || fy <= 0.0) {
    return Result::kErrParseFailed;
  }
  out_profile.intrinsics.fx = fx;
  out_profile.intrinsics.fy = fy;
  out_profile.intrinsics.cx = cx;
  out_profile.intrinsics.cy = cy;

  // distortion_coeffs (OpenCV Kannala-Brandt equidistant uses first 4 terms: k1..k4)
  size_t dc_pos = 0;
  std::vector<double> dc;
  if (!FindKeyValueStart(json_text, "distortion_coeffs", fp_pos, dc_pos) ||
      !ParseNestedNumberArray(json_text, dc_pos, dc) ||
      dc.size() < 4) {
    return Result::kErrParseFailed;
  }
  out_profile.intrinsics.dist_model = DistortionModel::kOpenCvFisheye;
  for (size_t i = 0; i < 4; ++i) {
    out_profile.intrinsics.dist_coeffs[i] = dc[i];
  }

  return Result::kOk;
}

Result ParseGyroflowLensProfileFile(const std::string& path,
                                    GyroflowLensProfile& out_profile) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    return Result::kErrIoFailed;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (!ifs.good() && !ifs.eof()) {
    return Result::kErrIoFailed;
  }
  return ParseGyroflowLensProfileJson(oss.str(), out_profile);
}

}  // namespace dvc::dataset
