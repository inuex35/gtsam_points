// SPDX-License-Identifier: MIT
// Unified Pairwise Registration Factor (Point-to-Point, Point-to-Plane, GICP) for SE(3) / SE(2)
//
// Minimizes batch Mahalanobis correspondence residuals between two poses (or a
// fixed target pose and an active source pose):
//   r_i(Delta) = p_t_i - Delta * p_s_i,   Delta = T_t^{-1} * T_s
//   E(T_t, T_s) = 0.5 * sum_i rho( r_i^T * Omega_i(Delta) * r_i )
//
// Decoupled from point-cloud containers and nearest-neighbor libraries:
//   - Fixed correspondences mode: pure const, thread-safe batch HessianFactor.
//   - Callback provider mode: external correspondence finder injected via std::function.

#pragma once

#include <gtsam/geometry/Pose2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <gtsam_points/util/gtsam_migration.hpp>

#include <Eigen/Core>
#include <Eigen/LU>

#include <cmath>
#include <functional>
#include <iostream>
#include <utility>
#include <vector>

namespace gtsam_points {

namespace detail {

template <class POSE>
struct RegistrationPoseTraits;

template <>
struct RegistrationPoseTraits<gtsam::Pose3> {
  static constexpr int Dim = 3;
  static constexpr int DoF = 6;
  using VectorD = Eigen::Matrix<double, 3, 1>;
  using MatrixD = Eigen::Matrix<double, 3, 3>;
  using MatrixH = Eigen::Matrix<double, 4, 4>;
  using MatrixDoF = Eigen::Matrix<double, 6, 6>;
  using VectorDoF = Eigen::Matrix<double, 6, 1>;

  static MatrixH toMatrix(const gtsam::Pose3& p) { return p.matrix(); }

  static MatrixD hat3(const VectorD& w) {
    MatrixD W;
    W << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
        -w.y(), w.x(), 0.0;
    return W;
  }

  static Eigen::Matrix<double, 3, 6> dTransformPoint_dXiSource(const MatrixH& Delta, const VectorD& p_s) {
    Eigen::Matrix<double, 3, 6> J;
    const MatrixD R = Delta.block<3, 3>(0, 0);
    J.block<3, 3>(0, 0) = -R * hat3(p_s);
    J.block<3, 3>(0, 3) = R;
    return J;
  }

  static Eigen::Matrix<double, 3, 6> dTransformPoint_dXiTarget(const MatrixH& Delta, const VectorD& p_s) {
    Eigen::Matrix<double, 3, 6> J;
    const VectorD q = Delta.block<3, 3>(0, 0) * p_s + Delta.block<3, 1>(0, 3);
    J.block<3, 3>(0, 0) = hat3(q);
    J.block<3, 3>(0, 3) = -MatrixD::Identity();
    return J;
  }
};

template <>
struct RegistrationPoseTraits<gtsam::Pose2> {
  static constexpr int Dim = 2;
  static constexpr int DoF = 3;
  using VectorD = Eigen::Matrix<double, 2, 1>;
  using MatrixD = Eigen::Matrix<double, 2, 2>;
  using MatrixH = Eigen::Matrix<double, 3, 3>;
  using MatrixDoF = Eigen::Matrix<double, 3, 3>;
  using VectorDoF = Eigen::Matrix<double, 3, 1>;

  static MatrixH toMatrix(const gtsam::Pose2& p) { return p.matrix(); }

  static Eigen::Matrix<double, 2, 3> dTransformPoint_dXiSource(const MatrixH& Delta, const VectorD& p_s) {
    Eigen::Matrix<double, 2, 3> J;
    const MatrixD R = Delta.block<2, 2>(0, 0);
    VectorD rot_p(-p_s.y(), p_s.x());
    J.block<2, 2>(0, 0) = R;
    J.block<2, 1>(0, 2) = R * rot_p;
    return J;
  }

  static Eigen::Matrix<double, 2, 3> dTransformPoint_dXiTarget(const MatrixH& Delta, const VectorD& p_s) {
    Eigen::Matrix<double, 2, 3> J;
    const VectorD q = Delta.block<2, 2>(0, 0) * p_s + Delta.block<2, 1>(0, 2);
    J.block<2, 2>(0, 0) = -MatrixD::Identity();
    J.block<2, 1>(0, 2) = VectorD(q.y(), -q.x());
    return J;
  }
};

}  // namespace detail

template <class POSE>
class RegistrationFactor : public gtsam::NonlinearFactor {
public:
  using Base = gtsam::NonlinearFactor;
  using This = RegistrationFactor<POSE>;
  using shared_ptr = gtsam_points::shared_ptr<This>;

  using Traits = detail::RegistrationPoseTraits<POSE>;
  static constexpr int Dim = Traits::Dim;
  static constexpr int DoF = Traits::DoF;
  using VectorD = typename Traits::VectorD;
  using MatrixD = typename Traits::MatrixD;
  using MatrixH = typename Traits::MatrixH;
  using MatrixDoF = typename Traits::MatrixDoF;
  using VectorDoF = typename Traits::VectorDoF;

  struct Correspondence {
    VectorD p_source = VectorD::Zero();
    VectorD p_target = VectorD::Zero();
    bool fixed_info = true;
    MatrixD info_matrix = MatrixD::Identity();
    MatrixD cov_source = MatrixD::Zero();
    MatrixD cov_target = MatrixD::Identity();
    double weight = 1.0;

    static Correspondence PointToPoint(const VectorD& ps, const VectorD& pt, double w = 1.0) {
      Correspondence c;
      c.p_source = ps;
      c.p_target = pt;
      c.fixed_info = true;
      c.info_matrix = MatrixD::Identity();
      c.weight = w;
      return c;
    }

    static Correspondence PointToPlane(const VectorD& ps, const VectorD& pt, const VectorD& normal_target, double w = 1.0) {
      Correspondence c;
      c.p_source = ps;
      c.p_target = pt;
      c.fixed_info = true;
      const VectorD n = normal_target.normalized();
      c.info_matrix = n * n.transpose();
      c.weight = w;
      return c;
    }

    static Correspondence GICP(const VectorD& ps, const MatrixD& cov_s, const VectorD& pt, const MatrixD& cov_t, double w = 1.0) {
      Correspondence c;
      c.p_source = ps;
      c.p_target = pt;
      c.fixed_info = false;
      c.cov_source = cov_s;
      c.cov_target = cov_t;
      c.weight = w;
      return c;
    }
  };

  using CorrespondenceProvider = std::function<std::vector<Correspondence>(const POSE& delta)>;

  // Binary factor with fixed correspondences
  RegistrationFactor(
      gtsam::Key target_key,
      gtsam::Key source_key,
      std::vector<Correspondence> correspondences,
      double huber_delta = 0.0,
      double cov_reg = 1e-6)
      : Base(gtsam::KeyVector{target_key, source_key}),
        is_binary_(true),
        fixed_target_pose_(POSE()),
        correspondences_(std::move(correspondences)),
        huber_delta_(huber_delta),
        cov_reg_(cov_reg) {}

  // Unary factor (fixed target pose) with fixed correspondences
  RegistrationFactor(
      const POSE& fixed_target_pose,
      gtsam::Key source_key,
      std::vector<Correspondence> correspondences,
      double huber_delta = 0.0,
      double cov_reg = 1e-6)
      : Base(gtsam::KeyVector{source_key}),
        is_binary_(false),
        fixed_target_pose_(fixed_target_pose),
        correspondences_(std::move(correspondences)),
        huber_delta_(huber_delta),
        cov_reg_(cov_reg) {}

  // Binary factor with external correspondence provider (decoupled NN search)
  RegistrationFactor(
      gtsam::Key target_key,
      gtsam::Key source_key,
      CorrespondenceProvider provider,
      double huber_delta = 0.0,
      double cov_reg = 1e-6)
      : Base(gtsam::KeyVector{target_key, source_key}),
        is_binary_(true),
        fixed_target_pose_(POSE()),
        provider_(std::move(provider)),
        huber_delta_(huber_delta),
        cov_reg_(cov_reg) {}

  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return gtsam_points::make_shared_ptr<This>(*this);
  }

  size_t dim() const override {
    return is_binary_ ? 2 * DoF : DoF;
  }

  void print(const std::string& s = "", const gtsam::KeyFormatter& keyFormatter = gtsam::DefaultKeyFormatter) const override {
    std::cout << s << "RegistrationFactor<" << Dim << "D>(";
    if (is_binary_) {
      std::cout << keyFormatter(keys_[0]) << ", " << keyFormatter(keys_[1]);
    } else {
      std::cout << "fixed, " << keyFormatter(keys_[0]);
    }
    std::cout << ") |corrs|=" << (provider_ ? -1 : static_cast<int>(correspondences_.size())) << std::endl;
  }

  double error(const gtsam::Values& values) const override {
    const auto [T_t, T_s] = extractPosePair(values);
    if (provider_) {
      const auto dyn_corrs = provider_(posePairToDelta(values));
      return evaluateError(T_t, T_s, dyn_corrs);
    }
    return evaluateError(T_t, T_s, correspondences_);
  }

  gtsam::GaussianFactor::shared_ptr linearize(const gtsam::Values& values) const override {
    const auto [T_t, T_s] = extractPosePair(values);
    if (provider_) {
      const auto dyn_corrs = provider_(posePairToDelta(values));
      return linearizeWith(T_t, T_s, dyn_corrs);
    }
    return linearizeWith(T_t, T_s, correspondences_);
  }

private:
  MatrixD computeInfo(const Correspondence& c, const MatrixD& R) const {
    if (c.fixed_info) {
      return c.info_matrix;
    }
    const MatrixD fused = c.cov_target + R * c.cov_source * R.transpose() + cov_reg_ * MatrixD::Identity();
    return fused.inverse();
  }

  double huberCost(double sq) const {
    if (huber_delta_ <= 0.0) return sq;
    const double d2 = huber_delta_ * huber_delta_;
    return (sq <= d2) ? sq : (2.0 * huber_delta_ * std::sqrt(sq) - d2);
  }

  double huberWeight(double sq) const {
    if (huber_delta_ <= 0.0) return 1.0;
    const double d2 = huber_delta_ * huber_delta_;
    return (sq <= d2) ? 1.0 : (huber_delta_ / std::sqrt(sq));
  }

  double evaluateError(const MatrixH& T_t, const MatrixH& T_s, const std::vector<Correspondence>& corrs) const {
    const MatrixH Delta = T_t.inverse() * T_s;
    const MatrixD R = Delta.template block<Dim, Dim>(0, 0);
    const VectorD t = Delta.template block<Dim, 1>(0, Dim);
    double total = 0.0;
    for (const auto& c : corrs) {
      const VectorD r = c.p_target - (R * c.p_source + t);
      const MatrixD Omega = computeInfo(c, R);
      const double sq = r.transpose() * Omega * r;
      total += 0.5 * c.weight * huberCost(sq);
    }
    return total;
  }

  gtsam::GaussianFactor::shared_ptr linearizeWith(const MatrixH& T_t, const MatrixH& T_s, const std::vector<Correspondence>& corrs) const {
    const MatrixH Delta = T_t.inverse() * T_s;
    const MatrixD R = Delta.template block<Dim, Dim>(0, 0);
    const VectorD t = Delta.template block<Dim, 1>(0, Dim);

    double err = 0.0;
    MatrixDoF H_tt = MatrixDoF::Zero();
    MatrixDoF H_ss = MatrixDoF::Zero();
    MatrixDoF H_ts = MatrixDoF::Zero();
    VectorDoF g_t = VectorDoF::Zero();
    VectorDoF g_s = VectorDoF::Zero();

    for (const auto& c : corrs) {
      const VectorD r = c.p_target - (R * c.p_source + t);
      const MatrixD Omega = computeInfo(c, R);
      const double sq = r.transpose() * Omega * r;
      err += 0.5 * c.weight * huberCost(sq);
      const double w_eff = c.weight * huberWeight(sq);

      const Eigen::Matrix<double, Dim, DoF> J_s = -Traits::dTransformPoint_dXiSource(Delta, c.p_source);
      const Eigen::Matrix<double, Dim, DoF> J_t = -Traits::dTransformPoint_dXiTarget(Delta, c.p_source);
      const MatrixD W_Omega = w_eff * Omega;
      const Eigen::Matrix<double, DoF, Dim> Jt_W = J_t.transpose() * W_Omega;
      const Eigen::Matrix<double, DoF, Dim> Js_W = J_s.transpose() * W_Omega;

      H_tt.noalias() += Jt_W * J_t;
      H_ss.noalias() += Js_W * J_s;
      H_ts.noalias() += Jt_W * J_s;
      g_t.noalias() += Jt_W * r;
      g_s.noalias() += Js_W * r;
    }

    if (is_binary_) {
      return gtsam_points::make_shared_ptr<gtsam::HessianFactor>(keys_[0], keys_[1], H_tt, H_ts, -g_t, H_ss, -g_s, 2.0 * err);
    }
    return gtsam_points::make_shared_ptr<gtsam::HessianFactor>(keys_[0], H_ss, -g_s, 2.0 * err);
  }

  std::pair<MatrixH, MatrixH> extractPosePair(const gtsam::Values& values) const {
    if (is_binary_) {
      return {Traits::toMatrix(values.at<POSE>(keys_[0])), Traits::toMatrix(values.at<POSE>(keys_[1]))};
    }
    return {Traits::toMatrix(fixed_target_pose_), Traits::toMatrix(values.at<POSE>(keys_[0]))};
  }

  POSE posePairToDelta(const gtsam::Values& values) const {
    const POSE target = is_binary_ ? values.at<POSE>(keys_[0]) : fixed_target_pose_;
    const POSE source = is_binary_ ? values.at<POSE>(keys_[1]) : values.at<POSE>(keys_[0]);
    return target.between(source);
  }

  bool is_binary_;
  POSE fixed_target_pose_;
  std::vector<Correspondence> correspondences_;
  CorrespondenceProvider provider_;
  double huber_delta_;
  double cov_reg_;
};

using RegistrationFactor3D = RegistrationFactor<gtsam::Pose3>;
using RegistrationFactor2D = RegistrationFactor<gtsam::Pose2>;

}  // namespace gtsam_points
