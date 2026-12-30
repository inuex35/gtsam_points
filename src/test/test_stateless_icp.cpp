// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>
#include <future>
#include <random>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/linear/VectorValues.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_points/factors/stateless_icp_factor.hpp>
#include <gtsam_points/types/point_cloud_cpu.hpp>

namespace {
using namespace gtsam_points;
using gtsam::Pose3;
using gtsam::Point3;
using gtsam::Rot3;

auto cloud(std::initializer_list<Eigen::Vector3d> coordinates) {
  return std::make_shared<PointCloudCPU>(std::vector<Eigen::Vector3d>(coordinates));
}
auto translated(double x) {
  return Pose3(Rot3(), Point3(x, 0, 0));
}
auto unary_values(double x) {
  gtsam::Values values;
  values.insert(7, translated(x));
  return values;
}
auto zero_delta(std::initializer_list<gtsam::Key> keys) {
  gtsam::VectorValues delta;
  for (const auto key : keys) delta.insert(key, gtsam::Vector6::Zero());
  return delta;
}
}  // namespace

TEST(StatelessICP, DeterministicAndClippedObjective) {
  const auto target = cloud({{0, 0, 0}, {3, 0, 0}});
  const auto source = cloud({{0, 0, 0}});
  StatelessICPFactor factor(Pose3::Identity(), 7, target, source, 1.0);
  const auto a = unary_values(0.2), b = unary_values(2.8), far = unary_values(1.5);
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_NEAR(factor.error(b), 0.02, 1e-12);
  EXPECT_DOUBLE_EQ(factor.error(far), 0.5);
  const auto H1 = factor.linearize(a);
  EXPECT_DOUBLE_EQ(factor.linearize(far)->error(zero_delta({7})), 0.5);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(1.0))->error(zero_delta({7})), 0.5);
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_TRUE(H1->equals(*factor.linearize(a), 1e-12));

  for (const auto& values : {a, b, far, unary_values(1.0)}) {
    EXPECT_DOUBLE_EQ(factor.error(values), factor.linearize(values)->error(zero_delta({7})));
  }
  auto outlier_delta = zero_delta({7});
  outlier_delta.at(7) = gtsam::Vector6::Ones();
  EXPECT_DOUBLE_EQ(factor.linearize(far)->error(outlier_delta), 0.5);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(1.0))->error(outlier_delta), 0.5);
  EXPECT_DOUBLE_EQ(factor.error(unary_values(1.0)), 0.5);

  target->points[0].x() = 100.0;
  source->points[0].x() = 100.0;
  EXPECT_NEAR(factor.error(a), 0.02, 1e-12);
  EXPECT_TRUE(factor.equals(*factor.clone()));
}

TEST(StatelessICP, EmptyTargetAndSource) {
  const auto empty = std::make_shared<PointCloudCPU>();
  const auto source = cloud({{0, 0, 0}, {1, 0, 0}});
  const StatelessICPFactor factor(Pose3(), 7, empty, source, 2.0);
  EXPECT_DOUBLE_EQ(factor.error(unary_values(0)), 4.0);
  EXPECT_DOUBLE_EQ(factor.linearize(unary_values(0))->error(zero_delta({7})), 4.0);
  const StatelessICPFactor no_source(Pose3(), 7, source, empty);
  EXPECT_DOUBLE_EQ(no_source.error(unary_values(0)), 0.0);
  EXPECT_THROW(StatelessICPFactor(Pose3(), 7, source, empty, 0.0), std::invalid_argument);
}

TEST(StatelessICP, AnalyticBinaryJacobian) {
  const auto target = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  const auto source = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {10, 10, 10}});
  // Reverse-sorted keys also exercise Hessian block ordering.
  const StatelessICPFactor factor(7, 2, target, source, 2.0);
  const Pose3 target_pose(Rot3::RzRyRx(0.04, -0.03, 0.05), Point3(0.1, 0.2, -0.2));
  const Pose3 source_pose(Rot3::RzRyRx(-0.02, 0.04, -0.01), Point3(0.2, 0.3, 0.1));
  gtsam::Values values;
  values.insert(7, target_pose);
  values.insert(2, source_pose);
  const auto linear = factor.linearize(values);
  EXPECT_DOUBLE_EQ(factor.error(values), linear->error(zero_delta({7, 2})));
  const double h = 1e-6;
  for (auto key : {gtsam::Key(7), gtsam::Key(2)}) {
    for (int d = 0; d < 6; ++d) {
      gtsam::Vector6 step = gtsam::Vector6::Zero();
      step(d) = h;
      auto plus = values, minus = values;
      plus.update(key, values.at<Pose3>(key).retract(step));
      minus.update(key, values.at<Pose3>(key).retract(-step));
      auto delta_plus = zero_delta({7, 2}), delta_minus = zero_delta({7, 2});
      delta_plus.at(key) = step;
      delta_minus.at(key) = -step;
      const double numerical = (factor.error(plus) - factor.error(minus)) / (2 * h);
      const double analytic = (linear->error(delta_plus) - linear->error(delta_minus)) / (2 * h);
      EXPECT_NEAR(analytic, numerical, 1e-7);
    }
  }
}

TEST(StatelessICP, StandardLMAndISAM2SingleInsertion) {
  const auto target = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  const auto source = cloud({{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}});
  gtsam::NonlinearFactorGraph graph;
  graph.add(make_shared_ptr<StatelessICPFactor>(Pose3::Identity(), 7, target, source, 2.0));
  gtsam::Values initial;
  initial.insert(7, Pose3(Rot3::RzRyRx(0.09, -0.07, 0.05), Point3(0.2, -0.1, 0.3)));
  const auto optimized = gtsam::LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT_NEAR(graph.error(optimized), 0.0, 1e-10);
  EXPECT_TRUE(optimized.at<Pose3>(7).equals(Pose3::Identity(), 1e-5));

  gtsam::ISAM2Params params;
  params.relinearizeSkip = 1;
  params.relinearizeThreshold = 1e-9;
  gtsam::ISAM2 isam(params);
  isam.update(graph, initial);
  for (int i = 0; i < 8; ++i) isam.update();
  EXPECT_TRUE(isam.calculateEstimate<Pose3>(7).equals(Pose3::Identity(), 1e-5));
  EXPECT_EQ(isam.getFactorsUnsafe().size(), 1);
}

TEST(StatelessICP, StandardOptimizersRematchAfterPoseUpdate) {
  std::vector<Eigen::Vector4d> src, dst;
  for (int y : {-1, 1}) {
    for (int z : {-1, 1}) {
      src.emplace_back(0, y, z, 1);
      src.emplace_back(-2, y, z, 1);
      for (double x : {0.0, 1.0, -0.35}) dst.emplace_back(x, y, z, 1);
    }
  }
  auto source = std::make_shared<PointCloudCPU>(src);
  auto target = std::make_shared<PointCloudCPU>(dst);
  gtsam::NonlinearFactorGraph graph;
  graph.add(make_shared_ptr<StatelessICPFactor>(Pose3::Identity(), 7, target, source));
  graph.add(gtsam::PriorFactor<Pose3>(7, translated(0.8), gtsam::noiseModel::Isotropic::Sigma(6, 0.2)));
  const auto initial = unary_values(0);

  // First update crosses a nearest-neighbor switch and brings previously
  // rejected points inside the gate. The second update must use fresh matches.
  const double expected = (25 * 0.8 + 4 * 1.0 + 4 * 1.65) / 33;
  const auto result = gtsam::LevenbergMarquardtOptimizer(graph, initial).optimize();
  EXPECT_NEAR(expected, result.at<Pose3>(7).x(), 1e-5);

  gtsam::ISAM2Params params;
  params.relinearizeSkip = 1;
  params.relinearizeThreshold = 1e-8;
  gtsam::ISAM2 isam(params);
  isam.update(graph, initial);
  for (int i = 0; i < 6; ++i) isam.update();
  EXPECT_NEAR(expected, isam.calculateEstimate<Pose3>(7).x(), 1e-5);
  EXPECT_EQ(isam.getFactorsUnsafe().size(), 2);
}

TEST(StatelessICP, CertificateAndSharedGeometryExactAcrossSwitches) {
  // Multiple candidates, ties, gate crossings, near/far poses.
  auto target = cloud({{0,0,0},{1,0,0},{2,0,0},{3,0,0},{0,2,0},{0,0,2},{-1,0,0},{1,2,3},{1,2,4}});
  auto source = cloud({{0,0,0},{0.1,0.3,0.2},{1,1,0},{-1,0,0},{10,10,10}});
  auto t = std::make_shared<StatelessICPCloud>(target);
  auto s = std::make_shared<StatelessICPCloud>(source);
  StatelessICPFactor exact(Pose3(),7,t,s,1.0);
  for (size_t k : {1,4,8,16}) {
    StatelessICPFactor cached(Pose3(),7,t,s,1.0,Pose3(),k);
    EXPECT_TRUE(exact.equals(cached));
    EXPECT_TRUE(cached.equals(*cached.clone()));
    const auto at_anchor = cached.search_statistics(unary_values(0));
    EXPECT_GT(at_anchor.certified,0);
    for (int i=-100;i<=100;++i) {
      const auto x = unary_values(i*0.05);
      EXPECT_NEAR(exact.error(x),cached.error(x),1e-12);
      EXPECT_TRUE(exact.linearize(x)->equals(*cached.linearize(x),1e-9));
      const auto stats = cached.search_statistics(x);
      EXPECT_EQ(stats.certified+stats.tree_searches,source->size());
    }
    // Large motion, nonidentity rotations, and queries well outside anchor.
    for (int i=0;i<50;++i) {
      gtsam::Values v;
      v.insert(7,Pose3(Rot3::RzRyRx(0.09*i,-0.03*i,0.02*i),Point3(i*0.1,-i*0.06,0.04*i)));
      EXPECT_NEAR(exact.error(v),cached.error(v),1e-12);
      EXPECT_TRUE(exact.linearize(v)->equals(*cached.linearize(v),1e-9));
    }
  }
  const double before=exact.error(unary_values(0));
  target->points[0].x()=100;
  source->points[0].x()=100;
  EXPECT_DOUBLE_EQ(exact.error(unary_values(0)),before);
}

TEST(StatelessICP, AggregateHessianMatchesDirectPerPointJacobians) {
  const auto target = cloud({{0,0,0},{4,0,0},{0,4,0},{0,0,4},{4,4,4},{-4,-4,-4}});
  const auto source = cloud({{0,0,0},{4,0,0},{0,4,0},{0,0,4},{4,4,4},{-4,-4,-4},{50,50,50}});
  auto t=std::make_shared<StatelessICPCloud>(target), s=std::make_shared<StatelessICPCloud>(source);
  StatelessICPFactor f(7,2,t,s,2.0,Pose3(),4);
  gtsam::Values v;
  v.insert(7,Pose3(Rot3::RzRyRx(.15,-.09,.21),Point3(.5,.1,-.3)));
  v.insert(2,Pose3(Rot3::RzRyRx(.11,-.13,.24),Point3(.2,.3,.4)));
  const Pose3 delta=v.at<Pose3>(7).between(v.at<Pose3>(2));
  const auto R=delta.rotation().matrix();
  const auto tr=delta.translation();
  Eigen::Matrix<double,13,13> direct=Eigen::Matrix<double,13,13>::Zero();
  for(size_t i=0;i<source->size();++i) {
    Eigen::Vector3d p=source->points[i].head<3>(), query=R*p+tr, residual;
    double best=4.0;
    for(size_t j=0;j<target->size();++j) {
      Eigen::Vector3d r=target->points[j].head<3>()-query;
      if(r.squaredNorm()<best){best=r.squaredNorm();residual=r;}
    }
    if(best>=4.0){direct(12,12)+=4.0;continue;}
    Eigen::Matrix<double,3,13> augmented;
    augmented.block<3,3>(0,0)=-gtsam::SO3::Hat(query);
    augmented.block<3,3>(0,3)=Eigen::Matrix3d::Identity();
    augmented.block<3,3>(0,6)=R*gtsam::SO3::Hat(p);
    augmented.block<3,3>(0,9)=-R;
    augmented.col(12)=-residual;
    direct.noalias()+=augmented.transpose()*augmented;
  }
  EXPECT_TRUE(direct.isApprox(f.linearize(v)->augmentedInformation(),1e-10));
}

TEST(StatelessICP, CertificateHandlesSingleAndEmptyTarget) {
  auto source=std::make_shared<StatelessICPCloud>(cloud({{0,0,0},{5,0,0}}));
  auto empty=std::make_shared<StatelessICPCloud>(std::make_shared<PointCloudCPU>());
  auto single=std::make_shared<StatelessICPCloud>(cloud({{0,0,0}}));
  for(auto target:{single,empty}) {
    StatelessICPFactor a(Pose3(),7,target,source,1.0);
    StatelessICPFactor b(Pose3(),7,target,source,1.0,Pose3(),8);
    for(double x:{0.,1.,-1.,5.,-5.,100.}) {
      const auto v=unary_values(x);
      EXPECT_DOUBLE_EQ(a.error(v),b.error(v));
      EXPECT_TRUE(a.linearize(v)->equals(*b.linearize(v),1e-12));
    }
  }
}

TEST(StatelessICP, RandomizedCertificatesAndConcurrentEvaluation) {
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> uniform(-3.,3.);
  std::vector<Eigen::Vector3d> tp,sp;
  for(int i=0;i<200;++i) tp.emplace_back(uniform(gen),uniform(gen),uniform(gen));
  for(int i=0;i<100;++i) sp.emplace_back(uniform(gen),uniform(gen),uniform(gen));
  auto target=std::make_shared<StatelessICPCloud>(std::make_shared<PointCloudCPU>(tp));
  auto source=std::make_shared<StatelessICPCloud>(std::make_shared<PointCloudCPU>(sp));
  const double gate=0.9;
  StatelessICPFactor exact(7,2,target,source,gate);
  auto grid=std::make_shared<StatelessICPCloud>(std::make_shared<PointCloudCPU>(tp),StatelessICPCloud::GridOptions{0.5,8});
  std::array<StatelessICPFactor,6> candidates{
    StatelessICPFactor(7,2,target,source,gate,Pose3(),1),
    StatelessICPFactor(7,2,target,source,gate,Pose3(),4),
    StatelessICPFactor(7,2,target,source,gate,Pose3(),8),
    StatelessICPFactor(7,2,target,source,gate,Pose3(),16),
    StatelessICPFactor(7,2,grid,source,gate),
    StatelessICPFactor(7,2,grid,source,gate,Pose3(),8)};
  std::vector<gtsam::Values> states;
  for(int k=0;k<160;++k) {
    gtsam::Vector6 d;
    const double scale=k<80 ? .02 : .5;
    for(int j=0;j<6;++j)d(j)=scale*uniform(gen);
    gtsam::Values v;
    const Pose3 anchor(Rot3::RzRyRx(.2,-.2,.1),Point3(1,2,3));
    v.insert(7,anchor);
    v.insert(2,anchor.compose(Pose3::Expmap(d)));
    states.push_back(v);
  }
  std::vector<double> reference;
  for(const auto& v:states) {
    const Pose3 delta=v.at<Pose3>(7).between(v.at<Pose3>(2));
    double brute=0;
    for(const auto& p:sp) {
      double best=gate*gate;
      const Eigen::Vector3d q=delta.transformFrom(p);
      for(const auto& t:tp) best=std::min(best,(t-q).squaredNorm());
      brute+=.5*best;
    }
    EXPECT_NEAR(brute,exact.error(v),1e-10);
    reference.push_back(brute);
    for(const auto& f:candidates) {
      EXPECT_NEAR(brute,f.error(v),1e-10);
      EXPECT_TRUE(f.linearize(v)->equals(*exact.linearize(v),1e-8));
    }
  }
  // Same shared factor queried in different orders on independent threads.
  std::vector<std::future<bool>> workers;
  for(size_t thread=0;thread<4;++thread) workers.push_back(std::async(std::launch::async,[&,thread]{
    for(size_t k=thread;k<states.size();k+=4) {
      if(std::abs(candidates[2].error(states[k])-reference[k])>1e-10) return false;
      if(!candidates[2].linearize(states[k])->equals(*exact.linearize(states[k]),1e-8)) return false;
    }
    return true;
  }));
  for(auto& worker:workers) EXPECT_TRUE(worker.get());
}

TEST(StatelessICP, AvoidCancellationInMomentDiagonal) {
  auto target=cloud({{1e10,1,1}});
  auto source=cloud({{1e10,1,1}});
  StatelessICPFactor f(Pose3(),7,target,source,1.0);
  const auto H=f.linearize(unary_values(0))->information();
  EXPECT_DOUBLE_EQ(H(0,0),2.0);
}
static_assert(!std::is_copy_assignable_v<StatelessICPCloud>, "shared cloud must not be mutable via assignment");

TEST(StatelessICP, SharedGridCertificatesWorkAwayFromAnchor) {
  auto tp=cloud({{0.1,0.1,0.1},{5.1,0.1,0.1},{10.1,0.1,0.1}});
  auto sp=cloud({{0.1,0.1,0.1}});
  auto t=std::make_shared<StatelessICPCloud>(tp,StatelessICPCloud::GridOptions{0.5,1});
  auto s=std::make_shared<StatelessICPCloud>(sp);
  StatelessICPFactor f(Pose3(),7,t,s,1.);
  StatelessICPFactor reference(Pose3(),7,tp,sp,1.);
  for(double x:{0.,5.,10.}) {
    auto v=unary_values(x);
    EXPECT_EQ(f.search_statistics(v).grid_certified,1);
    EXPECT_NEAR(f.error(v),reference.error(v),1e-12);
    EXPECT_TRUE(f.linearize(v)->equals(*reference.linearize(v),1e-9));
  }
  EXPECT_EQ(f.search_statistics(unary_values(2.5)).tree_searches,1);
  EXPECT_THROW(StatelessICPCloud(tp,StatelessICPCloud::GridOptions{0.0,8}),std::invalid_argument);
}
