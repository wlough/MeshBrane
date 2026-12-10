#pragma once

/**
 * @file simple_rigid_bodies.hpp
 * @brief Defines RigidSphere, RigidCylinder, and RigidTorus classes
 */

#include "meshbrane/kmc.hpp"
#include "meshbrane_data_types.hpp"
#include <yaml-cpp/yaml.h>

namespace meshbrane {

class RigidSphere {
public:
  // state variables
  Vec3d xyz_center_{0.0, 0.0, 0.0};
  Eigen::Matrix3d rotation_matrix_center_ = Eigen::Matrix3d::Identity();
  // force accumulators
  Vec3d force_{0.0, 0.0, 0.0};
  Vec3d torque_{0.0, 0.0, 0.0};
  // own parameters
  double radius_{0.0};
  double wca_sigma_{0.0};
  double wca_epsilon_{0.0};
  bool enable_fluctuations_{false};
  // global parameters
  double bulk_viscosity_{0.0};
  // set from bulk_viscosity_ and geometric parameters
  double linear_drag_coefficient_{0.0};
  double angular_drag_coefficient_{0.0};

  void set_parameters_from_yaml(const YAML::Node &sim_node,
                                const YAML::Node &own_node);
  void apply_thermal_fluctuations(double dt, double kBT,
                                  kmc::RandomNumberGenerator &rng);
  void clear_interactions();
  void update_state_variables(double dt);
  // Vec3d closest_point(Vec3d &x) {
  //   Vec3d dx_center = x - xyz_center_;
  //   double r_center = dx_center.norm();
  //   return xyz_center_ + dx_center * radius_ / r_center;
  // }
};

class RigidCylinder {
public:
  // state variables
  Vec3d xyz_center_{0.0, 0.0, 0.0};
  Eigen::Matrix3d rotation_matrix_center_ = Eigen::Matrix3d::Identity();
  // force accumulators
  Vec3d force_{0.0, 0.0, 0.0};
  Vec3d torque_{0.0, 0.0, 0.0};
  // own parameters
  double radius_{0.0};
  double length_{0.0};
  double wca_sigma_{0.0};
  double wca_epsilon_{0.0};
  bool enable_fluctuations_{false};
  // global parameters
  double bulk_viscosity_{0.0};
  // set from bulk_viscosity_ and geometric parameters
  // double lin_drag_per_len_par_{0.0};
  // double lin_drag_per_len_perp_{0.0};
  // double ang_drag_per_len_par_{0.0};
  double lin_drag_par_{0.0};
  double lin_drag_perp_{0.0};
  double ang_drag_par_{0.0};
  double ang_drag_perp_{0.0};
  // fixed parameters
  // cylinder aspect ratio length_ / radius_ must be larger than
  // exp(3/2)/2~2.24ish!
  double c_drag_constant_par_{-0.8068528194400547}; // -3/2+log(2) for cylinder
  // double c_drag_constant_perp_{1.0}; = c_drag_constant_par_+1

  void set_drag_coefficients();
  void set_parameters_from_yaml(const YAML::Node &sim_node,
                                const YAML::Node &own_node);
  void apply_thermal_fluctuations(double dt, double kBT,
                                  kmc::RandomNumberGenerator &rng);
  void clear_interactions();
  void update_state_variables(double dt);
};

class InfinitePlane {
public:
  Vec3d origin_{0, 0, 0};
  Vec3d normal_{0, 0, 1};
  double wca_sigma_{0.0};
  double wca_epsilon_{0.0};

  void set_parameters_from_yaml(const YAML::Node &sim_node,
                                const YAML::Node &own_node);
};

} // namespace meshbrane
