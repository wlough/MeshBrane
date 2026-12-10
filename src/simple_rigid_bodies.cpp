/**
 * @file simple_rigid_bodies.cpp
 */

#include "meshbrane/simple_rigid_bodies.hpp"
#include "meshbrane/math_utils.hpp"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace meshbrane {
//////////////////////////////////////////////////////////
// RigidSphere ///////////////////////////////////////////
//////////////////////////////////////////////////////////
void RigidSphere::set_parameters_from_yaml(const YAML::Node &sim_node,
                                           const YAML::Node &own_node) {
  // global sim parameters
  if (sim_node["bulk_viscosity"]) {
    bulk_viscosity_ = sim_node["bulk_viscosity"].as<double>();
  } else {
    throw std::runtime_error("RigidSphere: No "
                             "bulk_viscosity provided in sim parameters");
  }
  // object specific parameters
  if (own_node["radius"]) {
    radius_ = own_node["radius"].as<double>();
  } else {
    throw std::runtime_error("RigidSphere: No radius provided in parameters");
  }
  if (own_node["wca_sigma"]) {
    wca_sigma_ = own_node["wca_sigma"].as<double>();
  } else {
    throw std::runtime_error(
        "RigidSphere: No wca_sigma provided in parameters");
  }
  if (own_node["wca_epsilon"]) {
    wca_epsilon_ = own_node["wca_epsilon"].as<double>();
  } else {
    throw std::runtime_error("RigidSphere: No wca_epsilon "
                             "provided in parameters");
  }
  if (own_node["enable_fluctuations"]) {
    enable_fluctuations_ = own_node["enable_fluctuations"].as<bool>();
  } else {
    throw std::runtime_error("RigidSphere: No "
                             "enable_fluctuations provided in parameters");
  }
  // Set Stokes drag coeffs
  linear_drag_coefficient_ = 6.0 * std::numbers::pi * bulk_viscosity_ * radius_;
  angular_drag_coefficient_ =
      8.0 * std::numbers::pi * bulk_viscosity_ * radius_ * radius_ * radius_;
}

void RigidSphere::apply_thermal_fluctuations(double dt, double kBT,
                                             kmc::RandomNumberGenerator &rng) {
  if (!enable_fluctuations_) {
    return;
  }
  for (int i = 0; i < 3; i++) {
    force_[i] += std::sqrt(2 * kBT * linear_drag_coefficient_ / dt) *
                 rng.standard_normal();
    torque_[i] += std::sqrt(2 * kBT * angular_drag_coefficient_ / dt) *
                  rng.standard_normal();
  }
}

void RigidSphere::clear_interactions() {
  force_.setZero();
  torque_.setZero();
}

void RigidSphere::update_state_variables(double dt) {
  xyz_center_ += dt * force_ / linear_drag_coefficient_;
  rotation_matrix_center_ =
      lie::exp_so3(dt * torque_ / angular_drag_coefficient_) *
      rotation_matrix_center_;
}

//////////////////////////////////////////////////////////
// RigidCylinder /////////////////////////////////////////
//////////////////////////////////////////////////////////

void RigidCylinder::set_drag_coefficients() {
  double ang_drag_per_len_par =
      4.0 * std::numbers::pi * bulk_viscosity_ * radius_ * radius_;
  double aspect_ratio = length_ / radius_;
  double c_perp = c_drag_constant_par_ + 1;
  double log_term = std::log(aspect_ratio);
  double lin_drag_per_len_par = 2.0 * std::numbers::pi * bulk_viscosity_ /
                                (log_term + c_drag_constant_par_);
  double lin_drag_per_len_perp =
      4.0 * std::numbers::pi * bulk_viscosity_ / (log_term + c_perp);
  if (lin_drag_per_len_par < 0.0) {
    throw std::runtime_error(
        "RigidCylinder::set_drag_coefficients - Negative drag coefficient! "
        "Aspect ratio of RigidCylinder must be larger than 2.24ish.");
  }

  lin_drag_par_ = lin_drag_per_len_par * length_;
  lin_drag_perp_ = lin_drag_per_len_perp * length_;
  ang_drag_par_ = ang_drag_per_len_par * length_;
  ang_drag_perp_ = lin_drag_per_len_perp * length_ * length_ * length_ / 12.0;
}

void RigidCylinder::set_parameters_from_yaml(const YAML::Node &sim_node,
                                             const YAML::Node &own_node) {
  // global sim parameters
  if (sim_node["bulk_viscosity"]) {
    bulk_viscosity_ = sim_node["bulk_viscosity"].as<double>();
  } else {
    throw std::runtime_error("RigidCylinder: No "
                             "bulk_viscosity provided in sim parameters");
  }
  // object specific parameters
  if (own_node["radius"]) {
    radius_ = own_node["radius"].as<double>();
  } else {
    throw std::runtime_error("RigidCylinder: No radius provided in parameters");
  }
  if (own_node["length"]) {
    length_ = own_node["length"].as<double>();
  } else {
    throw std::runtime_error("RigidCylinder: No length provided in parameters");
  }
  if (own_node["wca_sigma"]) {
    wca_sigma_ = own_node["wca_sigma"].as<double>();
  } else {
    throw std::runtime_error(
        "RigidCylinder: No wca_sigma provided in parameters");
  }
  if (own_node["wca_epsilon"]) {
    wca_epsilon_ = own_node["wca_epsilon"].as<double>();
  } else {
    throw std::runtime_error("RigidCylinder: No wca_epsilon "
                             "provided in parameters");
  }
  if (own_node["enable_fluctuations"]) {
    enable_fluctuations_ = own_node["enable_fluctuations"].as<bool>();
  } else {
    throw std::runtime_error("RigidCylinder: No "
                             "enable_fluctuations provided in parameters");
  }
  // Set drag coeffs from bulk_viscosity_ and geometric parameters
  set_drag_coefficients();
}

void RigidCylinder::apply_thermal_fluctuations(
    double dt, double kBT, kmc::RandomNumberGenerator &rng) {
  if (!enable_fluctuations_) {
    return;
  }
  force_ += std::sqrt(2 * kBT * lin_drag_par_ / dt) * rng.standard_normal() *
            rotation_matrix_center_.col(2);
  torque_ += std::sqrt(2 * kBT * ang_drag_par_ / dt) * rng.standard_normal() *
             rotation_matrix_center_.col(2);
  for (int i = 0; i < 2; i++) {
    force_ += std::sqrt(2 * kBT * lin_drag_perp_ / dt) * rng.standard_normal() *
              rotation_matrix_center_.col(i);
    torque_ += std::sqrt(2 * kBT * ang_drag_perp_ / dt) *
               rng.standard_normal() * rotation_matrix_center_.col(i);
  }
}

void RigidCylinder::clear_interactions() {
  force_.setZero();
  torque_.setZero();
}

void RigidCylinder::update_state_variables(double dt) {
  Vec3d Uz = rotation_matrix_center_.col(2);
  Vec3d F_par = force_.dot(Uz) * Uz;
  Vec3d T_par = torque_.dot(Uz) * Uz;
  xyz_center_ +=
      dt * (F_par / lin_drag_par_ + (force_ - F_par) / lin_drag_perp_);
  rotation_matrix_center_ =
      lie::exp_so3(
          dt * (T_par / ang_drag_par_ + (torque_ - T_par) / ang_drag_perp_)) *
      rotation_matrix_center_;
}

//////////////////////////////////////////////////////////
// InfinitePlane /////////////////////////////////////////
//////////////////////////////////////////////////////////
void InfinitePlane::set_parameters_from_yaml(const YAML::Node &sim_node,
                                             const YAML::Node &own_node) {
  if (own_node["origin"]) {
    // std::vector<double> origin =
    // own_node["origin"].as<std::vector<double>>();
    origin_ = Vec3d(own_node["origin"].as<std::vector<double>>().data());
  } else {
    throw std::runtime_error("InfinitePlane: No origin provided in parameters");
  }
  if (own_node["normal"]) {
    normal_ = Vec3d(own_node["normal"].as<std::vector<double>>().data());
    normal_.normalize();
  } else {
    throw std::runtime_error("InfinitePlane: No normal provided in parameters");
  }
  if (own_node["wca_sigma"]) {
    wca_sigma_ = own_node["wca_sigma"].as<double>();
  } else {
    throw std::runtime_error(
        "InfinitePlane: No wca_sigma provided in parameters");
  }
  if (own_node["wca_epsilon"]) {
    wca_epsilon_ = own_node["wca_epsilon"].as<double>();
  } else {
    throw std::runtime_error("InfinitePlane: No wca_epsilon "
                             "provided in parameters");
  }
}

} // namespace meshbrane
