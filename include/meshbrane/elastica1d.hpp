#pragma once

/**
 * @file elastica1d.hpp
 * @brief Defines Elastica1D class
 */

#include "meshbrane/kmc.hpp"
#include "meshbrane/pretty_pictures.hpp"
#include "meshbrane_data_types.hpp"
#include <Eigen/Dense>
#include <yaml-cpp/yaml.h>

namespace meshbrane {

class Elastica1D {
public:
  // state variables
  Samples3d xyz_coord_V_;
  // force accumulator
  Samples3d force_V_;
  double wca_sigma_{0.0325};
  double wca_epsilon_{12.5};
  bool enable_fluctuations_{false};
  double bulk_viscosity_{1.0};
  double radius_{0.01};
  double bending_stiffness_{1.0};
  double stretching_stiffness_{100.0};
  // set from bulk_viscosity_ and initial geometry
  double lin_drag_per_len_par_{0.0};
  double lin_drag_per_len_perp_{0.0};

  // Reference geometry
  Vec3d xyz_end0_{0, 0, 0};
  Vec3d xyz_end1_{0, 0, 1};
  int Nv0{100};
  Samples1d ref_length_E_;

  // cached data
  Samples1d length_V_;
  Samples3d curvature_vec_V_;
  std::vector<Eigen::Matrix3d> mobility_V_;
  Samples1d length_E_;
  Samples3d tangent_E_;

  // visualization
  RGBA rgba_ = RGBA_DICT.at("green");

  // Initialization
  Elastica1D() = default;
  Elastica1D(const YAML::Node &sim_node, const YAML::Node &own_node);
  void default_init();
  void initialize_reference_geometry();
  void set_drag_coefficients();
  void set_parameters_from_yaml(const YAML::Node &sim_node,
                                const YAML::Node &own_node);

  // Simulation timestepping
  void clear_interactions();
  void update_cached_data();
  void apply_internal_interactions();
  void apply_thermal_fluctuations(double dt, double kBT,
                                  kmc::RandomNumberGenerator &rng);
  void update_state_variables(double dt);

  // Accessors
  int num_vertices() const;
  int num_edges() const;
  double total_length() const;
  double total_reference_length() const;

  // Geometry and mobility calculations
  void update_geometric_data_E();
  void update_geometric_data_V();
  void update_mobility_V();

  // Internal mechanics
  double get_stretch_e(int e) const;
  Vec3d get_stretching_force_resultant_e(int e) const;
  Vec3d get_bending_force_resultant_e(int e) const;

  // Thermal drift
  Vec3d get_thermal_drift_force_v(int v, double kBT) const;
};

} // namespace meshbrane
