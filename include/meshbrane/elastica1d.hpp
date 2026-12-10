#pragma once

/**
 * @file elastica1d.hpp
 * @brief Defines Elastica1D class
 */

#include "meshbrane/kmc.hpp"
#include "meshbrane/pretty_pictures.hpp"
#include "meshbrane_data_types.hpp"
#include <Eigen/Dense>
#include <iostream>
#include <yaml-cpp/yaml.h>

namespace meshbrane {

class Elastica1D {
public:
  std::string name_{"elastica"};
  // state variables
  Samples3d xyz_coord_V_;
  // force accumulator
  Samples3d force_V_;
  double bending_stiffness_{1.0};
  double stretching_stiffness_{100.0};
  double wca_sigma_{0.0325};
  double wca_epsilon_{12.5};
  bool enable_fluctuations_{false};
  double bulk_viscosity_{1.0};
  double radius_{0.01};
  // set from bulk_viscosity_ and initial geometry
  double lin_drag_per_len_par_{0.0};
  double lin_drag_per_len_perp_{0.0};

  // Reference geometry
  Vec3d xyz_end0_{0, 0, 0};
  Vec3d xyz_end1_{0, 0, 1};
  int Nv0_{100};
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
  void set_initial_state();
  void set_initial_state_half_circle();
  void set_initial_state_smooth_half_turn();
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
  void update_state_variables_explicit_1st_order(double dt);

  // Accessors
  int num_vertices() const;
  int num_edges() const;
  double total_length() const;
  double total_reference_length() const;

  // Geometry and mobility calculations
  double estimate_stable_timestep() const;
  void update_geometric_data_E();
  void update_geometric_data_V();
  void update_mobility_V();

  // Internal mechanics
  double get_stretch_e(int e) const;
  Vec3d get_stretching_force_resultant_e(int e) const;
  Vec3d get_bending_force_resultant_e(int e) const;

  // Thermal drift
  Vec3d get_thermal_drift_force_v(int v, double kBT) const;

  void print_debug_info(double dt, double kBT,
                        kmc::RandomNumberGenerator &rng) {
    std::cout << "  " << name_ << std::endl;
    // std::cout << "ref_length_E_ = " << ref_length_E_.transpose() << '\n';
    // std::cout << "length_E_ = " << length_E_.transpose() << '\n';
    std::cout << "bending_stiffness_ = " << bending_stiffness_ << '\n';
    std::cout << "stretching_stiffness_ = " << stretching_stiffness_ << '\n';
    std::cout << "wca_sigma_ = " << wca_sigma_ << '\n';
    std::cout << "wca_epsilon_ = " << wca_epsilon_ << '\n';
    std::cout << "bulk_viscosity_ = " << bulk_viscosity_ << '\n';
    std::cout << "radius_ = " << radius_ << '\n';
    std::cout << "lin_drag_per_len_par_ = " << lin_drag_per_len_par_ << '\n';
    std::cout << "lin_drag_per_len_perp_ = " << lin_drag_per_len_perp_ << '\n';
    // std::cout << "length_V_ = " << length_V_.transpose() << '\n';
    // std::cout << "curvature_vec_V_ = " << curvature_vec_V_ << '\n';
    // std::cout << "curvature_vec_V_ = " << curvature_vec_V_ << '\n';
    // std::cout << "tangent_E_ = " << tangent_E_ << '\n';
    // std::cout << "rgba_ = " << rgba_.transpose() << '\n';

    // std::cout << "mobility_V_ = " << mobility_V_ << '\n';

    std::cout << "total_length = " << length_E_.sum() << '\n';
    std::cout << "total_ref_length = " << ref_length_E_.sum() << '\n';
    std::cout << "dt_max = " << estimate_stable_timestep() << '\n';

    int Nv = num_vertices();
    int Ne = num_edges();

    Samples3d F_bend(Nv, 3);
    Samples3d F_stretch(Nv, 3);
    F_bend.setZero();
    F_stretch.setZero();
    for (int e = 0; e < num_edges(); ++e) {
      Vec3d F_bend_e = get_bending_force_resultant_e(e);
      Vec3d F_stretch_e = get_stretching_force_resultant_e(e);

      F_bend.row(e) += F_bend_e.transpose();
      F_bend.row(e + 1) -= F_bend_e.transpose();

      F_stretch.row(e) += F_stretch_e.transpose();
      F_stretch.row(e + 1) -= F_stretch_e.transpose();
    }

    Samples3d F_thermal(Nv, 3);
    Samples3d F_drift(Nv, 3);
    F_thermal.setZero();
    F_drift.setZero();
    const double prefactor = std::sqrt(2.0 * kBT / dt);
    for (int v = 0; v < Nv; v++) {
      F_drift.row(v) = get_thermal_drift_force_v(v, kBT);

      const Eigen::LLT<Eigen::Matrix3d> llt(mobility_V_[v]);

      Vec3d xi;
      for (int i = 0; i < 3; ++i) {
        xi[i] = rng.standard_normal();
      }

      const Vec3d F_thermal_v = prefactor * llt.matrixU().solve(xi);
      F_thermal.row(v) = F_thermal_v.transpose();
    }

    Samples1d normF_bend = F_bend.rowwise().norm();
    Samples1d normF_stretch = F_stretch.rowwise().norm();
    Samples1d normF_thermal = F_thermal.rowwise().norm();
    Samples1d normF_drift = F_drift.rowwise().norm();

    double meanF_bend = normF_bend.mean();
    double meanF_stretch = normF_stretch.mean();
    double meanF_thermal = normF_thermal.mean();
    double meanF_drift = normF_drift.mean();

    double maxF_bend = normF_bend.maxCoeff();
    double maxF_stretch = normF_stretch.maxCoeff();
    double maxF_thermal = normF_thermal.maxCoeff();
    double maxF_drift = normF_drift.maxCoeff();

    printf("*** maxF_bend = %.10f\n", maxF_bend);
    printf("*** maxF_stretch = %.10f\n", maxF_stretch);
    printf("*** maxF_thermal = %.10f\n", maxF_thermal);
    printf("*** maxF_drift = %.10f\n", maxF_drift);
    printf("*** *** *** ***\n");
    printf("*** meanF_bend = %.10f\n", meanF_bend);
    printf("*** meanF_stretch = %.10f\n", meanF_stretch);
    printf("*** meanF_thermal = %.10f\n", meanF_thermal);
    printf("*** meanF_drift = %.10f\n", meanF_drift);
  }

  void print_info() {
    std::cout << "  " << name_ << std::endl;
    Samples1d normF = force_V_.rowwise().norm();
    double meanF = normF.mean();
    double maxF = normF.maxCoeff();
    double L = length_E_.sum();
    double L0 = ref_length_E_.sum();

    printf("    (L-L0)/L0=%.10f\n", (L - L0) / L0);
    printf("    meanF=%.10f\n", meanF);
    printf("    maxF=%.10f\n", maxF);
  }
};

} // namespace meshbrane
