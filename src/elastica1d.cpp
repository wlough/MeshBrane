/**
 * @file elastica1d.cpp
 */

#include "meshbrane/elastica1d.hpp"
#include <Eigen/LU>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace meshbrane {
////////////////////
// Initialization //
////////////////////

void Elastica1D::set_initial_state() { set_initial_state_smooth_half_turn(); }

void Elastica1D::set_initial_state_half_circle() {
  // xyz_coord_V_.resize(Nv0_, 3);
  // Vec3d dx = (xyz_end1_ - xyz_end0_) / (Nv0_ - 1);
  // for (int v = 0; v < Nv0_; ++v) {
  //   xyz_coord_V_.row(v) = xyz_end0_ + v * dx;
  // }

  xyz_coord_V_.resize(Nv0_, 3);
  double dphi = std::numbers::pi / (Nv0_ - 1);
  double r = 1.0 / std::numbers::pi;
  for (int v = 0; v < Nv0_; ++v) {
    double phi = v * dphi;
    double x = r * std::sin(phi);
    double y = 0.0;
    double z = r * std::cos(phi);
    xyz_coord_V_.row(v) << x, y, z;
  }
}

void Elastica1D::set_initial_state_smooth_half_turn() {
  xyz_coord_V_.resize(Nv0_, 3);

  const double L0 = 1.0;
  const double h = L0 / (Nv0_ - 1);
  constexpr double pi = std::numbers::pi;

  auto tangent = [&](double S) -> Vec3d {
    const double u = S / L0;
    const double theta = pi * u - 0.5 * std::sin(2.0 * pi * u);

    return Vec3d(std::cos(theta), 0.0, -std::sin(theta));
  };

  xyz_coord_V_.row(0).setZero();

  for (int v = 1; v < Nv0_; ++v) {
    const double S0 = (v - 1) * h;
    const double S1 = v * h;
    const double Sm = 0.5 * (S0 + S1);

    const Vec3d dx =
        (h / 6.0) * (tangent(S0) + 4.0 * tangent(Sm) + tangent(S1));

    xyz_coord_V_.row(v) = xyz_coord_V_.row(v - 1) + dx.transpose();
  }

  // Center the endpoints about z = 0.
  xyz_coord_V_.col(2).array() -= 0.5 * xyz_coord_V_(Nv0_ - 1, 2);
}

void Elastica1D::default_init() {
  set_initial_state();
  initialize_reference_geometry();
  set_drag_coefficients();
  update_cached_data();
  clear_interactions();
}

Elastica1D::Elastica1D(const YAML::Node &sim_node, const YAML::Node &own_node) {
  set_parameters_from_yaml(sim_node, own_node);
  set_initial_state();
  initialize_reference_geometry();
  set_drag_coefficients();
  update_cached_data();
  clear_interactions();
}

void Elastica1D::initialize_reference_geometry() {

  // ref_length_E_.resize(num_edges());
  // for (int e = 0; e < num_edges(); ++e) {
  //   ref_length_E_[e] = (xyz_coord_V_.row(e + 1) -
  //   xyz_coord_V_.row(e)).norm();
  // }
  update_geometric_data_E();
  update_geometric_data_V();
  ref_length_E_ = length_E_;
}

void Elastica1D::set_drag_coefficients() {
  // printf("***Elastica1D::set_drag_coefficients()\n");
  double L = ref_length_E_.sum();
  // std::cout << "L = " << L << '\n';
  // std::cout << "a = " << radius_ << '\n';
  double log_aspect = std::log(ref_length_E_.sum() / radius_);
  // std::cout << "log_aspect = " << log_aspect << '\n';
  lin_drag_per_len_par_ =
      2.0 * std::numbers::pi * bulk_viscosity_ / (log_aspect - 0.5);
  lin_drag_per_len_perp_ =
      4.0 * std::numbers::pi * bulk_viscosity_ / (log_aspect + 0.5);
}

void Elastica1D::set_parameters_from_yaml(const YAML::Node &sim_node,
                                          const YAML::Node &own_node) {

  // global sim parameters
  if (sim_node["bulk_viscosity"]) {
    bulk_viscosity_ = sim_node["bulk_viscosity"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No "
                             "bulk_viscosity provided in sim parameters");
  }
  // object specific parameters
  if (own_node["radius"]) {
    radius_ = own_node["radius"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No radius provided in parameters");
  }
  if (own_node["wca_sigma"]) {
    wca_sigma_ = own_node["wca_sigma"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No wca_sigma provided in parameters");
  }
  if (own_node["wca_epsilon"]) {
    wca_epsilon_ = own_node["wca_epsilon"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No wca_epsilon "
                             "provided in parameters");
  }
  if (own_node["enable_fluctuations"]) {
    enable_fluctuations_ = own_node["enable_fluctuations"].as<bool>();
  } else {
    throw std::runtime_error("Elastica1D: No "
                             "enable_fluctuations provided in parameters");
  }
  if (own_node["bending_stiffness"]) {
    bending_stiffness_ = own_node["bending_stiffness"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No bending_stiffness "
                             "provided in parameters");
  }
  if (own_node["stretching_stiffness"]) {
    stretching_stiffness_ = own_node["stretching_stiffness"].as<double>();
  } else {
    throw std::runtime_error("Elastica1D: No stretching_stiffness "
                             "provided in parameters");
  }
  if (own_node["xyz_end0"]) {
    xyz_end0_ = Vec3d(own_node["xyz_end0"].as<std::vector<double>>().data());
  }
  if (own_node["xyz_end1"]) {
    xyz_end1_ = Vec3d(own_node["xyz_end1"].as<std::vector<double>>().data());
  }
  if (own_node["Nv0"]) {
    Nv0_ = own_node["Nv0"].as<int>();
  }
}

/////////////////////////////
// Simulation timestepping //
/////////////////////////////
void Elastica1D::clear_interactions() {

  force_V_.resize(num_vertices(), 3);
  force_V_.setZero();
}

void Elastica1D::update_cached_data() {
  update_geometric_data_E();
  update_geometric_data_V();
  update_mobility_V();
}

void Elastica1D::apply_internal_interactions() {
  for (int e = 0; e < num_edges(); ++e) {
    const Vec3d n =
        get_stretching_force_resultant_e(e) + get_bending_force_resultant_e(e);

    force_V_.row(e) += n.transpose();
    force_V_.row(e + 1) -= n.transpose();
  }
}

void Elastica1D::apply_thermal_fluctuations(double dt, double kBT,
                                            kmc::RandomNumberGenerator &rng) {
  if (!enable_fluctuations_) {
    return;
  }

  const double prefactor = std::sqrt(2.0 * kBT / dt);

  for (int v = 0; v < num_vertices(); ++v) {
    const Eigen::LLT<Eigen::Matrix3d> llt(mobility_V_[v]);

    Vec3d xi;
    for (int i = 0; i < 3; ++i) {
      xi[i] = rng.standard_normal();
    }

    const Vec3d F_thermal = prefactor * llt.matrixU().solve(xi);

    force_V_.row(v) += F_thermal.transpose();
    force_V_.row(v) += get_thermal_drift_force_v(v, kBT).transpose();
  }
}

void Elastica1D::update_state_variables(double dt) {
  const int Nv = num_vertices();
  const int Ne = num_edges();
  const int Ndof = 3 * Nv;

  using Mat3d = Eigen::Matrix3d;
  using SparseMat = Eigen::SparseMatrix<double>;
  using Triplet = Eigen::Triplet<double>;

  const Mat3d I = Mat3d::Identity();

  std::vector<Triplet> triplets;
  triplets.reserve(9 * (Nv + 4 * Ne + 9 * (Nv - 2)));

  Eigen::VectorXd rhs(Ndof);

  // Add a 3x3 block to the system matrix.
  auto add_block = [&](int v0, int v1, const Mat3d &block) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        triplets.emplace_back(3 * v0 + i, 3 * v1 + j, block(i, j));
      }
    }
  };

  ////////////////////////////////////////
  // Resistance matrix and RHS          //
  ////////////////////////////////////////

  for (int v = 0; v < Nv; ++v) {
    add_block(v, v, mobility_V_[v].inverse());

    rhs.segment<3>(3 * v) = dt * force_V_.row(v).transpose();
  }

  ////////////////////////////////////////
  // Stretching stiffness matrix        //
  ////////////////////////////////////////

  // Also compute the tangent differential operators
  // needed for the bending stiffness matrix.
  std::vector<Mat3d> Q_E(Ne);

  for (int e = 0; e < Ne; ++e) {
    const Vec3d t = tangent_E_.row(e).transpose();
    const Mat3d tt = t * t.transpose();

    Q_E[e] = (I - tt) / length_E_[e];

    const Mat3d H = (dt * stretching_stiffness_ / ref_length_E_[e]) * tt;

    add_block(e, e, H);
    add_block(e, e + 1, -H);
    add_block(e + 1, e, -H);
    add_block(e + 1, e + 1, H);
  }

  ////////////////////////////////////////
  // Bending stiffness matrix           //
  ////////////////////////////////////////

  for (int v = 1; v < Nv - 1; ++v) {
    const double w = dt * bending_stiffness_ / length_V_[v];

    const std::array<Mat3d, 3> J{Q_E[v - 1], -Q_E[v - 1] - Q_E[v], Q_E[v]};

    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        add_block(v - 1 + i, v - 1 + j, w * J[i].transpose() * J[j]);
      }
    }
  }

  ////////////////////////////////////////
  // Assemble and solve                 //
  ////////////////////////////////////////

  SparseMat A(Ndof, Ndof);
  A.setFromTriplets(triplets.begin(), triplets.end());

  Eigen::SimplicialLLT<SparseMat> solver;
  solver.compute(A);

  if (solver.info() != Eigen::Success) {
    throw std::runtime_error(
        "Elastica1D: stiffness matrix factorization failed");
  }

  const Eigen::VectorXd dx = solver.solve(rhs);

  if (solver.info() != Eigen::Success || !dx.allFinite()) {
    throw std::runtime_error("Elastica1D: displacement solve failed");
  }

  ////////////////////////////////////////
  // Update vertex positions            //
  ////////////////////////////////////////

  for (int v = 0; v < Nv; ++v) {
    xyz_coord_V_.row(v) += dx.segment<3>(3 * v).transpose();
  }
}

void Elastica1D::update_state_variables_explicit_1st_order(double dt) {
  for (int v = 0; v < num_vertices(); v++) {
    xyz_coord_V_.row(v) +=
        dt * (mobility_V_[v] * force_V_.row(v).transpose()).transpose();
  }
}

///////////////
// Accessors //
///////////////

int Elastica1D::num_vertices() const { return xyz_coord_V_.rows(); }
int Elastica1D::num_edges() const { return xyz_coord_V_.rows() - 1; }
double Elastica1D::total_length() const { return length_E_.sum(); }
double Elastica1D::total_reference_length() const {
  return ref_length_E_.sum();
}

////////////////////////////////////////
// Geometry and mobility calculations //
////////////////////////////////////////

double Elastica1D::estimate_stable_timestep() const {
  const double h = length_E_.minCoeff();
  const double h0 = ref_length_E_.minCoeff();

  const double zeta = std::min(lin_drag_per_len_par_, lin_drag_per_len_perp_);

  const double dt_stretch = zeta * h * h0 / (2.0 * stretching_stiffness_);

  const double dt_bend = zeta * h * h * h * h / (8.0 * bending_stiffness_);

  constexpr double safety_factor = 0.1;

  return safety_factor * std::min(dt_stretch, dt_bend);
}

void Elastica1D::update_geometric_data_E() {
  int Ne = num_edges();
  length_E_.resize(Ne);
  tangent_E_.resize(Ne, 3);
  for (int i = 0; i < Ne; i++) {
    tangent_E_.row(i) = xyz_coord_V_.row(i + 1) - xyz_coord_V_.row(i);
    length_E_[i] = tangent_E_.row(i).norm();
    tangent_E_.row(i) /= length_E_[i];
  }
}

void Elastica1D::update_geometric_data_V() {
  const int Nv = num_vertices();
  const int Ne = num_edges();

  length_V_.resize(Nv);
  curvature_vec_V_.resize(Nv, 3);

  // Interior vertices
  for (int v = 1; v < Nv - 1; ++v) {
    length_V_[v] = 0.5 * (length_E_[v - 1] + length_E_[v]);

    curvature_vec_V_.row(v) =
        (tangent_E_.row(v) - tangent_E_.row(v - 1)) / length_V_[v];
  }

  // Boundary vertices
  length_V_[0] = 0.5 * length_E_[0];
  length_V_[Nv - 1] = 0.5 * length_E_[Ne - 1];

  // Moment-free boundary conditions
  curvature_vec_V_.row(0).setZero();
  curvature_vec_V_.row(Nv - 1).setZero();
}

void Elastica1D::update_mobility_V() {
  const int Nv = num_vertices();
  const int Ne = num_edges();

  mobility_V_.resize(Nv);

  const double dzeta = lin_drag_per_len_par_ - lin_drag_per_len_perp_;

  for (int v = 0; v < Nv; ++v) {
    Eigen::Matrix3d drag =
        lin_drag_per_len_perp_ * length_V_[v] * Eigen::Matrix3d::Identity();

    // Incoming edge contribution
    if (v > 0) {
      const Vec3d t = tangent_E_.row(v - 1).transpose();
      drag += 0.5 * length_E_[v - 1] * dzeta * (t * t.transpose());
    }

    // Outgoing edge contribution
    if (v < Ne) {
      const Vec3d t = tangent_E_.row(v).transpose();
      drag += 0.5 * length_E_[v] * dzeta * (t * t.transpose());
    }

    mobility_V_[v] = drag.inverse();
  }
}

////////////////////////
// Internal mechanics //
////////////////////////

double Elastica1D::get_stretch_e(int e) const {
  return length_E_[e] / ref_length_E_[e];
}

Vec3d Elastica1D::get_stretching_force_resultant_e(int e) const {
  return stretching_stiffness_ * (get_stretch_e(e) - 1.0) *
         tangent_E_.row(e).transpose();
}

// Vec3d Elastica1D::get_bending_force_resultant_e(int e) const {
//   const Vec3d k0 = curvature_vec_V_.row(e).transpose();
//   const Vec3d k1 = curvature_vec_V_.row(e + 1).transpose();
//   const Vec3d t = tangent_E_.row(e).transpose();
//
//   const Vec3d dk_ds = (k1 - k0) / length_E_[e];
//   const double k_sq = 0.5 * (k0.squaredNorm() + k1.squaredNorm());
//
//   return -bending_stiffness_ * (dk_ds + 1.5 * k_sq * t);
// }
Vec3d Elastica1D::get_bending_force_resultant_e(int e) const {
  const Vec3d k0 = curvature_vec_V_.row(e).transpose();
  const Vec3d k1 = curvature_vec_V_.row(e + 1).transpose();
  const Vec3d t = tangent_E_.row(e).transpose();

  const Vec3d dk_ds = (k1 - k0) / length_E_[e];

  const Vec3d dk_ds_perp = dk_ds - dk_ds.dot(t) * t;

  const double k_sq = 0.5 * (k0.squaredNorm() + k1.squaredNorm());

  return -bending_stiffness_ * (dk_ds_perp + 0.5 * k_sq * t);
}

///////////////////
// Thermal drift //
///////////////////

Vec3d Elastica1D::get_thermal_drift_force_v(int v, double kBT) const {
  const Eigen::Matrix3d &M = mobility_V_[v];
  const double dzeta = lin_drag_per_len_par_ - lin_drag_per_len_perp_;
  const double trM = M.trace();

  auto edge_contribution = [&](int e) -> Vec3d {
    const Vec3d t = tangent_E_.row(e).transpose();
    const Vec3d Mt = M * t;

    return lin_drag_per_len_par_ * Mt + dzeta * (trM - t.dot(Mt)) * t;
  };

  Vec3d F = Vec3d::Zero();

  // Incoming edge
  if (v > 0) {
    F -= edge_contribution(v - 1);
  }

  // Outgoing edge
  if (v < num_edges()) {
    F += edge_contribution(v);
  }

  return 0.5 * kBT * F;
}
//
//
//
} // namespace meshbrane
