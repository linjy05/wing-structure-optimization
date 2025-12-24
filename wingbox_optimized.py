"""
=============================================================================
Aircraft Wing Structural Analysis - Wingbox Structure with OpenAeroStruct
=============================================================================
Date: 2025-11-02
Description: Complete aero-structural optimization using wingbox structure
            Compatible with official plot_wingbox.py visualization tool
=============================================================================
"""

import numpy as np
import openmdao.api as om
from openaerostruct.meshing.mesh_generator import generate_mesh
from openaerostruct.integration.aerostruct_groups import AerostructGeometry, AerostructPoint
from openaerostruct.structures.wingbox_fuel_vol_delta import WingboxFuelVolDelta
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

print("="*80)
print("Aircraft Wing Structural Analysis - OpenAeroStruct")
print("="*80)

# ============================================================================
# 1. Wingbox Airfoil Definition (NASA SC2-0612, 10%-60% portion)
# ============================================================================
print("\n[Step 1] Defining wingbox cross-section...")

# Airfoil coordinates for wingbox (dtype=complex128 for complex-step derivatives)
upper_x = np.array([0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6], dtype="complex128")
lower_x = np.array([0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6], dtype="complex128")
upper_y = np.array([0.0447, 0.046, 0.0472, 0.0484, 0.0495, 0.0505, 0.0514, 0.0523, 0.0531, 0.0538, 0.0545, 0.0551, 0.0557, 0.0563, 0.0568, 0.0573, 0.0577, 0.0581, 0.0585, 0.0588, 0.0591, 0.0593, 0.0595, 0.0597, 0.0599, 0.06, 0.0601, 0.0602, 0.0602, 0.0602, 0.0602, 0.0602, 0.0601, 0.06, 0.0599, 0.0598, 0.0596, 0.0594, 0.0592, 0.0589, 0.0586, 0.0583, 0.058, 0.0576, 0.0572, 0.0568, 0.0563, 0.0558, 0.0553, 0.0547, 0.0541], dtype="complex128")
lower_y = np.array([-0.0447, -0.046, -0.0473, -0.0485, -0.0496, -0.0506, -0.0515, -0.0524, -0.0532, -0.054, -0.0547, -0.0554, -0.056, -0.0565, -0.057, -0.0575, -0.0579, -0.0583, -0.0586, -0.0589, -0.0592, -0.0594, -0.0595, -0.0596, -0.0597, -0.0598, -0.0598, -0.0598, -0.0598, -0.0597, -0.0596, -0.0594, -0.0592, -0.0589, -0.0586, -0.0582, -0.0578, -0.0573, -0.0567, -0.0561, -0.0554, -0.0546, -0.0538, -0.0529, -0.0519, -0.0509, -0.0497, -0.0485, -0.0472, -0.0458, -0.0444], dtype="complex128")

print("   Wingbox section: NASA SC2-0612 airfoil (10%-60% chord)")
print(f"   Upper surface points: {len(upper_x)}")
print(f"   Lower surface points: {len(lower_x)}")

# ============================================================================
# 2. Generate Wing Mesh (same external shape as tube structure)
# ============================================================================
print("\n[Step 2] Generating wing mesh...")

mesh_dict = {
    "num_y": 81,          # Spanwise nodes (increased to 81 for extra fine mesh: 40 elements)
    "num_x": 3,           # Chordwise nodes
    "wing_type": "CRM",   # Same wing shape as tube structure
    "symmetry": True,     # Symmetric wing (model half)
    "num_twist_cp": 5     # Number of twist control points
}

mesh, twist_cp = generate_mesh(mesh_dict)
print(f"   Mesh size: {mesh.shape}")
print(f"   Spanwise nodes: {mesh_dict['num_y']}, Chordwise nodes: {mesh_dict['num_x']}")

# ============================================================================
# 3. Wing Surface Definition (Wingbox Structure)
# ============================================================================
print("\n[Step 3] Defining wingbox surface parameters...")

surface = {
    # ========== Basic Configuration ==========
    "name": "wing",
    "symmetry": True,
    "S_ref_type": "projected",
    "mesh": mesh,
    "fem_model_type": "wingbox",  # Key difference from tube
    
    # ========== Wingbox Cross-section ==========
    "data_x_upper": upper_x,
    "data_x_lower": lower_x,
    "data_y_upper": upper_y,
    "data_y_lower": lower_y,
    "original_wingbox_airfoil_t_over_c": 0.12,
    
    # ========== Structural Design Variables ==========
    "twist_cp": twist_cp,
    "spar_thickness_cp": np.array([0.004, 0.005, 0.008, 0.01, 0.012]),  # [m] 5 control points
    "skin_thickness_cp": np.array([0.005, 0.01, 0.015, 0.02, 0.025]),   # [m] 5 control points
    "t_over_c_cp": np.array([0.08, 0.09, 0.10, 0.09, 0.08]),           # 5 control points
    
    # ========== Aerodynamic Properties ==========
    "CL0": 0.0,
    "CD0": 0.0078,
    "with_viscous": True,
    "with_wave": True,
    "k_lam": 0.05,
    "c_max_t": 0.38,
    
    # ========== Material Properties (Aluminum 7075) ==========
    "E": 70.0e9,              # [Pa] Young's modulus
    "G": 70.0e9 / 2 / 1.33,   # [Pa] Shear modulus
    "yield": 500.0e6,         # [Pa] Yield stress
    "safety_factor": 2.0,     # Safety factor
    "mrho": 3000.0,           # [kg/m^3] Material density
    "strength_factor_for_upper_skin": 1.0,
    "wing_weight_ratio": 1.25,  # Accounts for ribs, attachments, etc.
    "exact_failure_constraint": False,  # Use KS function for smooth optimization
    
    # ========== Load Distribution ==========
    "struct_weight_relief": True,      # Include structural weight in load calculation
    "distributed_fuel_weight": True,   # Distribute fuel weight along wing
    "n_point_masses": 1,               # Engine mass
    
    # ========== Fuel Parameters ==========
    "fuel_density": 803.0,    # [kg/m^3]
    "Wf_reserve": 15000.0,    # [kg] Reserve fuel
}

surfaces = [surface]

print("   Material: Aluminum 7075")
print(f"   Young's Modulus: {surface['E']/1e9:.1f} GPa")
print(f"   Yield Strength: {surface['yield']/1e6:.0f} MPa")
print(f"   Safety Factor: {surface['safety_factor']}")
print("   Wingbox structure with distributed fuel weight")

# ============================================================================
# 4. Build OpenMDAO Problem with Multi-Point Analysis
# ============================================================================
print("\n[Step 4] Building OpenMDAO optimization problem...")

prob = om.Problem()

# ========== Independent Variables ==========
indep_var_comp = om.IndepVarComp()

# Multi-point analysis: [Cruise, Maneuver]
# Cruise: M=0.84 at 35000 ft
# Maneuver: M=0.64 at sea level with 2.5g load factor
indep_var_comp.add_output("v", val=np.array([248.136, 217.78]), units="m/s")
indep_var_comp.add_output("Mach_number", val=np.array([0.84, 0.64]))
indep_var_comp.add_output("re", val=np.array([0.348 * 295.07 * 0.84 * 1.0 / (1.43e-5), 
                                                1.225 * 340.294 * 0.64 * 1.0 / (1.81206e-5)]), units="1/m")
indep_var_comp.add_output("rho", val=np.array([0.348, 1.225]), units="kg/m**3")
indep_var_comp.add_output("speed_of_sound", val=np.array([295.07, 340.294]), units="m/s")
indep_var_comp.add_output("CT", val=0.53/3600, units="1/s")
indep_var_comp.add_output("R", val=14.307e6, units="m")
indep_var_comp.add_output("W0_without_point_masses", val=128000 + surface["Wf_reserve"], units="kg")
indep_var_comp.add_output("load_factor", val=np.array([1.0, 2.5]))  # [cruise, maneuver]
indep_var_comp.add_output("alpha", val=5.0, units="deg")
indep_var_comp.add_output("alpha_maneuver", val=5.0, units="deg")
indep_var_comp.add_output("empty_cg", val=np.zeros((3)), units="m")
indep_var_comp.add_output("fuel_mass", val=10000.0, units="kg")

# Point masses (engine)
point_masses = np.array([[10.0e3]])  # [kg]
point_mass_locations = np.array([[25, -10.0, 0.0]])  # [m]
indep_var_comp.add_output("point_masses", val=point_masses, units="kg")
indep_var_comp.add_output("point_mass_locations", val=point_mass_locations, units="m")

prob.model.add_subsystem("prob_vars", indep_var_comp, promotes=["*"])

# Compute total W0
prob.model.add_subsystem(
    "W0_comp",
    om.ExecComp("W0 = W0_without_point_masses + 2 * sum(point_masses)", units="kg"),
    promotes=["*"]
)

print("   Flight conditions:")
print("     Point 0 (Cruise): M=0.84, rho=0.348 kg/m³, load_factor=1.0")
print("     Point 1 (Maneuver): M=0.64, rho=1.225 kg/m³, load_factor=2.5")

# ========== Add Geometry Group ==========
aerostruct_group = AerostructGeometry(surface=surface)
prob.model.add_subsystem("wing", aerostruct_group)

# ========== Add Two Analysis Points ==========
for i in range(2):
    point_name = f"AS_point_{i}"
    AS_point = AerostructPoint(surfaces=surfaces, internally_connect_fuelburn=False)
    prob.model.add_subsystem(point_name, AS_point)
    
    # Connect flow properties
    prob.model.connect("v", f"{point_name}.v", src_indices=[i])
    prob.model.connect("Mach_number", f"{point_name}.Mach_number", src_indices=[i])
    prob.model.connect("re", f"{point_name}.re", src_indices=[i])
    prob.model.connect("rho", f"{point_name}.rho", src_indices=[i])
    prob.model.connect("CT", f"{point_name}.CT")
    prob.model.connect("R", f"{point_name}.R")
    prob.model.connect("W0", f"{point_name}.W0")
    prob.model.connect("speed_of_sound", f"{point_name}.speed_of_sound", src_indices=[i])
    prob.model.connect("empty_cg", f"{point_name}.empty_cg")
    prob.model.connect("load_factor", f"{point_name}.load_factor", src_indices=[i])
    prob.model.connect("fuel_mass", f"{point_name}.total_perf.L_equals_W.fuelburn")
    prob.model.connect("fuel_mass", f"{point_name}.total_perf.CG.fuelburn")
    
    # Connect geometry to analysis point
    prob.model.connect("load_factor", f"{point_name}.coupled.load_factor", src_indices=[i])
    prob.model.connect("wing.local_stiff_transformed", f"{point_name}.coupled.wing.local_stiff_transformed")
    prob.model.connect("wing.nodes", f"{point_name}.coupled.wing.nodes")
    prob.model.connect("wing.mesh", f"{point_name}.coupled.wing.mesh")
    prob.model.connect("wing.element_mass", f"{point_name}.coupled.wing.element_mass")
    
    # Connect to performance calculations
    prob.model.connect("wing.nodes", f"{point_name}.wing_perf.nodes")
    prob.model.connect("wing.cg_location", f"{point_name}.total_perf.wing_cg_location")
    prob.model.connect("wing.structural_mass", f"{point_name}.total_perf.wing_structural_mass")
    
    # Connect wingbox properties for stress calculations
    prob.model.connect("wing.Qz", f"{point_name}.wing_perf.Qz")
    prob.model.connect("wing.J", f"{point_name}.wing_perf.J")
    prob.model.connect("wing.A_enc", f"{point_name}.wing_perf.A_enc")
    prob.model.connect("wing.htop", f"{point_name}.wing_perf.htop")
    prob.model.connect("wing.hbottom", f"{point_name}.wing_perf.hbottom")
    prob.model.connect("wing.hfront", f"{point_name}.wing_perf.hfront")
    prob.model.connect("wing.hrear", f"{point_name}.wing_perf.hrear")
    prob.model.connect("wing.spar_thickness", f"{point_name}.wing_perf.spar_thickness")
    prob.model.connect("wing.t_over_c", f"{point_name}.wing_perf.t_over_c")
    
    # Connect point masses
    prob.model.connect("point_masses", f"{point_name}.coupled.wing.point_masses")
    prob.model.connect("point_mass_locations", f"{point_name}.coupled.wing.point_mass_locations")

# Connect alpha values
prob.model.connect("alpha", "AS_point_0.alpha")
prob.model.connect("alpha_maneuver", "AS_point_1.alpha")

# ========== Fuel Volume Constraint ==========
prob.model.add_subsystem("fuel_vol_delta", WingboxFuelVolDelta(surface=surface))
prob.model.connect("wing.struct_setup.fuel_vols", "fuel_vol_delta.fuel_vols")
prob.model.connect("AS_point_0.fuelburn", "fuel_vol_delta.fuelburn")

# Connect fuel volumes to both analysis points
for i in range(2):
    prob.model.connect("wing.struct_setup.fuel_vols", f"AS_point_{i}.coupled.wing.struct_states.fuel_vols")
    prob.model.connect("fuel_mass", f"AS_point_{i}.coupled.wing.struct_states.fuel_mass")

# Fuel mass consistency constraint
comp = om.ExecComp("fuel_diff = (fuel_mass - fuelburn) / fuelburn", units="kg")
prob.model.add_subsystem("fuel_diff", comp, promotes_inputs=["fuel_mass"], promotes_outputs=["fuel_diff"])
prob.model.connect("AS_point_0.fuelburn", "fuel_diff.fuelburn")

print("   Established aero-structural coupling connections")
print("   Added fuel volume and consistency constraints")

# ============================================================================
# 5. Configure Optimizer
# ============================================================================
print("\n[Step 5] Configuring optimizer...")

# Objective: minimize fuel burn
prob.model.add_objective("AS_point_0.fuelburn", scaler=1e-5)

# Design variables
prob.model.add_design_var("wing.twist_cp", lower=-15.0, upper=15.0, scaler=0.1)
prob.model.add_design_var("wing.spar_thickness_cp", lower=0.003, upper=0.1, scaler=1e2)
prob.model.add_design_var("wing.skin_thickness_cp", lower=0.003, upper=0.1, scaler=1e2)
prob.model.add_design_var("wing.geometry.t_over_c_cp", lower=0.07, upper=0.2, scaler=10.0)
prob.model.add_design_var("alpha_maneuver", lower=-15.0, upper=15.0)
prob.model.add_design_var("fuel_mass", lower=0.0, upper=2e5, scaler=1e-5)

# Constraints
prob.model.add_constraint("AS_point_0.CL", equals=0.5)  # Cruise lift requirement
prob.model.add_constraint("AS_point_1.L_equals_W", equals=0.0)  # Maneuver lift = weight
prob.model.add_constraint("AS_point_1.wing_perf.failure", upper=0.0)  # Structural failure
prob.model.add_constraint("fuel_vol_delta.fuel_vol_delta", lower=0.0)  # Fuel volume
prob.model.add_constraint("fuel_diff", equals=0.0)  # Fuel consistency

print("   Optimizer: SLSQP")
print("   Design variables:")
print("     - twist_cp (5 points)")
print("     - spar_thickness_cp (5 points)")
print("     - skin_thickness_cp (5 points)")
print("     - t_over_c_cp (5 points)")
print("     - alpha_maneuver")
print("     - fuel_mass")
print("   Constraints:")
print("     - Cruise CL = 0.5")
print("     - Maneuver L = W")
print("     - Structural failure ≤ 0")
print("     - Fuel volume ≥ 0")
print("     - Fuel consistency")
print("   Objective: minimize fuel burn")

# Optimizer setup
prob.driver = om.ScipyOptimizeDriver()
prob.driver.options["optimizer"] = "SLSQP"
prob.driver.options["tol"] = 1e-3
prob.driver.options["maxiter"] = 200

# ========== Add Recorder for plot_wingbox.py compatibility ==========
import os
os.makedirs("wingbox_out", exist_ok=True)
recorder = om.SqliteRecorder("wingbox_out/wingbox_optimization.db")
prob.driver.add_recorder(recorder)

# Record all necessary variables for plot_wingbox.py
prob.driver.recording_options["includes"] = [
    "alpha",
    "alpha_maneuver",
    "rho",
    "v",
    "AS_point_0.cg",
    "AS_point_1.cg",
    "AS_point_0.coupled.wing_loads.loads",
    "AS_point_1.coupled.wing_loads.loads",
    "AS_point_0.coupled.wing.normals",
    "AS_point_1.coupled.wing.normals",
    "AS_point_0.coupled.wing.widths",
    "AS_point_1.coupled.wing.widths",
    "AS_point_0.coupled.aero_states.wing_sec_forces",
    "AS_point_1.coupled.aero_states.wing_sec_forces",
    "AS_point_0.wing_perf.CL1",
    "AS_point_1.wing_perf.CL1",
    "AS_point_0.coupled.wing.S_ref",
    "AS_point_1.coupled.wing.S_ref",
    "wing.geometry.twist",
    "wing.mesh",
    "wing.skin_thickness",
    "wing.spar_thickness",
    "wing.t_over_c",
    "wing.structural_mass",
    "AS_point_0.wing_perf.vonmises",
    "AS_point_1.wing_perf.vonmises",
    "AS_point_0.coupled.wing.def_mesh",
    "AS_point_1.coupled.wing.def_mesh",
]
prob.driver.recording_options["record_objectives"] = True
prob.driver.recording_options["record_constraints"] = True
prob.driver.recording_options["record_desvars"] = True

print("   Optimization history will be saved to: wingbox_out/wingbox_optimization.db")

# ============================================================================
# 6. Setup and Run Optimization
# ============================================================================
print("\n[Step 6] Setting up problem...")
prob.setup()

# Configure linear solvers for coupled adjoint
prob.model.AS_point_0.coupled.linear_solver = om.LinearBlockGS(iprint=0, maxiter=30, use_aitken=True)
prob.model.AS_point_1.coupled.linear_solver = om.LinearBlockGS(iprint=0, maxiter=30, use_aitken=True)

print("\n[Step 7] Starting optimization...")
print("-" * 80)

prob.run_driver()

print("-" * 80)
print("Optimization complete!")

# ============================================================================
# 7. Output Results
# ============================================================================
print("\n" + "="*80)
print("Optimization Results")
print("="*80)

# Extract results
fuelburn = prob.get_val("AS_point_0.fuelburn", units="kg")[0]
CL_cruise = prob.get_val("AS_point_0.wing_perf.CL")[0]
CD_cruise = prob.get_val("AS_point_0.wing_perf.CD")[0]
structural_mass = prob.get_val("wing.structural_mass", units="kg")[0]
wingbox_mass = structural_mass / surface["wing_weight_ratio"]
failure_maneuver = prob.get_val("AS_point_1.wing_perf.failure")[0]
vonmises_maneuver = prob.get_val("AS_point_1.wing_perf.vonmises", units="Pa")
alpha_cruise = prob.get_val("alpha", units="deg")[0]
alpha_maneuver = prob.get_val("alpha_maneuver", units="deg")[0]
fuel_mass = prob.get_val("fuel_mass", units="kg")[0]

spar_thickness = prob.get_val("wing.spar_thickness", units="m")
skin_thickness = prob.get_val("wing.skin_thickness", units="m")
t_over_c = prob.get_val("wing.t_over_c")
twist = prob.get_val("wing.geometry.twist", units="deg")

print("\n[Design Variables]")
print(f"  Cruise angle of attack: {alpha_cruise:.3f} deg")
print(f"  Maneuver angle of attack: {alpha_maneuver:.3f} deg")
print(f"  Fuel mass: {fuel_mass:.2f} kg")
print(f"  Twist distribution (deg): {np.array2string(twist.flatten()[:5], precision=2, separator=', ')}")
print(f"  Spar thickness range: {np.min(spar_thickness)*1000:.2f} - {np.max(spar_thickness)*1000:.2f} mm")
print(f"  Skin thickness range: {np.min(skin_thickness)*1000:.2f} - {np.max(skin_thickness)*1000:.2f} mm")
print(f"  t/c range: {np.min(t_over_c):.4f} - {np.max(t_over_c):.4f}")

print("\n[Aerodynamic Performance - Cruise]")
print(f"  Lift coefficient (CL): {CL_cruise:.4f}")
print(f"  Drag coefficient (CD): {CD_cruise:.5f}")
print(f"  Lift-to-drag ratio (L/D): {CL_cruise/CD_cruise:.2f}")

print("\n[Structural Performance - Maneuver (2.5g)]")
print(f"  Total structural mass: {structural_mass:.2f} kg")
print(f"  Wingbox mass (excl. wing_weight_ratio): {wingbox_mass:.2f} kg")
print(f"  Max von Mises stress: {np.max(vonmises_maneuver)/1e6:.2f} MPa")
print(f"  Yield strength: {surface['yield']/1e6:.0f} MPa")
print(f"  Safety factor: {surface['yield']/np.max(vonmises_maneuver):.2f}")
print(f"  Failure index: {failure_maneuver:.6f} (should be ≤ 0)")

print("\n[Optimization Objective]")
print(f"  Fuel burn: {fuelburn:.2f} kg")

# ============================================================================
# 8. Generate Visualization
# ============================================================================
print("\n" + "="*80)
print("Generating Visualization Results")
print("="*80)

fig = plt.figure(figsize=(18, 10))
fig.suptitle('Wingbox Wing Structure - Optimization Results', fontsize=16, fontweight='bold')

# Get mesh data
mesh_plot = prob.get_val("wing.mesh")
def_mesh_cruise = prob.get_val("AS_point_0.coupled.wing.def_mesh")
def_mesh_maneuver = prob.get_val("AS_point_1.coupled.wing.def_mesh")

# ========== Subplot 1: 3D Structure with Deformation ==========
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
ax1.plot_wireframe(mesh_plot[:, :, 0], mesh_plot[:, :, 1], mesh_plot[:, :, 2],
                   color='gray', alpha=0.3, linewidth=0.5, label='Undeformed')
ax1.plot_wireframe(def_mesh_maneuver[:, :, 0], def_mesh_maneuver[:, :, 1], def_mesh_maneuver[:, :, 2],
                   color='red', linewidth=1.5, label='2.5g Maneuver')
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('3D Wing Structure (Maneuver Deformation)')
ax1.legend()

# ========== Subplot 2: Spar Thickness ==========
ax2 = fig.add_subplot(2, 3, 2)
spar_thick_plot = spar_thickness.flatten()
num_elements = len(spar_thick_plot)
y_positions = np.linspace(0, 1, num_elements + 1)
y_midpoints = (y_positions[:-1] + y_positions[1:]) / 2
ax2.plot(y_midpoints, spar_thick_plot * 1000, 'g-o', linewidth=2, markersize=6, label='Spar')
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('Spanwise Position (normalized)')
ax2.set_ylabel('Thickness (mm)')
ax2.set_title(f'Spar Thickness Distribution ({num_elements} elements)')
ax2.legend()
ax2.set_xlim([0, 1])

# ========== Subplot 3: Skin Thickness ==========
ax3 = fig.add_subplot(2, 3, 3)
skin_thick_plot = skin_thickness.flatten()
ax3.plot(y_midpoints, skin_thick_plot * 1000, 'b-o', linewidth=2, markersize=6, label='Skin')
ax3.grid(True, alpha=0.3)
ax3.set_xlabel('Spanwise Position (normalized)')
ax3.set_ylabel('Thickness (mm)')
ax3.set_title(f'Skin Thickness Distribution ({num_elements} elements)')
ax3.legend()
ax3.set_xlim([0, 1])

# ========== Subplot 4: Twist Distribution ==========
ax4 = fig.add_subplot(2, 3, 4)
twist_plot = twist.flatten()
y_nodes = np.linspace(0, 1, len(twist_plot))
ax4.plot(y_nodes, twist_plot, 'r-o', linewidth=2, markersize=6)
ax4.grid(True, alpha=0.3)
ax4.set_xlabel('Spanwise Position (normalized)')
ax4.set_ylabel('Twist (deg)')
ax4.set_title('Twist Distribution')
ax4.set_xlim([0, 1])

# ========== Subplot 5: von Mises Stress (Maneuver) ==========
ax5 = fig.add_subplot(2, 3, 5)
vm_plot = np.max(vonmises_maneuver, axis=1) / 1e6  # Convert to MPa
ax5.plot(y_midpoints, vm_plot, 'k-o', linewidth=2, markersize=6, label='von Mises')
ax5.axhline(y=surface['yield']/1e6, color='r', linestyle='--', linewidth=2, label='Yield Stress')
ax5.grid(True, alpha=0.3)
ax5.set_xlabel('Spanwise Position (normalized)')
ax5.set_ylabel('Stress (MPa)')
ax5.set_title('von Mises Stress Distribution (2.5g Maneuver)')
ax5.legend()
ax5.set_xlim([0, 1])

# ========== Subplot 6: Summary Text ==========
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')
summary_text = f"""
OPTIMIZATION SUMMARY

Aerodynamic (Cruise):
  • L/D Ratio: {CL_cruise/CD_cruise:.2f}
  • CL: {CL_cruise:.4f}
  • CD: {CD_cruise:.5f}
  • Alpha: {alpha_cruise:.2f}°

Structural (Maneuver 2.5g):
  • Wingbox Mass: {wingbox_mass:.0f} kg
  • Max Stress: {np.max(vonmises_maneuver)/1e6:.1f} MPa
  • Safety Factor: {surface['yield']/np.max(vonmises_maneuver):.2f}
  • Failure Index: {failure_maneuver:.6f}

Performance:
  • Fuel Burn: {fuelburn:.0f} kg
  • Fuel Mass: {fuel_mass:.0f} kg
  • Total Mass: {structural_mass:.0f} kg

Design:
  • Spar: {np.min(spar_thickness)*1000:.1f}-{np.max(spar_thickness)*1000:.1f} mm
  • Skin: {np.min(skin_thickness)*1000:.1f}-{np.max(skin_thickness)*1000:.1f} mm
  • t/c: {np.min(t_over_c):.3f}-{np.max(t_over_c):.3f}
"""
ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('wingbox_optimization_results.png', dpi=150, bbox_inches='tight')
print("  Figure saved: wingbox_optimization_results.png")
plt.show()  # Display the figure in the editor

# ============================================================================
# 9. Save wing geometry for comparison
# ============================================================================
np.save("wingbox_out/wing_le_te.npy", np.array([
    upper_x[0], upper_x[-1], surface['wing_weight_ratio']
]))

print("\n" + "="*80)
print("Analysis Complete!")
print("="*80)
print("\nTo view optimization history with official tool:")
print("  python plot_wingbox.py wingbox_out/wingbox_optimization.db")
print("\nNote: Official plot_wingbox.py provides interactive multi-point visualization")
print("="*80)
