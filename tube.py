"""
Aircraft Wing Structural Modeling and Analysis - OpenAeroStruct Tube Structure
Features:
1. Wing modeling using Tube structure
2. Aero-structural coupling analysis
3. Structural optimization (thickness control points)
4. Results recording and visualization
"""

import numpy as np
import openmdao.api as om
from openaerostruct.meshing.mesh_generator import generate_mesh
from openaerostruct.integration.aerostruct_groups import AerostructGeometry, AerostructPoint
from openaerostruct.utils.constants import grav_constant
import matplotlib.pyplot as plt
from matplotlib import cm
import sys

print("="*80)
print("Aircraft Wing Structural Analysis - OpenAeroStruct")
print("="*80)

# ============================================================================
# 1. Mesh Generation
# ============================================================================
print("\n[Step 1] Generating wing mesh...")

# Mesh parameters: control mesh density and shape
mesh_dict = {
    "num_y": 61,          # Spanwise nodes (increased to 61 for finer mesh: 30 elements)
    "num_x": 3,           # Chordwise nodes
    "wing_type": "CRM",   # Wing type (Common Research Model)
    "symmetry": True,     # Symmetric wing (model half only)
    "num_twist_cp": 5     # Number of twist control points
}

mesh, twist_cp = generate_mesh(mesh_dict)
print(f"   Mesh size: {mesh.shape}")
print(f"   Spanwise nodes: {mesh_dict['num_y']}, Chordwise nodes: {mesh_dict['num_x']}")

# ============================================================================
# 2. Wing Surface Definition (including aero and structural parameters)
# ============================================================================
print("\n[Step 2] Defining wing surface parameters...")

surface = {
    # ========== Basic Definition ==========
    "name": "wing",                    # Surface name
    "symmetry": True,                  # Symmetry
    "S_ref_type": "wetted",            # Reference area type
    
    # ========== Structural Model ==========
    "fem_model_type": "tube",          # Use tube structural model
    "thickness_cp": np.array([0.01, 0.015, 0.02, 0.015, 0.01]),  # Thickness control points (design variables)
    "twist_cp": twist_cp,              # Twist control points
    "mesh": mesh,                      # Mesh
    
    # ========== Aerodynamic Parameters ==========
    "CL0": 0.0,                        # Zero-alpha lift coefficient
    "CD0": 0.015,                      # Zero-alpha drag coefficient
    "k_lam": 0.05,                     # Laminar flow percentage
    "t_over_c_cp": np.array([0.15]),   # Airfoil thickness ratio (NACA0015)
    "c_max_t": 0.303,                  # Maximum thickness location
    "with_viscous": True,              # Consider viscous drag
    "with_wave": False,                # Do not consider wave drag
    
    # ========== Structural Material (Aluminum 7075) ==========
    "E": 70.0e9,                       # Young's modulus [Pa]
    "G": 30.0e9,                       # Shear modulus [Pa]
    "yield": 500.0e6,                  # Yield strength [Pa]
    "safety_factor": 2.0,              # Safety factor (consistent with wingbox)
    "mrho": 3.0e3,                     # Material density [kg/m^3]
    "fem_origin": 0.35,                # Beam chordwise position (35% chord)
    
    # ========== Weight Settings ==========
    "wing_weight_ratio": 2.0,          # Wing weight ratio
    "struct_weight_relief": True,      # Consider structural weight effect on loads (more realistic)
    "distributed_fuel_weight": False,  # Do not consider distributed fuel weight
    
    # ========== Constraint Settings ==========
    "exact_failure_constraint": False, # Use KS function for failure constraint
}

print("   Material: Aluminum 7075")
print(f"   Young's Modulus: {surface['E']/1e9:.1f} GPa")
print(f"   Yield Strength: {surface['yield']/1e6:.1f} MPa")
print(f"   Number of thickness control points: {len(surface['thickness_cp'])}")

# ============================================================================
# 3. Create OpenMDAO Problem
# ============================================================================
print("\n[Step 3] Building OpenMDAO optimization problem...")

prob = om.Problem()

# ========== Add flight conditions and design parameters ==========
indep_var_comp = om.IndepVarComp()
indep_var_comp.add_output("v", val=248.136, units="m/s")           # Flight velocity
indep_var_comp.add_output("alpha", val=5.0, units="deg")           # Angle of attack
indep_var_comp.add_output("Mach_number", val=0.84)                 # Mach number
indep_var_comp.add_output("re", val=1.0e6, units="1/m")           # Reynolds number
indep_var_comp.add_output("rho", val=0.348, units="kg/m**3")      # Air density (consistent with wingbox)
indep_var_comp.add_output("CT", val=grav_constant * 17.0e-6, units="1/s")  # Thrust coefficient
indep_var_comp.add_output("R", val=11.165e6, units="m")           # Range
indep_var_comp.add_output("W0", val=163000.0, units="kg")         # Takeoff weight (consistent with wingbox)
indep_var_comp.add_output("speed_of_sound", val=295.4, units="m/s")  # Speed of sound
indep_var_comp.add_output("load_factor", val=1.0)                 # Load factor
indep_var_comp.add_output("empty_cg", val=np.zeros((3)), units="m")  # Empty CG

prob.model.add_subsystem("prob_vars", indep_var_comp, promotes=["*"])

print("   Flight conditions:")
print(f"     Velocity: 248.136 m/s")
print(f"     Angle of attack: 5.0 deg")
print(f"     Mach number: 0.84")

# ========== Add aero-structural geometry group ==========
aerostruct_group = AerostructGeometry(surface=surface)
name = "wing"
prob.model.add_subsystem(name, aerostruct_group)

# ========== Add aero-structural coupling analysis point ==========
point_name = "AS_point_0"
AS_point = AerostructPoint(surfaces=[surface])

prob.model.add_subsystem(
    point_name,
    AS_point,
    promotes_inputs=[
        "v", "alpha", "Mach_number", "re", "rho",
        "CT", "R", "W0", "speed_of_sound", "empty_cg", "load_factor",
    ],
)

# ========== Connect aero-structural coupling variables ==========
com_name = point_name + "." + name + "_perf"

# Connect stiffness matrix
prob.model.connect(
    name + ".local_stiff_transformed", 
    point_name + ".coupled." + name + ".local_stiff_transformed"
)
# Connect node positions
prob.model.connect(name + ".nodes", point_name + ".coupled." + name + ".nodes")
# Connect mesh
prob.model.connect(name + ".mesh", point_name + ".coupled." + name + ".mesh")

# Connect performance calculation variables
prob.model.connect(name + ".radius", com_name + ".radius")
prob.model.connect(name + ".thickness", com_name + ".thickness")
prob.model.connect(name + ".nodes", com_name + ".nodes")
prob.model.connect(name + ".cg_location", point_name + ".total_perf." + name + "_cg_location")
prob.model.connect(name + ".structural_mass", point_name + ".total_perf." + name + "_structural_mass")
prob.model.connect(name + ".t_over_c", com_name + ".t_over_c")

print("   Established aero-structural coupling connections")

# ============================================================================
# 4. Configure Optimizer
# ============================================================================
print("\n[Step 4] Configuring optimizer...")

prob.driver = om.ScipyOptimizeDriver()
prob.driver.options["optimizer"] = "SLSQP"
prob.driver.options["tol"] = 1e-6
prob.driver.options["maxiter"] = 100

# ========== Design Variables ==========
# Twist angle control points
prob.model.add_design_var("wing.twist_cp", lower=-10.0, upper=15.0)
# Thickness control points (key structural design variable)
prob.model.add_design_var("wing.thickness_cp", lower=0.005, upper=0.5, scaler=1e2)
# Angle of attack
prob.model.add_design_var("alpha", lower=-10.0, upper=10.0)

# ========== Constraints ==========
# Failure constraint (ensure structural integrity)
prob.model.add_constraint("AS_point_0.wing_perf.failure", upper=0.0)
# Thickness intersection constraint (ensure reasonable thickness)
prob.model.add_constraint("AS_point_0.wing_perf.thickness_intersects", upper=0.0)
# Lift equals weight constraint
prob.model.add_constraint("AS_point_0.L_equals_W", equals=0.0)

# ========== Objective Function ==========
# Minimize fuel burn
prob.model.add_objective("AS_point_0.fuelburn", scaler=1e-5)

print("   Optimizer: SLSQP")
print("   Design variables: twist_cp (twist), thickness_cp (thickness), alpha (angle of attack)")
print("   Constraints: structural failure, thickness, lift balance")
print("   Objective: minimize fuel burn")

# ========== Add recorder to save optimization history ==========
# Save to tube_out directory for compatibility with official visualization tools
import os
os.makedirs("tube_out", exist_ok=True)
recorder = om.SqliteRecorder("tube_out/tube_optimization.db")

# Configure driver recorder - this records after each optimization iteration
prob.driver.add_recorder(recorder)
prob.driver.recording_options["record_desvars"] = True
prob.driver.recording_options["record_objectives"] = True
prob.driver.recording_options["record_constraints"] = True
prob.driver.recording_options["record_derivatives"] = False
# CRITICAL: Tell driver to also record all model outputs, not just desvars/objectives/constraints
prob.driver.recording_options["record_outputs"] = True
prob.driver.recording_options["includes"] = ['*']

print("   Optimization history will be saved to: tube_out/tube_optimization.db")

# ============================================================================
# 5. Setup and Run Optimization
# ============================================================================
print("\n[Step 5] Setting up problem...")
prob.setup()

print("\n[Step 6] Starting optimization...")
print("-" * 80)

prob.run_driver()

print("-" * 80)
print("Optimization complete!")

# ============================================================================
# 6. Output Results
# ============================================================================
print("\n" + "="*80)
print("Optimization Results")
print("="*80)

# Get optimal design variables
opt_twist = prob.get_val("wing.twist_cp", units="deg")
opt_thickness = prob.get_val("wing.thickness_cp")
opt_alpha = prob.get_val("alpha", units="deg")

# Get performance metrics
fuelburn = prob.get_val("AS_point_0.fuelburn", units="kg")
CL = prob.get_val("AS_point_0.wing_perf.CL")
CD = prob.get_val("AS_point_0.wing_perf.CD")
structural_mass = prob.get_val("AS_point_0.total_perf.wing_structural_mass", units="kg")
failure = prob.get_val("AS_point_0.wing_perf.failure")
vonmises = prob.get_val("AS_point_0.wing_perf.vonmises", units="Pa")

print("\n[Design Variables]")
print(f"  Optimal angle of attack: {opt_alpha[0]:.3f} deg")
print(f"  Twist distribution: {opt_twist}")
print(f"  Thickness distribution: {opt_thickness}")

print("\n[Aerodynamic Performance]")
print(f"  Lift coefficient (CL): {CL[0]:.4f}")
print(f"  Drag coefficient (CD): {CD[0]:.5f}")
print(f"  Lift-to-drag ratio (L/D): {CL[0]/CD[0]:.2f}")

print("\n[Structural Performance]")
print(f"  Structural mass: {structural_mass[0]:.2f} kg")
print(f"  Max von Mises stress: {np.max(vonmises)/1e6:.2f} MPa")
print(f"  Yield strength: {surface['yield']/1e6:.1f} MPa")
print(f"  Failure index: {np.max(failure):.6f} (should be <= 0)")

print("\n[Optimization Objective]")
print(f"  Fuel burn: {fuelburn[0]:.2f} kg")

# ============================================================================
# 7. Visualize Results
# ============================================================================
print("\n" + "="*80)
print("Generating Visualization Results")
print("="*80)

# Create figure
fig = plt.figure(figsize=(16, 10))
fig.suptitle('Wing Structural Optimization Results - OpenAeroStruct Tube Model', fontsize=16, fontweight='bold')

# ========== Subplot 1: 3D wing mesh and structure ==========
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
mesh_plot = prob.get_val("AS_point_0.coupled.wing.mesh")
def_mesh_plot = prob.get_val("AS_point_0.coupled.wing.def_mesh")

# Plot undeformed mesh
ax1.plot_wireframe(mesh_plot[:, :, 0], mesh_plot[:, :, 1], mesh_plot[:, :, 2], 
                   color='gray', alpha=0.3, linewidth=0.5, label='Undeformed')

# Plot deformed mesh
ax1.plot_wireframe(def_mesh_plot[:, :, 0], def_mesh_plot[:, :, 1], def_mesh_plot[:, :, 2], 
                   color='blue', linewidth=1.5, label='Deformed')

# Plot tube structure
radius = prob.get_val("wing.radius")
thickness_full = prob.get_val("wing.thickness")
num_circ = 8
p = np.linspace(0, 2 * np.pi, num_circ)

for i in range(len(thickness_full) - 1):
    r = np.array([radius[i], radius[i+1]])
    R, P = np.meshgrid(r, p)
    X, Z = R * np.cos(P), R * np.sin(P)
    
    chords = mesh_plot[-1, :, 0] - mesh_plot[0, :, 0]
    comp = surface['fem_origin'] * chords + mesh_plot[0, :, 0]
    
    X[:, 0] += comp[i]
    X[:, 1] += comp[i+1]
    Z[:, 0] += surface['fem_origin'] * (mesh_plot[-1, i, 2] - mesh_plot[0, i, 2]) + mesh_plot[0, i, 2]
    Z[:, 1] += surface['fem_origin'] * (mesh_plot[-1, i+1, 2] - mesh_plot[0, i+1, 2]) + mesh_plot[0, i+1, 2]
    
    Y = np.empty(X.shape)
    Y[:] = np.linspace(mesh_plot[0, i, 1], mesh_plot[0, i+1, 1], 2)
    
    col = thickness_full[i] / np.max(thickness_full)
    ax1.plot_surface(X, Y, Z, alpha=0.7, facecolors=cm.viridis([[col]]), linewidth=0)

ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_zlabel('Z (m)')
ax1.set_title('3D Wing Structure (with deformation)')
ax1.legend()

# ========== Subplot 2: Thickness distribution ==========
ax2 = fig.add_subplot(2, 3, 2)
# Flatten thickness array if 2D and get element midpoint positions
thickness_plot = thickness_full.flatten() if thickness_full.ndim > 1 else thickness_full
num_elements = len(thickness_plot)
# Element positions at midpoints between nodes
y_positions = np.linspace(0, 1, num_elements + 1)
y_midpoints = (y_positions[:-1] + y_positions[1:]) / 2
ax2.plot(y_midpoints, thickness_plot * 1000, 'b-o', linewidth=2, markersize=8)
ax2.grid(True, alpha=0.3)
ax2.set_xlabel('Spanwise Position (normalized)')
ax2.set_ylabel('Thickness (mm)')
ax2.set_title(f'Thickness Distribution ({num_elements} elements)')
ax2.set_xlim([0, 1])

# ========== Subplot 3: Twist distribution ==========
ax3 = fig.add_subplot(2, 3, 3)
y_twist = np.linspace(0, 1, len(opt_twist))
ax3.plot(y_twist, opt_twist, 'g-s', linewidth=2, markersize=6)
ax3.grid(True, alpha=0.3)
ax3.set_xlabel('Spanwise Position (normalized)')
ax3.set_ylabel('Twist Angle (deg)')
ax3.set_title('Twist Distribution')
ax3.set_xlim([0, 1])

# ========== Subplot 4: von Mises stress distribution ==========
ax4 = fig.add_subplot(2, 3, 4)
y_stress = np.linspace(0, 1, len(vonmises))
ax4.plot(y_stress, vonmises / 1e6, 'r-^', linewidth=2, markersize=6, label='von Mises Stress')
ax4.axhline(y=surface['yield']/1e6, color='k', linestyle='--', linewidth=2, label='Yield Strength')
ax4.axhline(y=surface['yield']/surface['safety_factor']/1e6, color='orange', 
            linestyle='--', linewidth=2, label='Design Allowable')
ax4.grid(True, alpha=0.3)
ax4.set_xlabel('Spanwise Position (normalized)')
ax4.set_ylabel('Stress (MPa)')
ax4.set_title('Stress Distribution')
ax4.legend()
ax4.set_xlim([0, 1])

# ========== Subplot 5: Lift distribution ==========
ax5 = fig.add_subplot(2, 3, 5)
sec_forces = prob.get_val("AS_point_0.coupled.aero_states.wing_sec_forces")
forces = np.sum(sec_forces, axis=0)
widths = prob.get_val("AS_point_0.coupled.wing.widths")

alpha_rad = opt_alpha[0] * np.pi / 180
cosa = np.cos(alpha_rad)
sina = np.sin(alpha_rad)
rho_val = prob.get_val("rho")[0]
v_val = prob.get_val("v")[0]

lift_dist = (-forces[:, 0] * sina + forces[:, 2] * cosa) / widths / (0.5 * rho_val * v_val**2)
y_lift = np.linspace(0, 1, len(lift_dist))

ax5.plot(y_lift, lift_dist, 'b-o', linewidth=2, markersize=4)
ax5.grid(True, alpha=0.3)
ax5.set_xlabel('Spanwise Position (normalized)')
ax5.set_ylabel('Lift Distribution (normalized)')
ax5.set_title('Spanwise Lift Distribution')
ax5.set_xlim([0, 1])

# ========== Subplot 6: Performance summary ==========
ax6 = fig.add_subplot(2, 3, 6)
ax6.axis('off')

summary_text = f"""
[Optimization Results Summary]

Aerodynamic Performance:
  Lift coefficient: {CL[0]:.4f}
  Drag coefficient: {CD[0]:.5f}
  Lift-to-drag ratio: {CL[0]/CD[0]:.2f}
  Angle of attack: {opt_alpha[0]:.3f} deg

Structural Performance:
  Structural mass: {structural_mass[0]:.2f} kg
  Max stress: {np.max(vonmises)/1e6:.2f} MPa
  Yield strength: {surface['yield']/1e6:.1f} MPa
  Safety margin: {(surface['yield']/np.max(vonmises) - 1)*100:.1f}%
  
Optimization Objective:
  Fuel burn: {fuelburn[0]:.2f} kg

Material: Aluminum 7075
Structure Type: Tube
Analysis Type: Aero-Structural Coupling
"""

ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes, 
         fontsize=11, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('wing_optimization_results.png', dpi=150, bbox_inches='tight')
print("\n  Figure saved: wing_optimization_results.png")

plt.show()

print("\n" + "="*80)
print("Analysis Complete!")
print("="*80)
print(f"\nTo view optimization history:")
print(f"  python plot_wing.py tube_optimization.db")
print("\nNote: You can view optimization iteration animation in plot_wing.py")
print("="*80)