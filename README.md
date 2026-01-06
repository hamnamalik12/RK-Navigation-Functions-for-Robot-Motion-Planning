# Rimon–Koditschek Navigation Functions for Robot Motion Planning

This repository implements **Rimon–Koditschek (RK) Navigation Functions** for safe robot motion planning in both **2D and 3D environments** containing circular (2D) and spherical (3D) obstacles.

The project demonstrates how artificial potential functions can guarantee **collision-free**, **goal-convergent** trajectories inside bounded workspaces.


## Features

- Classical Rimon–Koditschek navigation function formulation
- Supports:
  - 2D environments with circular obstacles
  - 3D environments with spherical obstacles
- Workspace boundary handling
- Numerical gradient computation
- Adaptive gradient descent for stability
- Static and animated visualizations


## File Overview

### 1. `rk_navigation_2d_static.py`
- 2D navigation using RK navigation function
- Displays:
  - Contour plot of navigation function φ(q)
  - Workspace boundary
  - Obstacles
  - Robot trajectory from start to goal
- No animation (static visualization)

**Use when:**  
You want a clear mathematical visualization of the navigation function landscape.

---

### 2. `rk_navigation_2d_animation.py`
- Animated 2D robot navigation
- Shows:
  - Moving robot
  - Trajectory trail
  - Live position updates
- Uses environments defined in `rk_environments_2d.py`

**Use when:**  
You want to demonstrate motion behavior dynamically.

---

### 3. `rk_environments_2d.py`
- Defines reusable 2D environments
- Each environment includes:
  - Workspace boundary
  - Obstacles
  - Start and goal locations
- Supports multiple predefined scenarios

**Use when:**  
You want clean separation between environment definition and planning logic.

---

### 4. `rk_navigation_3d.py`
- Full 3D implementation of RK navigation functions
- Features:
  - Spherical obstacles
  - Spherical workspace boundary
  - Adaptive step-size control
  - Safety checks to avoid obstacle penetration
  - 3D trajectory visualization

**Use when:**  
You want to extend navigation functions to higher-dimensional planning problems.

---

## Requirements

Results are attached in the pdf file.
```bash
pip install numpy matplotlib

