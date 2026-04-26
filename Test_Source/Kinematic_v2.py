"""
Kinematic.py — Chess Robot 4-DOF Kinematics
=============================================

Vertical Home Convention:
  All joints at 0° → arm points STRAIGHT UP along Z axis.

Robot Structure:
  Base(L1) → Shoulder(L2) → Elbow(L3) → Wrist(L4) → Tool(Lt, 80° from Z)

Angle Convention:
  θ1: Base yaw.  0° = +X (toward board). Positive = CCW from above.
  θ2: Shoulder.  0° = L2 along +Z (up). Positive = tilts toward board.
  θ3: Elbow, relative to L2.  0° = aligned. Positive = bends further forward.
  θ4: Wrist, relative to L3.  0° = aligned. Positive = bends further forward.

Coordinate System:
  X: toward chess board
  Y: left (from robot's perspective)
  Z: up

FK Equations (vertical plane, without tool):
  r = L2·sin(θ2) + L3·sin(θ2+θ3) + L4·sin(θ2+θ3+θ4)
  z = L1 + L2·cos(θ2) + L3·cos(θ2+θ3) + L4·cos(θ2+θ3+θ4)

  With tool (angle α from Z relative to L4):
  φ = θ2+θ3+θ4  (absolute angle of L4 from Z)
  tool direction from Z = φ + α
  r_tip = r + Lt·sin(φ+α)
  z_tip = z + Lt·cos(φ+α)

  Cartesian:
  x = r_tip · cos(θ1)
  y = r_tip · sin(θ1)

Gripper-Down Constraint (for chess):
  Tool must point -Z → φ + α = 180° → φ = 180° - α = 100°
  Therefore: θ2 + θ3 + θ4 = 100°
  When gripper is down, tool hangs vertically: zero horizontal offset.

Conversion to/from Horizontal Convention (old Kinematic.py):
  θ2_vertical =  90° - θ2_horizontal
  θ3_vertical = -θ3_horizontal
  θ4_vertical = -θ4_horizontal
  θ1 unchanged
"""

import math

# ═══════════════════════════════════════════════════════════════════════
# ROBOT PARAMETERS (cm, degrees)
# ═══════════════════════════════════════════════════════════════════════

L1 = 28.5  # base height
L2 = 20.0  # upper arm
L3 = 24.2  # forearm
L4 = 19.5  # wrist link
Lt = 37.3  # tool + gripper length
TOOL_ANGLE = 85.0  # degrees — tool axis angle from Z (= 90° - 10° from XY)

# Derived constant: φ value when gripper points straight down
GRIPPER_DOWN_PHI = 180.0 - TOOL_ANGLE  # = 100°

# Joint limits (degrees) — tune for actual hardware
JOINT_LIMITS = {
    "theta1": (-120.0, 120.0),
    "theta2": (-110.0, 110.0),
    "theta3": (-155.0, 155.0),
    "theta4": (-100.0, 100.0),
}

_EPS = 1e-9


# ═══════════════════════════════════════════════════════════════════════
# FORWARD KINEMATICS
# ═══════════════════════════════════════════════════════════════════════


def Forward_Kinematic(t1, t2, t3, t4):
    """
    FK: joint angles → gripper tip position.

    Args:
        t1..t4: Joint angles in degrees (vertical home convention).

    Returns:
        (x, y, z, phi_deg)
            x, y, z : gripper tip position (cm).
            phi_deg : absolute angle of L4 from Z = t2+t3+t4 (degrees).
    """
    t1r = math.radians(t1)
    t2r = math.radians(t2)
    s23 = t2r + math.radians(t3)
    phi = s23 + math.radians(t4)
    tool_dir = phi + math.radians(TOOL_ANGLE)

    r = (
        L2 * math.sin(t2r)
        + L3 * math.sin(s23)
        + L4 * math.sin(phi)
        + Lt * math.sin(tool_dir)
    )
    z = (
        L1
        + L2 * math.cos(t2r)
        + L3 * math.cos(s23)
        + L4 * math.cos(phi)
        + Lt * math.cos(tool_dir)
    )

    x = r * math.cos(t1r)
    y = r * math.sin(t1r)

    return round(x, 3), round(y, 3), round(z, 3), round(t2 + t3 + t4, 3)


def Forward_Kinematic_Wrist(t1, t2, t3, t4):
    """
    FK: joint angles → wrist position (end of L4, no tool).

    Returns:
        (x, y, z)
    """
    t1r = math.radians(t1)
    t2r = math.radians(t2)
    s23 = t2r + math.radians(t3)
    phi = s23 + math.radians(t4)

    r = L2 * math.sin(t2r) + L3 * math.sin(s23) + L4 * math.sin(phi)
    z = L1 + L2 * math.cos(t2r) + L3 * math.cos(s23) + L4 * math.cos(phi)

    x = r * math.cos(t1r)
    y = r * math.sin(t1r)

    return round(x, 3), round(y, 3), round(z, 3)


# ═══════════════════════════════════════════════════════════════════════
# INVERSE KINEMATICS — CHESS (gripper down)
# ═══════════════════════════════════════════════════════════════════════


def Inverse_Kinematic(x, y, z, phi_deg=None):
    """
    IK for chess robot.

    Solves for joint angles given gripper tip position and desired
    wrist orientation.  Default orientation = gripper pointing straight
    down (φ = 105° for 75° tool).

    Args:
        x, y, z : gripper tip target position (cm).
        phi_deg : desired θ2+θ3+θ4 in degrees (absolute angle of L4
                  from Z).  Default = GRIPPER_DOWN_PHI = 100°.

    Returns:
        (theta1, theta2, theta3, theta4) in degrees.

    Raises:
        ValueError: target is outside reachable workspace.
    """
    if phi_deg is None:
        phi_deg = GRIPPER_DOWN_PHI

    phi = math.radians(phi_deg)
    tool_dir = phi + math.radians(TOOL_ANGLE)

    # ── θ1 : base rotation ────────────────────────────────────────────
    theta1 = math.degrees(math.atan2(y, x))

    # ── Gripper tip → wrist position ─────────────────────────────────
    r_tip = math.sqrt(x * x + y * y)

    # Tool vector from wrist to tip
    tool_r = Lt * math.sin(tool_dir)  # horizontal component
    tool_z = Lt * math.cos(tool_dir)  # vertical component

    # Wrist = tip - tool_vector  (reverse tool offset)
    r_wrist = r_tip - tool_r
    z_wrist = z - tool_z

    # ── Wrist → 2-link target (subtract L4 contribution) ─────────────
    # L4 direction is known because φ is given.
    nx = r_wrist - L4 * math.sin(phi)
    nz = z_wrist - L1 - L4 * math.cos(phi)

    # ── 2-link IK for L2, L3 ─────────────────────────────────────────
    dist_sq = nx * nx + nz * nz
    dist = math.sqrt(dist_sq)

    max_reach = L2 + L3
    min_reach = abs(L2 - L3)

    if dist > max_reach + _EPS:
        raise ValueError(f"Unreachable: 2-link distance {dist:.4f} > max {max_reach}")
    if dist < min_reach - _EPS:
        raise ValueError(f"Unreachable: 2-link distance {dist:.4f} < min {min_reach}")

    c3 = (dist_sq - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
    c3 = max(-1.0, min(1.0, c3))
    s3_mag = math.sqrt(1.0 - c3 * c3)

    # ── Evaluate both elbow configurations ────────────────────────────
    # θ3 > 0 : elbow bends forward    (typical for reaching forward)
    # θ3 < 0 : elbow bends backward   (sometimes needed for close targets)

    LIMITS = [
        JOINT_LIMITS["theta1"],
        JOINT_LIMITS["theta2"],
        JOINT_LIMITS["theta3"],
        JOINT_LIMITS["theta4"],
    ]
    WEIGHTS = (0.1, 0.2, 0.3, 0.1)

    solutions = []
    for sign in [1, -1]:
        s3 = sign * s3_mag
        t3r = math.atan2(s3, c3)

        A = L2 + L3 * c3
        B = L3 * s3

        # Solve the 2×2 system:
        #   A·sin(θ2) + B·cos(θ2) = nx
        #   A·cos(θ2) − B·sin(θ2) = nz
        # Using Cramer's rule (denominator = A²+B² = dist_sq).
        if dist_sq < _EPS:
            t2r = 0.0
        else:
            t2r = math.atan2(A * nx - B * nz, B * nx + A * nz)

        t4r = phi - t2r - t3r

        sol = (
            theta1,
            math.degrees(t2r),
            math.degrees(t3r),
            math.degrees(t4r),
        )

        print(f"[IK DEBUG sign={sign:+d}] sol={tuple(round(a,2) for a in sol)}")

        # ── Hard-reject if ANY joint exceeds limit ────────────────────
        out_of_limits = False
        for ang, (lo, hi) in zip(sol, LIMITS):
            if ang < lo - _EPS or ang > hi + _EPS:
                print(f"[IK DEBUG] REJECT joint_limit: ang={ang:.2f} range=[{lo},{hi}]")
                out_of_limits = True
                break

        if out_of_limits:
            continue  # discard this solution entirely

        # ── Z-clearance: reject if gripper tip goes below ground ──────
        _, _, z_tip, _ = Forward_Kinematic(*sol)
        print(f"[IK DEBUG] z_tip={z_tip:.6f}")
        if z_tip < -_EPS:
            print(f"[IK DEBUG] REJECT z_clearance: z_tip={z_tip:.6f}")
            continue  # arm would go below ground plane

        # Score: lower is better (prefer smaller joint angles)
        score = 0.0
        for ang, w in zip(sol, WEIGHTS):
            score += abs(ang) * w
        solutions.append((score, sol))

    if not solutions:
        raise ValueError(
            "No valid IK solution: all candidates violate joint limits "
            "or z-clearance."
        )

    solutions.sort(key=lambda s: s[0])
    best_score, best = solutions[0]

    result = tuple(round(a, 3) for a in best)

    print(
        f"IK: θ1={result[0]:>7.2f}° θ2={result[1]:>7.2f}° "
        f"θ3={result[2]:>7.2f}° θ4={result[3]:>7.2f}° "
        f"[φ={result[1]+result[2]+result[3]:.1f}°]"
    )

    return result


# ═══════════════════════════════════════════════════════════════════════
# UTILITY: Convention conversion
# ═══════════════════════════════════════════════════════════════════════


def to_horizontal_convention(t1_v, t2_v, t3_v, t4_v):
    """
    Convert vertical-home angles to horizontal-home angles
    (compatible with old Kinematic.py).
    """
    return t1_v, 90.0 - t2_v, -t3_v, -t4_v


def from_horizontal_convention(t1_h, t2_h, t3_h, t4_h):
    """
    Convert horizontal-home angles to vertical-home angles.
    """
    return t1_h, 90.0 - t2_h, -t3_h, -t4_h


# ═══════════════════════════════════════════════════════════════════════
# VALIDATION
# ═══════════════════════════════════════════════════════════════════════


def check_joint_limits(t1, t2, t3, t4):
    """
    Check if joint angles are within limits.

    Returns:
        (ok, violations)
            ok        : True if all within limits.
            violations: list of (joint_name, angle, min, max) for violators.
    """
    names = ["theta1", "theta2", "theta3", "theta4"]
    angles = [t1, t2, t3, t4]
    violations = []

    for name, ang in zip(names, angles):
        lo, hi = JOINT_LIMITS[name]
        if ang < lo - _EPS or ang > hi + _EPS:
            violations.append((name, ang, lo, hi))

    return len(violations) == 0, violations


def check_z_clearance(t1, t2, t3, t4, z_min=0.0):
    """
    Verify gripper tip stays above z_min (default: ground level).

    Returns:
        (ok, z_tip)
    """
    _, _, z_tip, _ = Forward_Kinematic(t1, t2, t3, t4)
    return z_tip >= z_min, z_tip
