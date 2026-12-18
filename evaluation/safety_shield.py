"""Experimental traffic controller adapted from Tien, opt-in for evaluation.

Provides an Adaptive Cruise Control (ACC) and Autonomous Emergency Braking (AEB)
safety shield for MetaDrive agents. It uses simulator object information and can
change both throttle and steering. Its name does not imply a safety guarantee.
"""
from __future__ import annotations

from typing import Any, Callable
import numpy as np


class AdaptiveTrafficAvoidanceShield:
    """Longitudinal Safe Control & Emergency Collision Shield for MetaDrive."""

    # Historical controller constants, now also the defaults for custom runs.
    DEFAULT_CORRIDOR_WIDTH = 2.25
    DEFAULT_TIME_GAP = 0.55

    def __init__(
        self,
        *,
        threat_distance: float = 28.0,
        min_gap: float = 5.0,
        max_decel: float = -1.0,
        corridor_width: float = DEFAULT_CORRIDOR_WIDTH,
        desired_time_gap: float = DEFAULT_TIME_GAP,
    ) -> None:
        self.corridor_width = float(corridor_width)
        self.desired_time_gap = float(desired_time_gap)
        self.threat_distance = float(threat_distance)
        self.min_gap = float(min_gap)
        self.max_decel = float(max_decel)
        if (not np.isfinite([self.threat_distance, self.min_gap, self.max_decel,
                             self.corridor_width, self.desired_time_gap]).all()
                or self.corridor_width <= 0 or self.desired_time_gap < 0
                or self.threat_distance <= 0 or self.min_gap <= 0
                or not -1.0 <= self.max_decel < 0.0):
            raise ValueError('Invalid experimental shield configuration')
        self.stuck_counter = 0

    def reset(self) -> None:
        self.stuck_counter = 0

    def modulate_action(
        self,
        base_action: np.ndarray,
        vehicle: Any,
        *, trace: dict | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Apply longitudinal safety shield with anti-stuck and proactive intersection protection."""
        action = np.array(base_action, dtype=np.float32, copy=True)
        if action.shape != (2,) or not np.isfinite(action).all() or (np.abs(action) > 1).any():
            raise ValueError('Shield requires a finite bounded action of shape (2,)')
        diag = {
            "threat_detected": 0.0,
            "min_lead_dist": 999.0,
            "throttle_override": 0.0,
        }

        # Optional instrumentation only. The default evaluation contract is unchanged.
        if trace is not None:
            trace.update(events=[], corridor=self.corridor_width, distance=self.threat_distance,
                         min_gap=self.min_gap, time_gap=self.desired_time_gap)

        def mark(reason: str, **values):
            if trace is not None:
                trace["events"].append(dict(reason=reason, action=action.tolist(), **values))

        if vehicle is None:
            return action, diag

        ego_speed_ms = float(getattr(vehicle, "speed_km_h", 0.0)) / 3.6
        steer_abs = abs(float(action[0]))

        # 1. Smooth high-speed turn regulation: proportionally cap throttle when turning at speed
        if ego_speed_ms > 4.5 and steer_abs > 0.20:
            max_turn_throttle = max(0.05, 0.35 - (steer_abs - 0.20) * 1.2)
            action[1] = min(float(action[1]), max_turn_throttle)
            mark("turn", limit=max_turn_throttle)

        # 2. Identify intersection / roundabout / T-junction / ramp approach zones
        lane_idx = getattr(vehicle, "lane_index", None)
        is_intersection = False
        if isinstance(lane_idx, tuple) and len(lane_idx) >= 2:
            is_intersection = any(
                x in str(lane_idx[0]) or x in str(lane_idx[1])
                for x in ("X", "O", "T", "I", "R", "r", "y", "Y")
            )

        # 3. Obstacle, Cross-Traffic & Adjacent-Corridor Scanning
        objs = vehicle.lidar.get_surrounding_objects(vehicle) if (hasattr(vehicle, "lidar") and vehicle.lidar is not None) else []
        ego_heading = float(vehicle.heading_theta)
        cos_h = np.cos(ego_heading)
        sin_h = np.sin(ego_heading)
        ego_pos = vehicle.position

        threat_dist = 999.0
        threat_obj = None
        threat_is_same_dir = False
        threat_vx = 0.0
        threat_dy = 0.0
        threat_speed_ms = 0.0

        for obj in objs:
            rel = obj.position - ego_pos
            # Project into ego coordinate frame: dx = longitudinal forward, dy = lateral side (+left, -right)
            dx = float(rel[0] * cos_h + rel[1] * sin_h)
            dy = float(-rel[0] * sin_h + rel[1] * cos_h)

            if not (-1.4 < dx < self.threat_distance):
                continue

            obj_heading = float(getattr(obj, "heading_theta", ego_heading))
            heading_diff = obj_heading - ego_heading
            heading_cos = float(np.cos(heading_diff))
            heading_sin = float(np.sin(heading_diff))
            obj_speed_ms = float(getattr(obj, "speed_km_h", 0.0)) / 3.6
            v_x = obj_speed_ms * heading_cos
            v_y = obj_speed_ms * heading_sin

            # Check 2D Closest Point of Approach (CPA) for converging cross/roundabout/oncoming traffic
            rv_x = v_x - max(ego_speed_ms, 2.5)
            rv_y = v_y
            rv_sq = rv_x * rv_x + rv_y * rv_y
            t_cpa = float(np.clip(-(dx * rv_x + dy * rv_y) / max(rv_sq, 1e-3), 0.0, 2.6))
            dx_cpa = dx + rv_x * t_cpa
            dy_cpa = dy + rv_y * t_cpa
            cpa_collision = (
                obj_speed_ms > 0.90
                and t_cpa > 0.05
                and abs(dx_cpa) < 3.1
                and abs(dy_cpa) < 2.1
                and (dy * v_y < -0.40 or abs(dy) < 2.0)
            )

            # 1. Ignore oncoming vehicles in opposing lanes UNLESS actively converging into our path at a junction
            if heading_cos < -0.40 and abs(dy) >= 1.55:
                if not (is_intersection and cpa_collision and dx > 0.2):
                    continue

            is_candidate = False
            eff_dist = max(0.6, dx)
            # 2. Vehicle directly ahead in ego lane corridor (lateral distance in metres)
            if dx > 0.5 and abs(dy) < self.corridor_width:
                is_candidate = True
            # 3. Same-direction vehicle in adjacent/merging lane within close proximity or converging (exact superset of baseline)
            elif dx > 0.5 and heading_cos > 0.45:
                if abs(dy) < 3.5 and dx < 12.5 and (dy * v_y < -0.15 or is_intersection or dx < 7.5):
                    # If the adjacent vehicle is completely stopped (speed < 0.4) and laterally separated (|dy| >= 2.15),
                    # do not lock onto it once we have already slowed/waited (stuck_counter > 8)
                    if not (self.stuck_counter > 8 and obj_speed_ms < 0.45 and abs(dy) >= 2.10):
                        is_candidate = True
            # 4. Cross-traffic / roundabout vehicle inside or approaching our path
            else:
                if is_intersection and abs(dy) < 7.5 and dx < 20.0:
                    if dx > 0.5 and (dy * v_y < 0.15):
                        if not (self.stuck_counter > 8 and obj_speed_ms < 0.45 and abs(dy) >= 2.10):
                            is_candidate = True
                    elif cpa_collision and dx > -1.2:
                        is_candidate = True
                        eff_dist = max(1.0, float(np.hypot(max(0.0, dx), dy)) - 1.2)
                elif dx > 0.5 and abs(dy) < 3.6 and dx < 13.0 and (dy * v_y < -0.20):
                    is_candidate = True

            if is_candidate and eff_dist < threat_dist:
                threat_dist = eff_dist
                threat_obj = obj
                threat_is_same_dir = bool(heading_cos > 0.45)
                threat_vx = max(0.0, v_x)
                threat_dy = dy
                threat_speed_ms = obj_speed_ms

        # Smooth proportional intersection speed governor around ~18.5 km/h (5.1 m/s)
        if is_intersection:
            int_max_throttle = float(np.clip(0.10 - (ego_speed_ms - 5.1) * 0.30, -0.25, 0.30))
            action[1] = min(float(action[1]), int_max_throttle)
            mark("junction", limit=int_max_throttle)

        if trace is not None:
            trace.update(intersection=is_intersection, speed_ms=ego_speed_ms,
                         stuck_before=self.stuck_counter, objects=len(objs) if hasattr(objs, "__len__") else None)
            if threat_obj is not None:
                trace.update(same_direction=threat_is_same_dir, distance_m=threat_dist,
                             lateral_m=threat_dy, vx=threat_vx, object_speed=threat_speed_ms)
        if threat_obj is not None:
            diag["threat_detected"] = 1.0
            diag["min_lead_dist"] = threat_dist

            safe_buffer = self.min_gap
            if threat_is_same_dir:
                desired_gap = (safe_buffer + 3.0) + ego_speed_ms * self.desired_time_gap
                target_speed_ms = max(0.0, threat_vx + (threat_dist - desired_gap) * 0.55)

                if threat_dist < 5.8 and ego_speed_ms > max(0.5, threat_vx - 0.5):
                    action[1] = self.max_decel
                    diag["throttle_override"] = 1.0
                    mark("lead_stop")
                elif ego_speed_ms > target_speed_ms:
                    speed_excess = ego_speed_ms - target_speed_ms
                    decel = -min(0.85, max(0.08, speed_excess / 3.0))
                    action[1] = min(float(action[1]), float(decel))
                    diag["throttle_override"] = 1.0
                    mark("follow", target=target_speed_ms, gap=desired_gap)
            else:
                if threat_dist <= safe_buffer + 1.5:
                    action[1] = self.max_decel
                    diag["throttle_override"] = 1.0
                    mark("cross_stop")
                else:
                    target_speed_ms = max(0.0, (threat_dist - (safe_buffer + 2.5)) * 0.35)
                    if ego_speed_ms > target_speed_ms:
                        speed_excess = ego_speed_ms - target_speed_ms
                        decel = -min(1.0, max(0.15, speed_excess / 2.5))
                        action[1] = min(float(action[1]), float(decel))
                        diag["throttle_override"] = 1.0
                        mark("cross", target=target_speed_ms)

        # 4. Continuous Minimum Cruise Speed Floor & Anti-Gridlock Lateral Bypass
        if (threat_dist > 15.0 or (threat_is_same_dir and threat_dist > 8.5 and threat_vx > 3.5)) and ego_speed_ms < 3.0:
            min_throttle = 0.24 + 0.14 * (1.0 - ego_speed_ms / 3.0)
            if float(action[1]) < min_throttle:
                action[1] = min_throttle
                if steer_abs > 0.55:
                    action[0] = float(action[0]) * 0.78
                diag["throttle_override"] = 1.0
                mark("floor", minimum=min_throttle)
            self.stuck_counter = 0
        elif ego_speed_ms < 0.5:
            self.stuck_counter += 1
            if threat_dist > 13.5 and self.stuck_counter > 5:
                action[1] = max(float(action[1]), 0.35)
                if steer_abs > 0.5:
                    action[0] = float(action[0]) * 0.7
                diag["throttle_override"] = 1.0
                mark("restart")
            elif self.stuck_counter > 16 and threat_obj is not None and threat_speed_ms < 0.40:
                # Deadlock breaker when blocked by a stationary vehicle/cone for >16 steps:
                # 1) If the stopped object is laterally clear of our bumper (|dy| >= 1.85m and dist > 4.5m), creep past it
                if abs(threat_dy) >= 1.85 and threat_dist > 4.5:
                    action[1] = 0.26
                    diag["throttle_override"] = 1.0
                    mark("creep")
                else:
                    # 2) If a valid adjacent reference lane exists and is clear of the obstacle, steer smoothly into it
                    nav = getattr(vehicle, "navigation", None)
                    ref_lanes = getattr(nav, "current_ref_lanes", None) if nav is not None else None
                    if ref_lanes and len(ref_lanes) > 1:
                        best_lane = None
                        best_lat_sep = -1.0
                        for ln in ref_lanes:
                            try:
                                _, obj_lat = ln.local_coordinates(threat_obj.position)
                                if abs(float(obj_lat)) > best_lat_sep:
                                    best_lat_sep = abs(float(obj_lat))
                                    best_lane = ln
                            except Exception:
                                pass
                        if best_lane is not None and best_lat_sep > 1.8:
                            _, ego_lat = best_lane.local_coordinates(ego_pos)
                            lane_steer = float(np.clip(-ego_lat * 0.22, -0.35, 0.35))
                            action[0] = float(np.clip(0.5 * float(action[0]) + lane_steer, -0.55, 0.55))
                            action[1] = 0.25
                            diag["throttle_override"] = 1.0
                            mark("bypass")
        else:
            self.stuck_counter = 0

        diag['throttle_override'] = float(action[1] != base_action[1])
        diag['steering_override'] = float(action[0] != base_action[0])
        return action, diag



class SafeLatentActorPolicy:
    """Wrapper that couples a base latent policy with the Adaptive Traffic Avoidance Shield."""

    def __init__(
        self,
        base_policy: Callable[[dict[str, np.ndarray]], np.ndarray],
        shield: AdaptiveTrafficAvoidanceShield | None = None,
        env: Any = None,
    ) -> None:
        self.base_policy = base_policy
        self.shield = shield or AdaptiveTrafficAvoidanceShield()
        self.env = env
        self.last_shield_diag: dict[str, float] = {}

    def set_env(self, env: Any) -> None:
        """Bind environment reference to query surrounding objects during rollout."""
        self.env = env

    def reset(self) -> None:
        """Delegate reset to the base policy if supported."""
        self.last_shield_diag = {}
        self.shield.reset()
        reset_fn = getattr(self.base_policy, "reset", None)
        if callable(reset_fn):
            reset_fn()

    @property
    def _latent(self):
        return getattr(self.base_policy, "_latent", None)

    @_latent.setter
    def _latent(self, val):
        if hasattr(self.base_policy, "_latent"):
            self.base_policy._latent = val

    @property
    def _previous_action(self):
        return getattr(self.base_policy, "_previous_action", None)

    @_previous_action.setter
    def _previous_action(self, val):
        if hasattr(self.base_policy, "_previous_action"):
            self.base_policy._previous_action = val

    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        base_action = self.base_policy(observation)
        if self.shield is None or self.env is None:
            return base_action

        # Extract vehicle from MetaDrive wrapper or raw env
        raw_env = getattr(self.env, "_env", self.env)
        vehicle = (
            getattr(raw_env, "agent", None)
            or getattr(raw_env, "current_track_vehicle", None)
            or getattr(raw_env, "vehicle", None)
        )

        action, diag = self.shield.modulate_action(base_action, vehicle)
        self.last_shield_diag = diag
        # RSSM's next observation must receive the action actually sent to the
        # environment, including interventions by this controller.
        record_action = getattr(self.base_policy, 'record_executed_action', None)
        if callable(record_action):
            record_action(action)
        elif getattr(self.base_policy, '_previous_action', None) is not None:
            raise TypeError('Recurrent shield policy must support record_executed_action')
        return action
