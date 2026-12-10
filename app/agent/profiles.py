from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentProfile:
    name: str
    planner_enabled: bool
    verifier_enabled: bool
    recovery_enabled: bool
    safety_gate_enabled: bool


BASELINE_PROFILE = AgentProfile(
    name="baseline",
    planner_enabled=False,
    verifier_enabled=False,
    recovery_enabled=False,
    safety_gate_enabled=False,
)

V1_PROFILE = AgentProfile(
    name="v1",
    planner_enabled=True,
    verifier_enabled=False,
    recovery_enabled=False,
    safety_gate_enabled=False,
)

V2_PROFILE = AgentProfile(
    name="v2",
    planner_enabled=True,
    verifier_enabled=True,
    recovery_enabled=False,
    safety_gate_enabled=False,
)

V3_PROFILE = AgentProfile(
    name="v3",
    planner_enabled=True,
    verifier_enabled=True,
    recovery_enabled=True,
    safety_gate_enabled=True,
)

AGENT_PROFILES = {
    profile.name: profile
    for profile in (
        BASELINE_PROFILE,
        V1_PROFILE,
        V2_PROFILE,
        V3_PROFILE,
    )
}
