# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Definitions for neural-network components for RL-agents."""

from .actor_critic import ActorCritic
from .multi_critic_actor_critic import MultiCriticActorCritic
from .actor_critic_recurrent import ActorCriticRecurrent
from .dh_actor_critic import DHActorCritic
from .transformer_actor_critic import TransformerActorCritic
from .transformer1_actor_critic import Transformer1ActorCritic
from .sonic_robot_motion_actor_critic import SonicRobotMotionActorCritic
from .normalizer import EmpiricalNormalization, Normalizer
from .rnd import RandomNetworkDistillation
from .student_teacher import StudentTeacher
from .student_teacher_recurrent import StudentTeacherRecurrent

__all__ = [
    "ActorCritic",
    "ActorCriticRecurrent",
    "DHActorCritic",
    "MultiCriticActorCritic",
    "TransformerActorCritic",
    "Transformer1ActorCritic",
    "SonicRobotMotionActorCritic",
    "EmpiricalNormalization",
    "Normalizer",
    "RandomNetworkDistillation",
    "StudentTeacher",
    "StudentTeacherRecurrent",
]
