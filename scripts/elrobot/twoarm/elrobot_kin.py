# SPDX-License-Identifier: Apache-2.0
# (research1, 2026-11-12) ElRobot kinematics and statics from the URDF alone (twoarm/elrobot_src/elrobot_follower.urdf, NormaCore
# 6b494f77, read only): forward kinematics of every link, the geometric Jacobian of any point on a link, and the gravity torques from
# the URDF's link masses and centres of mass. Conventions: URDF (joint origin xyz + rpy = fixed X-Y-Z, axis in the joint frame);
# a revolute joint rotates its child about the axis, a prismatic joint slides it; mimic joints follow their leader
# (q = multiplier * q_leader + offset). Statics: tau = g(q) + J(q)^T F, where F is the force the point applies to the outside world and
# g(q) the torque that holds the arm (and any extra point masses) still against gravity (g = 9.80665 m/s^2, -z). No dependency but
# numpy; check_kin.py compares all of it with PyBullet. Units: m, rad, kg, N, N m.
import math, os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

URDF = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_src/elrobot_follower.urdf'))
G = 9.80665
ARM = [f"rev_motor_0{i}" for i in range(1, 8)]     # the seven arm joints
GRIPPER = "rev_motor_08"


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, a):
    k = np.asarray(axis, float); k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def tf(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _vec(s, n=3):
    return np.array([float(x) for x in s.split()]) if s else np.zeros(n)


class Robot:
    """The URDF tree with its joints, limits, mimics, link inertials and mesh origins."""

    def __init__(self, urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.links, self.joints, self.child_of = {}, {}, {}
        for L in root.findall("link"):
            inert = L.find("inertial")
            vis = L.find("visual")
            mesh = vis.find("geometry/mesh") if vis is not None else None
            self.links[L.get("name")] = dict(
                mass=float(inert.find("mass").get("value")) if inert is not None else 0.0,
                com=_vec(inert.find("origin").get("xyz")) if inert is not None else np.zeros(3),
                mesh=mesh.get("filename") if mesh is not None else None,
                mesh_scale=_vec(mesh.get("scale")) if mesh is not None else np.ones(3),
                mesh_xyz=_vec(vis.find("origin").get("xyz")) if vis is not None else np.zeros(3),
                mesh_rpy=_vec(vis.find("origin").get("rpy")) if vis is not None else np.zeros(3))
        for J in root.findall("joint"):
            o = J.find("origin")
            lim = J.find("limit"); mim = J.find("mimic"); ax = J.find("axis")
            j = dict(name=J.get("name"), type=J.get("type"), parent=J.find("parent").get("link"), child=J.find("child").get("link"),
                     T0=tf(rpy_matrix(*_vec(o.get("rpy"))), _vec(o.get("xyz"))) if o is not None else np.eye(4),
                     axis=_vec(ax.get("xyz")) if ax is not None else np.array([1.0, 0, 0]),
                     lower=float(lim.get("lower")) if lim is not None else None, upper=float(lim.get("upper")) if lim is not None else None,
                     effort=float(lim.get("effort")) if lim is not None else None, velocity=float(lim.get("velocity")) if lim is not None else None,
                     mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None)
            self.joints[j["name"]] = j
            self.child_of[j["child"]] = j["name"]
        parents = {j["parent"] for j in self.joints.values()}
        children = {j["child"] for j in self.joints.values()}
        self.root = (parents - children).pop()

    def chain(self, link):
        """Joint names from the root to link, in order."""
        out = []
        while link != self.root:
            jn = self.child_of[link]
            out.append(jn)
            link = self.joints[jn]["parent"]
        return out[::-1]

    def full_q(self, q):
        """Every movable joint's value from a dict of the independent ones (mimics follow their leaders; missing = 0)."""
        out = {}
        for n, j in self.joints.items():
            if j["type"] in ("revolute", "prismatic", "continuous"):
                if j["mimic"]:
                    lead, mul, off = j["mimic"]
                    out[n] = mul * q.get(lead, 0.0) + off
                else:
                    out[n] = q.get(n, 0.0)
        return out

    def fk(self, q):
        """World transform of every link and of every joint frame (the joint frame = the child frame at the joint's origin)."""
        fq = self.full_q(q)
        T = {self.root: np.eye(4)}
        Tj = {}
        pending = list(self.joints.values())
        while pending:
            rest = []
            for j in pending:
                if j["parent"] not in T:
                    rest.append(j); continue
                Tjoint = T[j["parent"]] @ j["T0"]
                Tj[j["name"]] = Tjoint
                if j["type"] in ("revolute", "continuous"):
                    M = tf(axis_angle(j["axis"], fq[j["name"]]))
                elif j["type"] == "prismatic":
                    a = np.asarray(j["axis"], float); a = a / np.linalg.norm(a)
                    M = tf(p=a * fq[j["name"]])
                else:
                    M = np.eye(4)
                T[j["child"]] = Tjoint @ M
            pending = rest
        return T, Tj

    def jacobian(self, q, link, point_world, joints=ARM):
        """6 x n geometric Jacobian (linear on top, angular below) of a point fixed to `link`, for the listed revolute joints."""
        T, Tj = self.fk(q)
        on = set(self.chain(link))
        Jm = np.zeros((6, len(joints)))
        for i, n in enumerate(joints):
            if n not in on:
                continue
            j = self.joints[n]
            z = Tj[n][:3, :3] @ (np.asarray(j["axis"], float) / np.linalg.norm(j["axis"]))
            o = Tj[n][:3, 3]
            Jm[:3, i] = np.cross(z, np.asarray(point_world) - o)
            Jm[3:, i] = z
        return Jm

    def gravity(self, q, extra=(), joints=ARM):
        """Holding torques g(q) of the listed joints: every link's mass at its centre of mass, plus extra point masses given as
        (link, kg, point in that link's frame)."""
        T, Tj = self.fk(q)
        masses = [(n, L["mass"], L["com"]) for n, L in self.links.items()] + list(extra)
        tau = np.zeros(len(joints))
        gvec = np.array([0, 0, -G])
        for i, n in enumerate(joints):
            j = self.joints[n]
            z = Tj[n][:3, :3] @ (np.asarray(j["axis"], float) / np.linalg.norm(j["axis"]))
            o = Tj[n][:3, 3]
            for link, m, c in masses:
                if n not in self.chain(link):
                    continue
                cw = T[link][:3, :3] @ np.asarray(c) + T[link][:3, 3]
                tau[i] -= np.dot(np.cross(z, cw - o), m * gvec)   # the motor balances gravity's generalised force
        return tau

    def limits(self, joints=ARM):
        return np.array([[self.joints[n]["lower"], self.joints[n]["upper"]] for n in joints])

    def effort(self, joints=ARM):
        return np.array([self.joints[n]["effort"] for n in joints])


def max_force(Jv, g, tau_max, d):
    """Largest f >= 0 with |g + f * Jv^T d| <= tau_max on every joint (Jv: 3 x n linear Jacobian of the contact point, d: unit
    direction of the force the point applies to the world). Returns (f, index of the limiting joint); inf when no joint resists.
    0 when the arm cannot even hold itself (some |g_i| > tau_max)."""
    a = Jv.T @ d
    if np.any(np.abs(g) > tau_max + 1e-12):
        return 0.0, int(np.argmax(np.abs(g) - tau_max))
    best, who = math.inf, -1
    for i in range(len(a)):
        if abs(a[i]) < 1e-12:
            continue
        f = ((tau_max[i] - g[i]) / a[i]) if a[i] > 0 else ((-tau_max[i] - g[i]) / a[i])
        if f < best:
            best, who = f, i
    return best, who
